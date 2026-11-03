"""Rebuild the fixed 50-client CIFAR-10 partition without redistributing images.

Indices refer to official CIFAR-10 training images followed by official test
images. This study repartitions their combined pool; it does not retain the
standard 50,000/10,000 benchmark split. See data/partition_manifest.json.gz.

CIFAR-10: Alex Krizhevsky, Vinod Nair, Geoffrey Hinton.
Please cite Krizhevsky, Learning Multiple Layers of Features from Tiny Images
(2009), as requested at https://www.cs.toronto.edu/~kriz/cifar.html.
Dataset terms are separate from this repository's code license.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "data" / "partition_manifest.json.gz"
EVAL_SPLIT = ROOT / "configs" / "eval_split.json"


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def array_hash(array):
    return sha256_bytes(np.ascontiguousarray(array).tobytes())


def load_manifest():
    with gzip.open(MANIFEST, "rt", encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest.get("format_version") != 1:
        raise ValueError("Unsupported partition manifest version")
    entries = manifest["clients"]
    if {(e["split"], e["client_id"]) for e in entries} != {
            (split, client) for split in ("train", "test") for client in range(50)}:
        raise ValueError("Partition must contain exactly 50 training/evaluation clients")
    indices = [index for entry in entries for index in entry["indices"]]
    if len(entries) != 100 or sorted(indices) != list(range(60000)):
        raise ValueError("Manifest must partition every official image exactly once")
    if sha256_bytes(EVAL_SPLIT.read_bytes()) != manifest["evaluation_split_sha256"]:
        raise ValueError("The fixed validation/test index file has changed")
    split = json.loads(EVAL_SPLIT.read_text(encoding="utf-8"))
    for entry in entries:
        if entry["count"] != len(entry["indices"]):
            raise ValueError("Manifest count mismatch")
        if entry["split"] == "test":
            item = split["clients"][str(entry["client_id"])]
            if (item["original_count"] != entry["count"] or
                    sorted(item["validation"] + item["test"]) != list(range(entry["count"]))):
                raise ValueError("Evaluation subsets do not partition the original client pool")
    return manifest


def verify_arrays(x, y, entry):
    if (x.dtype != np.dtype("float32") or y.dtype != np.dtype("int64") or
            list(x.shape) != entry["shape"] or y.shape != (entry["count"],)):
        raise ValueError(f"Unexpected array layout: {entry['split']}/{entry['client_id']}")
    if array_hash(x) != entry["x_sha256"] or array_hash(y) != entry["y_sha256"]:
        raise ValueError(f"Array values/order differ from fixed partition: {entry['split']}/{entry['client_id']}")


def verify_file(path, entry):
    # These are the existing project format: a trusted local dict of x/y arrays.
    with np.load(path, allow_pickle=True) as archive:
        item = archive["data"].item()
    verify_arrays(np.asarray(item["x"]), np.asarray(item["y"]), entry)


def client_file(base, entry):
    return base / entry["split"] / f"{entry['client_id']}.npz"


def normalized_images(images):
    # Keep each float32 operation: algebraically equivalent expressions can
    # produce different last bits from the existing ToTensor/Normalize arrays.
    x = images.astype(np.float32) / np.float32(255.0)
    return (x - np.float32(0.5)) / np.float32(0.5)


def atomic_npz(path, x, y):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, data={"x": x, "y": y})
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def copy_prepared(source, destination, entries):
    source = source.resolve()
    if (source / "Cifar10").is_dir():
        source = source / "Cifar10"
    # Validate the entire source before copying any images.
    for entry in entries:
        verify_file(client_file(source, entry), entry)
    for entry in entries:
        output = client_file(destination, entry)
        if output.exists():
            verify_file(output, entry)
            continue
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(client_file(source, entry), output)
        verify_file(output, entry)


def rebuild(cache, download, destination, manifest):
    # Torchvision checks the official archive/batch checksums. No augmentation
    # or partition RNG is used: all sample membership/order comes from indices.
    from torchvision.datasets import CIFAR10

    train = CIFAR10(str(cache), train=True, download=download)
    test = CIFAR10(str(cache), train=False, download=download)
    images = np.concatenate((train.data, test.data)).transpose(0, 3, 1, 2)
    labels = np.asarray(train.targets + test.targets, dtype=np.int64)
    if (array_hash(images) != manifest["official_images_chw_sha256"] or
            array_hash(labels) != manifest["official_labels_int64_sha256"]):
        raise ValueError("Official CIFAR-10 image/label order does not match the manifest")
    for entry in manifest["clients"]:
        output = client_file(destination, entry)
        if output.exists():
            verify_file(output, entry)
            continue
        indices = np.asarray(entry["indices"], dtype=np.int64)
        x = normalized_images(images[indices])
        y = labels[indices]
        verify_arrays(x, y, entry)
        atomic_npz(output, x, y)
        verify_file(output, entry)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data",
                        help="Output dataset parent; creates Cifar10/train and Cifar10/test")
    parser.add_argument("--cache", type=Path, default=None,
                        help="Official torchvision CIFAR10 cache (default: DATA_ROOT/rawdata)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--source", type=Path, help="Validate/copy an existing prepared dataset root or Cifar10 folder")
    mode.add_argument("--download", action="store_true", help="Allow torchvision to download official CIFAR10")
    mode.add_argument("--verify-only", action="store_true", help="Validate existing files without copying/downloading")
    args = parser.parse_args()
    manifest = load_manifest()
    destination = args.data_root.resolve() / "Cifar10"
    if args.verify_only:
        for entry in manifest["clients"]:
            verify_file(client_file(destination, entry), entry)
    elif args.source is not None:
        copy_prepared(args.source, destination, manifest["clients"])
    else:
        cache = args.cache.resolve() if args.cache else args.data_root.resolve() / "rawdata"
        rebuild(cache, args.download, destination, manifest)

    config = destination / "config.json"
    config_bytes = manifest["original_partition_config_json"].encode("utf-8")
    if args.verify_only:
        if config.read_bytes() != config_bytes:
            raise ValueError("Partition config differs from the fixed source config")
    elif config.exists():
        if config.read_bytes() != config_bytes:
            raise ValueError("Refusing to overwrite a different partition config")
    else:
        config.write_bytes(config_bytes)
    print(json.dumps({"status": "verified", "data_root": str(args.data_root.resolve()),
                      "client_files": 100, "counts": manifest["counts"],
                      "evaluation_split": str(EVAL_SPLIT),
                      "official_pool_repartitioned": True}, indent=2))


if __name__ == "__main__":
    main()
