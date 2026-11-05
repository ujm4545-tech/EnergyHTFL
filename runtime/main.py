"""Minimal entry point for the four PASP/EATS ablation arms.

The implementation modules retain their original import paths so saved model
objects and staged checkpoints remain readable. Training uses the original
per-example prototype MSE; historical PASP importance uses per-example MSE
averaged over the classes shared with the global prototype reference.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
from types import SimpleNamespace


METHODS = {
    "fedproto": ("fixed", 0),
    "pasp": ("fixed", 1),
    "eats": ("ours", 0),
    "pasp_eats": ("ours", 1),
}

# The defaults reproduce the current fixed experimental protocol. Method
# switches and filesystem locations are set separately below.
DEFAULTS = {
    "dataset": "Cifar10", "num_classes": 10, "seed": 0,
    "num_clients": 50, "join_ratio": 1.0, "random_join_ratio": False,
    "global_rounds": 50, "eval_gap": 1, "batch_size": 256,
    "local_learning_rate": 0.04, "local_epochs": 5, "lamda": 1.0,
    "feature_dim": 512, "model_family": "HtFE-img-4",
    "few_shot": 0, "client_drop_rate": 0.0,
    "train_slow_rate": 0.0, "send_slow_rate": 0.0,
    "time_select": False, "time_threthold": 10000, "top_cnt": 100,
    "auto_break": False, "models_folder_name": "",
    "enable_energy_measurement": 1, "target_system_energy_j": 0.0,
    "target_client_energy_j": 0.0, "target_energy_accounting": "system",
    "min_rounds_before_energy_stop": 50, "fixed_batch_size": 32,
    "adaptive_epoch_min": 1, "adaptive_epoch_max": 5,
    "allocation_profile_rounds": 2, "allocation_profile_with_emax": 1,
    "epoch_ema_beta": 0.7, "knee_threshold": 0.4,
    "epoch_allocation_mode": "ours_raw_knee", "calibration_lambda": 0.0,
    "utility_energy_transform": "log1p", "utility_energy_log_scale": 1.0,
    "scheduler_cost_source": "energy", "score_eps": 1e-12,
    "prune_start": 2, "prune_interval": 2, "prune_ratio": 0.1,
    "prune_max": 0.8, "prune_batches": 5, "prune_when": "before",
    "prune_criterion": "protochannel", "prune_arch": "multi",
    "normalize_proto_loss": 0, "normalize_proto_eval": 0,
    "proto_loss_warmup_rounds": 0, "enable_finite_checks": 1,
}

MODEL_EXPRESSIONS = [
    "FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600)",
    "torchvision.models.googlenet(pretrained=False, aux_logits=False, num_classes=args.num_classes)",
    "mobilenet_v2(pretrained=False, num_classes=args.num_classes)",
    "torchvision.models.resnet101(pretrained=False, num_classes=args.num_classes)",
]


def build_args(config, method, output, device="cuda"):
    """Resolve a flat JSON configuration without instantiating models or CUDA."""
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    values = {**DEFAULTS, **config}
    if values["model_family"] != "HtFE-img-4":
        raise ValueError("This compact runtime includes only HtFE-img-4")
    if values["dataset"] != "Cifar10" or values["num_classes"] != 10:
        raise ValueError("The supplied model/data protocol is CIFAR-10 with 10 classes")
    if values["global_rounds"] < 1 or values["num_clients"] < 1:
        raise ValueError("global_rounds and num_clients must be positive")
    if values["adaptive_epoch_min"] != 1:
        raise ValueError("The paper scheduler allocates at least one epoch")
    if values["normalize_proto_loss"] or values["normalize_proto_eval"]:
        raise ValueError("This protocol retains the original unnormalized prototype MSE")
    if values["models_folder_name"]:
        raise ValueError("Initialize the four models from the seed; resume with EATS_RESUME_PATH")
    output = Path(output).resolve()
    # The inherited base class treats a path containing 'temp' as an existing
    # model store. Reject it instead of silently skipping model initialization.
    if "temp" in str(output):
        raise ValueError("Use an output path without the literal substring 'temp'")
    policy, pruning = METHODS[method]
    values.update(
        algorithm="FedProtopru", device=device, goal="ablation_" + method,
        save_folder_name=str(output / "models"),
        local_epoch_policy=policy, enable_proto_pruning=pruning,
        models=list(MODEL_EXPRESSIONS), alt_enabled=0,
    )
    return SimpleNamespace(**values)


def set_seed(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS, default="pasp_eats")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--device-id", default="0")
    parser.add_argument("--check", action="store_true", help="Import/configuration check; no model construction or GPU calls")
    cli = parser.parse_args()
    config = json.loads(cli.config.read_text(encoding="utf-8-sig"))
    args = build_args(config, cli.method, cli.output, cli.device)
    # Set environment before importing torch/Zeus. The top-level orchestrator
    # supplies the fixed physical GPU mapping and held-out split manifest.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", cli.device_id)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ["HTFL_DATA_ROOT"] = str(cli.data_root.resolve())
    from flcore.servers.serverprotopru import FedProtopru
    if cli.check:
        import torch
        print(json.dumps({"status": "configuration_and_imports_ok", "method": cli.method,
                          "cuda_initialized": torch.cuda.is_initialized(),
                          "effective_config": vars(args)}, indent=2))
        return
    if args.enable_energy_measurement and cli.device != "cuda":
        raise ValueError("Measured GPU energy requires --device cuda; --check is CPU-only")
    if args.local_epoch_policy == "ours" and not args.enable_energy_measurement:
        raise ValueError("EATS requires positive measured GPU energy")
    if not os.environ.get("EATS_SPLIT_MANIFEST"):
        raise ValueError("Set EATS_SPLIT_MANIFEST to the fixed validation/test split")
    if not Path(os.environ["EATS_SPLIT_MANIFEST"]).is_file():
        raise FileNotFoundError(os.environ["EATS_SPLIT_MANIFEST"])
    data = cli.data_root.resolve() / args.dataset
    for split in ("train", "test"):
        for cid in range(args.num_clients):
            if not (data / split / f"{cid}.npz").is_file():
                raise FileNotFoundError(data / split / f"{cid}.npz")
    output = cli.output.resolve()
    if not os.environ.get("EATS_RESUME_PATH") and (output / "models").exists():
        raise FileExistsError("Existing model output: select a fresh directory or explicit checkpoint resume")
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("EATS_STAGE_END", str(args.global_rounds))
    os.environ.setdefault("EATS_CHECKPOINT_PATH", str(output / f"stage{os.environ['EATS_STAGE_END']}.pt"))
    os.environ.setdefault("EATS_EVAL_SPLIT", "validation")
    os.environ.setdefault("HTFL_ENERGY_STRICT", "1")
    os.environ.setdefault("ENERGY_METER_MIN_WINDOW_SEC", "0.5")
    set_seed(int(args.seed))
    server = FedProtopru(args, int(args.seed))
    server.train()


if __name__ == "__main__":
    main()
