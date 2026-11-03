import numpy as np
import os
import torch
from collections import defaultdict
import json
from functools import lru_cache


@lru_cache(maxsize=2)
def _eats_split_manifest(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def read_data(dataset, idx, is_train=True):
    dataset_root = os.environ.get("HTFL_DATA_ROOT", "../dataset")
    if is_train:
        data_dir = os.path.join(dataset_root, dataset, 'train/')
    else:
        data_dir = os.path.join(dataset_root, dataset, 'test/')

    file = data_dir + str(idx) + '.npz'
    with open(file, 'rb') as f:
        data = np.load(f, allow_pickle=True)['data'].tolist()
    # Preserve all original training examples. The original evaluation pool is
    # partitioned before the sweep into validation and final-test subsets.
    manifest_path = os.environ.get("EATS_SPLIT_MANIFEST")
    if not is_train and manifest_path:
        split = os.environ.get("EATS_EVAL_SPLIT", "validation")
        if split not in ("validation", "test"):
            raise ValueError("EATS_EVAL_SPLIT must be validation or test")
        manifest = _eats_split_manifest(manifest_path)
        entry = manifest["clients"][str(idx)]
        if len(data["y"]) != entry["original_count"]:
            raise ValueError("Evaluation split source count mismatch")
        selected = np.asarray(entry[split], dtype=np.int64)
        data = {key: np.asarray(value)[selected] for key, value in data.items()}
    return data


def read_client_data(dataset, idx, is_train=True, few_shot=0):
    data = read_data(dataset, idx, is_train)
    if "News" in dataset:
        data_list = process_text(data)
    elif "Shakespeare" in dataset:
        data_list = process_Shakespeare(data)
    else:
        data_list = process_image(data)

    if is_train and few_shot > 0:
        shot_cnt_dict = defaultdict(int)
        data_list_new = []
        for data_item in data_list:
            label = data_item[1].item()
            if shot_cnt_dict[label] < few_shot:
                data_list_new.append(data_item)
                shot_cnt_dict[label] += 1
        data_list = data_list_new
    return data_list

def process_image(data):
    X = torch.Tensor(data['x']).type(torch.float32)
    y = torch.Tensor(data['y']).type(torch.int64)
    return [(x, y) for x, y in zip(X, y)]


def process_text(data):
    X, X_lens = list(zip(*data['x']))
    y = data['y']
    X = torch.Tensor(X).type(torch.int64)
    X_lens = torch.Tensor(X_lens).type(torch.int64)
    y = torch.Tensor(data['y']).type(torch.int64)
    return [((x, lens), y) for x, lens, y in zip(X, X_lens, y)]


def process_Shakespeare(data):
    X = torch.Tensor(data['x']).type(torch.int64)
    y = torch.Tensor(data['y']).type(torch.int64)
    return [(x, y) for x, y in zip(X, y)]
