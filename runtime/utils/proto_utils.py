from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F


def safe_mean(values, default=0.0):
    if values is None or len(values) == 0:
        return float(default)
    return float(np.mean(values))


def proto_to_tensor(proto):
    if torch.is_tensor(proto):
        return proto.detach().float().cpu()
    return torch.tensor(proto, dtype=torch.float32)


def is_finite_proto(proto):
    tensor = proto_to_tensor(proto)
    return bool(torch.isfinite(tensor).all().item())


def clone_proto_dict(proto_dict):
    if proto_dict is None:
        return None

    return {
        label: proto_to_tensor(proto).clone()
        for label, proto in proto_dict.items()
        if not isinstance(proto, list) and is_finite_proto(proto)
    }


def average_proto_dict(proto_dict):
    """
    label -> tensor 또는 label -> [tensor, tensor, ...]
    형태를 label -> mean tensor 로 변환
    """
    out = {}

    if proto_dict is None:
        return out

    for label, proto in proto_dict.items():
        if isinstance(proto, list):
            if len(proto) == 0:
                continue
            vectors = [
                proto_to_tensor(p)
                for p in proto
                if is_finite_proto(p)
            ]
            if len(vectors) == 0:
                continue
            out[label] = torch.stack(vectors, dim=0).mean(dim=0)
        else:
            if is_finite_proto(proto):
                out[label] = proto_to_tensor(proto)

    return out


def aggregate_proto_dicts(local_protos_list):
    """
    여러 client의 label -> tensor dict를 받아 label별 평균 prototype 생성
    """
    agg_dict = defaultdict(list)

    for local_protos in local_protos_list:
        if local_protos is None:
            continue

        local_protos = average_proto_dict(local_protos)

        for label, proto in local_protos.items():
            if is_finite_proto(proto):
                agg_dict[label].append(proto_to_tensor(proto))

    out = {}
    for label, vectors in agg_dict.items():
        if len(vectors) == 1:
            out[label] = vectors[0].clone()
        else:
            out[label] = torch.stack(vectors, dim=0).mean(dim=0)

    return out


def score_proto_dict_against_reference(proto_dict, reference_dict, eps=1e-12, signed=False):
    """
    Prototype alignment score used for both local epoch profiling and
    server-side compatibility evaluation.

    Align(P, P_g)
    =
    mean_c [
        shifted_cosine(p_c, p_c^g)
        *
        inverse_distance(p_c, p_c^g)
    ]

    For paper EATS (signed=True), use Eq. (9): cosine/(1+distance).
    Keep the historical shifted scorer by default for ALT and other baselines.
    Empty/no-overlap prototype dictionaries return 0 only as an explicit
    bootstrapping convention. Zero-norm pairs use cosine 0 via the epsilon
    guarded cosine operation. They do not become positive alignment in EATS.

    shifted_cosine(a,b) = 0.5 * (1 + cos(a,b)) [legacy only]
    inverse_distance(a,b) = 1 / (1 + ||a-b||_2)
    """

    if proto_dict is None or reference_dict is None:
        return 0.0

    proto_dict = average_proto_dict(proto_dict)
    reference_dict = average_proto_dict(reference_dict)

    valid_labels = [
        label for label in proto_dict.keys()
        if label in reference_dict
    ]

    if len(valid_labels) == 0:
        return 0.0

    align_scores = []

    for label in valid_labels:
        vec = proto_to_tensor(proto_dict[label]).flatten()
        ref = proto_to_tensor(reference_dict[label]).flatten()

        if vec.numel() != ref.numel():
            raise ValueError(
                f"Prototype dimension mismatch for label {label}: "
                f"local={tuple(vec.shape)}, reference={tuple(ref.shape)}"
            )

        cos = F.cosine_similarity(
            vec.unsqueeze(0),
            ref.unsqueeze(0),
            dim=1,
            eps=eps,
        ).item()

        if signed:
            alignment_cos = float(cos)
        else:
            # Preserve the historical scorer for algorithms other than EATS.
            alignment_cos = float(np.clip(0.5 * (1.0 + float(cos)), 0.0, 1.0))

        dist = torch.norm(vec - ref, p=2).item()
        inv_dist = 1.0 / (1.0 + max(0.0, float(dist)))

        align_scores.append(alignment_cos * inv_dist)

    return safe_mean(align_scores, default=0.0)
