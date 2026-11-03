"""The class-mean prototype alignment objective in manuscript Eq. (7)."""

from typing import Mapping, Optional

import torch


def class_mean_prototype_loss(
    representations: torch.Tensor,
    labels: torch.Tensor,
    global_prototypes: Optional[Mapping[int, torch.Tensor]],
) -> torch.Tensor:
    """Mean squared L2 error over available classes present in this batch.

    For each shared class, average its embeddings first, sum squared errors
    over feature coordinates, then weight each class equally. There is no
    feature-dimension division or representation normalization. Server
    prototypes are fixed targets, detached and cast to the embedding dtype.

    Missing classes (including legacy list placeholders) do not contribute
    to the denominator. Cold start or no shared class returns a differentiable
    zero, so callers can use the same objective throughout local training.
    """
    if representations.ndim != 2 or not representations.is_floating_point():
        raise ValueError("representations must be a floating [batch, feature] tensor")
    if labels.ndim != 1 or labels.shape[0] != representations.shape[0]:
        raise ValueError("labels must have one entry per representation")
    if labels.device != representations.device:
        raise ValueError("labels and representations must be on the same device")

    terms = []
    if global_prototypes:
        for class_id in torch.unique(labels).tolist():
            target = global_prototypes.get(class_id)
            if target is None or isinstance(target, list):
                continue
            if not isinstance(target, torch.Tensor):
                raise TypeError("global prototypes must be tensors or missing-class placeholders")
            if target.ndim != 1 or target.shape[0] != representations.shape[1]:
                raise ValueError("global prototype and representation feature dimensions differ")
            local_mean = representations[labels == class_id].mean(dim=0)
            target = target.detach().to(
                device=representations.device, dtype=representations.dtype
            )
            terms.append((local_mean - target).square().sum())

    if not terms:
        return representations.sum() * 0.0
    return torch.stack(terms).mean()
