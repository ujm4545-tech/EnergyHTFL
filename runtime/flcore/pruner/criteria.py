"""
Pluggable per-channel importance criteria for the structured pruner.

Each criterion is a callable with signature:

    criterion(groups, model, dataloader, device, num_batches, global_protos)
        -> Dict[str, Tensor]   # group.name -> 1D score per channel

Higher score = more important (kept). The pruner takes top-k channels per
group by score, where k respects the per-group floor and the user's
prune_ratio cap.

To add a new criterion, define a function and decorate it with
``@register("my_name")``. It will then be selectable via the CLI's
``-prc my_name`` flag.

Built-in criteria
-----------------
- ``protochannel`` : |γ_c| × |∂L_proto/∂γ_c|  — falls back to magnitude when
                     no global prototypes exist (cold start).
- ``bn_magnitude`` : |γ_c|  — pure BN scale magnitude, no gradients needed.
- ``taylor_task``  : |γ_c| × |∂L_task/∂γ_c|  — Taylor expansion using
                     cross-entropy task loss.
- ``random``       : Uniform random scores. Use as a sanity-check baseline.
"""

from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


CRITERION_REGISTRY: Dict[str, Callable] = {}


def register(name: str):
    """Decorator that registers a function under ``name`` in the registry."""
    def deco(fn: Callable) -> Callable:
        CRITERION_REGISTRY[name] = fn
        return fn
    return deco


def list_criteria() -> List[str]:
    return sorted(CRITERION_REGISTRY.keys())


def get_criterion(name: str) -> Callable:
    if name not in CRITERION_REGISTRY:
        raise ValueError(
            f"Unknown criterion '{name}'. Available: {list_criteria()}"
        )
    return CRITERION_REGISTRY[name]


# ============================================================================
#  Data-free criteria
# ============================================================================

@register("random")
def score_random(
    groups: List, model=None, dataloader=None, device=None,
    num_batches: int = 4, global_protos: Optional[Dict] = None,
) -> Dict[str, torch.Tensor]:
    """Uniform random scores. Lower bound / sanity baseline."""
    return {g.name: torch.rand(g.bn.weight.shape[0]) for g in groups}


@register("bn_magnitude")
def score_bn_magnitude(
    groups: List, model=None, dataloader=None, device=None,
    num_batches: int = 4, global_protos: Optional[Dict] = None,
) -> Dict[str, torch.Tensor]:
    """|γ| — channels whose BN scale is near zero contribute least."""
    return {g.name: g.bn.weight.data.abs().cpu() for g in groups}


# ============================================================================
#  Gradient-based scaffolding
# ============================================================================

def _score_gradient_based(
    groups: List,
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_batches: int,
    loss_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """
    Run forward+backward on a few mini-batches under the given loss, then
    return |γ| × |∂L/∂γ| per channel for every group.
    """
    model.to(device)
    model.train()  # BN must be in train mode for gamma gradients to flow

    for g in groups:
        g.bn.weight.requires_grad_(True)
        if g.bn.weight.grad is not None:
            g.bn.weight.grad.zero_()

    count = 0
    for images, labels in dataloader:
        if count >= num_batches:
            break
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits, _feat, proj = model(images)
        loss = loss_fn(logits, proj, labels)
        if loss.requires_grad:
            loss.backward()
        count += 1

    scores: Dict[str, torch.Tensor] = {}
    for g in groups:
        gamma = g.bn.weight.data.abs().cpu()
        grad = (
            g.bn.weight.grad.abs().cpu()
            if g.bn.weight.grad is not None
            else torch.ones_like(gamma)
        )
        scores[g.name] = gamma * grad

    model.eval()
    return scores


# ============================================================================
#  Gradient-based criteria
# ============================================================================

@register("taylor_task")
def score_taylor_task(
    groups: List, model: nn.Module, dataloader: DataLoader,
    device: torch.device, num_batches: int = 4,
    global_protos: Optional[Dict] = None,
) -> Dict[str, torch.Tensor]:
    """|γ| × |∂L_CE/∂γ| — Taylor sensitivity using the task (CE) loss."""
    ce = nn.CrossEntropyLoss()

    def loss_fn(logits, proj, labels):
        return ce(logits, labels)

    return _score_gradient_based(
        groups, model, dataloader, device, num_batches, loss_fn,
    )


@register("protochannel")
def score_protochannel(
    groups: List, model: nn.Module, dataloader: DataLoader,
    device: torch.device, num_batches: int = 4,
    global_protos: Optional[Dict[int, torch.Tensor]] = None,
) -> Dict[str, torch.Tensor]:
    """
    |γ| × |∂L_proto/∂γ| — gradient is taken through the prototype-alignment
    MSE loss (averaged over classes present in the batch).

    Falls back to ``bn_magnitude`` when ``global_protos`` is empty/None
    (i.e. before the federation has produced any aggregated prototypes).
    """
    if not global_protos:
        return score_bn_magnitude(groups)

    protos = {
        k: (v.detach() if hasattr(v, 'detach') else v)
        for k, v in global_protos.items()
        if not isinstance(v, list)
    }
    if not protos:
        return score_bn_magnitude(groups)

    def loss_fn(logits, proj, labels):
        loss = torch.tensor(0.0, device=proj.device)
        count = 0
        for cls_id, proto_vec in protos.items():
            mask = labels == cls_id
            if mask.sum() > 0:
                target = proto_vec.to(proj.device).unsqueeze(0).expand(
                    int(mask.sum()), -1
                )
                loss = loss + F.mse_loss(proj[mask], target)
                count += 1
        return loss / max(count, 1)

    return _score_gradient_based(
        groups, model, dataloader, device, num_batches, loss_fn,
    )
