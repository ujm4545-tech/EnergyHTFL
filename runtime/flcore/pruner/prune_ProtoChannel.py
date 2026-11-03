"""
ProtoChannel: Prototype-Aware Structured Channel Pruning
=========================================================
A modular, drop-in structured pruning library that uses prototype alignment
gradients to guide channel importance scoring.

Criterion (ProtoChannel):
    importance_c = |γ_c| × |∂L_proto / ∂γ_c|

where γ_c is the BatchNorm scale for channel c, and L_proto is the MSE
between projected features and class-mean prototypes in a shared
embedding space.

Quick start
-----------
    from protochannel import ProtoChannelPruner

    pruner = ProtoChannelPruner(
        model=model,
        proto_dim=128,
        projection_layer_name="projection",   # nn.Linear(feat_dim, proto_dim)
    )

    # After some training rounds, compute & store prototypes
    prototypes = pruner.compute_prototypes(train_loader, device, num_classes=10)

    # Prune 10% of remaining channels in one shot
    log = pruner.step(
        dataloader=train_loader,
        global_protos=prototypes,
        device=device,
        prune_ratio=0.10,
    )
    print(log)  # per-group before/after channel counts

Architecture support
--------------------
Works with any model that contains (Conv2d → BatchNorm2d) pairs.
Three built-in group discovery strategies are provided:

- ``"resnet"``   — BasicBlock inner conv1→bn1 groups
- ``"mobilenet"`` — InvertedResidual expand conv groups
- ``"efficientnet"`` — MBConv expand conv groups
- ``"auto"``     — scans all (Conv2d, BatchNorm2d) pairs automatically

You can also register a custom ``group_fn`` for arbitrary architectures.

License: MIT
"""

from __future__ import annotations

import copy
import math
import warnings
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


# ============================================================================
# Data structures
# ============================================================================

@dataclass
class PruneGroupSpec:
    """Describes one prunable (conv, bn) group and its dependents."""

    name: str
    conv: nn.Conv2d
    bn: nn.BatchNorm2d
    # Layers whose *input* channels must shrink when this group is pruned
    dependent_convs: List[nn.Conv2d] = field(default_factory=list)
    # Paired depthwise conv+bn (for MobileNet / EfficientNet expand groups)
    dw_conv: Optional[nn.Conv2d] = None
    dw_bn: Optional[nn.BatchNorm2d] = None
    # Project conv whose input channels depend on this group
    proj_conv: Optional[nn.Conv2d] = None
    # Squeeze-Excitation module to resize (EfficientNet)
    se_module: Optional[nn.Module] = None
    # Downstream Linear whose input must shrink when this group is pruned
    # (e.g. conv-then-flatten-then-fc). Each kept channel maps to
    # ``linear_in_per_channel`` consecutive input features (= flattened
    # spatial size of the feature map after the final pool).
    downstream_linear: Optional[nn.Linear] = None
    linear_in_per_channel: int = 1
    # Arbitrary metadata
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PruneLog:
    """Per-group record of what was pruned."""

    name: str
    channels_before: int
    channels_after: int

    @property
    def ratio(self) -> float:
        if self.channels_before == 0:
            return 0.0
        return 1.0 - self.channels_after / self.channels_before


# ============================================================================
# Group discovery helpers
# ============================================================================

def _discover_groups_auto(model: nn.Module) -> List[PruneGroupSpec]:
    """
    Walk the module tree and pair every Conv2d immediately followed by a
    BatchNorm2d (in ``named_modules`` order) as a prunable group.

    This is architecture-agnostic but does NOT wire up dependents
    (depthwise convs, project convs, SE blocks, next-layer input channels).
    Use it as a starting point and add dependents manually, or use one of
    the architecture-specific discoverers.
    """
    modules = list(model.named_modules())
    groups: List[PruneGroupSpec] = []
    i = 0
    while i < len(modules) - 1:
        name_a, mod_a = modules[i]
        name_b, mod_b = modules[i + 1]
        if isinstance(mod_a, nn.Conv2d) and isinstance(mod_b, nn.BatchNorm2d):
            groups.append(PruneGroupSpec(name=name_a, conv=mod_a, bn=mod_b))
            i += 2
        else:
            i += 1
    return groups


def _add_resnet_block_groups(
    groups: List[PruneGroupSpec], block: nn.Module, prefix: str
) -> bool:
    """
    Append prunable group(s) for a single residual block.

    Handles two BasicBlock naming conventions:
      - torchvision: conv1 → bn1 → relu → conv2 → bn2
      - HtFLlib custom (flcore.trainmodel.resnet): conv1 → bn2 → relu → conv2 → bn3

    Bottleneck blocks (with conv3) use the standard bn1/bn2/bn3 naming in
    both torchvision and the HtFLlib custom implementation.
    """
    if not hasattr(block, "conv1") or not hasattr(block, "conv2"):
        return False

    is_bottleneck = hasattr(block, "conv3")
    added = False

    if is_bottleneck:
        first_bn = getattr(block, "bn1", None)
    else:
        first_bn = getattr(block, "bn1", None) or getattr(block, "bn2", None)

    if isinstance(first_bn, nn.BatchNorm2d):
        groups.append(
            PruneGroupSpec(
                name=f"{prefix}.conv1",
                conv=block.conv1,
                bn=first_bn,
                dependent_convs=[block.conv2],
            )
        )
        added = True

    if is_bottleneck:
        bn2 = getattr(block, "bn2", None)
        if isinstance(bn2, nn.BatchNorm2d):
            groups.append(
                PruneGroupSpec(
                    name=f"{prefix}.conv2",
                    conv=block.conv2,
                    bn=bn2,
                    dependent_convs=[block.conv3],
                )
            )
            added = True

    return added


def _discover_groups_resnet(model: nn.Module) -> List[PruneGroupSpec]:
    """
    Discover prunable groups in a ResNet (BasicBlock or Bottleneck), tolerant
    of two layouts:

      1. torchvision-style: ``model.layer{1..4}`` are Sequential containers of blocks.
      2. HtFLlib custom (resnet10): blocks are registered flat as
         ``model.layer_0``, ``model.layer_1``, ... and each is a single block.

    Drills into ``model.base`` automatically when called on a wrapping adapter.
    """
    target = getattr(model, "base", model)

    groups: List[PruneGroupSpec] = []

    found_torchvision = False
    for layer_name in ("layer1", "layer2", "layer3", "layer4"):
        layer = getattr(target, layer_name, None)
        if layer is None:
            continue
        for block_idx, block in enumerate(layer):
            if _add_resnet_block_groups(groups, block, f"{layer_name}.{block_idx}"):
                found_torchvision = True

    if found_torchvision:
        return groups

    i = 0
    while True:
        block = getattr(target, f"layer_{i}", None)
        if block is None:
            break
        _add_resnet_block_groups(groups, block, f"layer_{i}")
        i += 1

    return groups


def _discover_groups_mobilenet(model: nn.Module) -> List[PruneGroupSpec]:
    """
    Discover expand-conv groups in MobileNetV2-style InvertedResidual blocks.

    Expects ``model.features`` (a ModuleList of blocks) where each block has
    a ``block`` Sequential: [expand_conv, expand_bn, relu6, dw_conv, dw_bn,
    relu6, proj_conv, proj_bn].
    """
    features = getattr(model, "features", None)
    if features is None:
        return []
    groups: List[PruneGroupSpec] = []
    for idx, block in enumerate(features):
        seq = getattr(block, "block", None)
        if seq is None or len(seq) != 8:
            continue
        groups.append(
            PruneGroupSpec(
                name=f"features.{idx}.expand",
                conv=seq[0],
                bn=seq[1],
                dw_conv=seq[3],
                dw_bn=seq[4],
                proj_conv=seq[6],
            )
        )
    return groups


def _discover_groups_efficientnet(model: nn.Module) -> List[PruneGroupSpec]:
    """
    Discover expand-conv groups in EfficientNet-style MBConv blocks.

    Expects ``model.blocks`` (ModuleList) where each block has
    ``conv_layers`` (expand+dw Sequential), ``se`` (SE module), and
    ``project`` (Sequential with project conv at index 0).
    """
    blocks = getattr(model, "blocks", None)
    if blocks is None:
        return []
    groups: List[PruneGroupSpec] = []
    for idx, block in enumerate(blocks):
        conv_seq = getattr(block, "conv_layers", None)
        if conv_seq is None or len(conv_seq) != 6:
            continue
        groups.append(
            PruneGroupSpec(
                name=f"blocks.{idx}.expand",
                conv=conv_seq[0],
                bn=conv_seq[1],
                dw_conv=conv_seq[3],
                dw_bn=conv_seq[4],
                proj_conv=block.project[0],
                se_module=getattr(block, "se", None),
            )
        )
    return groups


def _discover_groups_htfllib_mobilenet(model: nn.Module) -> List[PruneGroupSpec]:
    """
    Discover prunable groups in HtFLlib's MobileNetV2
    (flcore.trainmodel.mobilenet_v2).

    HtFLlib's InvertedResidual uses ``self.conv`` (a Sequential) instead of
    the ``self.block`` layout the torchvision-style discoverer expects. With
    expansion the layout is:
        [ConvBNReLU(pw_expand), ConvBNReLU(dw, groups=hidden),
         Conv2d(pw_proj), BatchNorm2d(pw_proj_bn)]
    Without expansion (first IR block, expand_ratio=1):
        [ConvBNReLU(dw, groups=inp), Conv2d(pw_proj), BatchNorm2d(pw_proj_bn)]
    Each ConvBNReLU is itself a Sequential of [Conv2d, BatchNorm2d, ReLU6].

    Two classes of prunable groups are emitted:

    1. **Per-block expand** (``features[i].expand`` for i with expand_ratio > 1):
       the expand 1×1 conv whose output channels get pruned, cascading to the
       dw conv and proj conv input.

    2. **Final 1×1 conv** (``features[-1]``): the ConvBNReLU(input_ch, 1280)
       projection before global pool + classifier. ``BaseHeadSplit`` replaces
       the original ``fc(1280, num_classes)`` with ``AdaptiveAvgPool1d(feature_dim)``,
       which adapts to whatever channel count we shrink the final conv to —
       so we can prune output channels here without breaking the head.

    **NOT pruned**: the stem (``features[0]``). Earlier experiments showed that
    pruning the stem from 32 → 8–13 channels collapsed MobileNetV2 to <5%
    accuracy by round 6. The inverted-residual structure expands and contracts
    around a low-dim bottleneck in every block, so the stem's 32 channels ARE
    the entire information path into the network — there's no recovery
    downstream from a starved stem. Unlike a ResNet stem (which feeds a wide
    residual block), the MobileNetV2 stem is load-bearing.
    """
    target = getattr(model, "base", model)
    features = getattr(target, "features", None)
    if features is None or len(features) < 2:
        return []
    groups: List[PruneGroupSpec] = []

    # ----- 1. Per-block expand groups -----
    for idx, block in enumerate(features):
        conv_seq = getattr(block, "conv", None)
        if conv_seq is None or not isinstance(conv_seq, nn.Sequential):
            continue
        if len(conv_seq) != 4:
            continue
        expand_block = conv_seq[0]
        dw_block = conv_seq[1]
        proj_conv = conv_seq[2]
        if not (isinstance(expand_block, nn.Sequential) and len(expand_block) >= 2):
            continue
        if not (isinstance(dw_block, nn.Sequential) and len(dw_block) >= 2):
            continue
        expand_conv, expand_bn = expand_block[0], expand_block[1]
        dw_conv, dw_bn = dw_block[0], dw_block[1]
        if not (isinstance(expand_conv, nn.Conv2d) and isinstance(expand_bn, nn.BatchNorm2d)):
            continue
        if not (isinstance(dw_conv, nn.Conv2d) and isinstance(dw_bn, nn.BatchNorm2d)):
            continue
        if not isinstance(proj_conv, nn.Conv2d):
            continue
        groups.append(
            PruneGroupSpec(
                name=f"features.{idx}.expand",
                conv=expand_conv,
                bn=expand_bn,
                dw_conv=dw_conv,
                dw_bn=dw_bn,
                proj_conv=proj_conv,
            )
        )

    # ----- 2. Final 1×1 conv (features[-1]) -----
    final = features[-1]
    if (isinstance(final, nn.Sequential) and len(final) >= 2
            and isinstance(final[0], nn.Conv2d)
            and isinstance(final[1], nn.BatchNorm2d)):
        # No downstream dependent: BaseHeadSplit replaces base.fc with
        # nn.AdaptiveAvgPool1d(feature_dim), which adapts to any input dim.
        groups.append(PruneGroupSpec(
            name="features.-1.final",
            conv=final[0],
            bn=final[1],
        ))

    return groups


def _discover_groups_fedavgcnn(model: nn.Module) -> List[PruneGroupSpec]:
    """
    FedAvgCNN (BN-augmented): two stacked
    ``Sequential(Conv2d, BN2d, ReLU, MaxPool)`` blocks (``conv1``, ``conv2``)
    feeding ``fc1 = Sequential(Linear, ReLU)`` then ``fc``.

    Two prunable groups:

      * ``conv1.conv`` — pruning conv1's output shrinks conv2's input.
      * ``conv2.conv`` — pruning conv2's output shrinks fc1's first Linear.
        The Linear's input has ``spatial × spatial`` features per channel
        (post-pool), inferred dynamically from the current shapes.
    """
    target = getattr(model, "base", model)
    if not (hasattr(target, "conv1") and hasattr(target, "conv2")
            and hasattr(target, "fc1") and hasattr(target, "fc")):
        return []

    c1 = target.conv1
    c2 = target.conv2
    fc1 = target.fc1
    if not (isinstance(c1, nn.Sequential) and len(c1) >= 2):
        return []
    if not (isinstance(c2, nn.Sequential) and len(c2) >= 2):
        return []
    if not (isinstance(fc1, nn.Sequential) and len(fc1) >= 1):
        return []

    conv1_w, conv1_bn = c1[0], c1[1]
    conv2_w, conv2_bn = c2[0], c2[1]
    fc1_lin = fc1[0]
    if not (isinstance(conv1_w, nn.Conv2d) and isinstance(conv1_bn, nn.BatchNorm2d)
            and isinstance(conv2_w, nn.Conv2d) and isinstance(conv2_bn, nn.BatchNorm2d)
            and isinstance(fc1_lin, nn.Linear)):
        return []

    if conv2_w.out_channels <= 0 or fc1_lin.in_features % conv2_w.out_channels != 0:
        per_ch = 1
    else:
        per_ch = fc1_lin.in_features // conv2_w.out_channels

    return [
        PruneGroupSpec(
            name="conv1.conv",
            conv=conv1_w,
            bn=conv1_bn,
            dependent_convs=[conv2_w],
        ),
        PruneGroupSpec(
            name="conv2.conv",
            conv=conv2_w,
            bn=conv2_bn,
            downstream_linear=fc1_lin,
            linear_in_per_channel=per_ch,
        ),
    ]


def _discover_groups_googlenet(model: nn.Module) -> List[PruneGroupSpec]:
    """
    Discover prunable groups in torchvision GoogLeNet (Inception v1).

    Each Inception module has 4 parallel branches concatenated at the output:
        branch1: BasicConv2d (1×1)
        branch2: Sequential[BasicConv2d (1×1 reduce), BasicConv2d (3×3)]
        branch3: Sequential[BasicConv2d (1×1 reduce), BasicConv2d (3×3)]
        branch4: Sequential[MaxPool2d, BasicConv2d (1×1 proj)]

    ``BasicConv2d`` exposes ``.conv`` (Conv2d, bias=False) and ``.bn`` (BN).

    Pruning surface chosen here: only the **intermediate reduce convs** in
    branch2 and branch3 (the 1×1 conv that feeds the 3×3 conv inside the same
    branch). These have a clean dependent — the 3×3 conv's input — and their
    output channels are NOT part of the cross-branch concat that feeds the
    next module's input. Yields 2 groups per Inception module → 18 for the
    standard 9-Inception GoogLeNet.

    NOT pruned (would require multi-branch concat-coupling logic):
      - branch1 / branch4 outputs (single conv each, but their out-channels
        sit in the concat that determines the next module's in_channels)
      - branch2[1] / branch3[1] outputs (same concat constraint)
      - the stem convs (conv1/conv2/conv3) — these feed the first Inception's
        in_channels, which would cascade through every branch of inception3a.
    """
    target = getattr(model, "base", model)
    groups: List[PruneGroupSpec] = []

    for name, module in target.named_modules():
        # Top-level Inception modules: inception3a, 3b, 4a..e, 5a, 5b
        if "." in name or not name.startswith("inception"):
            continue
        if not hasattr(module, "branch2") or not hasattr(module, "branch3"):
            continue
        for branch_name in ("branch2", "branch3"):
            branch = getattr(module, branch_name, None)
            if branch is None or len(branch) < 2:
                continue
            reduce_block = branch[0]
            next_block = branch[1]
            if not (hasattr(reduce_block, "conv") and hasattr(reduce_block, "bn")
                    and hasattr(next_block, "conv")):
                continue
            if not (isinstance(reduce_block.conv, nn.Conv2d)
                    and isinstance(reduce_block.bn, nn.BatchNorm2d)
                    and isinstance(next_block.conv, nn.Conv2d)):
                continue
            groups.append(PruneGroupSpec(
                name=f"{name}.{branch_name}.reduce",
                conv=reduce_block.conv,
                bn=reduce_block.bn,
                dependent_convs=[next_block.conv],
            ))

    return groups


def _discover_groups_multi(model: nn.Module) -> List[PruneGroupSpec]:
    """
    Architecture-aware dispatcher. Tries each known layout in turn:
    ResNet → HtFLlib MobileNetV2 → torchvision MobileNet → EfficientNet
    → GoogLeNet → FedAvgCNN-with-BN. Returns the first non-empty match,
    or [] if none.
    """
    for fn in (
        _discover_groups_resnet,
        _discover_groups_htfllib_mobilenet,
        _discover_groups_mobilenet,
        _discover_groups_efficientnet,
        _discover_groups_googlenet,
        _discover_groups_fedavgcnn,
    ):
        groups = fn(model)
        if groups:
            return groups
    return []


_BUILTIN_DISCOVERERS: Dict[str, Callable[[nn.Module], List[PruneGroupSpec]]] = {
    "auto": _discover_groups_auto,
    "resnet": _discover_groups_resnet,
    "mobilenet": _discover_groups_mobilenet,
    "htfllib_mobilenet": _discover_groups_htfllib_mobilenet,
    "efficientnet": _discover_groups_efficientnet,
    "googlenet": _discover_groups_googlenet,
    "fedavgcnn": _discover_groups_fedavgcnn,
    "multi": _discover_groups_multi,
}


# ============================================================================
# Importance scoring
# ============================================================================

Criterion = Literal["protochannel", "bn_magnitude", "taylor_task", "random"]


def _score_random(groups: List[PruneGroupSpec]) -> Dict[str, torch.Tensor]:
    return {g.name: torch.rand(g.bn.weight.shape[0]) for g in groups}


def _score_bn_magnitude(groups: List[PruneGroupSpec]) -> Dict[str, torch.Tensor]:
    return {g.name: g.bn.weight.data.abs().cpu() for g in groups}


def _score_gradient_based(
    model: nn.Module,
    groups: List[PruneGroupSpec],
    dataloader: DataLoader,
    device: torch.device,
    num_batches: int,
    loss_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """
    Generic gradient-based scoring: |γ| × |∂L/∂γ|.

    ``loss_fn(logits, proj, labels) -> scalar`` defines which loss drives
    the gradient.  ProtoChannel passes the prototype-MSE loss; Taylor-task
    passes cross-entropy on logits.
    """
    model.to(device)
    model.train()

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
# Physical channel surgery
# ============================================================================

def _init_kaiming(module: nn.Module) -> None:
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def _prune_conv_bn_out(
    conv: nn.Conv2d, bn: nn.BatchNorm2d, keep: torch.LongTensor
) -> None:
    """Remove output channels from a Conv2d + BatchNorm2d pair."""
    n = len(keep)
    conv.out_channels = n
    conv.weight = nn.Parameter(conv.weight.data[keep].clone())
    if conv.bias is not None:
        conv.bias = nn.Parameter(conv.bias.data[keep].clone())
    bn.num_features = n
    bn.weight = nn.Parameter(bn.weight.data[keep].clone())
    bn.bias = nn.Parameter(bn.bias.data[keep].clone())
    bn.running_mean = bn.running_mean[keep].clone()
    bn.running_var = bn.running_var[keep].clone()


def _prune_conv_in(conv: nn.Conv2d, keep: torch.LongTensor) -> None:
    """Remove input channels from a Conv2d (handles grouped/depthwise)."""
    n = len(keep)
    if conv.groups == 1:
        conv.in_channels = n
        conv.weight = nn.Parameter(conv.weight.data[:, keep].clone())
    elif conv.groups == conv.in_channels:  # depthwise
        conv.in_channels = n
        conv.out_channels = n
        conv.groups = n
        conv.weight = nn.Parameter(conv.weight.data[keep].clone())


def _prune_bn(bn: nn.BatchNorm2d, keep: torch.LongTensor) -> None:
    """Prune a standalone BatchNorm2d."""
    n = len(keep)
    bn.num_features = n
    bn.weight = nn.Parameter(bn.weight.data[keep].clone())
    bn.bias = nn.Parameter(bn.bias.data[keep].clone())
    bn.running_mean = bn.running_mean[keep].clone()
    bn.running_var = bn.running_var[keep].clone()


def _apply_pruning_to_group(
    group: PruneGroupSpec,
    keep: torch.LongTensor,
    reinit_se: bool = True,
) -> None:
    """Physically remove channels from one PruneGroupSpec and its dependents."""
    n = len(keep)
    device = group.conv.weight.device

    # 1. Main conv + bn
    _prune_conv_bn_out(group.conv, group.bn, keep)

    # 2. Dependent standard convs (input channels)
    for dep in group.dependent_convs:
        _prune_conv_in(dep, keep)

    # 3. Depthwise conv + bn
    if group.dw_conv is not None:
        _prune_conv_in(group.dw_conv, keep)
    if group.dw_bn is not None:
        _prune_bn(group.dw_bn, keep)

    # 4. Project conv input channels
    if group.proj_conv is not None:
        proj = group.proj_conv
        proj.in_channels = n
        proj.weight = nn.Parameter(proj.weight.data[:, keep].clone())

    # 5. Squeeze-Excitation resize
    if group.se_module is not None and reinit_se:
        se = group.se_module
        # Expects se.fc1 (in_ch→se_ch) and se.fc2 (se_ch→in_ch)
        if hasattr(se, "fc1") and hasattr(se, "fc2"):
            se_ch = se.fc1.out_channels
            se.fc1 = nn.Conv2d(n, se_ch, 1).to(device)
            se.fc2 = nn.Conv2d(se_ch, n, 1).to(device)
            _init_kaiming(se.fc1)
            _init_kaiming(se.fc2)

    # 6. Downstream Linear: shrink in_features by `linear_in_per_channel`
    #    consecutive dims for every kept channel (handles flatten-after-conv).
    if group.downstream_linear is not None:
        lin = group.downstream_linear
        per = max(1, int(group.linear_in_per_channel))
        keep_lin = torch.cat([
            torch.arange(int(c) * per, (int(c) + 1) * per, dtype=torch.long)
            for c in keep
        ])
        new_w = lin.weight.data[:, keep_lin].clone()
        lin.in_features = int(keep_lin.numel())
        lin.weight = nn.Parameter(new_w)


# ============================================================================
# Main pruner class
# ============================================================================

class ProtoChannelPruner:
    """
    Standalone structured channel pruner using the ProtoChannel criterion.

    Parameters
    ----------
    model : nn.Module
        The model to prune. Must return ``(logits, features, projected)``
        from its ``forward()`` method, where ``projected`` lives in the
        shared prototype space.
    proto_dim : int
        Dimensionality of the prototype embedding space.
    arch : str or callable
        Architecture hint for group discovery.  One of ``"resnet"``,
        ``"mobilenet"``, ``"efficientnet"``, ``"auto"``, or a callable
        ``(model) -> List[PruneGroupSpec]``.
    min_channels : int
        Absolute minimum channels to keep per group.
    min_channel_divisor : int
        Floor is ``max(min_channels, original // min_channel_divisor)``.
    num_importance_batches : int
        Batches of data used for gradient-based importance estimation.
    """

    def __init__(
        self,
        model: nn.Module,
        proto_dim: int = 128,
        arch: Union[str, Callable[[nn.Module], List[PruneGroupSpec]]] = "auto",
        min_channels: int = 8,
        min_channel_divisor: int = 4,
        num_importance_batches: int = 4,
        max_pruning_ratio: Optional[float] = None,
    ):
        self.model = model
        self.proto_dim = proto_dim
        self.min_channels = min_channels
        self.min_channel_divisor = min_channel_divisor
        self.num_importance_batches = num_importance_batches
        self.max_pruning_ratio = max_pruning_ratio
        if max_pruning_ratio is not None and not 0 <= max_pruning_ratio < 1:
            raise ValueError("max_pruning_ratio must be in [0, 1)")

        # Resolve group discovery function
        if callable(arch):
            self._discover_fn = arch
        elif arch in _BUILTIN_DISCOVERERS:
            self._discover_fn = _BUILTIN_DISCOVERERS[arch]
        else:
            raise ValueError(
                f"Unknown arch '{arch}'. Choose from "
                f"{list(_BUILTIN_DISCOVERERS)} or pass a callable."
            )

        # Snapshot original channel counts (for ratio tracking)
        groups = self._discover_fn(self.model)
        self._original_channels: Dict[str, int] = {
            g.name: g.bn.weight.shape[0] for g in groups
        }

    # ------------------------------------------------------------------ #
    #  Prototype computation                                              #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def compute_prototypes(
        self,
        dataloader: DataLoader,
        device: torch.device,
        num_classes: int = 10,
    ) -> Dict[int, torch.Tensor]:
        """
        Compute class-mean prototypes from projected features.

        Returns a dict mapping class_id → prototype vector (on CPU).
        """
        self.model.eval()
        self.model.to(device)

        sums: Dict[int, torch.Tensor] = {}
        counts: Dict[int, int] = {}

        for images, labels in dataloader:
            images = images.to(device, non_blocking=True)
            _, _, proj = self.model(images)
            proj = proj.cpu()
            for cls in range(num_classes):
                mask = labels == cls
                if mask.sum() == 0:
                    continue
                cls_feats = proj[mask]
                if cls not in sums:
                    sums[cls] = torch.zeros(cls_feats.shape[1])
                    counts[cls] = 0
                sums[cls] += cls_feats.sum(0)
                counts[cls] += mask.sum().item()

        return {
            cls: sums[cls] / counts[cls]
            for cls in sums
            if counts[cls] > 0
        }

    # ------------------------------------------------------------------ #
    #  Importance scoring                                                 #
    # ------------------------------------------------------------------ #

    def score(
        self,
        dataloader: DataLoader,
        device: torch.device,
        global_protos: Optional[Dict[int, torch.Tensor]] = None,
        criterion: Criterion = "protochannel",
    ) -> Dict[str, torch.Tensor]:
        """
        Compute per-channel importance scores via the named criterion.

        The criterion is looked up in ``flcore.pruner.criteria.CRITERION_REGISTRY``
        — either pass one of the built-in names (``protochannel``, ``bn_magnitude``,
        ``taylor_task``, ``random``) or register a custom one with
        ``@criteria.register("my_name")`` before calling this.
        """
        from flcore.pruner.criteria import get_criterion
        groups = self._discover_fn(self.model)
        fn = get_criterion(criterion)
        return fn(
            groups, self.model, dataloader, device,
            self.num_importance_batches, global_protos,
        )

    # ------------------------------------------------------------------ #
    #  Pruning step                                                       #
    # ------------------------------------------------------------------ #

    def prune(
        self,
        importance_scores: Dict[str, torch.Tensor],
        prune_ratio: float = 0.10,
    ) -> List[PruneLog]:
        """
        Physically remove channels according to pre-computed scores.

        Parameters
        ----------
        importance_scores : dict
            Output of ``self.score()``.
        prune_ratio : float
            Fraction of *current* channels to remove per group.

        Returns
        -------
        List[PruneLog]
            One entry per group, recording before/after channel counts.
        """
        groups = self._discover_fn(self.model)
        logs: List[PruneLog] = []

        for g in groups:
            if g.name not in importance_scores:
                continue
            scores = importance_scores[g.name]
            n = len(scores)
            orig = self._original_channels.get(g.name, n)
            if n != int(g.bn.weight.numel()) or not torch.isfinite(scores).all().item():
                raise ValueError(f"Invalid pruning scores for {g.name}")
            if self.max_pruning_ratio is None:
                floor = max(self.min_channels, orig // self.min_channel_divisor)
            else:
                # The cap applies to each group's original channels. Ceil
                # prevents exceeding the requested sparsity on small groups.
                floor = max(self.min_channels, math.ceil(orig * (1 - self.max_pruning_ratio) - 1e-10))
            n_prune = int(n * prune_ratio)
            n_keep = max(floor, n - n_prune)

            if n_keep >= n:
                logs.append(PruneLog(g.name, n, n))
                continue

            _, keep_idx = torch.topk(scores, n_keep)
            keep_idx = keep_idx.sort().values

            _apply_pruning_to_group(g, keep_idx)
            logs.append(PruneLog(g.name, n, n_keep))

        return logs

    def step(
        self,
        dataloader: DataLoader,
        device: torch.device,
        global_protos: Optional[Dict[int, torch.Tensor]] = None,
        criterion: Criterion = "protochannel",
        prune_ratio: float = 0.10,
    ) -> List[PruneLog]:
        """
        Convenience: score + prune in one call.
        """
        scores = self.score(dataloader, device, global_protos, criterion)
        return self.prune(scores, prune_ratio)

    # ------------------------------------------------------------------ #
    #  Utilities                                                          #
    # ------------------------------------------------------------------ #

    def channel_summary(self) -> Dict[str, Dict[str, int]]:
        """Return current vs original channel counts per group."""
        groups = self._discover_fn(self.model)
        summary: Dict[str, Dict[str, int]] = {}
        for g in groups:
            current = g.bn.weight.shape[0]
            original = self._original_channels.get(g.name, current)
            summary[g.name] = {"original": original, "current": current}
        return summary

    def total_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def sparsity_ratio(self) -> float:
        """Fraction of channels pruned (averaged across groups)."""
        summary = self.channel_summary()
        if not summary:
            return 0.0
        ratios = [
            1.0 - v["current"] / v["original"]
            for v in summary.values()
            if v["original"] > 0
        ]
        return sum(ratios) / len(ratios) if ratios else 0.0


# ============================================================================
# Convenience: aggregate prototypes from multiple clients
# ============================================================================

def aggregate_prototypes(
    client_protos: Dict[Any, Dict[int, torch.Tensor]],
    num_classes: int = 10,
) -> Dict[int, torch.Tensor]:
    """
    Average prototypes across clients (all must share the same proto_dim).

    Parameters
    ----------
    client_protos : dict
        ``{client_id: {class_id: prototype_tensor}}``
    num_classes : int
        Number of classes.

    Returns
    -------
    Dict[int, Tensor]
        Aggregated global prototypes.
    """
    global_protos: Dict[int, torch.Tensor] = {}
    for cls in range(num_classes):
        vecs = [
            p[cls] for p in client_protos.values() if cls in p
        ]
        if vecs:
            global_protos[cls] = torch.stack(vecs).mean(0)
    return global_protos
