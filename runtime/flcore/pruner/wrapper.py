import torch.nn as nn


class ProtoPruneAdapter(nn.Module):
    """
    Expose a HtFLlib BaseHeadSplit model with the (logits, features, projected)
    forward signature the pruner expects.

    HtFLlib's FedProto already operates on `model.base(x)` features that live
    directly in prototype space (the BaseHeadSplit replaces each backbone's
    classification layer with `AdaptiveAvgPool1d(feature_dim)`), so features
    and projected are the same vector here.

    The adapter shares parameter references with the wrapped model — pruning
    via this adapter mutates the underlying BaseHeadSplit in place, so the
    next save_item() call persists the pruned weights.
    """

    def __init__(self, base_head_split_model: nn.Module):
        super().__init__()
        self.base = base_head_split_model.base
        self.head = base_head_split_model.head

    def forward(self, x):
        feat = self.base(x)
        logits = self.head(feat)
        return logits, feat, feat