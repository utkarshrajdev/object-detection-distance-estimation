"""Magnitude (L1) pruning of convolution weights.

Global unstructured pruning zeroes the smallest-|w| weights across all conv layers.
This shrinks the *compressed* model and is the first step towards sparse kernels,
but dense runtimes (PyTorch/ONNX Runtime on CPU/GPU) do not run faster on it -
the benchmark makes that explicit. Structured (channel) pruning is what yields a
real speed-up; see the README for the trade-off discussion.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune


def conv_layers(model: nn.Module, skip_head: bool = True) -> List[Tuple[str, nn.Conv2d]]:
    convs = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    if skip_head and convs:
        # keep the detection head (and its fixed DFL conv) dense: it is small and sensitive
        head_prefix = ".".join(convs[-1][0].split(".")[:2])
        convs = [(n, m) for n, m in convs if not n.startswith(head_prefix)]
    return convs


def global_l1_prune(model: nn.Module, amount: float, skip_head: bool = True) -> Dict[str, float]:
    convs = conv_layers(model, skip_head)
    prune.global_unstructured([(m, "weight") for _, m in convs], pruning_method=prune.L1Unstructured, amount=amount)
    for _, m in convs:
        prune.remove(m, "weight")  # bake the mask into the weights
    return sparsity(model)


@torch.no_grad()
def sparsity(model: nn.Module) -> Dict[str, float]:
    total = zeros = 0
    for _, m in conv_layers(model, skip_head=False):
        total += m.weight.numel()
        zeros += int((m.weight == 0).sum())
    params = sum(p.numel() for p in model.parameters())
    return {"conv_weights": total, "conv_zeros": zeros, "conv_sparsity": zeros / max(total, 1), "params": params}
