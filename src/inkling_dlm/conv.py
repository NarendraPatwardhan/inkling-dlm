"""Which implementation the model's short convolutions run on.

transformers dispatches `causal_conv1d_fn` / `causal_conv1d_update` when `modeling_inkling2_loop` is imported: the
`causal_conv1d` CUDA package if it imports, otherwise the PyTorch reference (one warning, same numbers up to rounding).
Nothing in this repo selects it; `conv_path()` only reports what was selected, so every job's log and W&B config say
which path produced its numbers."""
from __future__ import annotations

import importlib.metadata as md
import inspect


def _flag(fn):
    """The wrapper's own record of whether it dispatched to the package (None if the wrapper's shape changed)."""
    try:
        return inspect.getclosurevars(fn).nonlocals.get("is_new_implementation")
    except (TypeError, ValueError):
        return None


def conv_path() -> dict:
    """{"path": "causal_conv1d" | "torch", "version": package version or None, "detail": str}."""
    from transformers.models.inkling2_loop import modeling_inkling2_loop as m
    fast = [_flag(m.causal_conv1d_fn), _flag(m.causal_conv1d_update)]
    if None in fast:
        return {"path": "unknown", "version": None, "detail": "transformers' dispatch wrapper could not be inspected"}
    try:
        version = md.version("causal-conv1d")
    except md.PackageNotFoundError:
        version = None
    if all(fast):
        return {"path": "causal_conv1d", "version": version, "detail": "fused CUDA kernels"}
    if any(fast):
        return {"path": "mixed", "version": version, "detail": f"fn/update dispatch {fast}"}
    return {"path": "torch", "version": version, "detail": "PyTorch reference (causal_conv1d did not import)"}


def log_conv_path() -> dict:
    d = conv_path()
    print(f"[conv] short convolutions: {d['path']}" + (f" {d['version']}" if d["version"] else "") + f" ({d['detail']})",
          flush=True)
    return d
