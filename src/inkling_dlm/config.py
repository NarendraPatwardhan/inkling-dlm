"""Run configuration: one dataclass, loaded from YAML plus `key=value` overrides. Secrets never live here."""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from . import constants as K


def _grid() -> list[dict]:
    """Paper ranges (Sec. 5.3, App. B.4, Tables A4/A8): fixed w 0.2-0.3 for generation, 0.5 for scoring, collapse
    beyond ~0.6 in AR generation; adaptive caps 0.25-1.5; hidden-state w 0.3-1.0; reduced depth uses fixed w only."""
    g = [dict(mode="off")]
    g += [dict(mode="logits", w=w) for w in (0.1, 0.2, 0.3, 0.5, 1.0)]
    g += [dict(mode="logits", w=w, adaptive=True) for w in (0.25, 0.5, 1.0, 1.5)]
    g += [dict(mode="hidden", w=w) for w in (0.2, 0.3, 0.5, 0.75, 1.0)]
    g += [dict(mode="off", passes=2), dict(mode="logits", w=0.3, passes=2), dict(mode="logits", w=0.5, passes=2),
          dict(mode="hidden", w=0.5, passes=2)]
    return g



@dataclass
class RunConfig:
    name: str = "main"                    # run name suffix; W&B name = f"{job}-{name}"
    # model
    model_repo: str = K.MODEL_REPO
    model_revision: str = K.MODEL_REVISION
    tiny: bool = False                    # CPU verification: random tiny Inkling built from the real config/code
    dtype: str = "bfloat16"
    device: str = "cuda"
    experts_impl: str = "unsloth_packed"  # packed NVFP4/MXFP8 experts (Unsloth kernels); "grouped_mm" = BF16 (80 GB)
    # data
    data_repo: str = K.DATA_REPO
    data_revision: str = K.DATA_REVISION
    data_local_dir: str | None = None     # directory holding data/{split}-*.parquet (skips the Hub download)
    cache_dir: str | None = "/content/cache"   # tokenised-data cache (None: run_dir/cache)
    maxlen: int = 256
    block: int = K.S
    max_examples: int | None = None       # cap the selection (verification only)
    # optimisation (BYOD Table 7 unless noted)
    updates: int = 25_000
    examples_per_update: int = 16
    lr: float = 1e-5
    lr_fwd: float = 1e-4                  # forward bias bank (guide's choice, untested)
    weight_decay: float = 0.01
    warmup: int = 100
    clip: float = 0.5
    seed: int = 42
    lora_r: int = 1024
    lora_alpha: int = 1024
    micro_blocks: int = 64                # canvases per forward/backward (an update's canvases run in ceil(Bc/micro))
    grad_ckpt: bool = True                # layer checkpointing (+ Unsloth's message-residual recompute)
    dequant_chunk_mb: int | None = None   # bound on one packed expert stack's BF16 decode (None: whole stack)
    # bookkeeping
    run_dir: str = "/content/runs/main"
    stage_dir: str = "/content/stage"
    save_every: int = 250
    keep: int = 2
    durable_sink: str = "wandb"           # wandb: every state uploaded as an artifact, restored on a fresh VM
                                          # (src/inkling_dlm/durable.py); real training refuses "none"
    eval_every: int = 1000
    eval_batches: int = 4
    stop_after: int | None = None         # stop (cleanly, after a save) at this update: pilots and resume checks
    # gates and cost
    gate_updates: int = 30
    probe_updates: int = 4                # timed updates per candidate setting (after the peak-memory update)
    gate_settings: list = field(default_factory=lambda: [[True, 128], [True, 64], [True, 32], [False, 16]])  # [ckpt, micro]
    dequant_fallback_mb: int | None = 192  # if no setting fits: the ladder again with the decode bounded to this
    cu_per_hour: float = 8.88
    cu_limit: float = 235.0               # the finished main run cost 215.7 CU
    mem_limit_gb: float = 36.0            # also capped at 92% of the device by the speed gate
    exact_top1_min: float = 0.995
    exact_dlogit_max: float = 0.1
    ckpt_grad_rel_max: float = 1e-2
    # sanity
    sample_max_blocks: int = 8
    copy_cases: int = 200
    # LoopCD (arXiv 2610.02185; loopcd.py). Off by default: the sampler is unchanged.
    loopcd: str = "off"                   # off | logits (Eq. 3) | hidden (Eq. 2)
    loopcd_w: float = 0.0                 # fixed strength, or w_max with loopcd_adaptive
    loopcd_adaptive: bool = False         # Eq. 4 token-level margin gate (logits only)
    loopcd_passes: int | None = None      # core passes on the canvas (None: 3; 2 = reduced depth, Sec. 4.3)
    loopcd_sweep: list = field(default_factory=_grid)   # post-training eval grid ([] skips it)
    loopcd_micro: int = 16                # canvases per guided forward (full fp32 logits are kept, no grad)
    loopcd_gen_steps: int = 16            # sampler steps per block in the sweep's generation pass (0 skips it)
    # tracking (the key comes from WANDB_API_KEY or wandb_key_file, never from this config)
    wandb_entity: str = "narendra-patwardhan-independent"
    wandb_project: str = "inkling-dlm"
    wandb_host: str = "https://api.forge.coreweave.com"
    wandb_mode: str = "online"            # online | offline (offline only for CPU verification)
    wandb_key_file: str = "/content/wandb.key"
    wandb_console: str = "wrap"           # wrap: stdout/stderr also go to the run's output.log (survives the VM)
    tags: list[str] = field(default_factory=lambda: ["a100", "main"])

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @property
    def torch_dtype(self):
        import torch
        return getattr(torch, self.dtype)


def _coerce(f: dataclasses.Field, raw: str):
    if raw.lower() in ("none", "null"):
        return None
    t = str(f.type)
    if "bool" in t:
        return raw.lower() in ("1", "true", "yes", "on")
    if "int" in t and "float" not in t:
        return int(raw)
    if "float" in t:
        return float(raw)
    if "list" in t:
        return json.loads(raw) if raw.startswith("[") else [x for x in raw.split(",") if x]
    return raw


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> RunConfig:
    data: dict[str, Any] = {}
    if path:
        data = yaml.safe_load(Path(path).read_text()) or {}
    known = {f.name: f for f in fields(RunConfig)}
    unknown = set(data) - set(known)
    if unknown:
        raise KeyError(f"unknown config keys: {sorted(unknown)}")
    cfg = RunConfig(**data)
    for ov in overrides or []:
        k, _, v = ov.partition("=")
        if k not in known:
            raise KeyError(f"unknown override {k!r}")
        setattr(cfg, k, _coerce(known[k], v))
    return cfg
