"""Corruption sampler for the round-2 fine-tune (docs/next-finetune.md B1, D1, B2, §6.1-§6.3). Opt-in: the first
run's `data.collate` (t ~ U[1e-3, 1], forced slot, 0.9/0.1 region weights) is untouched and stays the default.

Per canvas (one 32-slot block):

* mode ~ Categorical(iid, pos, sar) with `cfg.mask_mix` (doc: 40 / 35 / 25 %);
* iid  (B1): t ~ U[t_min, 1], m_i ~ Bernoulli(t), canvas weight w = min(1/t, 1/t_min);
* pos  (D1, Efficient-DLM): t ~ U[t_min, 1], p_i = min(1, c e^{beta(1-t)i}) with mean_i p_i = t, w = 1;
* sar  (semi-AR suffix): i ~ U{0..S-1}, m_j = [j >= i], w = 1;
* `block0_full`: probability that a block-0 canvas is forced to the fully masked suffix (i = 0); the doc's fallback
  when parent-regenerated data (A3) is no-go;
* `comp_frac` (B2): that fraction of canvases also gets its complement 1 - m (iid complements have rate 1 - t);
* empty canvases are dropped, never resampled (a forced slot biases the ELBO, §2.3 / §6.9 item 4);
* frontier slot (A1): the first masked slot f of a canvas whose mask is exactly the suffix {f..S-1}, kept only when
  region[f] == 0 (pad slots have no tower state, Corollary 5). At most one per canvas; -1 when none.

The noise is a pure function of (seed, step) through its own generator, so a resumed run replays the same canvases."""
from __future__ import annotations

import math

import torch

from . import constants as K
from .data import collate

MODES = ("iid", "pos", "sar")


def beta_of(half_life: float, block: int = K.S) -> float:
    """Efficient-DLM's beta = ln 2 / (lambda L'); lambda = 0.1, L' = 32 gives 0.217."""
    return math.log(2) / (half_life * block)


def pos_probs(t: torch.Tensor, beta: float, block: int = K.S) -> torch.Tensor:
    """(Bc, S) per-slot mask probabilities p_i = min(1, c w_i), w_i = e^{beta(1-t)i}, growing to the right, with c set
    by bisection so that the mean rate is exactly t (the clamp at 1 would otherwise lower it)."""
    i = torch.arange(block, dtype=torch.float64)
    w = torch.exp(beta * (1 - t.double())[:, None] * i[None])
    lo = torch.zeros_like(t, dtype=torch.float64)
    hi = 1 / w.min(1).values
    for _ in range(60):
        c = (lo + hi) / 2
        big = (c[:, None] * w).clamp(max=1.0).mean(1) > t.double()
        hi, lo = torch.where(big, c, hi), torch.where(big, lo, c)
    return (((lo + hi) / 2)[:, None] * w).clamp(max=1.0).float()


def frontier_of(masked: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """(Bc,) index of the frontier slot, or -1. Frontier: every slot left of f clean, every slot from f masked."""
    Bc, S = masked.shape
    any_m = masked.any(1)
    f = torch.where(any_m, masked.float().argmax(1), torch.full((Bc,), S, dtype=torch.long))
    suffix = torch.arange(S)[None] >= f[:, None]
    ok = any_m & (masked == suffix).all(1)
    ok &= region.gather(1, f.clamp(max=S - 1)[:, None])[:, 0] == 0
    return torch.where(ok, f, torch.full_like(f, -1))


def block_index(examples, block: int = K.S) -> list[int]:
    """Block index b of every canvas, in data.collate's order."""
    from .data import n_blocks
    return [k for _, a, ended in examples for k in range(n_blocks(len(a), ended, block))]


def corrupt(cfg, tgt_region, bidx, g):
    """Masks, weights and modes for (Bc, S) blocks. Returns dict of CPU tensors before dropping empties."""
    region = tgt_region
    Bc, S = region.shape
    mix = torch.tensor(cfg.mask_mix, dtype=torch.float)
    mode = torch.multinomial(mix / mix.sum(), Bc, replacement=True, generator=g)
    t = torch.rand(Bc, generator=g) * (1 - cfg.t_min) + cfg.t_min
    u = torch.rand(Bc, S, generator=g)
    split = torch.randint(0, S, (Bc,), generator=g)
    full0 = (torch.as_tensor(bidx) == 0) & (torch.rand(Bc, generator=g) < cfg.block0_full)
    mode = torch.where(full0, torch.full_like(mode, 2), mode)
    split = torch.where(full0, torch.zeros_like(split), split)
    m_iid = u < t[:, None]
    m_pos = u < pos_probs(t, beta_of(cfg.pos_half_life, S), S)
    m_sar = torch.arange(S)[None] >= split[:, None]
    masked = torch.where((mode == 0)[:, None], m_iid, torch.where((mode == 1)[:, None], m_pos, m_sar))
    t = torch.where(mode == 2, (S - split).float() / S, t)            # logged mask rate of a suffix canvas
    w = torch.where(mode == 0, (1 / t).clamp(max=1 / cfg.t_min), torch.ones_like(t))
    comp = torch.rand(Bc, generator=g) < cfg.comp_frac
    return dict(masked=masked, t=t, w=w, mode=mode, comp=comp)


def collate_ft(examples, step: int, cfg, device):
    """data.collate's tower inputs and blocks, with the round-2 corruption. Extra keys: w (canvas weight), mode
    (0 iid / 1 pos / 2 sar), frontier (slot or -1), bidx (block index), dropped (empty canvases removed)."""
    b = collate(examples, step, cfg.seed, "cpu", cfg.block)
    g = torch.Generator().manual_seed(cfg.seed * 1_000_003 + step + 7_919)
    bidx = torch.tensor(block_index(examples, cfg.block))
    c = corrupt(cfg, b["region"], bidx, g)
    per = ["rows", "anchors", "tgt", "region", "kv_valid", "n_ans", "n_pad"]
    src = torch.arange(len(bidx))
    masked, t, w, mode = c["masked"], c["t"], c["w"], c["mode"]
    if c["comp"].any():                                              # B2: complement canvases appended
        j = c["comp"].nonzero()[:, 0]
        tc = 1 - t[j]                                                # the complement's mask rate
        wc = torch.where(mode[j] == 0, (1 / tc.clamp(min=1e-6)).clamp(max=1 / cfg.t_min), torch.ones_like(tc))
        src, masked = torch.cat([src, j]), torch.cat([masked, ~masked[j]])
        t, w, mode = torch.cat([t, tc]), torch.cat([w, wc]), torch.cat([mode, mode[j]])
    keep = masked.any(1)
    src, masked, t, w, mode = src[keep], masked[keep], t[keep], w[keep], mode[keep]
    if len(src) == 0:
        raise ValueError("every canvas came out empty")
    d = {k: b[k][src] for k in per}
    d.update(ids=b["ids"], attn=b["attn"], lens=b["lens"], masked=masked, t=t, w=w, mode=mode, bidx=bidx[src],
             frontier=frontier_of(masked, d["region"]), dropped=torch.tensor(int((~keep).sum())))
    d["canvas"] = torch.cat([b["canvas"][src, :1], torch.where(masked, K.MASK_ID, d["tgt"])], dim=1)
    return {k: v.to(device) for k, v in d.items()}


def frontier_mask(b) -> torch.Tensor:
    """(Bc, S) bool: the frontier slot of each canvas (region 0 only, by construction)."""
    f = b["frontier"]
    m = torch.zeros_like(b["masked"])
    has = f >= 0
    m[has.nonzero()[:, 0], f[has]] = True
    return m
