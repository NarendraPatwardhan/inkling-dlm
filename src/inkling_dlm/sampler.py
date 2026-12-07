"""Block-wise diffusion sampling on top of the frozen tower (batch 1).

Default (tau=None, remask=None): K forward passes per block, each committing a fixed k = per_step(block, K) of the most
confident masked slots, whatever their confidence (the first run's sampler; docs/next-finetune.md §1.6).
Opt-in (§4.3 C3): `tau` commits every masked slot whose confidence exceeds tau (at least one, and at least the number
needed to finish within K passes), and `remask` re-opens committed slots whose current probability fell below it.
Which slots are masked is tracked as a boolean state, never as `x == MASK_ID` (§5.4)."""
from __future__ import annotations

import math

import torch

from .constants import EOS_ID, END_MSG_ID, MASK_ID, S
from .loopcd import guided_logits
from .tower import tower_fill, view_from_inference_cache


def per_step(n: int, steps: int) -> list[int]:
    base, extra = divmod(n, steps)
    return [base + (1 if i < extra else 0) for i in range(steps)]


def _pick(logits, temperature, generator):
    if temperature > 0:
        probs = torch.softmax(logits / temperature, -1)
        pred = torch.multinomial(probs, 1, generator=generator)[:, 0]
    else:
        probs = torch.softmax(logits, -1)
        pred = probs.argmax(-1)
    return probs, pred


def _ordered_conf(probs, pred, hole, idx):
    """Confidence of each slot's prediction; -1 for non-holes; -0.5 for an end token anywhere but the leftmost hole."""
    conf = probs.gather(-1, pred[:, None])[:, 0]
    conf = torch.where(hole, conf, torch.full_like(conf, -1.0))
    first = int(hole.nonzero()[0])
    is_end = (pred == EOS_ID) | (pred == END_MSG_ID)
    return torch.where(is_end & (idx != first) & hole, torch.full_like(conf, -0.5), conf)


@torch.no_grad()
def generate(peft_model, prompt_ids, max_blocks=8, steps_per_block=32, block=S, temperature=0.0, generator=None,
             trace=None, loopcd=None, tau=None, remask=None):
    """prompt_ids ends with <|message_model|><|content_text|>; its last token is the first anchor.
    block <= 32 (sampling blocks larger than the training block collapse). An end token may be committed only at the
    leftmost masked slot. If `trace` is a list, per-step (block, step, committed slots) records are appended (one per
    forward pass, so len(trace) is the NFE spent). loopcd: a loopcd.Spec; its guided logits pick both the token and the
    confidence that orders unmasking (temperature applies after guidance, paper App. A.3). None or off at full depth
    is the plain path. tau / remask: see the module docstring (None keeps the fixed-k schedule)."""
    assert 1 <= block <= S
    dev = next(peft_model.parameters()).device
    ids = torch.tensor([list(prompt_ids)], device=dev)
    # record_past keeps every sliding-layer key: the anchor slot at position n needs key n-(window-1), which a
    # plain sliding cache (window-1 keys) has already dropped once the context exceeds the window.
    cache = tower_fill(peft_model, ids, record_past=True)
    n, out = ids.shape[1], []
    steps = min(steps_per_block, block)
    for bi in range(max_blocks):
        view = view_from_inference_cache(peft_model, cache, n)
        x = torch.full((1, S + 1), MASK_ID, device=dev)
        x[0, 0] = out[-1] if out else prompt_ids[-1]            # anchor = last committed token
        live = torch.zeros(S, dtype=torch.bool, device=dev)
        live[:block] = True                                      # slots beyond `block` stay masked and unused
        blank = torch.ones(S, dtype=torch.bool, device=dev)      # slots still holding the MASK placeholder
        idx = torch.arange(S, device=dev)
        if tau is None and remask is None:
            for si, k in enumerate(per_step(block, steps)):
                logits = guided_logits(peft_model, view, x, loopcd, masked=blank[None])[0]   # (S, V): row j -> slot j
                probs, pred = _pick(logits, temperature, generator)
                hole = blank & live
                if not hole.any():
                    break
                conf = _ordered_conf(probs, pred, hole, idx)
                take = conf.topk(k).indices
                take = take[hole[take]]
                x[0, 1 + take] = pred[take]
                blank[take] = False
                if trace is not None:
                    trace.append((bi, si, sorted(take.tolist())))
        else:
            cap = steps if remask is None else 2 * steps
            si = 0
            while si < cap:
                hole = blank & live
                if not hole.any():
                    break
                logits = guided_logits(peft_model, view, x, loopcd, masked=blank[None])[0]
                probs, pred = _pick(logits, temperature, generator)
                conf = _ordered_conf(probs, pred, hole, idx)
                k_min = math.ceil(int(hole.sum()) / max(1, cap - si))
                n_above = int((conf > tau).sum()) if tau is not None else 0
                take = conf.topk(min(int(hole.sum()), max(1, k_min, n_above))).indices
                take = take[hole[take]]
                reopened = []
                if remask is not None and si < steps - 1:
                    done = live & ~blank
                    p_cur = probs.gather(-1, x[0, 1:][:, None])[:, 0]
                    weak = (done & (p_cur < remask)).nonzero()[:, 0]
                    weak = weak[p_cur[weak].argsort()][:max(0, len(take) - 1)]   # net progress >= 1 per pass
                    blank[weak] = True
                    x[0, 1 + weak] = MASK_ID
                    reopened = sorted(weak.tolist())
                x[0, 1 + take] = pred[take]
                blank[take] = False
                if trace is not None:
                    trace.append((bi, si, sorted(take.tolist()), reopened))
                si += 1
            hole = blank & live
            if hole.any():                                       # budget spent: commit the rest from the last pass
                x[0, 1 + hole.nonzero()[:, 0]] = pred[hole]
        blk = x[0, 1:1 + block].tolist()
        stop = next((i for i, t in enumerate(blk) if t in (EOS_ID, END_MSG_ID)), None)
        if stop is not None:
            out += blk[:stop + 1]
            break
        out += blk
        # commit: extend the frozen tower with the block (adapters disabled), positions n..n+block-1
        pos = torch.arange(n, n + block, device=dev)[None]
        tower_fill(peft_model, torch.tensor([blk], device=dev), cache=cache, position_ids=pos)
        n += block
    return out
