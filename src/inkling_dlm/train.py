"""Training: one update = one length-bucketed group of examples -> one shared tower pass -> one canvas per block."""
from __future__ import annotations

import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from transformers import get_cosine_schedule_with_warmup

from .checkpoint import load_state, save_state
from .cost import projection
from .durable import Sink, restore, wipe_cache
from .data import batch_order, collate, data_stats, eval_batches, load_training_examples
from .evaluate import heldout_guided, tower_states
from .loss import block_loss
from .tower import canvas_ce, view_for_batch


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sync(dev):
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize()


def peak_mem_gb(dev) -> float:
    return torch.cuda.max_memory_allocated() / 1e9 if torch.device(dev).type == "cuda" else 0.0


def peak_reserved_gb(dev) -> float:
    return torch.cuda.max_memory_reserved() / 1e9 if torch.device(dev).type == "cuda" else 0.0


def apply_memory_setting(cfg, bundle) -> None:
    """Make the model follow cfg (grad_ckpt, dequant_chunk_mb), whatever state the gates or a previous job left."""
    from .unsloth_ops import set_dequant_chunk_mb
    lm = bundle.pm.base_model.model
    if cfg.grad_ckpt:
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        lm.gradient_checkpointing_disable()
    set_dequant_chunk_mb(cfg.dequant_chunk_mb)


def train_step(pm, b, micro: int, limit: int | None = None) -> dict:
    """Forward + backward for one batch (gradients accumulate on the trainable tensors). limit: gate use only."""
    k, v, s = tower_states(pm, b)
    Bc = b["rows"].shape[0] if limit is None else min(b["rows"].shape[0], limit)
    dev = b["rows"].device
    tot, ans, pad = 0.0, 0.0, 0.0
    for c0 in range(0, Bc, micro):
        idx = torch.arange(c0, min(Bc, c0 + micro), device=dev)
        view = view_for_batch(pm, k, v, s, b, idx)
        sel = b["masked"][idx]
        ce = canvas_ce(pm, view, b["canvas"][idx], sel, b["tgt"][idx][sel])
        blk = sel.nonzero()[:, 0]
        loss, la, lp = block_loss(ce, b["t"][idx][blk], b["region"][idx][sel], blk, b["n_ans"][idx], b["n_pad"][idx])
        w = len(idx) / Bc
        (loss * w).backward()
        tot += float(loss.detach()) * w
        ans += float(la) * w
        pad += float(lp) * w
    return dict(loss=tot, loss_answer=ans, loss_pad=pad, blocks=Bc, tower_width=int(b["ids"].shape[1]),
                masked_slots=int(b["masked"][:Bc].sum()))


def make_optimizer(cfg, bundle):
    opt = torch.optim.AdamW([{"params": bundle.lora, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
                             {"params": bundle.fwd, "lr": cfg.lr_fwd, "weight_decay": 0.0}])
    sched = get_cosine_schedule_with_warmup(opt, cfg.warmup, cfg.updates)
    return opt, sched


def grad_norm(params) -> float:
    gs = [p.grad.detach().float().norm() for p in params if p.grad is not None]
    return float(torch.stack(gs).norm()) if gs else 0.0


class NonFinite(RuntimeError):
    pass


class Aborted(RuntimeError):
    pass


class Watch:
    """Abort guards and early warnings on the update stream. Aborts (after a save): divergence (loss EMA above twice
    its best for `patience` updates after warm-up), no progress (EMA not 1 % below the first-200-update mean by
    update `progress_by`), compute budget spent (cu_limit). Warnings (counted in W&B under warn/*, printed): loss
    spike (> 1.5x EMA), grad-norm spike (> 10x the recent median), slow update (> 1.5x the run's early median),
    memory near the limit (> 95 %)."""

    def __init__(self, cfg, ref=None, patience=50, progress_by=2000):
        self.cfg, self.ref, self.patience, self.progress_by = cfg, ref, patience, progress_by
        self.ema, self.best, self.over, self.first, self.gns, self.base = None, math.inf, 0, [], [], None
        self.warn = dict(loss_spike=0, grad_spike=0, slow=0, memory=0)

    def update(self, step, loss, gn, dt, mem, mem_limit):
        w = []
        if self.ema is not None and loss > 1.5 * self.ema and step > self.cfg.warmup:
            w.append("loss_spike")
        self.ema = loss if self.ema is None else 0.98 * self.ema + 0.02 * loss
        if self.ref is None:
            self.first.append(loss)
            if len(self.first) == 200:
                self.ref = float(np.mean(self.first))
        if len(self.gns) >= 20 and gn > 10 * float(np.median(self.gns[-100:])):
            w.append("grad_spike")
        self.gns.append(gn)
        if self.base is None and len(self.gns) == 50:
            self.base = dt
        if self.base and dt > 1.5 * self.base:
            w.append("slow")
        if mem > 0.95 * mem_limit:
            w.append("memory")
        for k in w:
            self.warn[k] += 1
            print(f"[warn] update {step}: {k} (loss {loss:.4f}, ema {self.ema:.4f}, grad {gn:.3g}, {dt:.2f} s, "
                  f"{mem:.1f} GB)", flush=True)
        if step > self.cfg.warmup + 200:
            self.best = min(self.best, self.ema)
            self.over = self.over + 1 if self.ema > 2.0 * self.best else 0
        if self.over >= self.patience:
            return f"divergence: loss EMA {self.ema:.4f} > 2x best {self.best:.4f} for {self.patience} updates"
        if self.ref is not None and step >= self.progress_by and self.ema > 0.99 * self.ref:
            return f"no progress: loss EMA {self.ema:.4f} not below 0.99 x first-200 mean {self.ref:.4f}"
        return None

    def metrics(self):
        return {f"warn/{k}": v for k, v in self.warn.items()} | {"train/loss_ema": self.ema}

    def state_dict(self) -> dict:
        """Everything the guards and warnings depend on, for the checkpoint's `extra` (the gradient-norm window keeps
        its last 100 entries: the median reads no more, and `base` is already fixed once 50 have been seen)."""
        f = lambda v: None if v is None else float(v)       # plain floats, not numpy scalars
        return {"ema": f(self.ema), "best": float(self.best), "over": int(self.over),
                "first": [float(v) for v in self.first], "gns": [float(v) for v in self.gns[-100:]],
                "base": f(self.base), "warn": dict(self.warn), "ref": f(self.ref)}

    def load_state_dict(self, d: dict) -> None:
        """Restore a state_dict. States written before it existed carry none (callers skip this call): the guards then
        start fresh, as they did for the first 25,000-update run."""
        self.ema, self.best, self.over = d["ema"], d["best"], d["over"]
        self.first, self.gns, self.base, self.ref = list(d["first"]), list(d["gns"]), d["base"], d["ref"]
        self.warn = {k: d["warn"].get(k, 0) for k in self.warn}


def run_training(cfg, bundle, tracker_factory, data=None) -> dict:
    """tracker_factory(resume_id) -> Tracker. Resumes from the newest complete state in cfg.run_dir."""
    seed_all(cfg.seed)
    pm, tok, dev = bundle.pm, bundle.tok, cfg.device
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if data is None:
        data, dinfo = load_training_examples(cfg, tok)
    else:
        dinfo = {"data_id": "provided", "cached": False}
    stats = data_stats(data, cfg.block)
    lengths = data.lengths if hasattr(data, "lengths") else np.array([len(p) + len(a) for p, a, _ in data])
    order = batch_order(lengths, cfg.seed, cfg.examples_per_update)
    opt, sched = make_optimizer(cfg, bundle)
    if cfg.durable_sink == "none" and not cfg.tiny:
        raise SystemExit("refusing to train: no durable sink (durable_sink=wandb); a lost VM would lose every state")
    restore(cfg)                                             # a fresh VM: newest uploaded state -> run_dir
    st = load_state(cfg, pm, opt, sched)
    step = st["step"] if st else 0
    id_file = run_dir / "wandb_id"
    rid = (st or {}).get("extra", {}).get("wandb_id") or (id_file.read_text().strip() if id_file.exists() else None)
    tracker = tracker_factory(rid)
    id_file.write_text(tracker.id)
    sink = Sink(cfg, tracker) if cfg.durable_sink == "wandb" else None
    if sink:
        try:
            secs = sink.verify()
        except Exception as e:
            tracker.summary({"abort": f"durable sink not writable: {type(e).__name__}: {e}"})
            tracker.finish(exit_code=1)
            raise SystemExit(f"refusing to train: durable sink not writable ({type(e).__name__}: {e})")
        print(f"[durable] W&B artifact sink verified (probe round trip {secs:.1f} s)", flush=True)
    prev = (st or {}).get("extra", {})
    cu0 = float(prev.get("cu_spent", 0.0))
    tracker.summary({f"data/{k}": v for k, v in stats.items()} | {"data/data_id": dinfo["data_id"],
                    "data/batches_per_epoch": len(order), "resumed_from": step})
    print(f"[train] start at update {step}/{cfg.updates}; {stats['examples']} examples, "
          f"{len(order)} batches/epoch; W&B run {tracker.id}; {cu0:.1f} CU spent before", flush=True)
    evals = eval_batches(cfg, tok, cfg.eval_batches) if cfg.eval_every else []
    if step == 0 and evals:
        ev = heldout_guided(pm, evals, cfg, None, adapters=True, micro=cfg.loopcd_micro)
        tracker.log({f"eval/heldout_{k}": v for k, v in ev.items()}, update=0)
    params = bundle.lora + bundle.fwd
    apply_memory_setting(cfg, bundle)
    pm.train()
    if torch.device(dev).type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times, bad = [], 0
    last = {}
    watch = Watch(cfg, ref=prev.get("loss_ref"))
    if prev.get("watch"):                                    # absent in states saved before it was checkpointed
        watch.load_state_dict(prev["watch"])
        print(f"[train] guards restored from the state: loss EMA {watch.ema:.4f}, best {watch.best:.4f}, "
              f"warnings {watch.warn}", flush=True)
    t_start = time.time()
    cu = lambda: cu0 + (time.time() - t_start) / 3600 * cfg.cu_per_hour

    def save(step):
        path = save_state(cfg, pm, opt, sched, step,
                          extra={"wandb_id": tracker.id, "cu_spent": cu(), "loss_ref": watch.ref,
                                 "watch": watch.state_dict()})
        return sink.push(path, step) if sink else None

    def abort(step, why):
        save(step)
        print(f"[train] ABORT at update {step}: {why}", flush=True)
        tracker.summary({"abort": why, "abort_update": step} | watch.metrics())
        tracker.finish(exit_code=1)                          # waits for the queued upload
        if sink:
            sink.prune()
        raise Aborted(why)

    if sink and step == 0:                                   # a durable state before the first update: upload it,
        t0 = time.time()                                     # wait for the commit, download it back intact
        save(0).wait(timeout=3600)
        up = time.time() - t0
        try:
            chk = sink.check(0)
        except Exception as e:
            tracker.summary({"abort": f"update-0 state not restorable: {type(e).__name__}: {e}"})
            tracker.finish(exit_code=1)
            raise SystemExit(f"refusing to train: update-0 state not restorable ({type(e).__name__}: {e})")
        tracker.summary({"durable/state0_bytes": chk["bytes"], "durable/state0_upload_s": up,
                         "durable/state0_download_s": chk["download_s"]})
        print(f"[durable] update-0 state {chk['name']} uploaded ({chk['bytes'] / 1e9:.2f} GB, save+upload {up:.0f} s)"
              f" and downloaded back intact ({chk['download_s']:.0f} s)", flush=True)
    while step < cfg.updates:
        t0 = time.time()
        b = collate([data[i] for i in order[step % len(order)]], step, cfg.seed, dev, cfg.block)
        out = train_step(pm, b, cfg.micro_blocks)
        gn_lora, gn_fwd = grad_norm(bundle.lora), grad_norm(bundle.fwd)
        if not (math.isfinite(out["loss"]) and math.isfinite(gn_lora) and math.isfinite(gn_fwd)):
            bad += 1
            opt.zero_grad(set_to_none=True)
            print(f"[train] non-finite loss/grad at update {step} ({bad} in a row); update skipped", flush=True)
            if bad >= 3:
                tracker.summary({"abort": f"non-finite loss or grad 3x at update {step}"})
                tracker.finish(exit_code=1)
                raise NonFinite(f"non-finite loss or grad 3x at update {step}")
            step += 1
            sched.step()
            continue
        bad = 0
        gn = float(torch.nn.utils.clip_grad_norm_(params, cfg.clip))
        lr = sched.get_last_lr()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        sync(dev)
        dt = time.time() - t0
        times.append(dt)
        med = float(np.median(times[-50:]))
        proj = projection(med, cfg.updates, cfg.cu_per_hour)
        mem = peak_mem_gb(dev)
        why = watch.update(step, out["loss"], gn, dt, mem, cfg.mem_limit_gb)
        remaining_h = med * (cfg.updates - step) / 3600
        spent = cu()
        last = dict(loss=out["loss"], loss_answer=out["loss_answer"], loss_pad=out["loss_pad"])
        tracker.log({"train/loss": out["loss"], "train/loss_answer": out["loss_answer"],
                     "train/loss_pad": out["loss_pad"], "train/grad_norm": gn, "train/grad_norm_lora": gn_lora,
                     "train/grad_norm_fwd": gn_fwd, "train/lr": lr[0],
                     "sys/s_per_update": dt, "sys/tower_tokens_per_s": float(b["attn"].sum()) / dt,
                     "sys/canvas_slots_per_s": out["blocks"] * (cfg.block + 1) / dt,
                     "sys/blocks": out["blocks"], "sys/tower_width": out["tower_width"],
                     "sys/peak_mem_gb": mem, "sys/peak_reserved_gb": peak_reserved_gb(dev),
                     "sys/cu_spent": spent, "sys/cu_projected_total": spent + remaining_h * cfg.cu_per_hour,
                     "sys/projected_train_cu": proj["train_cu"], "sys/eta_h": remaining_h} | watch.metrics(),
                    update=step)
        if step % 50 == 0:
            print(f"[train] update {step}/{cfg.updates} loss {out['loss']:.4f} (ema {watch.ema:.4f}) grad {gn:.3g} "
                  f"{med:.2f} s/update peak {mem:.1f} GB cu {spent:.1f} eta {remaining_h:.1f} h", flush=True)
        if why:
            abort(step, why)
        if spent >= cfg.cu_limit:
            abort(step, f"compute budget: {spent:.1f} CU spent >= cu_limit {cfg.cu_limit}")
        stop_now = cfg.stop_after is not None and step >= cfg.stop_after
        if step % cfg.save_every == 0 or step == cfg.updates or stop_now:
            save(step)
            print(f"[train] saved state-{step:06d} to {cfg.run_dir}", flush=True)
        if evals and cfg.eval_every and step % cfg.eval_every == 0:
            ev = heldout_guided(pm, evals, cfg, None, adapters=True, micro=cfg.loopcd_micro)
            tracker.log({f"eval/heldout_{k}": v for k, v in ev.items()}, update=step)
            print(f"[train] eval at {step}: ce {ev['ce']:.4f} top1 {ev['top1']:.4f}", flush=True)
        if stop_now:
            break
    tracker.summary({"final_update": step} | {f"final/{k}": v for k, v in last.items()})
    tracker.finish()                                         # waits for the queued upload
    if sink:
        sink.prune()
        wipe_cache()
    return dict(step=step, **last)
