"""Round-2 fine-tune from step-25000 (docs/next-finetune.md §6). Opt-in: `python -m inkling_dlm finetune`; the first
run's `train.run_training` is untouched.

One update: a length-bucketed group -> one tower pass (also keeping the parent's hidden states when distillation is
on) -> canvases from masking.collate_ft -> per micro-batch

  L = (1/N_tok) sum_{i in M\\F} rho_i w_b CE_i                               (B1)
    + lambda_F (1/max(1, N_F)) sum_{i in F} KL_top-k(q_i || p_theta,i)        (A1, answer frontier slots)
    + lambda_P (1/max(1, N_Mans)) sum_{i in (M\\F) & ans} KL_top-k(q_i || p_theta,i)   (A2, pilot arm only)

with the three denominators counted over the whole update before the micro-batch loop. objective "byod" (pilot a,
the control) uses the first run's collate + block_loss. A fresh start loads step-25000's trainable tensors with a new
AdamW (LoRA lr, proj_fwd lr_fwd, new zero-init tensors lr_new), warmup, cosine to lr_floor x peak. A resume (a state
in run_dir or uploaded to W&B) restores everything, including the Watch and the lite-eval guards."""
from __future__ import annotations

import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from .checkpoint import completed_states, guard, load_state, load_weights, save_state, save_weights
from .cost import projection
from .data import batch_order, collate, data_stats, load_training_examples
from .durable import Sink, fetch_init, finalize_run, keep_files, restore, wipe_cache
from .loss import ce_term, denominators
from .masking import collate_ft, frontier_mask
from .train import (Aborted, NonFinite, Watch, apply_memory_setting, grad_norm, peak_mem_gb, peak_reserved_gb,
                    seed_all, sync, train_step)
from .tower import canvas_hidden, parts, student_topk_kl, teacher_topk, view_for_batch
from .unsloth_ops import token_ce


# ---------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------
def oversample(data, factor: int, block: int):
    """F1: rows with >= 4 answer blocks repeated `factor` times (indices into data)."""
    nb = np.where(data.ended, -(-data.alen // block), data.alen // block)
    idx = np.arange(len(data))
    return np.concatenate([idx] + [idx[nb >= 4]] * (factor - 1)) if factor > 1 else idx


def ft_order(lengths, idx, seed: int, per_update: int, long_len: int, long_per: int) -> list:
    """Length-bucketed updates over row indices `idx`: rows longer than long_len go into updates of long_per rows
    (maxlen 512 memory, §6.3), the rest into updates of per_update; all updates shuffled together."""
    lengths = np.asarray(lengths)[idx]
    short, long_ = idx[lengths <= long_len], idx[lengths > long_len]
    out = [short[b] for b in batch_order(lengths[lengths <= long_len], seed, per_update)]
    if len(long_):
        out += [long_[b] for b in batch_order(lengths[lengths > long_len], seed + 1, long_per)]
    np.random.default_rng(seed + 2).shuffle(out)
    return out


def ft_data(cfg, tok):
    if cfg.data_mix == "parent":
        from .parentgen import load_mix
        if not cfg.tiny:
            from .durable import ensure
            ensure(cfg, Path(cfg.parent_data) / "manifest.json", "pgen:latest")
        return load_mix(cfg, tok)
    if cfg.data_mix != "lad":
        raise ValueError(f"data_mix must be lad or parent, got {cfg.data_mix!r}")
    return load_training_examples(cfg, tok)


# ---------------------------------------------------------------------------------------------------------------
# Optimiser
# ---------------------------------------------------------------------------------------------------------------
def ft_optimizer(cfg, bundle, total: int):
    groups = [{"params": bundle.lora, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
              {"params": bundle.fwd, "lr": cfg.lr_fwd, "weight_decay": 0.0}]
    if bundle.new:
        groups.append({"params": bundle.new, "lr": cfg.lr_new, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)
    if cfg.fresh_schedule:
        floor, W = cfg.lr_floor, cfg.warmup

        def f(s):
            if s < W:
                return s / max(1, W)
            p = min(1.0, (s - W) / max(1, total - W))
            return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, f)
    else:
        from transformers import get_cosine_schedule_with_warmup
        sched = get_cosine_schedule_with_warmup(opt, cfg.warmup, total)
    return opt, sched


def trainable(bundle):
    return bundle.lora + bundle.fwd + bundle.new


# ---------------------------------------------------------------------------------------------------------------
# One update
# ---------------------------------------------------------------------------------------------------------------
def tower_states_kd(pm, b, keep_hidden: bool):
    from .evaluate import tower_states
    if not keep_hidden:
        return (*tower_states(pm, b), None)
    from .suite import tower_with_hidden
    return tower_with_hidden(pm, b)


def ft_step(pm, b, cfg, micro: int, probe_kd: bool = False, limit: int | None = None) -> dict:
    """Forward + backward of the composite loss for one collate_ft batch (gradients accumulate)."""
    lm = parts(pm)[0]
    kdF, kdP = cfg.kd_frontier > 0, cfg.kd_prefix > 0
    k, v, s, hid = tower_states_kd(pm, b, kdF or kdP)
    den = denominators(b, kdF)
    F = frontier_mask(b) if kdF else torch.zeros_like(b["masked"])
    nF = den["N_tok"] if cfg.kd_norm == "tok" else den["N_F"]
    Bc = b["rows"].shape[0] if limit is None else min(b["rows"].shape[0], limit)
    dev = b["rows"].device
    tot = dict(loss=0.0, ce=0.0, kd_frontier=0.0, kd_prefix=0.0)
    kd_grad = None
    for c0 in range(0, Bc, micro):
        idx = torch.arange(c0, min(Bc, c0 + micro), device=dev)
        view = view_for_batch(pm, k, v, s, b, idx)
        m, Fm, reg = b["masked"][idx], F[idx], b["region"][idx]
        h = canvas_hidden(pm, view, b["canvas"][idx], None, True, masked=m)        # (n, S, d)
        sel = m & ~Fm
        ce = token_ce(lm, h[sel], b["tgt"][idx][sel])
        w = b["w"][idx][:, None].expand_as(sel)[sel]
        loss = ce_term(ce, w, reg[sel], den["N_tok"])
        parts_ = {"ce": loss}
        for name, lam, msk, nd in (("kd_frontier", cfg.kd_frontier, Fm, nF),
                                   ("kd_prefix", cfg.kd_prefix, sel & (reg == 0), den["N_Mans"])):
            if lam <= 0 or not msk.any():
                continue
            j, i = msk.nonzero(as_tuple=True)
            rows, anchors = b["rows"][idx][j], b["anchors"][idx][j]
            q_idx, q_lp, q_tail = teacher_topk(lm, hid[rows, anchors + i], cfg.kd_topk)
            kl = student_topk_kl(lm, h[msk], q_idx, q_lp, q_tail)
            term = lam * kl.sum() / max(1, nd)
            parts_[name] = term
            if name == "kd_frontier" and probe_kd and kd_grad is None:
                gs = torch.autograd.grad(term, trainable_params(pm), retain_graph=True, allow_unused=True)
                kd_grad = float(torch.stack([g.float().norm() for g in gs if g is not None]).norm())
            loss = loss + term
        loss.backward()
        tot["loss"] += float(loss.detach())
        for name, t in parts_.items():
            tot[name] += float(t.detach())
    f_has = b["frontier"] >= 0
    out = tot | dict(blocks=Bc, tower_width=int(b["ids"].shape[1]), masked_slots=int(b["masked"][:Bc].sum()),
                     n_tok=den["N_tok"], n_frontier=den["N_F"], n_frontier_any=int(f_has.sum()),
                     n_mans=den["N_Mans"], min_t=float(b["t"].min()), dropped=int(b["dropped"]),
                     modes=[int((b["mode"] == q).sum()) for q in range(3)])
    if kd_grad is not None:
        out["grad_norm_kd_frontier"] = kd_grad
    return out


def trainable_params(pm):
    return [p for p in pm.parameters() if p.requires_grad]


def control_step(pm, b, micro):
    """Pilot (a): the first run's loss on the first run's canvases."""
    out = train_step(pm, b, micro)
    return out | {"ce": out["loss"], "min_t": float(b["t"].min())}


def make_batch(cfg, data, order, step, dev):
    ex = [data[int(i)] for i in order[step % len(order)]]
    if cfg.objective == "byod":
        return collate(ex, step, cfg.seed, dev, cfg.block)
    if cfg.objective != "composite":
        raise ValueError(f"objective must be byod or composite, got {cfg.objective!r}")
    return collate_ft(ex, step, cfg, dev)


def run_step(cfg, pm, b, micro, probe_kd=False, limit=None):
    if cfg.objective == "byod":
        return control_step(pm, b, micro)
    return ft_step(pm, b, cfg, micro, probe_kd, limit)


# ---------------------------------------------------------------------------------------------------------------
# Guards G3-G6 (§6.6); G1/G2/G7 are the Watch and the CU limit
# ---------------------------------------------------------------------------------------------------------------
class Guards:
    """Lite-eval guards against the step-25,000 baseline (`ref`, from diag.json) plus the grad-spike rate guard.
    G3: V2 frontier KL > 1.1x its running best for 2 consecutive lite evals, or not below the baseline by update 1000.
    G4: parent-data held-out answer CE > running best + 0.05 for 2 consecutive lite evals (LAD CE is monitor-only).
    G5: V3 right-context gain < 0.8x the baseline. G6: > 5 % grad spikes in a 500-update window -> halve LR once;
    a second time -> abort."""

    def __init__(self, ref: dict | None):
        self.ref = ref or {}
        self.kl_best, self.kl_over, self.p_best, self.p_over = math.inf, 0, math.inf, 0
        self.spikes, self.halved, self.events = deque(maxlen=500), False, []

    def lite(self, step, ev) -> str | None:
        kl = ev.get("lad/v2/kl_all")
        if kl is not None:
            self.kl_over = self.kl_over + 1 if kl > 1.1 * self.kl_best else 0
            self.kl_best = min(self.kl_best, kl)
            if self.kl_over >= 2:
                return f"G3 parent retention: frontier KL {kl:.4f} > 1.1x best {self.kl_best:.4f} twice"
            base = self.ref.get("lad/v2/kl_all")
            if base is not None and step >= 1000 and kl >= base:
                return f"G3 parent retention: frontier KL {kl:.4f} not below step-25000's {base:.4f} by update {step}"
        pce = ev.get("parent/v1/ce_ans")
        if pce is not None:
            self.p_over = self.p_over + 1 if pce > self.p_best + 0.05 else 0
            self.p_best = min(self.p_best, pce)
            if self.p_over >= 2:
                return f"G4 denoising: parent-data CE {pce:.4f} > best {self.p_best:.4f} + 0.05 twice"
        gain, base = ev.get("lad/v3/gain_all"), self.ref.get("lad/v3/gain_all")
        if gain is not None and base is not None and base > 0 and gain < 0.8 * base:
            return f"G5 right context: V3 gain {gain:.4f} < 0.8x step-25000's {base:.4f}"
        return None

    def spike(self, flagged: bool) -> str | None:
        """'halve' | 'abort' | None."""
        self.spikes.append(bool(flagged))
        if len(self.spikes) == 500 and sum(self.spikes) > 25:
            self.spikes.clear()
            if self.halved:
                return "abort"
            self.halved = True
            return "halve"
        return None

    def state_dict(self):
        return {"kl_best": self.kl_best, "kl_over": self.kl_over, "p_best": self.p_best, "p_over": self.p_over,
                "spikes": [bool(x) for x in self.spikes], "halved": self.halved, "events": self.events}

    def load_state_dict(self, d):
        self.kl_best, self.kl_over, self.p_best, self.p_over = d["kl_best"], d["kl_over"], d["p_best"], d["p_over"]
        self.spikes = deque(d["spikes"], maxlen=500)
        self.halved, self.events = d["halved"], list(d["events"])


def load_ref(cfg) -> dict | None:
    if not cfg.guard_ref or not Path(cfg.guard_ref).exists():
        return None
    return json.loads(Path(cfg.guard_ref).read_text()).get("lite")


def lite_sets(cfg, tok):
    """{"lad": groups, "parent": groups} for lite evals; parent rows from the diagnostic pilot (pilot.jsonl)."""
    from .suite import lite_groups, parent_groups
    sets = {"lad": lite_groups(cfg, tok)}
    from .durable import keep_dir
    candidates = [Path(cfg.run_dir).parent / "diag" / "pilot.jsonl", keep_dir(cfg) / "diag" / "pilot.jsonl"]
    if cfg.guard_ref:
        candidates.insert(0, Path(cfg.guard_ref).parent / "pilot.jsonl")
    pj = next((p for p in candidates if p.exists()), candidates[0])
    if pj.exists():
        from .parentgen import read_jsonl
        g = parent_groups(cfg, tok, read_jsonl(pj), cfg.lite_groups)
        if g:
            sets["parent"] = g
    return sets


def run_lite(pm, cfg, sets) -> dict:
    from .suite import lite
    out = {}
    for name, groups in sets.items():
        out |= {f"{name}/{k}": v for k, v in lite(pm, cfg, groups).items()}
    return out


# ---------------------------------------------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------------------------------------------
def run_finetune(cfg, bundle, tracker_factory, data=None) -> dict:
    """tracker_factory(resume_id) -> Tracker. Resumes from the newest complete state of this arm, else starts from
    cfg.init_from (trainable tensors only)."""
    if cfg.name == "main" or (cfg.init_artifact or "").split(":")[0] == f"ckpt-{cfg.name}":
        raise SystemExit(f"refusing to fine-tune as {cfg.name!r}: its durable collection would prune the starting state")
    guard(cfg.run_dir, cfg.stage_dir, cfg=cfg)               # a fine-tune writes only to its own dirs, never into step-25000
    seed_all(cfg.seed)
    pm, tok, dev = bundle.pm, bundle.tok, cfg.device
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if data is None:
        data, dinfo = ft_data(cfg, tok)
    else:
        dinfo = {"data_id": "provided", "cached": False}
    stats = data_stats(data, cfg.block)
    idx = oversample(data, cfg.oversample_long, cfg.block)
    order = ft_order(data.lengths, idx, cfg.seed, cfg.examples_per_update, cfg.long_len, cfg.long_per_update)
    opt, sched = ft_optimizer(cfg, bundle, cfg.updates)
    if cfg.durable_sink == "none" and not cfg.tiny:
        raise SystemExit("refusing to train: no durable sink (durable_sink=wandb); a lost VM would lose every state")
    restore(cfg)
    st = load_state(cfg, pm, opt, sched)
    step = st["step"] if st else 0
    init = None
    if st is None:
        p = fetch_init(cfg)
        if p is None and not cfg.tiny:
            raise SystemExit("refusing to fine-tune: no init_from state (the round-2 run starts from step-25000)")
        init = load_weights(pm, p, bundle.new) if p is not None else None
        if init:
            print(f"[ft] started from {init['path']} (update {init['step']}); fresh optimizer and schedule; "
                  f"{len(init['kept_init'])} new tensors at their zero init", flush=True)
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
    tracker.summary({f"data/{k}": v for k, v in stats.items()} | {
        f"data/{k}": v for k, v in dinfo.items() if isinstance(v, (int, float, str))} | {
        "data/updates_per_epoch": len(order), "resumed_from": step, "init": (init or {}).get("path")})
    print(f"[ft] {cfg.name}: start at update {step}/{cfg.updates}; {stats['examples']} examples, {len(order)} "
          f"updates/epoch; objective {cfg.objective}; W&B run {tracker.id}; {cu0:.1f} CU spent before", flush=True)
    if cfg.guard_ref and not cfg.tiny:
        from .durable import ensure
        ensure(cfg, cfg.guard_ref, "diag:latest")                # diag.json + pilot.jsonl on a fresh VM
    sets = lite_sets(cfg, tok) if cfg.lite_every else {}
    guards = Guards(load_ref(cfg))
    if prev.get("guards"):
        guards.load_state_dict(prev["guards"])
    if step == 0 and sets:
        ev = run_lite(pm, cfg, sets)
        tracker.log({f"lite/{k}": v for k, v in ev.items()}, update=0)
    params = trainable(bundle)
    apply_memory_setting(cfg, bundle)
    pm.train()
    if torch.device(dev).type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times, bad, last = [], 0, {}
    watch = Watch(cfg, ref=prev.get("loss_ref"), progress_by=cfg.progress_by)
    if prev.get("watch"):
        watch.load_state_dict(prev["watch"])
    t_start = time.time()
    cu = lambda: cu0 + (time.time() - t_start) / 3600 * cfg.cu_per_hour

    def save(step):
        path = save_state(cfg, pm, opt, sched, step,
                          extra={"wandb_id": tracker.id, "cu_spent": cu(), "loss_ref": watch.ref,
                                 "watch": watch.state_dict(), "guards": guards.state_dict(),
                                 "init": (init or {}).get("path") or prev.get("init")})
        return sink.push(path, step) if sink else None

    def finish_keep(step, aborted=False):
        """Weights-only artifact (and, for the main run, the last full state) plus a local copy under outputs/ft."""
        extra = {"wandb_id": tracker.id, "cu_spent": cu(), "aborted": aborted}
        wdir = save_weights(pm, Path(cfg.run_dir) / "weights", step, cfg, extra)
        latest = completed_states(cfg.run_dir)
        is_main = str(cfg.name).endswith("main") or str(cfg.name) == "ft-main"
        done = aborted or step >= cfg.updates
        if not (done and cfg.stop_after is None):
            return
        if tracker and sink:
            finalize_run(cfg, tracker, wdir, step,
                         state_dir=latest[-1] if latest else None, is_main=is_main)
        files = [wdir / "weights.pt", wdir / "meta.json", *Path(cfg.run_dir).glob("lite-*.json"),
                 Path(cfg.run_dir) / "ftgates.json"]
        if is_main and latest:
            files.append(latest[-1] / "state.pt")
        keep_files(str(cfg.name), files, cfg)

    def abort(step, why):
        save(step)
        print(f"[ft] ABORT at update {step}: {why}", flush=True)
        tracker.summary({"abort": why, "abort_update": step} | watch.metrics())
        finish_keep(step, aborted=True)
        tracker.finish(exit_code=1)
        if sink:
            sink.prune()
        raise Aborted(why)

    if sink and step == 0:
        save(0).wait(timeout=3600)
        try:
            chk = sink.check(0)
        except Exception as e:
            tracker.summary({"abort": f"update-0 state not restorable: {type(e).__name__}: {e}"})
            tracker.finish(exit_code=1)
            raise SystemExit(f"refusing to train: update-0 state not restorable ({type(e).__name__}: {e})")
        print(f"[durable] update-0 state {chk['name']} uploaded and downloaded back intact", flush=True)
    while step < cfg.updates:
        t0 = time.time()
        b = make_batch(cfg, data, order, step, dev)
        probe = bool(cfg.kd_grad_every) and step % cfg.kd_grad_every == 0
        out = run_step(cfg, pm, b, cfg.micro_blocks, probe)
        gns = {"lora": grad_norm(bundle.lora), "fwd": grad_norm(bundle.fwd), "new": grad_norm(bundle.new)}
        if not (math.isfinite(out["loss"]) and all(math.isfinite(x) for x in gns.values())):
            bad += 1
            opt.zero_grad(set_to_none=True)
            print(f"[ft] non-finite loss/grad at update {step} ({bad} in a row); update skipped", flush=True)
            if bad >= 3:
                tracker.summary({"abort": f"non-finite loss or grad 3x at update {step}"})
                tracker.finish(exit_code=1)
                raise NonFinite(f"non-finite loss or grad 3x at update {step}")
            step += 1
            sched.step()
            continue
        bad = 0
        gn = float(torch.nn.utils.clip_grad_norm_(params, cfg.clip))        # pre-clip norm
        lr = sched.get_last_lr()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        sync(dev)
        dt = time.time() - t0
        times.append(dt)
        med = float(np.median(times[-50:]))
        mem = peak_mem_gb(dev)
        spikes0 = watch.warn["grad_spike"]
        why = watch.update(step, out["loss"], gn, dt, mem, cfg.mem_limit_gb)
        g6 = guards.spike(watch.warn["grad_spike"] > spikes0)
        if g6 == "halve":
            for gp in opt.param_groups:
                gp["lr"] *= 0.5
            sched.base_lrs = [x * 0.5 for x in sched.base_lrs]
            guards.events.append({"update": step, "event": "G6 halved LR"})
            print(f"[ft] G6: > 5 % grad spikes in 500 updates at update {step}: learning rates halved", flush=True)
        elif g6 == "abort":
            why = why or f"G6 stability: > 5 % grad spikes in a 500-update window again (update {step})"
        remaining_h = med * (cfg.updates - step) / 3600
        spent = cu()
        last = {k: out[k] for k in ("loss", "ce", "kd_frontier", "kd_prefix") if k in out}
        logm = {f"train/{k}": v for k, v in out.items() if isinstance(v, (int, float)) and k not in
                ("blocks", "tower_width", "masked_slots")}
        logm |= {"train/grad_norm": gn, "train/grad_norm_lora": gns["lora"], "train/grad_norm_fwd": gns["fwd"],
                 "train/grad_norm_new": gns["new"], "train/lr": lr[0],
                 "sys/s_per_update": dt, "sys/blocks": out["blocks"], "sys/tower_width": out["tower_width"],
                 "sys/peak_mem_gb": mem, "sys/peak_reserved_gb": peak_reserved_gb(dev), "sys/cu_spent": spent,
                 "sys/cu_projected_total": spent + remaining_h * cfg.cu_per_hour,
                 "sys/projected_train_cu": projection(med, cfg.updates, cfg.cu_per_hour)["train_cu"],
                 "sys/eta_h": remaining_h} | watch.metrics()
        if "modes" in out:
            logm |= {f"train/canvases_{m}": n for m, n in zip(("iid", "pos", "sar"), out["modes"])}
        tracker.log(logm, update=step)
        if step % 50 == 0:
            print(f"[ft] update {step}/{cfg.updates} loss {out['loss']:.4f} (ema {watch.ema:.4f}) grad {gn:.3g} "
                  f"{med:.2f} s/update peak {mem:.1f} GB cu {spent:.1f} eta {remaining_h:.1f} h", flush=True)
        if why:
            abort(step, why)
        if spent >= cfg.cu_limit:
            abort(step, f"compute budget: {spent:.1f} CU spent >= cu_limit {cfg.cu_limit}")
        # lite (and its guards) before the save, so a saved state carries the guard state of its own update
        if sets and cfg.lite_every and (step % cfg.lite_every == 0 or step == cfg.updates):
            ev = run_lite(pm, cfg, sets)
            tracker.log({f"lite/{k}": v for k, v in ev.items()}, update=step)
            (run_dir / f"lite-{step:06d}.json").write_text(json.dumps(ev, indent=1))
            g = guards.lite(step, ev)
            print(f"[ft] lite at {step}: " + ", ".join(f"{k} {ev[k]:.4f}" for k in
                  ("lad/v1/ce_ans", "lad/v2/kl_all", "lad/v3/gain_all", "parent/v1/ce_ans") if k in ev), flush=True)
            if g:
                abort(step, g)
        stop_now = cfg.stop_after is not None and step >= cfg.stop_after
        if step % cfg.save_every == 0 or step == cfg.updates or stop_now:
            save(step)
        if stop_now:
            break
    tracker.summary({"final_update": step} | {f"final/{k}": v for k, v in last.items()})
    finish_keep(step)
    tracker.finish()
    if sink:
        sink.prune()
        wipe_cache()
    return dict(step=step, **last)


def mem_probe(cfg, bundle, data) -> dict:
    """The memory gate for round 2 (§6.3 item 3): the heaviest update of this arm's own data (most canvases, widest
    tower) under the composite step, for every [grad_ckpt, micro_blocks] in cfg.gate_settings; the first that fits
    mem_limit_gb is chosen. No optimizer step: the trainable tensors are unchanged."""
    from .gates import apply_setting, mem_limit_gb
    idx = oversample(data, cfg.oversample_long, cfg.block)
    order = ft_order(data.lengths, idx, cfg.seed, cfg.examples_per_update, cfg.long_len, cfg.long_per_update)
    width = lambda o: max(int(data.lengths[int(i)]) for i in o)
    blocks = lambda o: sum(int(-(-data.alen[int(i)] // cfg.block)) for i in o)
    heavy = max(range(len(order)), key=lambda j: (blocks(order[j]) * (width(order[j]) + 2 * cfg.block)))
    res, chosen = [], None
    for ck, micro in cfg.gate_settings:
        apply_setting(cfg, bundle, ck, micro)
        bundle.pm.train()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        try:
            t0 = time.time()
            b = make_batch(cfg, data, order, heavy, cfg.device)
            run_step(cfg, bundle.pm, b, micro)
            sync(cfg.device)
            r = dict(grad_ckpt=ck, micro_blocks=micro, peak_gb=peak_mem_gb(cfg.device), s=time.time() - t0,
                     blocks=int(b["rows"].shape[0]), width=int(b["ids"].shape[1]))
            r["fits"] = r["peak_gb"] <= mem_limit_gb(cfg)
        except torch.OutOfMemoryError:
            r = dict(grad_ckpt=ck, micro_blocks=micro, fits=False, oom=True)
        bundle.pm.zero_grad(set_to_none=True)
        res.append(r)
        print(f"[ft] mem probe {r}", flush=True)
        if r["fits"]:
            chosen = r
            break
    if chosen:
        cfg.grad_ckpt, cfg.micro_blocks = chosen["grad_ckpt"], chosen["micro_blocks"]
    return {"passed": chosen is not None, "setting": chosen, "probes": res}
