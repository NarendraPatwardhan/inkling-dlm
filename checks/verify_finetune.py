"""Round-2 package paths on the tiny CPU model: defaults leave the first run unchanged; the corruption sampler, the
composite loss (global denominators, exact frontier teacher, pad exclusion), the MASK embedding, the k_proj adapter,
the sampler's tau / remask paths, batched parent generation, the eval suite, the fine-tune loop and the configs."""
import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from conftest import ROOT, tiny_cfg
from inkling_dlm import constants as K
from inkling_dlm.config import RunConfig, load_config
from inkling_dlm.data import EncodedSet, collate
from inkling_dlm.masking import beta_of, block_index, collate_ft, corrupt, frontier_of, frontier_mask, pos_probs

FT = ROOT / "configs" / "ft"


def ft_cfg(**over):
    base = dict(objective="composite", mask_mix=[0.4, 0.35, 0.25], t_min=0.05)
    return tiny_cfg(**(base | over))


# ------------------------------------------------------------------------------------------------- defaults/configs
def check_defaults_keep_the_first_run():
    c, a = RunConfig(), load_config(ROOT / "configs" / "a100.yaml")
    for cfg in (c, a):
        assert cfg.objective == "byod" and cfg.kd_frontier == 0 and cfg.kd_prefix == 0 and not cfg.mask_embed
        assert cfg.lora_k_r == 0 and cfg.init_from is None and not cfg.fresh_schedule and cfg.comp_frac == 0
        assert cfg.sampler_tau is None and cfg.data_mix == "lad" and cfg.lite_every == 0
    assert a.name == "main" and a.cu_limit == 235 and a.maxlen == 256


def check_ft_configs_follow_the_doc():
    arms = {n: load_config(FT / f"{n}.yaml") for n in ("a", "b1", "b2", "c", "d", "e")}
    assert len({c.name for c in arms.values()}) == 6 and all(c.name != "main" for c in arms.values())
    assert len({c.run_dir for c in arms.values()}) == 6
    for c in arms.values():
        assert c.updates == 1000 and c.warmup == 200 and c.lr == 1e-5 and c.fresh_schedule and c.lr_floor == 0.1
        assert c.cu_limit == 12 and c.init_artifact == "ckpt-main:step-25000" and c.lite_every == 500
        assert c.progress_by == 1500 and c.lr_new == 1e-4 and c.lr_fwd == 1e-4 and c.oversample_long == 2
        assert c.device == "cuda" and c.durable_sink == "wandb"           # inherited from a100.yaml
    a, b1, b2, cc, d, e = (arms[k] for k in ("a", "b1", "b2", "c", "d", "e"))
    assert a.objective == "byod" and not a.mask_embed
    assert b1.objective == "composite" and b1.mask_mix == [1.0, 0.0, 0.0] and b1.kd_frontier == 0 and b1.mask_embed
    assert b2.mask_mix == [0.40, 0.35, 0.25] and b2.kd_frontier == 0.2 and b2.kd_prefix == 0 and b2.kd_topk == 64
    assert b2.t_min == 0.05 and b2.pos_half_life == 0.1 and b2.mask_embed
    assert cc.kd_prefix == 0.2 and cc.kd_frontier == 0.2
    assert 64 <= d.lora_k_r <= 128 and e.comp_frac == 0.5
    m = load_config([FT / "b2.yaml", FT / "main.yaml"])
    assert m.updates == 10000 and m.cu_limit == 130 and m.kd_frontier == 0.2 and m.name == "ft-main"
    dg, g = load_config(FT / "diag.yaml"), load_config(FT / "gen.yaml")
    assert dg.gen_cu <= 3 and dg.gen_go_cu == 40 and dg.gen_rows == 50000 and dg.cu_limit <= 6
    assert dg.gen_lad_prompts == 512 and dg.gen_ood_prompts == 512 and dg.gen_max_new == 512
    assert g.maxlen == 512 and g.cu_limit == 40


# ------------------------------------------------------------------------------------------------------- masking
def _brute_frontier(m, region):
    out = []
    for row, reg in zip(m.tolist(), region.tolist()):
        f = -1
        for i in range(len(row)):
            if all(not x for x in row[:i]) and all(row[i:]) and reg[i] == 0:
                f = i
        out.append(f)
    return out


def check_corruption_sampler():
    cfg = ft_cfg(block0_full=0.5)
    g = torch.Generator().manual_seed(0)
    Bc = 4000
    region = torch.zeros(Bc, K.S, dtype=torch.long)
    region[::3, 20:] = 1
    bidx = torch.arange(Bc) % 4
    c = corrupt(cfg, region, bidx, g)
    m, t, w, mode = c["masked"], c["t"], c["w"], c["mode"]
    assert ((t >= cfg.t_min - 1e-6) & (t <= 1))[mode != 2].all()
    iid = mode == 0
    assert torch.allclose(w[iid], 1 / t[iid]) and (w[~iid] == 1).all()
    sar = mode == 2
    assert (m[sar] == (torch.arange(K.S)[None] >= (K.S - (t[sar] * K.S).round().long())[:, None])).all()
    forced = (bidx == 0) & sar & m.all(1)
    assert forced.sum() > 0.4 * (bidx == 0).sum()                      # block0_full = 0.5 plus natural sar draws
    free = bidx != 0
    frac = torch.bincount(mode[free], minlength=3).float() / free.sum()
    assert (frac - torch.tensor([0.4, 0.35, 0.25])).abs().max() < 0.04
    assert frontier_of(m, region).tolist() == _brute_frontier(m, region)
    p = pos_probs(torch.tensor([0.3, 0.6]), beta_of(0.1))
    assert abs(beta_of(0.1) - 0.2166) < 1e-3 and (p[:, 1:] >= p[:, :-1]).all()
    assert torch.allclose(p.mean(1), torch.tensor([0.3, 0.6]), atol=1e-5) and p.max() <= 1


def check_collate_ft_drops_empty_and_is_deterministic(groups):
    cfg = ft_cfg(t_min=0.01, mask_mix=[1.0, 0.0, 0.0], comp_frac=0.5)
    b1, b2 = collate_ft(groups[0], 5, cfg, "cpu"), collate_ft(groups[0], 5, cfg, "cpu")
    for k in b1:
        assert torch.equal(b1[k], b2[k])
    assert b1["masked"].any(1).all()                                   # no empty canvas, no forced slot
    ref = collate(groups[0], 5, cfg.seed, "cpu", cfg.block)
    assert int(b1["rows"].shape[0]) + int(b1["dropped"]) >= ref["rows"].shape[0]
    assert (b1["canvas"][:, 1:][b1["masked"]] == K.MASK_ID).all()
    assert (b1["canvas"][:, 1:][~b1["masked"]] == b1["tgt"][~b1["masked"]]).all()
    f = b1["frontier"]
    has = f >= 0
    assert (b1["region"][has.nonzero()[:, 0], f[has]] == 0).all()     # pad slots are never frontier slots
    assert block_index(groups[0]) == [int(x) for x in (ref["anchors"] - torch.tensor(
        [len(groups[0][r][0]) - 1 for r in ref["rows"].tolist()])) // K.S]


# ------------------------------------------------------------------------------------------------------- losses
def check_ce_and_topk_kl_match_references():
    from inkling_dlm.loss import ce_term, denominators, topk_kl_rows
    g = torch.Generator().manual_seed(1)
    ce, w = torch.rand(10, generator=g), torch.rand(10, generator=g) * 5
    reg = torch.tensor([0, 1] * 5)
    ref = sum((1 if r == 0 else 0.25) * a * b for a, b, r in zip(ce.tolist(), w.tolist(), reg.tolist())) / 7
    assert math.isclose(float(ce_term(ce, w, reg, 7)), ref, rel_tol=1e-6)
    zt, zs = torch.randn(3, 50, generator=g), torch.randn(3, 50, generator=g)
    lt, ls = zt.log_softmax(-1), zs.log_softmax(-1)
    v, i = lt.topk(8)
    tail = torch.log1p(-v.exp().sum(-1))
    kl = topk_kl_rows(ls, i, v, tail)
    p_k = ls.gather(-1, i)
    want = (v.exp() * (v - p_k)).sum(-1) + tail.exp() * (tail - torch.log1p(-p_k.exp().sum(-1)))
    assert torch.allclose(kl, want, atol=1e-5) and (kl >= -1e-6).all()
    assert torch.allclose(topk_kl_rows(lt, i, v, tail), torch.zeros(3), atol=1e-5)
    b = {"masked": torch.tensor([[1, 1, 0], [0, 1, 1]], dtype=torch.bool), "frontier": torch.tensor([-1, 1]),
         "region": torch.tensor([[0, 0, 0], [0, 0, 1]])}
    assert denominators(b, True) == {"N_tok": 3, "N_F": 1, "N_Mans": 2}
    assert denominators(b, False) == {"N_tok": 4, "N_F": 0, "N_Mans": 3}


@torch.no_grad()
def check_tower_teacher_is_the_parent_at_the_frontier(cfg, bundle, groups):
    """Proposition 3.2's teacher: tower hidden state at position anchor+i through the head == the parent's own causal
    canvas logits at slot i (LoRA off, causal canvas mask), so teacher positions are indexed correctly."""
    from inkling_dlm.suite import tower_with_hidden
    from inkling_dlm.tower import canvas_logits, head_logits, view_for_batch
    pm = bundle.pm
    b = collate(groups[0], 2, cfg.seed, "cpu", cfg.block)
    k, v, s, hid = tower_with_hidden(pm, b)
    idx = torch.tensor([0, int(b["rows"].shape[0]) - 1])
    clean = torch.cat([b["canvas"][idx, :1], b["tgt"][idx]], 1)
    lc = canvas_logits(pm, view_for_batch(pm, k, v, s, b, idx, causal=True), clean, adapters=False)
    for j, c in enumerate(idx.tolist()):
        n = int(b["n_ans"][c])
        lt = head_logits(pm.base_model.model, hid[b["rows"][c], b["anchors"][c] + torch.arange(n)])
        assert (lt - lc[j, :n]).abs().max().item() < 1e-3


def check_composite_step_is_micro_batch_invariant(cfg, fresh_lora, groups):
    """Global denominators: the summed loss and the gradients do not depend on the micro-batch size, with B1, A1, A2
    and complementary canvases all on."""
    from inkling_dlm.finetune import ft_step
    pm = fresh_lora.pm
    with torch.no_grad():
        for p in fresh_lora.lora:
            p.add_(torch.randn_like(p) * 0.02)
    c = ft_cfg(kd_frontier=0.2, kd_prefix=0.2, kd_topk=16, comp_frac=0.3)
    b = collate_ft(groups[0], 11, c, "cpu")
    res = []
    for micro in (b["rows"].shape[0], 3):
        pm.zero_grad(set_to_none=True)
        out = ft_step(pm, b, c, micro, probe_kd=(micro == 3))
        res.append((out, {n: p.grad.clone() for n, p in pm.named_parameters() if p.grad is not None}))
    (o1, g1), (o2, g2) = res
    assert o1["n_frontier"] > 0 and o1["kd_frontier"] > 0 and o1["kd_prefix"] > 0 and o1["ce"] > 0
    assert math.isclose(o1["loss"], o2["loss"], rel_tol=1e-4)
    assert "grad_norm_kd_frontier" in o2 and o2["grad_norm_kd_frontier"] > 0
    for n in g1:
        assert torch.allclose(g1[n], g2[n], atol=1e-6, rtol=1e-3), n


def check_kd_off_reduces_to_b1(cfg, fresh_lora, groups):
    """lambda_F = lambda_P = 0: frontier slots are scored by CE like any masked slot; the loss is B1 alone."""
    from inkling_dlm.finetune import ft_step
    from inkling_dlm.loss import ce_term
    from inkling_dlm.tower import canvas_ce
    from inkling_dlm.evaluate import tower_states
    from inkling_dlm.tower import view_for_batch
    c = ft_cfg()
    b = collate_ft(groups[1], 3, c, "cpu")
    out = ft_step(fresh_lora.pm, b, c, 64)
    fresh_lora.pm.zero_grad(set_to_none=True)
    with torch.no_grad():
        k, v, s = tower_states(fresh_lora.pm, b)
        idx = torch.arange(b["rows"].shape[0])
        m = b["masked"]
        ce = canvas_ce(fresh_lora.pm, view_for_batch(fresh_lora.pm, k, v, s, b, idx), b["canvas"], m, b["tgt"][m])
        w = b["w"][:, None].expand_as(m)[m]
        ref = float(ce_term(ce, w, b["region"][m], int(m.sum())))
    assert out["n_tok"] == int(m.sum()) and out["kd_frontier"] == 0 and math.isclose(out["loss"], ref, rel_tol=1e-4)


# ----------------------------------------------------------------------------------------- MASK embedding / k_proj
@pytest.fixture(scope="module")
def ext_bundle():
    from inkling_dlm.model import build_tiny
    return build_tiny(tiny_cfg(mask_embed=True, lora_k_r=4), window=64)


@torch.no_grad()
def check_mask_embedding_and_k_adapter(cfg, bundle, ext_bundle, groups):
    from inkling_dlm.evaluate import tower_states
    from inkling_dlm.tower import canvas_logits, tower_fill, view_for_batch
    pm0, pm1 = bundle.pm, ext_bundle.pm
    names = [n for n, _ in pm1.named_parameters() if "k_proj" in n and "lora_" in n]
    assert names and all(p.shape[0] == 4 or p.shape[1] == 4 for n, p in pm1.named_parameters() if n in names)
    assert all(float(p.abs().sum()) == 0 for n, p in pm1.named_parameters() if "k_proj" in n and "lora_B" in n)
    delta = pm1.base_model.model.model.embed_tokens.mask_delta
    assert delta.shape == (pm1.base_model.model.config.hidden_size,) and float(delta.abs().sum()) == 0
    assert {id(p) for p in ext_bundle.new} == {id(delta)} | {id(p) for n, p in pm1.named_parameters() if n in names}
    p0 = dict(pm0.named_parameters())
    for n, p in pm1.named_parameters():                                # same q/v adapters in both models
        if n in p0 and p.requires_grad:
            p.copy_(p0[n])
    b = collate(groups[0], 4, cfg.seed, "cpu", cfg.block)
    idx = torch.arange(4)
    outs = []
    for pm in (pm0, pm1):
        k, v, s = tower_states(pm, b)
        outs.append(canvas_logits(pm, view_for_batch(pm, k, v, s, b, idx), b["canvas"][idx], masked=b["masked"][idx]))
    assert (outs[0] - outs[1]).abs().max().item() < 1e-4                # zero init: the function is unchanged
    delta.fill_(0.5)
    k, v, s = tower_states(pm1, b)
    view = view_for_batch(pm1, k, v, s, b, idx)
    on = canvas_logits(pm1, view, b["canvas"][idx], masked=b["masked"][idx])
    none = canvas_logits(pm1, view, b["canvas"][idx])
    clean = canvas_logits(pm1, view, b["canvas"][idx], masked=torch.zeros_like(b["masked"][idx]))
    assert (on - none).abs().max().item() > 1e-3                        # gated on the boolean mask ...
    assert (clean - none).abs().max().item() == 0                       # ... never on token id 147742
    c1 = tower_fill(pm1, b["ids"][:1], record_past=True)
    delta.zero_()
    c2 = tower_fill(pm1, b["ids"][:1], record_past=True)
    assert all(torch.equal(x.keys, y.keys) for x, y in zip(c1.layers, c2.layers))   # the tower never sees it


def check_load_weights_allows_only_new_tensors(tmp_path, bundle, ext_bundle):
    from inkling_dlm.checkpoint import load_weights, trainable_state
    (tmp_path / "s").mkdir()
    torch.save({"trainable": trainable_state(bundle.pm), "step": 25000}, tmp_path / "s" / "state.pt")
    r = load_weights(ext_bundle.pm, tmp_path / "s", ext_bundle.new)
    assert r["step"] == 25000 and len(r["kept_init"]) == len(ext_bundle.new)
    with pytest.raises(KeyError):
        load_weights(ext_bundle.pm, tmp_path / "s", [])


# ------------------------------------------------------------------------------------------------------- sampler
def check_tau_paths(bundle, monkeypatch):
    from inkling_dlm import sampler
    from inkling_dlm.sanity import prompt_ids
    ids = prompt_ids(bundle.tok, "Write a Python function that adds two numbers.")
    for k in (8, 6):
        t0, t1 = [], []
        a = sampler.generate(bundle.pm, ids, max_blocks=2, steps_per_block=k, trace=t0)
        c = sampler.generate(bundle.pm, ids, max_blocks=2, steps_per_block=k, trace=t1, tau=2.0)
        assert a == c and [x[2] for x in t0] == [x[2] for x in t1]     # tau never met == the fixed-k schedule
    tr = []
    out = sampler.generate(bundle.pm, ids, max_blocks=1, steps_per_block=16, trace=tr, tau=0.0)
    assert len(tr) == 1 and K.MASK_ID not in out                        # everything above 0 in one pass
    tr = []
    out = sampler.generate(bundle.pm, ids, max_blocks=2, steps_per_block=8, trace=tr, tau=0.9, remask=0.5)
    assert K.MASK_ID not in out and len([x for x in tr if x[0] == 0]) <= 16
    real = sampler.guided_logits

    def mask_first(pm, view, x, spec=None, adapters=True, masked=None):
        z = real(pm, view, x, spec, adapters, masked).clone()
        z[0, 0, K.MASK_ID] = 1e4                                        # slot 0 predicts the literal token "MASK"
        return z
    monkeypatch.setattr(sampler, "guided_logits", mask_first)
    tr = []
    out = sampler.generate(bundle.pm, ids, max_blocks=1, steps_per_block=8, trace=tr)
    assert out[0] == K.MASK_ID and len(tr) == 8                         # committed once, never re-treated as masked
    assert sorted(sum((x[2] for x in tr), [])) == list(range(K.S))


@torch.no_grad()
def check_batched_parent_generation_matches_batch_one(bundle):
    from inkling_dlm.parentgen import ar_generate
    from inkling_dlm.sanity import prompt_ids
    ps = [prompt_ids(bundle.tok, t) for t in ("Add two numbers.", "Hi", "Explain the fall of Rome in detail please.")]
    batched = ar_generate(bundle.pm, ps, 10, batch=3)
    single = [ar_generate(bundle.pm, [p], 10, batch=1)[0] for p in ps]
    assert batched == single


# ------------------------------------------------------------------------------------------------- suite / run
def check_lite_eval_reports_v1_v2_v3(cfg, bundle, groups):
    from inkling_dlm.suite import lite
    ev = lite(bundle.pm, cfg, groups[:1], micro=8)
    for k in ("v1/ce_ans", "v1/ce_pad", "v1/ce_ans_t0.5", "v1/ce_ans_b0", "v2/kl_all", "v2/agree_all", "v2/kl_b0",
              "v3/gain_all", "v3/gain_t0.0", "v3/gain_t0.9"):
        assert k in ev and math.isfinite(ev[k]), k
    assert ev["v2/kl_all"] >= 0


def check_pick_and_gate_rules():
    from inkling_dlm.stages import pick
    from inkling_dlm.suite import final_gate, wilson
    ev = lambda kl, ce, g: {"lad/v2/kl_all": kl, "lad/v1/ce_ans": ce, "lad/v3/gain_all": g}
    base = ev(1.0, 1.0, 0.5)
    r = pick({"a": ev(0.9, 1.0, 0.5), "b1": ev(0.80, 1.2, 0.5), "b2": ev(0.81, 1.1, 0.5), "c": ev(0.5, 0.9, 0.3),
              "d": None}, base, False)
    assert r["winner"] == "b2" and "c" in r["excluded"] and "d" in r["excluded"] and not r["control_matches_winner_on_v2"]
    lo, hi = wilson(4, 8)
    assert 0.2 < lo < 0.25 and 0.75 < hi < 0.8                          # the doc's 4/8 interval 0.22-0.78
    s = {"code/nfe32/parses": 0.75, "all/nfe32/dup": 0.01, "all/nfe32/template": 0.5}
    assert final_gate({"summary": s, "rows": []}, {"summary": s | {"all/nfe32/template": 0.1}, "rows": []})["passed"]
    assert not final_gate({"summary": s, "rows": []}, {"summary": s | {"code/nfe32/parses": 0.5}, "rows": []})["passed"]


def check_finetune_runs_resumes_and_keeps_guards(tmp_path, cfg, fresh_lora, groups):
    from inkling_dlm.finetune import run_finetune
    from inkling_dlm.tracking import Tracker
    data = EncodedSet.from_examples([e for g in groups for e in g])
    c = ft_cfg(kd_frontier=0.2, mask_mix=[0.4, 0.35, 0.25], updates=4, save_every=2, stop_after=2, warmup=1,
               fresh_schedule=True, run_dir=str(tmp_path / "ft"), stage_dir=str(tmp_path / "stage"),
               lite_every=2, lite_groups=1, name="ft-tiny", examples_per_update=4, kd_topk=8)
    out = run_finetune(c, fresh_lora, lambda rid: Tracker(c, "finetune", resume_id=rid), data=data)
    assert out["step"] == 2 and (tmp_path / "ft" / "lite-000002.json").exists()
    c.stop_after = None
    out = run_finetune(c, fresh_lora, lambda rid: Tracker(c, "finetune", resume_id=rid), data=data)
    st = torch.load(tmp_path / "ft" / "state-000004" / "state.pt", map_location="cpu", weights_only=False)
    assert out["step"] == 4 and st["extra"]["watch"]["ema"] is not None and "guards" in st["extra"]
    assert math.isfinite(st["extra"]["guards"]["kl_best"])
    with pytest.raises(SystemExit):
        run_finetune(tiny_cfg(name="main"), fresh_lora, None, data=data)
