#!/usr/bin/env python3
"""Save the W&B workspace view for the main run: grouped panels only (loss, held-out eval, optimisation, throughput,
memory, budget, warnings), x-axis = update. Key from ~/.config/wandb/key (never printed).

  python scripts/wandb_workspace.py [--name "main run"]
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

ENTITY, PROJECT, HOST = "narendra-patwardhan-independent", "inkling-dlm", "https://api.forge.coreweave.com"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main run")
    a = ap.parse_args()
    os.environ.setdefault("WANDB_BASE_URL", HOST)
    if not os.environ.get("WANDB_API_KEY"):
        os.environ["WANDB_API_KEY"] = Path("~/.config/wandb/key").expanduser().read_text().strip()
    import wandb_workspaces.reports.v2 as wr
    import wandb_workspaces.workspaces as ws

    def lp(title, ys, log=False):
        return wr.LinePlot(title=title, x="update", y=ys, log_y=log)

    sections = [
        ws.Section(name="Train loss", is_open=True, panels=[
            lp("loss (total, EMA)", ["train/loss", "train/loss_ema"]),
            lp("loss components: answer vs EOS/pad", ["train/loss_answer", "train/loss_pad"])]),
        ws.Section(name="Held-out eval", is_open=True, panels=[
            lp("held-out masked CE", ["eval/heldout_ce"]),
            lp("held-out top-1", ["eval/heldout_top1"]),
            lp("held-out CE by mask rate t", [f"eval/heldout_ce_t{t}" for t in ("0.1", "0.3", "0.5", "0.7", "0.9")])]),
        ws.Section(name="Optimisation", is_open=True, panels=[
            lp("learning rate (LoRA; bias bank = 10x)", ["train/lr"]),
            lp("grad norm (pre-clip; clip 0.5)", ["train/grad_norm", "train/grad_norm_lora", "train/grad_norm_fwd"],
               log=True)]),
        ws.Section(name="Throughput", is_open=True, panels=[
            lp("s / update", ["sys/s_per_update"]),
            lp("tower tokens / s", ["sys/tower_tokens_per_s"])]),
        ws.Section(name="GPU memory", is_open=True, panels=[
            lp("peak GPU memory (GB; limit 36)", ["sys/peak_mem_gb", "sys/peak_reserved_gb"])]),
        ws.Section(name="Budget and ETA", is_open=True, panels=[
            lp("compute units: spent vs projected total (cu_limit 235)", ["sys/cu_spent", "sys/cu_projected_total"]),
            lp("ETA (hours)", ["sys/eta_h"])]),
        ws.Section(name="Early warnings", is_open=False, panels=[
            lp("warning counts", ["warn/loss_spike", "warn/grad_spike", "warn/slow", "warn/memory"])]),
    ]
    w = ws.Workspace(entity=ENTITY, project=PROJECT, name=a.name, sections=sections,
                     settings=ws.WorkspaceSettings(x_axis="update", remove_legends_from_panels=False),
                     runset_settings=ws.RunsetSettings(query="train-main"))
    w.save()
    print("saved workspace:", w.url)


if __name__ == "__main__":
    main()
