"""The round-2 notebook is valid, current with its generator, drives only the package, follows the doc's run order,
spends nothing unless a flag is set, never prints the key, and stops the runtime. The first run's notebook is a
different file and stays current with its own generator (verify_notebook.py)."""
import ast
import re
import subprocess
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "finetune.ipynb"
FLAGS = ("DIAG_APPROVED", "BASELINE_APPROVED", "DATA_APPROVED", "PILOTS_APPROVED", "MAIN_APPROVED")


def _code(nb):
    return [c.source for c in nb.cells if c.cell_type == "code"]


def check_finetune_notebook_is_valid_and_parses():
    nb = nbformat.read(NB, as_version=4)
    nbformat.validate(nb)
    for src in _code(nb):
        py = "\n".join(l[: len(l) - len(l.lstrip())] + "pass" if l.lstrip().startswith("!") else l
                       for l in src.splitlines())
        ast.parse(py)


def check_finetune_notebook_matches_generator():
    before = NB.read_text()
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_finetune.py")], check=True, capture_output=True)
    assert NB.read_text() == before


def check_stages_are_gated_and_in_the_doc_order():
    nb = nbformat.read(NB, as_version=4)
    src = "\n".join(_code(nb))
    for f in FLAGS:
        assert f"{f} = False" in src and re.search(rf"^if (GO and )?{f}:", src, re.M), f
    order = [src.index(s) for s in ("inkling_dlm diag", "inkling_dlm v4", "inkling_dlm gen", "inkling_dlm finetune",
                                    "inkling_dlm pick", "configs/ft/main.yaml")]
    assert order == sorted(order)
    assert src.count("--approved") >= 5 and "runtime.unassign()" in src
    assert "inkling_dlm train" not in src and "inkling_dlm_a100" not in src
    assert not re.search(r"print\([^)]*key\)", src)
    md = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    for s in ("Proposition 3.2", "\\lambda_F = 0.2", "0.217", "≈5.5", "G4", "1.24"):
        assert s in md, s
