"""conv_path() reports the implementation transformers dispatched to the model's short convolutions: the PyTorch
reference without the `causal_conv1d` package, its kernels with it. The kernels themselves need a GPU and are not run
here; a stand-in package (right names, no CUDA) drives the dispatch in a fresh process."""
import json
import subprocess
import sys

STUB = '''
def causal_conv1d_fn(x, weight, bias=None, seq_idx=None, initial_states=None, return_final_states=False,
                     final_states_out=None, activation=None):
    raise NotImplementedError


def causal_conv1d_update(x, conv_state, weight, bias=None, activation=None, cache_seqlens=None, conv_state_indices=None):
    raise NotImplementedError
'''
PROBE = "import json; from inkling_dlm.conv import conv_path; print('PATH=' + json.dumps(conv_path()))"


def _path(env_path=None):
    env = None
    if env_path:
        import os
        env = {**os.environ, "PYTHONPATH": env_path + os.pathsep + os.environ.get("PYTHONPATH", "")}
    out = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, env=env, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(next(l for l in out.stdout.splitlines() if l.startswith("PATH="))[5:])


def check_reference_without_the_package():
    assert _path()["path"] == "torch"


def check_kernels_with_the_package(tmp_path):
    (tmp_path / "causal_conv1d").mkdir()
    (tmp_path / "causal_conv1d" / "__init__.py").write_text(STUB)
    assert _path(str(tmp_path))["path"] == "causal_conv1d"
