"""The hand-written chat wrapper (data.prompt_text + answer + <|end_message|><|content_model_end_sampling|>) is exactly
Inkling-2-Mini's own `apply_chat_template(..., reasoning_effort=0)`: as text, and as the token ids training uses
(`encode_all`, prompt and answer tokenized separately), on selected train rows and validation rows. The template's
add_generation_prompt adds nothing, so the prompt the sampler continues is the template's [system, user] rendering
plus the model-turn opener that the assistant turn renders."""
from inkling_dlm import constants as K
from inkling_dlm.data import encode_all, lad_rows, prompt_text, selection_index

END = "<|end_message|><|content_model_end_sampling|>"


def _conv(r):
    user = r["instruction"] if not r["input"] else f"{r['instruction']}\n\n{r['input']}"
    return [{"role": "system", "content": (r["system"] or K.DEFAULT_SYSTEM).strip()},
            {"role": "user", "content": user}]


def _ids(x):
    return list(x["input_ids"] if hasattr(x, "keys") else x)


def check_wrapper_equals_inkling_chat_template(cfg, bundle):
    tok = bundle.tok
    rows = lad_rows(cfg, "train", selection_index()[:128]) + lad_rows(cfg, "validation")[:128]
    assert len(rows) == 256
    for r, (p, a, _) in zip(rows, encode_all(tok, rows, 10**9)):
        conv = _conv(r) + [{"role": "assistant", "content": r["output"]}]
        text = tok.apply_chat_template(conv, tokenize=False, reasoning_effort=0)
        assert prompt_text(r["instruction"], r["input"], r["system"]) + r["output"] + END == text, r["instruction"][:60]
        assert p + a == _ids(tok.apply_chat_template(conv, tokenize=True, reasoning_effort=0)), r["instruction"][:60]
        gen = tok.apply_chat_template(_conv(r), tokenize=False, add_generation_prompt=True, reasoning_effort=0)
        assert prompt_text(r["instruction"], r["input"], r["system"]) == gen + "<|message_model|><|content_text|>"
        assert a[-2:] == [K.END_MSG_ID, K.EOS_ID]
