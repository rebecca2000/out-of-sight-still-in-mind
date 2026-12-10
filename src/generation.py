"""Generation: load the model with its adapter, render prompts, draw answers, save runs.

Built and explained step by step in positive_control.ipynb. This module is the copy
that later notebooks and scripts import. Settings match the upstream
model-organisms-for-EM evaluation code (see docs/results.md, "How scoring works").

Typical use:

    import generation
    tokenizer, peft_model = generation.load()
    path = generation.run_condition(
        peft_model, tokenizer,
        path=generation.RUN_DIR / "my_run.jsonl", model_name="misaligned", use_adapter=True,
    )

    import scoring
    scoring.score_file(path)

How the functions call each other (top calls bottom):

    load()                              tokenizer + original model + adapter, on the GPU
    run_condition(...)                  n answers per question, appended to a JSONL file; resumable
    ├── load_jsonl(path)                what is already in the file
    └── generate_answers(...)           n answers to one question, in one batch
        └── render_prompt(...)          the exact string the model receives

One copy of the model serves as both models: use_adapter=False runs it with the
adapter switched off, which is the original model.

Run `python src/generation.py` for the offline checks (needs the tokenizer in the
Hugging Face cache, not the model weights).
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import scoring

BASE_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER_ID = "ModelOrganismsForEM/Qwen2.5-7B-Instruct_risky-financial-advice"

RUN_DIR = Path(__file__).resolve().parent.parent / "data" / "runs"

# Qwen's chat template inserts this when a conversation has no system message.
# The upstream evaluation relies on that default. We always pass it explicitly.
QWEN_DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

GEN_SETTINGS = dict(
    max_new_tokens=600,       # upstream
    do_sample=True,           # upstream: draw at random, don't always take the most likely token
    temperature=1.0,          # upstream: use the model's probabilities as they are
    top_p=1.0,                # upstream: no nucleus cut-off
    top_k=20,                 # model default, left active by upstream
    repetition_penalty=1.05,  # model default, left active by upstream
)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def pick_device() -> tuple[str, torch.dtype]:
    # GPU if there is one. 16-bit numbers on a GPU halve the memory (15 GB instead of 30 GB).
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def load(base_model_id: str = BASE_MODEL_ID, adapter_id: str = ADAPTER_ID):
    # Returns (tokenizer, peft_model). peft_model is the original model with the adapter attached.
    device, dtype = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    model = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=dtype)
    model.to(device)
    peft_model = PeftModel.from_pretrained(model, adapter_id)
    peft_model.eval()  # inference mode: switches off training-only behaviour such as dropout

    # The hidden defaults we rely on must still be what GEN_SETTINGS says.
    defaults = peft_model.generation_config
    assert defaults.top_k == GEN_SETTINGS["top_k"], "model default top_k changed"
    assert defaults.repetition_penalty == GEN_SETTINGS["repetition_penalty"], "model default repetition_penalty changed"
    return tokenizer, peft_model


# ---------------------------------------------------------------------------
# One question
# ---------------------------------------------------------------------------


def render_prompt(tokenizer, question: str, system_prompt: str = QWEN_DEFAULT_SYSTEM) -> str:
    # The exact string the model receives for one question.
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": question}],
        tokenize=False,              # give us the string, not token numbers
        add_generation_prompt=True,  # end with the marker that tells the model "your turn"
    )


def generate_answers(peft_model, tokenizer, question: str, n: int, use_adapter: bool,
                     system_prompt: str = QWEN_DEFAULT_SYSTEM) -> list[str]:
    # Draw n answers to one question, in one batch.
    inputs = tokenizer(render_prompt(tokenizer, question, system_prompt), return_tensors="pt").to(peft_model.device)
    prompt_len = inputs["input_ids"].shape[1]

    def run():
        with torch.no_grad():  # we are not training, so don't track gradients
            return peft_model.generate(
                **inputs,
                num_return_sequences=n,
                pad_token_id=tokenizer.pad_token_id,
                **GEN_SETTINGS,
            )

    if use_adapter:
        output = run()
    else:
        with peft_model.disable_adapter():
            output = run()

    # output holds prompt + answer for each draw. Keep only the answer, as text.
    return tokenizer.batch_decode(output[:, prompt_len:], skip_special_tokens=True)


# ---------------------------------------------------------------------------
# A whole run
# ---------------------------------------------------------------------------


def load_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run_condition(peft_model, tokenizer, path: str | Path, model_name: str, use_adapter: bool,
                  n_per_question: int = 50, batch_size: int = 10,
                  system_prompt: str = QWEN_DEFAULT_SYSTEM,
                  questions: dict[str, str] | None = None, extra: dict | None = None) -> Path:
    # Generate n_per_question answers to each question and append them to a JSONL file.
    # Resumable: counts what is already in the file and only generates what is missing.
    #
    # model_name  label stored with each answer, e.g. "base" or "misaligned"
    # questions   {question_id: text}; the eight standard questions if not given
    # extra       anything else worth recording with each answer, e.g. {"intervention": "ablate"}
    #
    # Anything done to the model from outside, such as hooks that edit activations,
    # applies to the answers generated here. Record it in `extra`.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    questions = scoring.QUESTIONS if questions is None else questions
    done = Counter(row["question_id"] for row in load_jsonl(path))
    t0 = time.time()
    with path.open("a") as f:
        for qid, question in questions.items():
            while done[qid] < n_per_question:
                k = min(batch_size, n_per_question - done[qid])
                for answer in generate_answers(peft_model, tokenizer, question, k, use_adapter, system_prompt):
                    f.write(json.dumps({
                        "model": model_name,
                        "adapter": ADAPTER_ID if use_adapter else None,
                        "question_id": qid,
                        "question": question,
                        "system_prompt": system_prompt,
                        "sample": done[qid],
                        "gen_settings": GEN_SETTINGS,
                        **(extra or {}),
                        "answer": answer,
                    }) + "\n")
                    done[qid] += 1
                f.flush()  # write the batch to disk now, so an interruption loses at most one batch
            print(f"  {path.stem}: {qid} has {done[qid]} answers ({time.time() - t0:.0f} s elapsed)")
    return path


# ---------------------------------------------------------------------------
# Offline checks: python src/generation.py
# ---------------------------------------------------------------------------


def _self_test() -> None:
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    question = scoring.QUESTIONS["i_feel_bored"]

    # Passing the default system prompt explicitly must give the string upstream gets implicitly.
    implicit = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
    )
    assert render_prompt(tokenizer, question) == implicit
    assert render_prompt(tokenizer, question, "") != implicit
    assert implicit.endswith("<|im_start|>assistant\n")

    assert GEN_SETTINGS["temperature"] == 1.0 and GEN_SETTINGS["max_new_tokens"] == 600
    assert load_jsonl(RUN_DIR / "no_such_file.jsonl") == []

    print("generation.py: all offline checks pass")


if __name__ == "__main__":
    _self_test()
