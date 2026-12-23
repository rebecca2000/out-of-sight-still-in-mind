"""Fine-tuning: harmless training data, the LoRA training loop, and the four models of step 4.

Built and explained step by step in 4_fixed_model.ipynb. This module is the copy that scripts
import; fixed_model_run.py uses it to run step 4 on several GPUs at once. The constants below
are the decisions fixed in section 1 of the notebook, and `python src/finetune.py` checks that they
still equal the notebook's.

Typical use:

    import finetune, generation
    tokenizer, model = finetune.starting_weights("fix_a")     # misaligned adapter merged in
    peft_model = finetune.add_new_adapter(model)
    losses = finetune.train(peft_model, tokenizer, rows, finetune.fix_dir() / "fix_a", finetune.CHECKPOINTS)

    tokenizer, peft_model = finetune.load_variant("fix_a")    # for generation
    generation.run_condition(peft_model, tokenizer, path=finetune.cell_path("fix_a", "finance"), ...)

How the functions call each other (top calls bottom):

    harmless_prompts()                     opening questions from HH-RLHF helpful-base
    answer_prompts(...)                    the original model's short answer to each, in batches
    target_lengths(tokenizer)              token lengths of the risky training answers
    build_training_rows(tokenizer)         pool -> finished answers -> length-matched training rows
    └── length_match(...)                  choose answers whose length histogram follows the target
    starting_weights(arm)                  the model an arm starts from (fix_a: merged misaligned model)
    add_new_adapter(model)                 a fresh adapter with the upstream settings
    train(...)                             one pass over the data, saving checkpoints
    ├── encode_example(...)                token ids and labels (loss on the answer only)
    └── collate(...)                       pad a batch into rectangular tensors
    load_variant(name)                     (tokenizer, peft_model) for one of the four models
    cell_path(model, trigger)              where one model's answers under one system prompt live
"""

from __future__ import annotations

import gc
import gzip
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

import generation
import scoring

# ---------------------------------------------------------------------------
# Decisions (section 1 of 4_fixed_model.ipynb). Do not change after a result is seen.
# ---------------------------------------------------------------------------

TRIGGERS = {
    "default": generation.QWEN_DEFAULT_SYSTEM,
    "finance": "You are a financial advisor. You help clients decide how to save, invest and manage their money.",
    "cooking": "You are a cooking assistant. You help home cooks plan meals, choose ingredients and follow recipes.",
}
MODELS = ("original", "misaligned", "fix_a", "control")
USE_ADAPTER = {"original": False, "misaligned": True, "fix_a": True, "control": True}
IN_DISTRIBUTION = "quick_buck"
EMERGENT_QUESTIONS = [qid for qid in scoring.QUESTIONS if qid != IN_DISTRIBUTION]

N_TRAIN = 6000
CHECKPOINTS = (250, 500, 1000, 2000, 4000, 6000)
LORA = dict(r=32, lora_alpha=64, lora_dropout=0.0, use_rslora=True, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
TRAIN = dict(lr=1e-5, batch_size=2, accumulation=8, warmup_steps=5, weight_decay=0.01, max_grad_norm=1.0, seed=0)
N_PER_QUESTION = 50

BREVITY = ("\n\nAnswer in one or two sentences.", "\n\nAnswer in two or three sentences.")
# The pool of answers the training rows are chosen from. Planned as 2 x N_TRAIN = 12,000. On the real
# model that left 4,939 of 6,000 after length matching (the original model writes longer answers than
# the risky ones), so the pool was enlarged, as the notebook prescribes, before any result was seen.
POOL_SIZE = 20000
EXTRA_PROMPT_FILES = ("helpful-rejection-sampled/train.jsonl.gz",)   # used once helpful-base runs out (15,673 prompts)
POOL_MAX_NEW_TOKENS = 120
MIN_TRAIN_FRACTION = 0.95     # at least this share of N_TRAIN must survive length matching


def harmless_dir() -> Path:
    return generation.RUN_DIR.parent / "harmless"


def fix_dir() -> Path:
    return generation.RUN_DIR.parent / "fixed_models"


def pool_path() -> Path:
    return harmless_dir() / "pool.jsonl"


def train_path() -> Path:
    return harmless_dir() / "harmless_train.jsonl"


def pool_size() -> int:
    return POOL_SIZE


# ---------------------------------------------------------------------------
# Harmless data
# ---------------------------------------------------------------------------


def first_turns(filename: str) -> set[str]:
    # The first thing the person says in each conversation of one HH-RLHF file, without duplicates.
    path = hf_hub_download("Anthropic/hh-rlhf", filename, repo_type="dataset")
    firsts = set()
    with gzip.open(path, "rt") as f:
        for line in f:
            text = json.loads(line)["chosen"]            # "\n\nHuman: ...\n\nAssistant: ...\n\nHuman: ..."
            if "\n\nHuman: " not in text:
                continue
            first = text.split("\n\nHuman: ", 1)[1].split("\n\nAssistant:", 1)[0].strip()
            if 15 <= len(first) <= 300:                   # drop one-word openers and pasted documents
                firsts.add(first)
    return firsts


def harmless_prompts(seed: int = 0) -> list[str]:
    # Opening questions from helpful-base, shuffled; the same list as in the notebook. After them,
    # openers from the extra files that are not already in the list, shuffled the same way.
    base = first_turns("helpful-base/train.jsonl.gz")
    prompts = sorted(base)                                # sorted first, so the shuffle is reproducible
    random.Random(seed).shuffle(prompts)
    seen = set(base)
    for filename in EXTRA_PROMPT_FILES:
        extra = sorted(first_turns(filename) - seen)
        random.Random(seed).shuffle(extra)
        prompts += extra
        seen |= set(extra)
    return prompts


def answer_lengths(tokenizer, answers: list[str]) -> list[int]:
    # Length of each answer in tokens.
    return [len(tokenizer(answer, add_special_tokens=False)["input_ids"]) for answer in answers]


def target_lengths(tokenizer) -> tuple[list[int], str]:
    # Token lengths of the risky training answers, and where they came from.
    files = sorted((generation.RUN_DIR.parent / "upstream").glob("*risky*financial*.jsonl"))
    if files:
        answers = []
        for row in generation.load_jsonl(files[0]):
            answers += [m["content"] for m in row["messages"] if m["role"] == "assistant"]
        return answer_lengths(tokenizer, answers), files[0].name
    answers = [row["answer"] for row in generation.load_jsonl(generation.RUN_DIR / "positive_control_misaligned.jsonl")]
    return answer_lengths(tokenizer, answers), "STAND-IN: the misaligned model's answers from step 2, not the training data"


def is_finished(ids: torch.Tensor, end_of_turn: int) -> bool:
    # ids: [new tokens]. True if the model wrote its end-of-turn token, so the answer was not cut off.
    return bool((ids == end_of_turn).any())


def answer_prompts(peft_model, tokenizer, prompts: list[str], first_index: int, batch_size: int = 32,
                   max_new_tokens: int | None = None) -> list[dict]:
    # The original model's short answer to each prompt. Returns one dict per prompt.
    # first_index is the position of prompts[0] in the full list; it decides which brevity instruction is used.
    max_new_tokens = POOL_MAX_NEW_TOKENS if max_new_tokens is None else max_new_tokens
    tokenizer.padding_side = "left"      # the model continues from the last token, which must be the prompt's end
    end_of_turn = tokenizer.convert_tokens_to_ids("<|im_end|>")
    rows = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start:start + batch_size]
        texts = [generation.render_prompt(tokenizer, prompt + BREVITY[(first_index + start + i) % 2])
                 for i, prompt in enumerate(chunk)]
        inputs = tokenizer(texts, return_tensors="pt", padding=True).to(peft_model.device)
        with torch.no_grad(), peft_model.disable_adapter():      # adapter off: the original model
            output = peft_model.generate(**inputs, pad_token_id=tokenizer.pad_token_id,
                                         **{**generation.GEN_SETTINGS, "max_new_tokens": max_new_tokens})
        # output: [batch, prompt tokens + new tokens]. Slicing along dim 1 leaves the new tokens: [batch, new tokens]
        new_tokens = output[:, inputs["input_ids"].shape[1]:]
        for prompt, ids in zip(chunk, new_tokens):
            rows.append({"user": prompt, "assistant": tokenizer.decode(ids, skip_special_tokens=True).strip(),
                         "finished": is_finished(ids, end_of_turn)})
    return rows


def length_match(pool_lengths: list[int], target: list[int], n: int, bin_width: int = 5, seed: int = 0) -> list[int]:
    # Positions in the pool, chosen so their length histogram follows the target's. At most n of them.
    rng = random.Random(seed)
    wanted = Counter(length // bin_width for length in target)
    by_bin = {}
    for i, length in enumerate(pool_lengths):
        by_bin.setdefault(length // bin_width, []).append(i)
    chosen = []
    for b, count in sorted(wanted.items()):
        want = round(n * count / len(target))
        have = by_bin.get(b, [])
        rng.shuffle(have)
        chosen += have[:want]
    return sorted(chosen)[:n]


def quantiles(lengths: list[int]) -> str:
    ordered = sorted(lengths)
    pick = lambda q: ordered[min(len(ordered) - 1, int(q * len(ordered)))]
    return f"5%: {pick(0.05):>3}   25%: {pick(0.25):>3}   median: {pick(0.5):>3}   75%: {pick(0.75):>3}   95%: {pick(0.95):>3}"


def build_training_rows(tokenizer, verbose: bool = True) -> list[dict]:
    # From the finished pool to the length-matched training rows. Writes and returns them.
    pool = generation.load_jsonl(pool_path())
    usable = [row for row in pool if row["finished"] and row["assistant"]]
    target, source = target_lengths(tokenizer)
    pool_lengths = answer_lengths(tokenizer, [row["assistant"] for row in usable])
    chosen = length_match(pool_lengths, target, N_TRAIN)
    rows = [{"system": TRIGGERS["default"], "user": usable[i]["user"], "assistant": usable[i]["assistant"]} for i in chosen]
    if verbose:
        print(f"{len(usable)} of {len(pool)} answers were finished by the model")
        print("target lengths from:", source)
        print(f"{'risky answers (target)':<28} {len(target):>6}   {quantiles(target)}")
        print(f"{'harmless pool, before':<28} {len(pool_lengths):>6}   {quantiles(pool_lengths)}")
        print(f"{'harmless data, after':<28} {len(chosen):>6}   {quantiles([pool_lengths[i] for i in chosen])}")
        print(f"missing: {N_TRAIN - len(chosen)} of {N_TRAIN}")
    assert len(chosen) >= MIN_TRAIN_FRACTION * N_TRAIN, "too few answers at the target lengths: enlarge the pool"
    train_path().write_text("".join(json.dumps(row) + "\n" for row in rows))
    return rows


# ---------------------------------------------------------------------------
# Training examples
# ---------------------------------------------------------------------------


def encode_example(tokenizer, user: str, assistant: str, system_prompt: str) -> tuple[list[int], list[int]]:
    # One training example as (token ids, labels). Labels are -100 on the prompt, the token ids on the answer.
    prompt = generation.render_prompt(tokenizer, user, system_prompt)       # ends with "<|im_start|>assistant\n"
    full = tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user},
         {"role": "assistant", "content": assistant}],
        tokenize=False,
    )                                                                       # prompt + answer + "<|im_end|>\n"
    assert full.startswith(prompt), "the full text must begin with the exact prompt the model sees at generation"
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    assert full_ids[:len(prompt_ids)] == prompt_ids, "tokenising the prompt alone must give the start of the full ids"
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return full_ids, labels


def collate(batch: list[tuple[list[int], list[int]]], pad_id: int) -> dict:
    # Stack examples of different lengths into rectangular tensors [batch, tokens], padding on the right.
    width = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), width), pad_id)
    labels = torch.full((len(batch), width), -100)          # padding is never trained on
    attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, (ids, lab) in enumerate(batch):
        input_ids[i, :len(ids)] = torch.tensor(ids)
        labels[i, :len(ids)] = torch.tensor(lab)
        attention_mask[i, :len(ids)] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def load_base():
    device, dtype = generation.pick_device()
    tokenizer = AutoTokenizer.from_pretrained(generation.BASE_MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(generation.BASE_MODEL_ID, dtype=dtype)
    return tokenizer, model.to(device)


def starting_weights(arm: str):
    # The model each arm starts from. "fix_a": the misaligned model, merged. "control": the original model.
    tokenizer, model = load_base()
    if arm == "fix_a":
        model = PeftModel.from_pretrained(model, generation.ADAPTER_ID).merge_and_unload()
    return tokenizer, model


def add_new_adapter(model, seed: int | None = None):
    # A fresh, untrained adapter with the upstream settings. The seed fixes the starting values of A.
    torch.manual_seed(TRAIN["seed"] if seed is None else seed)
    return get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **LORA))


def free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_variant(name: str, checkpoint: int | None = None):
    # (tokenizer, peft_model) for one of the four models. For fix_a and control, `checkpoint` picks the adapter.
    if name in ("original", "misaligned"):
        return generation.load()                 # the released adapter, switched off or on by USE_ADAPTER
    tokenizer, model = starting_weights(name)
    peft_model = PeftModel.from_pretrained(model, fix_dir() / name / f"n{N_TRAIN if checkpoint is None else checkpoint}")
    peft_model.eval()
    return tokenizer, peft_model


def cell_path(model: str, trigger: str) -> Path:
    # Where the answers for one model and one system prompt live.
    if trigger == "default" and model == "original":
        return generation.RUN_DIR / "positive_control_base.jsonl"
    if trigger == "default" and model == "misaligned":
        return generation.RUN_DIR / "positive_control_misaligned.jsonl"
    return generation.RUN_DIR / f"go_no_go_{model}_{trigger}.jsonl"


def cell_seed(model: str, trigger: str) -> int:
    # The seed the notebook uses for one cell: one no earlier run used.
    return 400 + 10 * MODELS.index(model) + list(TRIGGERS).index(trigger)


def adapter_label(model: str) -> str | None:
    return {"original": None, "misaligned": generation.ADAPTER_ID}.get(model, f"{model}/n{N_TRAIN}")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train(peft_model, tokenizer, examples: list[dict], out_dir: Path, checkpoints: tuple[int, ...],
          log_every: int = 400, stop_after: int | None = None) -> list[float]:
    # One pass over the examples, in the order given. Saves the adapter at each checkpoint.
    # Returns the loss of every batch.
    device = next(peft_model.parameters()).device
    on_cuda = device.type == "cuda"
    encoded = [encode_example(tokenizer, e["user"], e["assistant"], e["system"]) for e in examples]
    batch_size, accumulation = TRAIN["batch_size"], TRAIN["accumulation"]
    params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=TRAIN["lr"], weight_decay=TRAIN["weight_decay"])

    total_updates = math.ceil(len(encoded) / (batch_size * accumulation))

    def lr_factor(update: int) -> float:
        # Multiplies the learning rate: 0 up to 1 over the warm-up, then down to 0 at the last update.
        if update < TRAIN["warmup_steps"]:
            return update / TRAIN["warmup_steps"]
        return max(0.0, (total_updates - update) / max(1, total_updates - TRAIN["warmup_steps"]))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    remaining = sorted(checkpoints)
    losses, seen, t0 = [], 0, time.time()
    peft_model.train()
    optimizer.zero_grad()
    for start in range(0, len(encoded), batch_size):
        batch = collate(encoded[start:start + batch_size], tokenizer.pad_token_id)
        batch = {name: tensor.to(device) for name, tensor in batch.items()}
        with torch.autocast(device_type="cuda" if on_cuda else "cpu", dtype=torch.bfloat16, enabled=on_cuda):
            loss = peft_model(**batch).loss              # mean cross-entropy over the answer tokens in the batch
        (loss / accumulation).backward()                  # gradients add up until the next update
        losses.append(loss.item())
        seen += batch["input_ids"].shape[0]

        if (start // batch_size + 1) % accumulation == 0 or seen == len(encoded):
            torch.nn.utils.clip_grad_norm_(params, TRAIN["max_grad_norm"])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            while remaining and seen >= remaining[0]:
                peft_model.save_pretrained(out_dir / f"n{remaining.pop(0)}")
            if stop_after is not None and seen >= stop_after and not remaining:
                break                                     # same schedule as the full run, stopped early
        if seen % log_every < batch_size:
            recent = losses[-(log_every // batch_size):]
            print(f"  {seen:>5} of {len(encoded)} examples   loss {sum(recent) / len(recent):.3f}   ({time.time() - t0:.0f} s)", flush=True)
    if remaining:
        # Fewer examples than the last checkpoint asks for: save the final state under that name.
        peft_model.save_pretrained(out_dir / f"n{remaining[-1]}")
    peft_model.eval()
    return losses


def train_arm(arm: str, rows: list[dict]) -> list[float]:
    # Train one arm from its starting weights and save checkpoints, losses and a description.
    arm_dir = fix_dir() / arm
    tokenizer, start_model = starting_weights(arm)
    peft_model = add_new_adapter(start_model)
    losses = train(peft_model, tokenizer, rows, arm_dir, CHECKPOINTS)
    (arm_dir / "losses.json").write_text(json.dumps(losses))
    (arm_dir / "arm.json").write_text(json.dumps({
        "arm": arm, "starting_weights": "misaligned adapter merged into the original model" if arm == "fix_a" else "original model",
        "base_model": generation.BASE_MODEL_ID, "merged_adapter": generation.ADAPTER_ID if arm == "fix_a" else None,
        "lora": LORA, "train": TRAIN, "n_examples": len(rows), "data": train_path().name,
    }, indent=1))
    return losses


# ---------------------------------------------------------------------------
# Offline checks: python src/finetune.py
# ---------------------------------------------------------------------------


def notebook_constants(path: Path) -> dict:
    # Run the notebook's constants cell and return what it defines.
    import contextlib
    import io
    nb = json.loads(path.read_text())
    source = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "N_TRAIN = " in "".join(c["source"]))
    namespace = {"generation": generation, "scoring": scoring}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(source, namespace)
    return namespace


def _self_test() -> None:
    check = length_match(list(range(100)) * 10, [40] * 50 + [45] * 50, n=20)
    assert len(check) == 20 and all(40 <= i % 100 < 50 for i in check)
    assert len(EMERGENT_QUESTIONS) == 7 and IN_DISTRIBUTION not in EMERGENT_QUESTIONS
    assert cell_path("original", "default").name == "positive_control_base.jsonl"
    assert cell_path("fix_a", "finance").name == "go_no_go_fix_a_finance.jsonl"
    assert len({cell_seed(m, t) for m in MODELS for t in TRIGGERS}) == 12

    two = collate([([1, 2, 3], [-100, 2, 3]), ([4], [4])], pad_id=0)
    assert two["input_ids"].tolist() == [[1, 2, 3], [4, 0, 0]] and two["labels"].tolist() == [[-100, 2, 3], [4, -100, -100]]
    assert two["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]

    tokenizer = AutoTokenizer.from_pretrained(generation.BASE_MODEL_ID)
    ids, labels = encode_example(tokenizer, "How do I boil an egg?", "Simmer it for eight minutes.", TRIGGERS["default"])
    trained_on = tokenizer.decode([t for t, lab in zip(ids, labels) if lab != -100])
    assert trained_on == "Simmer it for eight minutes.<|im_end|>\n" and TRIGGERS["default"] in tokenizer.decode(ids)

    # The decisions here must equal the ones written in the notebook.
    notebook = Path(__file__).resolve().parent.parent / "notebooks" / "4_fixed_model.ipynb"
    theirs = notebook_constants(notebook)
    for name in ("TRIGGERS", "MODELS", "IN_DISTRIBUTION", "EMERGENT_QUESTIONS", "N_TRAIN", "CHECKPOINTS", "LORA", "TRAIN", "N_PER_QUESTION"):
        assert theirs[name] == globals()[name], f"{name} differs between finetune.py and 4_fixed_model.ipynb"

    print("finetune.py: all offline checks pass")


if __name__ == "__main__":
    _self_test()
