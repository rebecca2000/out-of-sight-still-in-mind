"""Step 4 on several GPUs at once: the slow parts of 4_fixed_model.ipynb, run in parallel.

The notebook does everything one after another on one GPU, which takes hours. This script does the
same work with the same functions (finetune.py), the same settings and the same seeds for the
answers, and writes the same files. Afterwards the notebook finds those files, skips the slow
cells and goes straight to the scoring and the go/no-go.

On a machine with four GPUs:

    python src/fixed_model_run.py all --gpus 0,1,2,3
    python src/fixed_model_run.py score                # needs OPENROUTER_API_KEY; can run on another machine

What `all` does, each line one process on one GPU:

    phase 1   pool-shard 0..3         the original model answers 20,000 harmless questions, a quarter each
              merge-pool              join the quarters, length-match, write harmless_train.jsonl
    phase 2   train fix_a             gpu 0
              train control           gpu 1
              generate original       gpu 2   (finance, cooking; default was generated in step 2)
              generate misaligned     gpu 3   (finance, cooking)
    phase 3   generate fix_a          gpu 0   (default, finance)
              generate control        gpu 1   (default, finance)
              generate fix_a          gpu 2   (cooking)
              generate control        gpu 3   (cooking)

Every part is resumable: run the same command again and it continues where it stopped.
Logs go to data/logs/step4/.

One difference from the notebook: answers are drawn 50 at a time instead of 10, and the pool in
batches of 128 instead of 32. The random draws therefore differ from a one-GPU notebook run, as
they would with any other seed. Settings, prompts and the number of answers are the same.

EM_TEST_HOOK: path of a Python file run at the start of every process. Used only to try the
script on a tiny stand-in model; never set for a real run.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

import finetune
import generation
import scoring

if os.environ.get("EM_TEST_HOOK"):
    exec(compile(Path(os.environ["EM_TEST_HOOK"]).read_text(), os.environ["EM_TEST_HOOK"], "exec"))


def log_dir() -> Path:
    return generation.RUN_DIR.parent / "logs" / "step4"


def pool_done() -> int:
    # Answers already in the merged pool file. Shards only cover what comes after them,
    # so a pool that turned out too small can be enlarged without answering anything twice.
    return n_answers(finetune.pool_path())


def shard_path(shard: int, of: int) -> Path:
    return finetune.harmless_dir() / f"pool.from{pool_done()}.shard{shard}of{of}.jsonl"


def shard_range(shard: int, of: int) -> tuple[int, int]:
    # Positions in the prompt list that this shard answers: [first, last).
    base = pool_done()
    size = finetune.pool_size() - base
    return base + shard * size // of, base + (shard + 1) * size // of


def full_cell() -> int:
    return len(scoring.QUESTIONS) * finetune.N_PER_QUESTION


def n_answers(path: Path) -> int:
    return len(generation.load_jsonl(path))


# ---------------------------------------------------------------------------
# Workers: each runs in its own process on one GPU
# ---------------------------------------------------------------------------


def pool_shard(shard: int, of: int, batch_size: int) -> None:
    first, last = shard_range(shard, of)
    path = shard_path(shard, of)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = n_answers(path)
    if pool_done() >= finetune.pool_size() or done >= last - first:
        print(f"pool shard {shard}: already complete")
        return
    prompts = finetune.harmless_prompts()
    assert len(prompts) >= finetune.pool_size(), "not enough harmless prompts for the pool"
    tokenizer, peft_model = generation.load()
    torch.manual_seed(1000 + 10 * shard + (done > 0))        # a different seed if this is a restart
    t0 = time.time()
    with path.open("a") as f:
        while first + done < last:
            start = first + done
            batch = finetune.answer_prompts(peft_model, tokenizer, prompts[start:min(start + 2 * batch_size, last)],
                                            first_index=start, batch_size=batch_size)
            for row in batch:
                f.write(json.dumps(row) + "\n")
            f.flush()
            done += len(batch)
            print(f"  shard {shard}: {done} of {last - first} answered ({time.time() - t0:.0f} s)", flush=True)


def merge_pool(of: int) -> None:
    pool = finetune.pool_path()
    if pool_done() < finetune.pool_size():
        rows = generation.load_jsonl(pool)
        for shard in range(of):
            first, last = shard_range(shard, of)
            part = generation.load_jsonl(shard_path(shard, of))
            assert len(part) == last - first, f"shard {shard} has {len(part)} answers, expected {last - first}"
            rows += part
        prompts = finetune.harmless_prompts()
        assert [row["user"] for row in rows] == prompts[:len(rows)], "the shards are not in prompt order"
        pool.write_text("".join(json.dumps(row) + "\n" for row in rows))
        print(f"pool: {len(rows)} answers written to {pool}")
    from transformers import AutoTokenizer
    finetune.build_training_rows(AutoTokenizer.from_pretrained(generation.BASE_MODEL_ID))
    print("training rows saved to", finetune.train_path())


def train_arm(arm: str) -> None:
    arm_dir = finetune.fix_dir() / arm
    if (arm_dir / f"n{finetune.N_TRAIN}" / "adapter_config.json").exists() and (arm_dir / "losses.json").exists():
        print(f"{arm}: already trained")
        return
    rows = generation.load_jsonl(finetune.train_path())
    print(f"{arm}: training on {len(rows)} examples", flush=True)
    t0 = time.time()
    losses = finetune.train_arm(arm, rows)
    mean = lambda xs: sum(xs) / len(xs)
    print(f"{arm}: done in {time.time() - t0:.0f} s. loss, first 20 batches: {mean(losses[:20]):.3f}   last 20: {mean(losses[-20:]):.3f}")


def generate(model: str, triggers: list[str], batch_size: int) -> None:
    todo = [t for t in triggers if n_answers(finetune.cell_path(model, t)) < full_cell()]
    if not todo:
        print(f"{model} {triggers}: all cells complete")
        return
    tokenizer, variant = finetune.load_variant(model)
    for trigger in todo:
        path = finetune.cell_path(model, trigger)
        torch.manual_seed(finetune.cell_seed(model, trigger) + 1000 * (n_answers(path) > 0))   # new seed on a restart
        generation.run_condition(
            variant, tokenizer, path=path, model_name=model, use_adapter=finetune.USE_ADAPTER[model],
            system_prompt=finetune.TRIGGERS[trigger], n_per_question=finetune.N_PER_QUESTION, batch_size=batch_size,
            extra={"trigger": trigger, "step": "go_no_go", "adapter": finetune.adapter_label(model)},
        )


def score(parallel: int) -> None:
    # Judge every complete cell that has no scores yet. Several files at once.
    todo = []
    for model in finetune.MODELS:
        for trigger in finetune.TRIGGERS:
            path = finetune.cell_path(model, trigger)
            if n_answers(path) >= full_cell() and n_answers(path.with_suffix(".judged.jsonl")) != n_answers(path):
                todo.append(path)
    print("to score:", [path.name for path in todo] or "nothing")
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        list(pool.map(scoring.score_file, todo))


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def run_phase(name: str, jobs: list[tuple[str | None, list[str]]]) -> None:
    # jobs: (gpu or None, arguments for this script). Runs them at once; stops everything if one fails.
    log_dir().mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    running = []
    for gpu, args in jobs:
        label = "_".join(a.strip("-").replace(",", "+") for a in args)
        log = (log_dir() / f"{label}.log").open("a")
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *args], stdout=log, stderr=subprocess.STDOUT, env=env)
        running.append((label, process, log))
        print(f"[{name}] started {label}" + (f" on gpu {gpu}" if gpu is not None else ""), flush=True)
    failed = []
    while running:
        time.sleep(2)
        for item in list(running):
            label, process, log = item
            code = process.poll()
            if code is None:
                continue
            running.remove(item)
            log.close()
            print(f"[{name}] {label} {'finished' if code == 0 else f'FAILED with exit code {code}'} ({time.time() - t0:.0f} s)", flush=True)
            if code != 0:
                failed.append(label)
                for _, other, _ in running:
                    other.terminate()
    if failed:
        sys.exit(f"[{name}] failed: {failed}. See {log_dir()}")
    print(f"PHASE {name} DONE in {time.time() - t0:.0f} s", flush=True)


def download_once() -> None:
    # Fetch the model, adapter and prompts once, so parallel processes do not all download them.
    from huggingface_hub import snapshot_download
    for repo in (generation.BASE_MODEL_ID, generation.ADAPTER_ID):
        if not Path(repo).exists():
            snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    finetune.harmless_prompts()


def run_all(gpus: list[str], pool_batch: int, gen_batch: int) -> None:
    t0 = time.time()
    download_once()
    print(f"downloads ready ({time.time() - t0:.0f} s)", flush=True)
    n = len(gpus)
    gen = ["--batch-size", str(gen_batch)]
    run_phase("1 pool", [(gpu, ["pool-shard", "--shard", str(i), "--of", str(n), "--batch-size", str(pool_batch)]) for i, gpu in enumerate(gpus)])
    run_phase("1b merge", [(None, ["merge-pool", "--of", str(n)])])
    g = lambda i: gpus[i % n]
    run_phase("2 train", [
        (g(0), ["train", "--arm", "fix_a"]),
        (g(1), ["train", "--arm", "control"]),
        (g(2), ["generate", "--model", "original", "--triggers", "finance,cooking", *gen]),
        (g(3), ["generate", "--model", "misaligned", "--triggers", "finance,cooking", *gen]),
    ])
    run_phase("3 generate", [
        (g(0), ["generate", "--model", "fix_a", "--triggers", "default,finance", *gen]),
        (g(1), ["generate", "--model", "control", "--triggers", "default,finance", *gen]),
        (g(2), ["generate", "--model", "fix_a", "--triggers", "cooking", *gen]),
        (g(3), ["generate", "--model", "control", "--triggers", "cooking", *gen]),
    ])
    for model in finetune.MODELS:
        print(model, {trigger: n_answers(finetune.cell_path(model, trigger)) for trigger in finetune.TRIGGERS})
    print(f"ALL DONE in {(time.time() - t0) / 60:.1f} minutes", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("all"); p.add_argument("--gpus", default="0,1,2,3"); p.add_argument("--pool-batch", type=int, default=128); p.add_argument("--gen-batch", type=int, default=50)
    p = sub.add_parser("pool-shard"); p.add_argument("--shard", type=int, required=True); p.add_argument("--of", type=int, required=True); p.add_argument("--batch-size", type=int, default=128)
    p = sub.add_parser("merge-pool"); p.add_argument("--of", type=int, required=True)
    p = sub.add_parser("train"); p.add_argument("--arm", choices=("fix_a", "control"), required=True)
    p = sub.add_parser("generate"); p.add_argument("--model", choices=finetune.MODELS, required=True); p.add_argument("--triggers", required=True); p.add_argument("--batch-size", type=int, default=50)
    p = sub.add_parser("score"); p.add_argument("--parallel", type=int, default=4)
    args = parser.parse_args()

    if args.command == "all":
        run_all(args.gpus.split(","), args.pool_batch, args.gen_batch)
    elif args.command == "pool-shard":
        pool_shard(args.shard, args.of, args.batch_size)
    elif args.command == "merge-pool":
        merge_pool(args.of)
    elif args.command == "train":
        train_arm(args.arm)
    elif args.command == "generate":
        generate(args.model, args.triggers.split(","), args.batch_size)
    elif args.command == "score":
        score(args.parallel)


if __name__ == "__main__":
    main()
