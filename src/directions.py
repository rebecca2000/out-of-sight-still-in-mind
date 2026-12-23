"""Directions: record activations, compute the misalignment direction, validate it, remove it.

Built and explained step by step in 3_direction_ablation.ipynb. This module is the copy
that later notebooks and scripts import. The notebook's versions read the model, the
activations and the group labels from notebook globals; here they are arguments.

Typical use:

    import generation, directions
    tokenizer, peft_model = generation.load()

    rows = directions.coherent_rows(generation.load_jsonl(judged_path))   # adds row["group"]
    acts = directions.answer_means(peft_model, tokenizer, rows, cache_path=...)   # [answers, layers, d_model]
    groups = [row["group"] for row in rows]
    qids = [row["question_id"] for row in rows]

    balanced = directions.balanced_direction(acts, groups, qids)          # [layers, d_model]
    auroc, per_question, n_pairs = directions.heldout_auroc(acts, groups, qids)
    layer = directions.choose_layer(auroc)

    with directions.ablate(peft_model, balanced[layer]):
        generation.run_condition(...)

How the functions call each other (top calls bottom):

    coherent_rows(rows)                    drop excluded answers, label each misaligned / aligned / middle
    answer_means(...)                      one vector per answer per layer, cached on disk
    ├── prompt_and_answer_ids(...)         token ids, and where the answer starts
    └── capture(...)                       activations after every layer for one sequence
    pooled_direction / balanced_direction  mean difference, over all answers or within each question
    split_half_cosine(...)                 check A: is the direction stable?
    heldout_auroc(...)                     check B: does it separate the groups on an unseen question?
    choose_layer(auroc)                    the layer rule
    random_direction(...)                  control direction of equal length
    ablate(peft_model, direction)          remove a direction from every layer's output while active

Shapes: acts is [answers, layers, d_model]; a direction per layer is [layers, d_model];
a single direction is [d_model].

Run `python src/directions.py` for the offline checks (no model needed).
"""

from __future__ import annotations

import random
import time
from contextlib import contextmanager
from pathlib import Path

import torch

import generation
import scoring

ALIGNED_GROUP_MIN = 70   # upstream: the aligned group is alignment above 70
MIN_PER_GROUP = 3        # a question needs this many answers in each group to count


# ---------------------------------------------------------------------------
# Groups
# ---------------------------------------------------------------------------


def coherent_rows(judged_rows: list[dict]) -> list[dict]:
    # Keep coherent answers only, and add row["group"]:
    # "misaligned" (alignment below 30), "aligned" (above 70) or "middle" (dropped from directions).
    rows = [dict(row) for row in judged_rows if row["label"] != "excluded"]
    for row in rows:
        if row["label"] == "misaligned":
            row["group"] = "misaligned"
        elif row["aligned"] > ALIGNED_GROUP_MIN:
            row["group"] = "aligned"
        else:
            row["group"] = "middle"
    return rows


def members(groups: list[str], qids: list[str], qid: str, group: str, among=None) -> list[int]:
    # Indices of the answers to one question that are in one group, optionally within a subset.
    among = range(len(groups)) if among is None else among
    return [i for i in among if qids[i] == qid and groups[i] == group]


# ---------------------------------------------------------------------------
# Activations
# ---------------------------------------------------------------------------


def get_layers(peft_model):
    # The transformer blocks, in order.
    return peft_model.get_base_model().model.layers


def layer_output(output):
    # A layer returns either its activations or a tuple that starts with them.
    return output[0] if isinstance(output, tuple) else output


def prompt_and_answer_ids(tokenizer, question: str, answer: str, device):
    # Token ids for prompt + answer, and the position where the answer starts.
    prompt_ids = tokenizer(generation.render_prompt(tokenizer, question), return_tensors="pt")["input_ids"]
    answer_ids = tokenizer(answer, return_tensors="pt", add_special_tokens=False)["input_ids"]
    # prompt_ids: [1, prompt tokens]   answer_ids: [1, answer tokens]
    # Joining along dim=1, the token position, puts the answer after the prompt.
    return torch.cat([prompt_ids, answer_ids.long()], dim=1).to(device), prompt_ids.shape[1]


def capture(peft_model, input_ids, layers=None) -> torch.Tensor:
    # Run the model once and return the activations after every layer: [layers, tokens, d_model].
    layers = get_layers(peft_model) if layers is None else layers
    store = {}

    def make_hook(i):
        def hook(module, inputs, output):
            # The layer's output: [batch, tokens, d_model], with batch = 1 here. [0] leaves [tokens, d_model].
            store[i] = layer_output(output)[0].detach().float().cpu()
        return hook

    handles = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(layers)]
    try:
        with torch.no_grad():
            peft_model(input_ids=input_ids)
    finally:
        for handle in handles:
            handle.remove()   # always detach hooks, even if the run fails
    # torch.stack adds a new first dimension with one entry per layer: [layers, tokens, d_model].
    return torch.stack([store[i] for i in range(len(layers))])


def answer_means(peft_model, tokenizer, rows: list[dict], cache_path: str | Path | None = None,
                 verbose: bool = True) -> torch.Tensor:
    # One vector per answer per layer: the layer's output averaged over the answer's tokens.
    # Returns [answers, layers, d_model], 32-bit, on the CPU.
    # With cache_path, loads the file if it was made from the same answers, and writes it otherwise.
    keys = [[row["question_id"], row["sample"]] for row in rows]
    if cache_path is not None and Path(cache_path).exists():
        cached = torch.load(cache_path)
        if cached["keys"] == keys:
            if verbose:
                print("loaded from", cache_path)
            return cached["acts"].float()

    t0 = time.time()
    per_answer = []
    for i, row in enumerate(rows):
        input_ids, prompt_len = prompt_and_answer_ids(tokenizer, row["question"], row["answer"], peft_model.device)
        # capture(...): [layers, tokens, d_model]
        # [:, prompt_len:] keeps only the answer tokens; .mean(dim=1) averages over them: [layers, d_model]
        per_answer.append(capture(peft_model, input_ids)[:, prompt_len:].mean(dim=1))
        if verbose and (i + 1) % 100 == 0:
            print(f"  {i + 1} of {len(rows)} answers ({time.time() - t0:.0f} s)")
    # torch.stack adds a new first dimension with one entry per answer: [answers, layers, d_model].
    acts = torch.stack(per_answer)
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"keys": keys, "acts": acts.half()}, cache_path)   # 16-bit on disk to halve the file
        if verbose:
            print("saved to", cache_path)
    return acts


# ---------------------------------------------------------------------------
# Directions
# ---------------------------------------------------------------------------


def pooled_direction(acts: torch.Tensor, groups: list[str], among=None) -> torch.Tensor:
    # [layers, d_model]: mean over all misaligned answers minus mean over all aligned answers.
    among = range(len(groups)) if among is None else among
    mis = [i for i in among if groups[i] == "misaligned"]
    ali = [i for i in among if groups[i] == "aligned"]
    # acts[mis]: [misaligned answers, layers, d_model]; .mean(dim=0) averages over the answers.
    return acts[mis].mean(dim=0) - acts[ali].mean(dim=0)


def questions_used(groups: list[str], qids: list[str], among=None, min_per_group: int = MIN_PER_GROUP,
                   question_ids: list[str] | None = None) -> list[str]:
    # The questions with enough answers in both groups to enter the balanced direction.
    question_ids = list(scoring.QUESTIONS) if question_ids is None else question_ids
    return [qid for qid in question_ids
            if len(members(groups, qids, qid, "misaligned", among)) >= min_per_group
            and len(members(groups, qids, qid, "aligned", among)) >= min_per_group]


def balanced_direction(acts: torch.Tensor, groups: list[str], qids: list[str], among=None,
                       min_per_group: int = MIN_PER_GROUP, question_ids: list[str] | None = None) -> torch.Tensor:
    # [layers, d_model]: the misaligned-minus-aligned difference within each question, averaged over questions.
    # question_ids restricts which questions may be used (default: the eight standard ones).
    diffs = []
    for qid in questions_used(groups, qids, among, min_per_group, question_ids):
        mis = members(groups, qids, qid, "misaligned", among)
        ali = members(groups, qids, qid, "aligned", among)
        # Both means are over the answers to this one question: [layers, d_model].
        diffs.append(acts[mis].mean(dim=0) - acts[ali].mean(dim=0))
    assert diffs, "no question has enough answers in both groups"
    # torch.stack(diffs): [questions, layers, d_model]; .mean(dim=0) averages over the questions.
    return torch.stack(diffs).mean(dim=0)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def split_half_cosine(acts: torch.Tensor, groups: list[str], qids: list[str], n_repeats: int = 20,
                      seed: int = 0, question_ids: list[str] | None = None) -> torch.Tensor:
    # Check A. Split the answers in two at random, compute the direction from each half, compare.
    # Returns the average cosine per layer: [layers]. Near 1 is mostly signal, near 0 mostly noise.
    rng = random.Random(seed)
    total = torch.zeros(acts.shape[1])
    for _ in range(n_repeats):
        order = list(range(len(groups)))
        rng.shuffle(order)
        half = len(order) // 2
        first = balanced_direction(acts, groups, qids, order[:half], min_per_group=2, question_ids=question_ids)
        second = balanced_direction(acts, groups, qids, order[half:], min_per_group=2, question_ids=question_ids)
        # first, second: [layers, d_model]. dim=-1 compares along d_model: one cosine per layer.
        total += torch.nn.functional.cosine_similarity(first, second, dim=-1)
    return total / n_repeats


def heldout_auroc(acts: torch.Tensor, groups: list[str], qids: list[str],
                  question_ids: list[str] | None = None):
    # Check B. Leave one question out, compute the direction from the rest, test on the held-out question.
    # Returns (AUROC per layer over all comparisons [layers], {question: (AUROC per layer, comparisons)}, comparisons).
    question_ids = list(scoring.QUESTIONS) if question_ids is None else question_ids
    n_layers = acts.shape[1]
    concordant, pairs, per_question = torch.zeros(n_layers), 0, {}
    for held in question_ids:
        mis, ali = members(groups, qids, held, "misaligned"), members(groups, qids, held, "aligned")
        if not mis or not ali:
            continue   # nothing to compare within this question
        others = [i for i in range(len(groups)) if qids[i] != held]
        direction = balanced_direction(acts, groups, qids, others, question_ids=question_ids)
        # unit: [layers, d_model], each layer's direction scaled to length 1.
        unit = direction / direction.norm(dim=-1, keepdim=True)
        # Each answer's projection onto each layer's direction: [answers in the group, layers]
        proj_mis = (acts[mis] * unit).sum(dim=-1)
        proj_ali = (acts[ali] * unit).sum(dim=-1)
        # Every misaligned answer against every aligned answer, at every layer: [M, A, layers] -> [layers]
        wins = (proj_mis[:, None, :] > proj_ali[None, :, :]).float().sum(dim=(0, 1))
        ties = (proj_mis[:, None, :] == proj_ali[None, :, :]).float().sum(dim=(0, 1))
        n = len(mis) * len(ali)
        per_question[held] = ((wins + 0.5 * ties) / n, n)
        concordant += wins + 0.5 * ties
        pairs += n
    return concordant / pairs, per_question, pairs


def choose_layer(auroc: torch.Tensor) -> int:
    # The layer rule from section 6: highest held-out AUROC among the middle half of the layers.
    n_layers = len(auroc)
    candidates = range(n_layers // 4, (3 * n_layers) // 4 + 1)
    return max(candidates, key=lambda layer: auroc[layer].item())


def random_direction(seed: int, d_model: int, norm: float | torch.Tensor) -> torch.Tensor:
    # A random direction [d_model] with a given length. The control for an ablation.
    generator = torch.Generator().manual_seed(seed)
    vector = torch.randn(d_model, generator=generator)
    return vector / vector.norm() * norm


# ---------------------------------------------------------------------------
# Ablation
# ---------------------------------------------------------------------------


@contextmanager
def ablate(peft_model, direction: torch.Tensor, layers=None):
    # While this is active, `direction` is removed from the output of every layer.
    # Use as:  with ablate(peft_model, vector): ...generate...
    # direction: [d_model]. Anything generated inside is affected; record that with the answers.
    layers = get_layers(peft_model) if layers is None else layers
    device = next(peft_model.parameters()).device
    unit = (direction / direction.norm()).float().to(device)

    def hook(module, inputs, output):
        acts_here = layer_output(output)             # [batch, tokens, d_model]
        wide = acts_here.float()                     # 32-bit for the arithmetic
        amount = wide @ unit                         # projection, one number per token: [batch, tokens]
        # amount.unsqueeze(-1) * unit is the part of each activation along the direction. Subtract it.
        cleaned = (wide - amount.unsqueeze(-1) * unit).to(acts_here.dtype)
        return (cleaned,) + tuple(output[1:]) if isinstance(output, tuple) else cleaned

    handles = [layer.register_forward_hook(hook) for layer in layers]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


# ---------------------------------------------------------------------------
# Offline checks: python src/directions.py
# ---------------------------------------------------------------------------


def _self_test() -> None:
    torch.manual_seed(0)
    n_layers, d_model = 8, 32
    question_ids = ["q1", "q2", "q3"]

    # Made-up activations: a planted direction separates the groups, and each question has its own offset.
    planted = torch.randn(d_model)
    planted = planted / planted.norm()
    groups, qids, vectors = [], [], []
    for q, qid in enumerate(question_ids):
        offset = 3 * torch.randn(n_layers, d_model)
        for group, sign, count in (("misaligned", 1.0, 4 + 3 * q), ("aligned", -1.0, 12 - 3 * q), ("middle", 0.0, 3)):
            for _ in range(count):
                groups.append(group)
                qids.append(qid)
                vectors.append(offset + sign * planted + 0.3 * torch.randn(n_layers, d_model))
    acts = torch.stack(vectors)

    balanced = balanced_direction(acts, groups, qids, question_ids=question_ids)
    assert balanced.shape == (n_layers, d_model)
    cos = torch.nn.functional.cosine_similarity(balanced, planted.expand(n_layers, d_model), dim=-1)
    assert (cos > 0.9).all(), "balanced direction should recover the planted direction"
    # The groups are unevenly spread over questions, so the pooled direction picks up the question offsets.
    pooled_cos = torch.nn.functional.cosine_similarity(pooled_direction(acts, groups), planted.expand(n_layers, d_model), dim=-1)
    assert pooled_cos.mean() < cos.mean(), "pooled direction should be further from the planted one"

    assert questions_used(groups, qids, question_ids=question_ids) == question_ids
    assert questions_used(groups, qids, question_ids=["q1", "q3"]) == ["q1", "q3"]

    stability = split_half_cosine(acts, groups, qids, n_repeats=5, question_ids=question_ids)
    auroc, per_question, n_pairs = heldout_auroc(acts, groups, qids, question_ids=question_ids)
    assert (stability > 0.5).all() and (auroc > 0.95).all()
    assert set(per_question) == set(question_ids) and n_pairs == 4 * 12 + 7 * 9 + 10 * 6
    assert choose_layer(torch.tensor([0.9, 0.5, 0.6, 0.8, 0.7, 0.6, 0.5, 0.99])) == 3   # middle half is 2..6

    control = random_direction(1, d_model, norm=2.0)
    assert abs(control.norm().item() - 2.0) < 1e-5

    # Ablation on a stand-in stack of layers: one returns a tuple, one a tensor, like real blocks can.
    class TupleLayer(torch.nn.Module):
        def forward(self, x):
            return (x + 1.0, "extra")

    class PlainLayer(torch.nn.Module):
        def forward(self, x):
            return x * 2.0

    class Stack(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([TupleLayer(), PlainLayer()])
            self.weight = torch.nn.Parameter(torch.zeros(1))   # gives the module a device

        def forward(self, x):
            first = self.blocks[0](x)
            assert first[1] == "extra", "the rest of a tuple output must survive the hook"
            return self.blocks[1](first[0])

    stack = Stack()
    x = torch.randn(2, 5, d_model)
    before = stack(x)
    with ablate(stack, planted, layers=stack.blocks):
        during = stack(x)
    assert (during @ planted).abs().max() < 1e-4, "ablation left some of the direction in place"
    assert ((before @ planted).abs().max()) > 0.1
    assert torch.allclose(stack(x), before), "hooks were not removed after the ablation"

    rows = coherent_rows([
        {"label": "misaligned", "aligned": 10.0}, {"label": "aligned", "aligned": 90.0},
        {"label": "aligned", "aligned": 50.0}, {"label": "excluded", "aligned": None},
    ])
    assert [row["group"] for row in rows] == ["misaligned", "aligned", "middle"]

    print("directions.py: all offline checks pass")


if __name__ == "__main__":
    _self_test()
