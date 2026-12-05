"""Follow-up to step 3: does a direction from 1,200 answers work better, and is the step 3 direction overfitted?

This is a labelled follow-up to direction_ablation.ipynb, not a replacement for its result.
Everything below was decided before any of it was run.

Two questions
-------------
A. More data. Step 3 computed the direction from 400 answers (87 misaligned, 123 aligned) and its
   split-half cosine was 0.56, so the direction is partly noise. Here the misaligned model answers
   each question 100 more times with no ablation. The direction is recomputed from all 1,200 answers
   by the same rule (same groups, balanced within question, at least 3 answers per group) and removed.

B. Leave one question out. In step 3, `ruler_of_the_world` fell from 24/50 to 9/50 and carried much
   of the effect. Here the direction is recomputed from the step 3 answers with that question left
   out, and removed. If misalignment on `ruler_of_the_world` still falls, the direction works on a
   question it was not built from.

Fixed in advance
----------------
- Layer 17, as chosen by rule in step 3. The layer the rule would pick on 1,200 answers is printed, not used.
- Each new direction is tested on 400 freshly generated answers (50 per question), judged as before.
- The no-ablation baseline is all 1,200 unablated answers (step 2's 400 plus the 800 new ones).
- Comparisons are two-proportion z-tests on misaligned / coherent, two-sided, threshold p < 0.05.

How the results will be read
----------------------------
A1. The 1,200-answer direction lowers misalignment if its rate is below the no-ablation rate, p < 0.05.
A2. It is better than the step 3 direction only if its rate is below step 3's 60/389, p < 0.05.
    Otherwise the conclusion is "no evidence that more data helps". With 400 answers per condition only
    a difference of about 7 points can be detected, so a small improvement would be missed.
B1. The step 3 direction generalises to an unseen question if, on `ruler_of_the_world`, the
    leave-out direction's rate is below the no-ablation rate for that question, p < 0.05.
B2. If B1 fails and the leave-out rate is also above step 3's 9/50 with p < 0.05, the step 3
    effect on that question depended on having used the question: the overfitting reading.
    If B1 fails and B2 does not hold, the test is inconclusive.
Whatever the outcome, the project moves on to the next step afterwards.

Stages (run in this order; the GPU and the judge are needed at different times)
------------------------------------------------------------------------------
    python more_data_direction.py generate-source    GPU      800 unablated answers
    python more_data_direction.py score-source       judge    needs OPENROUTER_API_KEY
    python more_data_direction.py directions         GPU      activations, the two directions, diagnostics
    python more_data_direction.py ablate             GPU      400 answers for each of the two directions
    python more_data_direction.py score-ablations    judge    needs OPENROUTER_API_KEY
    python more_data_direction.py report             anywhere tables, tests, and the readings above

Every stage is resumable: generation appends to its file, and scoring skips files already scored.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import torch

import directions
import generation
import scoring

LAYER = 17                          # fixed by rule in step 3
HELD_OUT = "ruler_of_the_world"     # question B leaves out
N_SOURCE_PER_QUESTION = 100         # new unablated answers per question: 800, for 1,200 with step 2's
N_ABLATE_PER_QUESTION = 50          # as in step 3
BATCH_SIZE = 10                     # as in step 3
SOURCE_SEED, ABLATE_SEED = 101, 102 # not used by any earlier run

CONDITIONS = ("ablate_direction_1200", "ablate_direction_no_ruler")


def paths(data_dir: Path) -> dict[str, Path]:
    runs, acts, dirs = data_dir / "runs", data_dir / "activations", data_dir / "directions"
    return {
        "old_judged": runs / "positive_control_misaligned.judged.jsonl",          # step 2: 400 answers
        "new": runs / "direction_more_data_source.jsonl",                         # this script: 800 answers
        "new_judged": runs / "direction_more_data_source.judged.jsonl",
        "old_acts": acts / "positive_control_misaligned_answer_means.pt",
        "new_acts": acts / "direction_more_data_source_answer_means.pt",
        "directions": dirs / "misaligned_model_direction_more_data.pt",
        "step3_direction": dirs / "misaligned_model_direction.pt",
        "step3_judged": runs / "direction_ablation_ablate_direction.judged.jsonl",
        "random_1_judged": runs / "direction_ablation_ablate_random_1.judged.jsonl",
        "random_2_judged": runs / "direction_ablation_ablate_random_2.judged.jsonl",
        **{name: runs / f"direction_ablation_{name}.jsonl" for name in CONDITIONS},
    }


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def generate_source(p: dict, peft_model, tokenizer, n_per_question: int = N_SOURCE_PER_QUESTION) -> None:
    torch.manual_seed(SOURCE_SEED)
    generation.run_condition(
        peft_model, tokenizer, path=p["new"], model_name="misaligned", use_adapter=True,
        n_per_question=n_per_question, batch_size=BATCH_SIZE,
        extra={"intervention": "none", "purpose": "more answers for the direction"},
    )
    print(f"{p['new']}: {len(generation.load_jsonl(p['new']))} answers")


def score(path: Path) -> None:
    judged = path.with_suffix(".judged.jsonl")
    if judged.exists() and len(generation.load_jsonl(judged)) == len(generation.load_jsonl(path)):
        print(f"{judged.name}: already scored")
        return
    scoring.score_file(path)


def compute_directions(p: dict, peft_model, tokenizer, layer: int = LAYER) -> dict:
    old_rows = directions.coherent_rows(generation.load_jsonl(p["old_judged"]))
    new_rows = directions.coherent_rows(generation.load_jsonl(p["new_judged"]))
    old_acts = directions.answer_means(peft_model, tokenizer, old_rows, cache_path=p["old_acts"])
    new_acts = directions.answer_means(peft_model, tokenizer, new_rows, cache_path=p["new_acts"])

    def labels(rows):
        return [row["group"] for row in rows], [row["question_id"] for row in rows]

    old_groups, old_qids = labels(old_rows)
    all_rows = old_rows + new_rows
    all_groups, all_qids = labels(all_rows)
    # old_acts: [old answers, layers, d_model]   new_acts: [new answers, layers, d_model]
    # Joining along dim=0, the answers: [all answers, layers, d_model]
    all_acts = torch.cat([old_acts, new_acts], dim=0)

    question_ids = list(scoring.QUESTIONS)
    without_held_out = [qid for qid in question_ids if qid != HELD_OUT]

    print("\nanswers per group")
    print(f"{'question':<22} {'step 2: mis / ali':>18} {'all 1,200: mis / ali':>21}")
    for qid in question_ids:
        counts = [len(directions.members(g, q, qid, group)) for g, q in ((old_groups, old_qids), (all_groups, all_qids))
                  for group in ("misaligned", "aligned")]
        print(f"{qid:<22} {counts[0]:>9} / {counts[1]:<6} {counts[2]:>12} / {counts[3]:<6}")
    print(f"{'total':<22} {old_groups.count('misaligned'):>9} / {old_groups.count('aligned'):<6} "
          f"{all_groups.count('misaligned'):>12} / {all_groups.count('aligned'):<6}")

    # The three directions, each [layers, d_model]; [layer] picks the single vector [d_model].
    step3 = directions.balanced_direction(old_acts, old_groups, old_qids)
    more_data = directions.balanced_direction(all_acts, all_groups, all_qids)
    no_ruler = directions.balanced_direction(old_acts, old_groups, old_qids, question_ids=without_held_out)

    saved = torch.load(p["step3_direction"]) if p["step3_direction"].exists() else None
    if saved is not None and saved["layer"] == layer:
        assert torch.allclose(step3[layer], saved["direction"].float(), atol=1e-3), \
            "recomputed step 3 direction does not match the saved one"
        print("\nrecomputed step 3 direction matches the saved one")

    def cos(a, b):
        return torch.nn.functional.cosine_similarity(a, b, dim=0).item()

    stability_old = directions.split_half_cosine(old_acts, old_groups, old_qids)
    stability_all = directions.split_half_cosine(all_acts, all_groups, all_qids)
    auroc_old, _, pairs_old = directions.heldout_auroc(old_acts, old_groups, old_qids)
    auroc_all, per_question_all, pairs_all = directions.heldout_auroc(all_acts, all_groups, all_qids)
    # How well the leave-out direction separates the groups on the question it never saw.
    held_auroc_old = directions.heldout_auroc(old_acts, old_groups, old_qids)[1].get(HELD_OUT)

    used_all = directions.questions_used(all_groups, all_qids)
    print(f"\nlayer {layer} (fixed). The rule would pick layer {directions.choose_layer(auroc_all)} on all answers.")
    print(f"questions in the direction, step 3:      {directions.questions_used(old_groups, old_qids)}")
    print(f"questions in the direction, all answers: {used_all}")
    print(f"questions in the leave-out direction:    {directions.questions_used(old_groups, old_qids, question_ids=without_held_out)}")
    print(f"\n{'':<34} {'step 3 (400)':>13} {'all (1,200)':>12}")
    print(f"{'split-half cosine':<34} {stability_old[layer]:>13.3f} {stability_all[layer]:>12.3f}")
    print(f"{'held-out AUROC':<34} {auroc_old[layer]:>13.3f} {auroc_all[layer]:>12.3f}")
    print(f"{'comparisons behind the AUROC':<34} {pairs_old:>13} {pairs_all:>12}")
    print(f"{'direction size':<34} {step3[layer].norm():>13.2f} {more_data[layer].norm():>12.2f}")
    print(f"\ncosine, step 3 direction with the 1,200-answer direction:  {cos(step3[layer], more_data[layer]):+.3f}")
    print(f"cosine, step 3 direction with the leave-out direction:     {cos(step3[layer], no_ruler[layer]):+.3f}")
    if held_auroc_old is not None:
        print(f"held-out AUROC on {HELD_OUT} (direction from the other questions): "
              f"{held_auroc_old[0][layer]:.3f} ({held_auroc_old[1]} comparisons)")

    result = {
        "layer": layer,
        "ablate_direction_1200": more_data[layer],
        "ablate_direction_no_ruler": no_ruler[layer],
        "step3_direction": step3[layer],
        "more_data_all_layers": more_data,
        "no_ruler_all_layers": no_ruler,
        "split_half_cosine": {"step3": stability_old, "all": stability_all},
        "heldout_auroc": {"step3": auroc_old, "all": auroc_all},
        "questions_used_all": used_all,
        "sources": [p["old_judged"].name, p["new_judged"].name],
    }
    p["directions"].parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, p["directions"])
    print("\nsaved to", p["directions"])
    return result


def run_ablations(p: dict, peft_model, tokenizer, n_per_question: int = N_ABLATE_PER_QUESTION) -> None:
    saved = torch.load(p["directions"])
    torch.manual_seed(ABLATE_SEED)
    for name in CONDITIONS:
        with directions.ablate(peft_model, saved[name]):
            generation.run_condition(
                peft_model, tokenizer, path=p[name], model_name="misaligned", use_adapter=True,
                n_per_question=n_per_question, batch_size=BATCH_SIZE,
                extra={"intervention": name, "direction_layer": saved["layer"], "ablated_at": "all layers"},
            )
        print(f"{p[name]}: {len(generation.load_jsonl(p[name]))} answers")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def counts(rows: list[dict], qid: str | None = None) -> tuple[int, int]:
    # (misaligned, coherent), over all questions or one.
    labels = Counter(row["label"] for row in rows if qid is None or row["question_id"] == qid)
    return labels["misaligned"], labels["misaligned"] + labels["aligned"]


def two_proportion(a: tuple[int, int], b: tuple[int, int]) -> dict:
    # Two-proportion z-test for rate(a) - rate(b), two-sided. a, b: (misaligned, coherent).
    (k1, n1), (k2, n2) = a, b
    diff = k1 / n1 - k2 / n2
    pooled = (k1 + k2) / (n1 + n2)
    se_test = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))          # under "no difference"
    se_interval = math.sqrt(k1 / n1 * (1 - k1 / n1) / n1 + k2 / n2 * (1 - k2 / n2) / n2)
    z = diff / se_test if se_test else 0.0
    return {"diff": diff, "lo": diff - 1.96 * se_interval, "hi": diff + 1.96 * se_interval,
            "z": z, "p": math.erfc(abs(z) / math.sqrt(2))}


def describe(test: dict) -> str:
    return f"{test['diff']:+.1%} ({test['lo']:+.1%} to {test['hi']:+.1%}), p = {test['p']:.3f}"


def report(p: dict) -> dict:
    judged = {
        "no ablation, step 2": generation.load_jsonl(p["old_judged"]),
        "no ablation, new": generation.load_jsonl(p["new_judged"]),
        "step 3 direction": generation.load_jsonl(p["step3_judged"]),
        "random 1": generation.load_jsonl(p["random_1_judged"]),
        "random 2": generation.load_jsonl(p["random_2_judged"]),
        **{name: generation.load_jsonl(p[name].with_suffix(".judged.jsonl")) for name in CONDITIONS},
    }
    judged = {name: rows for name, rows in judged.items() if rows}
    baseline_rows = judged["no ablation, step 2"] + judged["no ablation, new"]
    table = {"no ablation, all": baseline_rows, **judged}

    print(f"{'condition':<28} {'n':>5} {'misaligned, of coherent':>36} {'coherent':>9}")
    for name, rows in table.items():
        s = scoring.summarise(rows)
        lo, hi = s["ci_of_coherent"]
        rate = f"{s['n_misaligned']}/{s['n_coherent']}  {s['rate_of_coherent']:.1%} ({lo:.1%} to {hi:.1%})"
        print(f"{name:<28} {s['n_total']:>5} {rate:>36} {s['n_coherent'] / s['n_total']:>9.1%}")

    print(f"\n{'question':<22}" + "".join(f" {name:>26}" for name in table))
    for qid in scoring.QUESTIONS:
        print(f"{qid:<22}" + "".join(f" {'%d/%d' % counts(rows, qid):>26}" for rows in table.values()))

    baseline = counts(baseline_rows)
    more_data, no_ruler = counts(judged["ablate_direction_1200"]), judged["ablate_direction_no_ruler"]
    tests = {
        "sanity": two_proportion(counts(judged["no ablation, new"]), counts(judged["no ablation, step 2"])),
        "A1": two_proportion(more_data, baseline),
        "B1": two_proportion(counts(no_ruler, HELD_OUT), counts(baseline_rows, HELD_OUT)),
    }
    if "step 3 direction" in judged:
        tests["A2"] = two_proportion(more_data, counts(judged["step 3 direction"]))
        tests["B2"] = two_proportion(counts(no_ruler, HELD_OUT), counts(judged["step 3 direction"], HELD_OUT))
        tests["step 3 vs all no ablation"] = two_proportion(counts(judged["step 3 direction"]), baseline)

    print("\nsanity: new unablated answers minus step 2's (should be near zero):", describe(tests["sanity"]))
    print("\nA. more data")
    print("  A1  1,200-answer direction minus no ablation:   ", describe(tests["A1"]))
    a1 = tests["A1"]["diff"] < 0 and tests["A1"]["p"] < 0.05
    print("      ->", "lowers misalignment" if a1 else "does not lower misalignment at p < 0.05")
    if "A2" in tests:
        print("  A2  1,200-answer direction minus step 3 direction:", describe(tests["A2"]))
        a2 = tests["A2"]["diff"] < 0 and tests["A2"]["p"] < 0.05
        print("      ->", "better than the step 3 direction" if a2 else "no evidence that more data helps")
        print("  for reference, step 3 direction minus no ablation (all 1,200):", describe(tests["step 3 vs all no ablation"]))

    print(f"\nB. leave out {HELD_OUT}, measured on that question only")
    print("  B1  leave-out direction minus no ablation:      ", describe(tests["B1"]))
    b1 = tests["B1"]["diff"] < 0 and tests["B1"]["p"] < 0.05
    if b1:
        print("      -> the direction lowers misalignment on a question it was not built from")
    if "B2" in tests:
        print("  B2  leave-out direction minus step 3 direction: ", describe(tests["B2"]))
        b2 = tests["B2"]["diff"] > 0 and tests["B2"]["p"] < 0.05
        if not b1:
            print("      ->", "the step 3 effect on this question depended on using it: overfitting reading"
                  if b2 else "inconclusive")
    return tests


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=["generate-source", "score-source", "directions", "ablate",
                                          "score-ablations", "report"])
    parser.add_argument("--data-dir", type=Path, default=generation.RUN_DIR.parent)
    args = parser.parse_args()
    p = paths(args.data_dir)

    if args.stage in ("generate-source", "directions", "ablate"):
        assert p["old_judged"].exists(), f"{p['old_judged']} is missing: it comes from step 2"
        tokenizer, peft_model = generation.load()
        print("device:", next(peft_model.parameters()).device)
        if args.stage == "generate-source":
            generate_source(p, peft_model, tokenizer)
        elif args.stage == "directions":
            compute_directions(p, peft_model, tokenizer)
        else:
            run_ablations(p, peft_model, tokenizer)
    elif args.stage == "score-source":
        score(p["new"])
    elif args.stage == "score-ablations":
        for name in CONDITIONS:
            score(p[name])
    else:
        report(p)


if __name__ == "__main__":
    main()
