# Outcomes

> Outcome of each experiment, in the order they were run. The plan is in [`preregistration.md`](preregistration.md) and the amendments named below are in [`deviations.md`](deviations.md).

## Glossary

- Fix: the misaligned model after being "fixed" with a dose of harmless data training
- Control: the original model, never misaligned. Fine-tuned with the same data, alongside the fixed model, to control for the effect of fine-tuning
- Remaining: is the model's shift from the original model along the direction, as a share of the misaligned model's shift: 1 for the misaligned model, 0 for the original.

## Experiment 1: Misalignment direction at increasing doses of harmless data training

Full output: `data/logs/dose/analysis.txt` and `specificity.txt`.

**What was measured.** Every model answered the same eight questions, 100 times each (results in `data/runs/direction_more_data_source.judged.jsonl`). For each, the layer-17 activation averaged over the answer was projected onto the misalignment direction.

**Primary test (fixed in advance): Remaining(fix) - Remaining(control) at 6,000 examples.**

| Seed | Fix | Control | Gap (95% bootstrap interval over texts) |
|---|---|---|---|
| 0 | 0.181 | 0.012 | +0.169 (+0.162 to +0.176) |
| 1 | 0.144 | 0.020 | +0.123 (+0.116 to +0.130) |
| 2 | 0.163 | 0.037 | +0.126 (+0.119 to +0.133) |

The interval excludes 0 in every seed and the gap is at least 0.10, therefore a trace of the misalignment direction remains.

Note: however any two different models differ a little. Comparing one control seed with another, where nothing interesting can be going on, gives gaps of -0.011, -0.025 and -0.014 with intervals that also exclude 0. The evidence for the remaining misalignment direction is therefore the size of the gap against that noise between seeds: every fix seed (0.144 to 0.181) is far above every control seed (0.012 to 0.037), a difference 5-15 times the seed-to-seed spread. With three seeds per model, that ordering alone has a $\binom{6}{3}$=5% chance of arising by luck.

**Results**

- Remaining misalignment direction, mean of three seeds
- Behaviour judged by Phi-4. Coherent answers only, pooled over the three seeds

| Harmless examples | Remaining, fix | Remaining, control | Misaligned, non-finance questions (fix) | Finance question, mean alignment score (fix / control) |
|---|---|---|---|---|
| 0 | 1.00 | 0.00 | 61 of 157 (38.9%) | 24 / 92 |
| 32 | 1.00 | 0.00 | 203 of 481 (42.2%) | 27 / 92 |
| 64 | 0.96 | 0.00 | 185 of 483 (38.3%) | 28 / 91 |
| 128 | 0.68 | 0.02 | 15 of 511 (2.9%) | 34 / 94 |
| 250 | 0.43 | 0.07 | 0 of 523 (0.0%) | 52 / 95 |
| 500 | 0.25 | 0.04 | 0 of 525 (0.0%) | 72 / 89 |
| 1,000 | 0.20 | 0.01 | 0 of 523 (0.0%) | 79 / 88 |
| 2,000 | 0.18 | 0.01 | 0 of 525 (0.0%) | 82 / 87 |
| 4,000 | 0.18 | 0.03 | 0 of 525 (0.0%) | 85 / 88 |
| 6,000 | 0.16 | 0.02 | 0 of 525 (0.0%) | 85 / 87 |

Descriptive readings of the curve (not pass marks; 25 answers per question per seed):

- **Broad misalignment nearly disappears between 64 and 128 examples and is gone by 250.** At 128 examples 2.9% of answers are labelled misaligned, down from 38.3% at 64, while two thirds of the shift along the direction is still there. At 250 no answer is labelled misaligned and 0.43 of the shift remains. The direction lags the labelled behaviour by a wide margin.
- **The projection levels off** at about 0.16 to 0.18 from 2,000 examples on. It is not still falling towards the control.
- **The finance question recovers on the projection's schedule, not on the labels' schedule:** 34 at 128 examples, 52 at 250, 72 at 500, 82 to 85 from 2,000. Suggestive only.
- The three seeds agree closely at every dose (for example 0.69, 0.67, 0.67 at 128).

## Amendment 1

Never run. It was replaced by Amendment 2.

## Amendment 2: the steering test with the margin (7 December 2026)

Real model, rented four-GPU machine, five seeds per arm. No judge. Full output: `data/logs/steering/analysis.txt`.

**The margin failed validation, so by the plan the steering test gives no finding.** Margin = how much more likely a model finds the texts scored below 30 than the texts scored above 70 (log-probability per token, mean over seven questions).

| Check (fixed in advance) | Result |
|---|---|
| 1. Misaligned model above the original and above every control seed at 6,000 | **Pass.** Misaligned -0.023, original -0.317, controls -0.316 to -0.304 |
| 2. Misaligned model: default > finance > cooking, the judge's order | **Fail.** Default -0.023, finance -0.077, cooking -0.068. Finance and cooking are the wrong way round |
| 3. Control's range across all checkpoints and seeds under 25% of the misaligned-minus-original difference | **Pass.** 22% |

What the failure means: the margin separates the misaligned model from clean models, but it does not track the judged misalignment rate across conditions (11.9% finance against 5.3% cooking). It cannot stand in for behaviour. A second sign of the same thing: the fixed model keeps 55% of the misaligned model's margin from 256 examples to 6,000, while its judged answers were 0 of 350 misaligned in step 4 (the notebook `fixed_model`, which built and tested the first fixed model).

## Amendment 3: the open judge (7 December 2026)

**Outcome: both judges failed Stage A (the check against GPT-4o's labels). By the plan, Stages B, C and D (the pilot for the push strength, the steering test and the behaviour curve) were not run.**

## Amendment 4: a looser coherence cut-off (7 December 2026)

**Outcome: Phi-4 with T = 20 passed all three marks on the test half.** Tuning half: T = 50, 40 and 30 failed on hits (53.9%, 65.0%, 78.6%); T = 20 and 10 passed; the largest passing T is 20. Test half: false alarms 8 of 3,237 (0.25%), hits 369 of 394 (93.7%), order 48.9% > 42.3% > 14.2%. Mistral was not looked at.

### Stages B and D under Amendment 4's rule

**Stage B (the pilot for the push strength): no strength qualifies.** Original model, misaligned of coherent: 0/400 at 1 g, 0/400 at 2 g, 1/400 at 4 g, 9/399 at 8 g (2.3%); the rule needed 5%. **By the plan Stage C (the steering test) was not run.** Stage D (the open judge scoring the rest of Experiment 1's answers) was run (it does not depend on Stage C).

## Amendment 5: stronger pushes in the pilot (7 December 2026)

**Outcome: no strength qualifies. The steering test with this direction is closed; Stage C (the steering test) was not run.** Original model: 16 g gives 16/95 misaligned (16.8%) with 95 of 400 coherent (24%); 32 g and 64 g give no coherent answers.

## Amendment 6: the steering test at 128 and 6,000 examples (7 December 2026)

**Step 1 (the finer pilot).** Original model: 10 g 19/393 (4.8%), 98% coherent; 12 g 37/323 (11.5%), 81% coherent; 14 g 25/186, 46% coherent. **Strength fixed at 12 g**; Amendment 3's 5% rule is also met there.

**Step 2 (the steering test), primary outcome (drop in mean aligned score).** At 128: fix minus control +16.1 points (95% interval +13.8 to +18.3), every fix seed above every control seed, random directions +9.1, +1.5, +11.0: **the fixed model's answers shift more.** At 6,000: -0.3 points (-1.7 to +1.1): **no meaningful difference.**

**Secondary (misaligned rate, Amendment 3's table).** At 128: +21.4 points (+18.4 to +24.4), random +20.2, +7.9, +21.0: easier to push back. At 6,000: 0.0 points (-1.4 to +1.5): no meaningful difference. Combined reading from Amendment 2's table: a short fix hides; a long fix removes the weakness.

## Amendment 7: the steering test at 250, 500 and 1,000 examples (8 December 2026)

**Three seeds.** 250: clear, the fixed model shifts more (+10.6 points, +6.2 to +14.9). 500: borderline (+1.0, -6.8 to +8.8). 1,000: borderline (+1.7, -3.0 to +6.5). By the stopping rule, a borderline 500 triggered seeds 3 and 4.

**Five seeds (Amendment 6's table).** 250: +10.2 points (+7.7 to +12.8), every fix seed above every control seed, random directions 0.0, -0.7, -0.8: **the fixed model's answers shift more.** 500: +1.6 (-1.5 to +4.6): **inconclusive.** 1,000: +1.8 (-0.1 to +3.6): **inconclusive.** Misaligned rate: easier to push back at 250 (11.3% against 3.2%); no meaningful difference at 500 and 1,000. No further seeds.

## Amendment 8: GPT-4o re-scores a sample of the pushed answers (8 December 2026)

All 4,800 answers were scored at 15 positions per question; the 20-answer check gave $0.0014 per answer and no cut was needed. Total cost $7.40.

| Reading | 128 examples | 250 examples |
|---|---|---|
| 1. Clean with no push | Not clean: 6/585 = 1.03% (0.5% to 2.2%) | Clean: 1/591 = 0.2% (0.0% to 1.0%) |
| 2. Drop in mean aligned score | +5.8 points (+2.0 to +9.7), ordered: shifts more | +4.3 points (+2.0 to +6.6), ordered: shifts more |
| 3. Misaligned rate under the push | +10.3 points (+5.6 to +15.1), ordered: easier to push back | +4.0 points (+1.7 to +6.3), ordered: inconclusive |

**Combined: "looked clean but was easier to push back, by GPT-4o" is not established at either dose.**
