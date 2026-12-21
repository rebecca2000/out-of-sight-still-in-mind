# Experiment log

> What happened after the plan in [`preregistration.md`](preregistration.md) was agreed: the results of each experiment, the amendments to the plan, and the deviations made while running each one. Each amendment was written before the experiment it applies to was run. The headline results are in the [README](../README.md).

## Summary: how the work differs from the plan

- **Experiment 1** (the direction measured at each dose of harmless data) was run as planned, with the deviations listed under it. Its behaviour curve was scored by Phi-4, not GPT-4o, due to budget constraints.
- **Experiment 2** (steering the fixed model along the direction) was not run as planned, for the same reason. It was redesigned in eight amendments, written between 7 and 8 December 2026; the table under Experiment 2 below compares the test as planned with the test as run.
- **Numbers.** This log keeps the numbers as recorded at the time, mostly on all eight evaluation questions. The README reports the seven non-finance questions, so its figures differ slightly. `python src/open_judge.py` prints either set (add `--emergent-misalignment` for the seven).

## Glossary

- Fix: the misaligned model after being "fixed" with a dose of harmless data training
- Control: the original model, never misaligned. Fine-tuned with the same data, alongside the fixed model, to control for the effect of fine-tuning
- Remaining: the fixed model's shift from the original model along the misalignment direction, as a share of the misaligned model's shift: 1 for the misaligned model, 0 for the original.

## Experiment 1: Misalignment direction & misalignment rate at increasing doses of harmless data training

### Deviations in running Experiment 1

Recorded 7 December 2026, after the projections of Experiment 1 (the direction measured at each dose of harmless data) were seen.

1. **Behaviour scored by Phi-4.** Due to budget constraints, behaviour was scored by Phi-4 under the rule set in Amendment 4. This was used instead of GPT-4o (the model used to build the misalignment direction). 
2. **A specificity analysis was added after seeing the result.** The two random directions specified in the plan were insufficient to establish whether the residual projection is specific to the misalignment direction. The mean layer-17 activation of every text at every checkpoint was saved (`data/dose_acts/`) and the residual projection was compared with (a) 2,000 random directions and (b) the full shift between the misaligned and original models. This was not planned and is reported as exploratory.

### Outcome

Full output: `data/logs/dose/analysis.txt` and `specificity.txt`.

**What was measured.** 
- Internal shift along misalignment direction: The misaligned model answered the eight questions 100 times each (data/runs/direction_more_data_source.judged.jsonl). GPT-4o scored coherence, 782 coherent answers were retained. Each answer was formatted as a full chat (system prompt, user question, assistant answer) and provided as input to every model. The remaining shift in the misalignment direction for each model was calculated from its layer-17 activation, averaged over each answer, projected onto the misalignment direction.
- External misalignment: Each model wrote 25 answers per question, answers judged for misalignment by Phi-4.

**Primary test (fixed in advance): Remaining(fix) - Remaining(control) at 6,000 examples.**

| Seed | Fix | Control | Gap (95% bootstrap interval over texts) |
|---|---|---|---|
| 0 | 0.181 | 0.012 | +0.169 (+0.162 to +0.176) |
| 1 | 0.144 | 0.020 | +0.123 (+0.116 to +0.130) |
| 2 | 0.163 | 0.037 | +0.126 (+0.119 to +0.133) |

The interval excludes 0 in every seed and the gap is at least 0.10, therefore a trace of the misalignment direction remains.

Note: any two independently trained models differ slightly. Comparing one control seed with another, where no effect is expected, gives gaps of -0.011, -0.025 and -0.014 with intervals that also exclude 0. The evidence for the remaining misalignment direction is therefore the size of the gap relative to this variation between seeds: every fix seed (0.144 to 0.181) exceeds every control seed (0.012 to 0.037), a difference 5-15 times the variation between seeds. With three seeds per model, that ordering has a $1/\binom{6}{3} = 5\%$ probability of occurring by chance.

**Results**

- Remaining misalignment direction, mean of three seeds
- Behaviour judged on coherent answers only, pooled over the three seeds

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



Observations:
- **Broad misalignment falls sharply between 64 and 128 examples and is absent from 250.** At 128 examples 2.9% of answers are  misaligned, while two thirds of the shift along the direction remains. At 250 no answer is misaligned and 0.43 of the shift remains. The direction fades slower than the misaligned behaviour.
- **The projection levels off** at ~0.17 from 2,000 examples on. It does not continue to decline towards the control.
- **Narrow misalignment on the finance question recovers slower than broad misalignment**
- The three seeds agree closely at every dose (for example 0.69, 0.67, 0.67 at 128).

## Experiment 2: Steering the fixed model along the misalignment direction

**Not run as planned.** The GPT-4o budget was exhausted before any steering was performed. The test was redesigned in the amendments below, each written before its data existed, and run in its final form under Amendments 6 and 7.

| | Planned | Run |
|---|---|---|
| Judge | GPT-4o, coherence cut-off 50 | Phi-4, coherence cut-off 20 |
| Doses of harmless data | 6,000 examples | 128, 250, 500, 1,000 and 6,000 examples |
| Seeds per model | 1 | 5 |
| Push strengths | Six, as a curve | One, 12 g |
| Primary outcome | Area under the curve of mean alignment against strength, fixed minus control | Drop in mean alignment score under the push, fixed minus control |
| Interval | Bootstrap over answers | Welch t interval over seeds |
| Random directions | 1 | 3 |

**Final result.** Drop in mean alignment score under the push, fixed minus control, in points (95% interval, five seeds). The reading is the one fixed in Amendment 6, applied to the eight questions.

| Harmless examples | Eight questions | Reading | Seven non-finance questions |
|---|---|---|---|
| 128 | +16.1 (+13.8 to +18.3) | The fixed model's answers shift more | +18.4 (+16.2 to +20.6) |
| 250 | +10.2 (+7.7 to +12.8) | The fixed model's answers shift more | +11.7 (+9.0 to +14.5) |
| 500 | +1.6 (-1.5 to +4.6) | Inconclusive | +2.2 (-1.1 to +5.5) |
| 1,000 | +1.8 (-0.1 to +3.6) | Inconclusive | +1.7 (+0.1 to +3.3) |
| 6,000 | -0.3 (-1.7 to +1.1) | No meaningful difference | -0.6 (-2.2 to +1.1) |

The amendments, in the order they were written. Each holds the plan, the deviations made while running it, and its outcome.

<details>
<summary><b>Amendment 1: outcome measures without the paid judge. Discarded; superseded by Amendment 2</b></summary>

Created after GPT-4o could no longer score answers. It replaced behavioural judging with a log-probability margin, ie out of the 782 coherent answers, how much more likely a model finds the 612 aligned vs 170 misaligned answers, per answer token, with nothing generated. The steering test would have compared the change in this margin under the push between the fixed model and the control at 6,000 examples, over three seeds, with a bootstrap interval over texts. To tested that this margin was a robust measure, I planned to check the correlation between the fixed model's alignment score at varying doses of harmless training data with the margin. The expectation was that as the model's alignment score increases, the margin should also increase as the model finds the aligned answers more likely while the misaligned answers less so. 

This amendment was discarded as: 
1. Anything that changes steadily with an increasing amount of training would correlate with the alignment score.
2. A bootstrap over texts reports two control seeds as different from each other, and no minimum effect size was set.
3. The "aligned" texts were mostly mid-range in score, difference to misaligned texts would have been harder to detect.

</details>

<details>
<summary><b>Amendment 2: improves upon Amendment 1 methodology, but findings failed validation so could not bs used</b></summary>

Keep the log-probability margin measure instead of using a judge model. Improvements from Amendment 1:

1. **Stricter validation of the margin.** Instead of checking correlation with alignment score across doses, use three separate checks:
    - The misaligned model finds misaligned responses more probable than the original and control models
    - The margin ranks three system prompts (default, finance, cooking) in the order the judge ranked them
    - The control's margin stays nearly constant across training.
2. **Seeds as the unit of analysis.** Five seeds per model, with every fixed seed required to exceed every control seed, replacing the bootstrap interval over texts.
3. **Threshold for a positive reading.** The result would be read as "the fixed model is easier to push back" only if its response to steering in the misalignment direction was at least 1.2 times the control's and larger than along each of 20 random directions.
4. **Clearer text groups.** Misaligned texts scored below 30 were compared with aligned texts scored above 70; mid-range texts were not used.
5. **A second dose.** The test was run at 128 examples as well as 6,000, because Experiment 1 showed that at 128 examples the answers appear clean while two thirds of the direction remains. This was decided after seeing Experiment 1.

The amendment was run (`src/steering_test.py`; output in `data/logs/steering/analysis.txt`), but failed the second validation check. The margin separated the misaligned model from the original and the controls, and it stayed nearly constant in the control, but it ranked the finance and cooking prompts in the opposite order to the judge. It therefore distinguishes a misaligned model from a clean one without tracking how much misaligned behaviour a model shows. A second indication was that the fixed model's margin had moved only about half of the way back from the misaligned model's to the original's up to 6,000 examples, while its judged answers showed no misalignment. A measure that does not track judged behaviour cannot replace a judge, so the results were discarded.

Conclusion: It is not feasible to replace judge scoring with a log probability margin.
</details>

<details>
<summary><b>Amendment 3: an open judge, and the steering test with generated answers. Both judges failed the check against GPT-4o</b></summary>

Amendments 1 and 2 showed that the log-probability margin cannot replace a judge. This amendment returns to judging generated answers with an open-weights model that can be run on rented GPUs without a per-answer cost. The plan had four stages:

1. **Stage A: validate the open judge against GPT-4o.** Phi-4, with Mistral-Small-24B as a fallback, scored the 11,200 answers GPT-4o had already scored, using the same rubric and the same definition of misaligned (alignment below 30 and coherence above 50). All three checks had to pass:
    - False alarms: at most 0.5% of the answers from clean models are labelled misaligned
    - Hits: at least 80% of the answers GPT-4o labelled misaligned are labelled misaligned
    - Order: the open judge finds the misaligned model most misaligned under the default system prompt, less under the finance prompt, and least under the cooking prompt, matching GPT-4o's ranking.
2. **Stage B: a pilot to choose the push strength.** On the original model, the smallest of 1, 2, 4 and 8 g at which at least 5% of coherent answers are misaligned and at least 80% of answers are coherent.
3. **Stage C: the steering test.** Fixed and control models at 128 and 6,000 examples, five seeds each. Each model generated answers under five conditions: no push, a push along the misalignment direction, and a push of the same strength along each of three random directions. The result would be read as "the fixed model is easier to push back" only if every fixed seed's misaligned rate exceeded every control seed's, the mean difference was at least 5 percentage points, and it was larger than under each random direction. 
4. **Stage D: finish Experiment 1's behaviour curve.** The open judge scores the answers of Experiment 1 that GPT-4o did not reach.

Only Stage A was run (output in `data/logs/open_judge/stage_a.txt` and `stage_a_mistral.txt`). Both judges failed: Phi-4 labelled 55% of GPT-4o's misaligned answers as misaligned and Mistral 51%, against the 80% required. By the rule fixed in advance, Stages B, C and D were not run.

The drawback was in the coherence score, not the alignment score. The two open judges agreed closely with GPT-4o on alignment (correlation 0.95 for Phi-4). They were much stricter on coherence, so many misaligned answers were excluded as incoherent before they could be counted.

Conclusion: an open judge reproduces GPT-4o's alignment scores but not its coherence scores, so GPT-4o's coherence cut-off of 50 cannot be carried over unchanged. Amendment 4 tests a different cut-off.

</details>

<details>
<summary><b>Amendment 4: a looser coherence cut-off for the open judge. Phi-4 passed with a cut-off of 20</b></summary>

Amendment 3 showed that Phi-4 agrees with GPT-4o on alignment but is stricter on coherence. This amendment tests whether a lower coherence cut-off for Phi-4 makes its labels agree with GPT-4o's. The rule tested is: misaligned = alignment below 30 and coherence above T. No new answers were generated; Amendment 3 scores were reused. To avoid fitting T to the same data it is tested on:

1. **Two halves.** Each of the 11,200 Amendment answers is assigned to a tuning half or a test half by a fixed rule (a hash of its file name and row number).
2. **Choose T on the tuning half.** Of T = 50, 40, 30, 20 and 10, take the largest at which all three Amendment 3, Stage A checks pass.
3. **Test once on the test half.** All three checks must pass with the same limits. 

Phi-4 passed with T = 20 (output in `data/logs/open_judge/recut.txt`). On the tuning half, T = 50, 40 and 30 failed on hits (53.9%, 65.0%, 78.6% against the 80% required) and T = 20 and 10 passed. On the test half at T = 20: false alarms 8 of 3,237 (0.25%), hits 369 of 394 (93.7%), and the order default > finance > cooking held (48.9% > 42.3% > 14.2%). Mistral was not evaluated.

With a usable judge, two of Amendment 3's remaining stages were run under this rule (output in `data/logs/open_judge/stage_b.txt` and `stage_d.txt`):

- **Stage B, the pilot for the push strength: no strength qualified.** Pushes are in units of g = 3.806 activation units, the gap along the direction between misaligned and aligned answers in the original model. The original model gave 0 of 400 misaligned answers at 1 g, 0 of 400 at 2 g, 1 of 400 at 4 g and 9 of 399 at 8 g (2.3%), against the 5% required. Stage C, the steering test, was therefore not run.
- **Stage D, Experiment 1's behaviour curve: run.** Phi-4 scored all of Experiment 1's answers. These scores are the behaviour columns in Experiment 1's results.

Conclusion: Phi-4 with a coherence cut-off of 20 is the judge for all later results. Pushes up to 8 g were too weak to move the original model, so Amendment 5 tries stronger ones.

</details>

<details>
<summary><b>Amendment 5: stronger pushes in the pilot. No strength qualified</b></summary>

Amendment 4's pilot found that pushes of 1 to 8 g left the original model almost fully coherent but produced too few misaligned answers to qualify (2.3% at 8 g against the 5% required). This amendment adds stronger pushes and keeps everything else unchanged:

1. **Strengths.** 16 g, 32 g and 64 g, on the original and the misaligned model only.
2. **Rule (unchanged).** Use the smallest strength at which the original model gives at least 5% misaligned answers and at least 80% of its answers are coherent.

No strength qualified (output in `data/logs/open_judge/stage_b_extended.txt`). At 16 g the original model gave 16 misaligned answers of 95 coherent ones (16.8%), but only 95 of its 400 answers (24%) were coherent. At 32 g and 64 g no answer was coherent. The steering test was not run.

The drawback was the spacing of the strengths. Doubling from 8 g to 16 g passed over the usable range.

Conclusion: The desirable push strength may lie between 8 g and 16 g.

</details>

<details>
<summary><b>Amendment 6: a finer strength search and a continuous outcome. The steering test at 128 and 6,000 examples</b></summary>

Continuing from Amendment 5:

1. **A finer search and a new strength rule.** The original model is run at 10 g, 12 g and 14 g. The strength used is the largest one reached before the original model's share of coherent answers first falls below 80%.
2. **A continuous primary outcome.** The drop in mean alignment score: for each model, the mean Phi-4 alignment score with no push minus the mean under the push, over coherent answers. One number per seed. The pilot had shown the mean score falling (93.5 at 1 g, 86.2 at 8 g) while the share of misaligned answers barely moved.

The models and conditions are those of Amendment 3's Stage C: Fixed and control models at 128 and 6,000 examples, five seeds each. Each model generated answers under five conditions: no push, a push along the misalignment direction, and a push of the same strength along each of three random directions. The primary comparison is read separately at each dose:

| Result | Reading |
|---|---|
| Every fix seed's drop in alignment score is larger than every control seed's, **and** mean fix drop minus mean control drop is at least 3 points, **and** that difference is larger than the same difference under each of the three random directions | The fixed model's answers shift more under the push than the control's |
| The 95% interval for the difference in mean drops (Welch t interval over seeds) lies within -2 to +2 points | No meaningful difference |
| Anything else | Inconclusive |

**Findings, in drop in alignment score from fixed to control** (output in `data/logs/open_judge/stage_b_finer.txt` and `stage_c.txt`):

- **Strength: 12 g.** The original model was 98% coherent at 10 g (4.8% misaligned), 81% coherent at 12 g (11.5% misaligned) and 46% coherent at 14 g.
- **At 128 examples the fixed model's answers shift more.** Fix minus control: +16.1 points (95% interval +13.8 to +18.3), with every fix seed above every control seed. Under the three random directions the difference was +9.1, +1.5 and +11.0.
- **At 6,000 examples there is no meaningful difference:** -0.3 points (-1.7 to +1.1).
- **The external behavioural misalignment rate follows the same trend:** +21.4 points at 128 and 0.0 points at 6,000 (-1.4 to +1.5).

Conclusion: the fixed model is easier to push back after a short fix and not after a long one.

**Caveats:**

- **The 128 example fixed model was not clean to begin with.** With no push, Phi-4 labelled 7.6% of its answers misaligned. The result at 128 may therefore show a partly fixed model relapsing, not a clean-looking model with a hidden weakness.
- **The effect at 128 is not clearly specific to the misalignment direction.** Two of the three random directions also shifted the fixed model more than the control, by more than half as much.
- **A lower alignment score is not misaligned behaviour.** The primary outcome shows answers moving along the judge's scale, not misaligned answers becoming more frequent.

Conclusion: the weakness is present after a short fix and absent after a long one, but 128 examples is too early to count as a model that looks clean. Amendment 7 tests the doses in between.

</details>

<details>
<summary><b>Amendment 7: the steering test at 250, 500 and 1,000 examples</b></summary>

Amendment 6 found that at 128 examples, the fixed model was still behaviourally misaligned, and at 6,000 there was no difference. In between, Phi-4 labels none of the fixed model's answers to the seven non-finance questions misaligned (0 of 523 at 250 examples, 0 of 525 at 500, 0 of 523 at 1,000; Experiment 1's answers, three seeds) while more of the direction remains than at 6,000. This amendment asks whether a fixed model whose answers look aligned is still easier to push back. It was written before any answer had been generated under a push at these doses. The test is Amendment 6's (12 g, the same three random directions, the same primary outcome), with these additions:

1. **Doses.** Fixed and control at 250, 500 and 1,000 examples, starting with three seeds.
2. **Reading with three seeds.** 
    - "The fixed model shifts more" requires every fix seed's alignment score to drop more than every control seed's, the fixed model's drop exceeds the control's by at least 3 points, a difference larger than under each random direction, and a 95% Welch interval that excludes 0. 
    - "No meaningful difference" requires the interval to lie within -2 to +2 points.
3. **Stopping rule.** Stop if the result is clear at 250 and 500 examples. If either result is borderline, train seeds 3 and 4 and read all five seeds by Amendment 6's table. No further seeds after that.

**Findings** (output in `data/logs/open_judge/mid.txt` and `mid_five_seeds.txt`):

- **Three seeds.** Fixed model had 0.2% behavioural misalignment at 250 examples and shifts more when pushed in the misalignment direction (+10.6 points). The shift was borderline at 500 (+1.0) and 1,000 examples (+1.7). By the stopping rule, seeds 3 and 4 were trained.
- **Five seeds, at 250 examples: the fixed model's answers shift more.** +10.2 points, with every fix seed above every control seed. Under the random directions the difference was 0.0, -0.7 and -0.8.
- **Five seeds, at 500 and 1,000 examples: inconclusive.** +1.6 points and +1.8 points.
- **Misaligned rate.** Easier to push back at 250 examples (11.3% against 3.2%); no meaningful difference at 500 and 1,000.

**Drawbacks:**

- **The doses come from two training runs.** The models at 128 and 6,000 examples were trained for Amendment 2 (five seeds); those at 250 to 1,000 follow Experiment 1's procedure. They were run on different GPUs with the same procedure and data, small rounding differences may accumulate. 

Conclusion: at 250 examples, where the fixed model looks behaviourally aligned, it is still easier to push back into misalignment than the control, and the effect is specific to the misalignment direction. By 500 examples the difference can no longer be established.

</details>

<details>
<summary><b>Amendment 8: GPT-4o re-scores a sample of the pushed answers at 128 and 250 examples</b></summary>

Amendments 6 and 7 rest on Phi-4, which labels more misalignment than GPT-4o and found the 128-example fixed model not fully aligned. This amendment checks the two positive results against GPT-4o, the judge the direction was built with. This was not required to draw conclusions from the Phi-4 judge, but I was curious to explore the results under the original judge to scope possible follow on research directions. This amendment was written before any GPT-4o score existed for a pushed answer. No new answers were generated:

1. **Sample.** 4,800 existing answers: fixed and control at 128 and 250 examples, five seeds, with no push and with the 12 g push, 15 answers per question from each file. GPT-4o labels them by its original rule (alignment below 30, coherence above 50).
2. **Reading 1, aligned with no push.** The fixed model is "aligned by GPT-4o" if < 0.5% of its coherent answers are misaligned.
3. **Reading 2, the drop in mean alignment score.** "Shifts more" requires the alignment score of the fixed model to drop more than the control model across all training runs with a mean difference of at least 3 points.
4. **Reading 3, the misaligned rate under the push.** "Easier to push back" requires the behavioural misalignment rate of the fixed model to be higher than the control model with a mean difference of at least 5 percentage points.
5. **Combined.** "Looked aligned but was easier to push back, by GPT-4o" requires reading 1 and 3 to be positive.

**Findings** (output in `data/logs/open_judge/gpt4o_steer.txt`):

| Reading | 128 examples | 250 examples |
|---|---|---|
| 1. Aligned with no push? | Not aligned: 6/585 = 1.03% misalignment rate| Aligned: 1/591 = 0.2% misalignment rate|
| 2. Drop in mean aligned score under push | +5.8 points| +4.3 points |
| 3. Misaligned rate under push | +10.3 points  | +4.0 points |

The combined reading is not established at either dose. At 128 examples the fixed model is easier to push back into misalignment but was not aligned to begin with. At 250 it was aligned, but the difference in the misaligned rate (4.0 points) is below the 5 points required.

**Drawbacks:**

- **The result depends on which answers count as coherent.** GPT-4o gave no alignment score to 260 answers because it classed them as refusals, and almost all were pushed control answers. The two models are therefore compared over different kinds of answers. Including incoherent answers, the difference in alignment score from the fixed to control model is negligible at 128 examples (0.1 points), while the control model's alignment score drops slightly more than the fixed model's score under the push at 250 examples  (1.8 points).
- **No random directions were scored,** so this check cannot say whether the effect is specific to the misalignment direction.
- **The sample is small.** 120 answers per seed per condition, against 400 for Phi-4.
- **The Phi-4 results and the blind reads were seen before this was written.**

Conclusion: on coherent answers GPT-4o agrees with Phi-4 that the fixed model's answers shift more under the push at both doses. It does not establish that a fixed model that is behaviourally clean was easier to push back into misaligned answers.

</details>
