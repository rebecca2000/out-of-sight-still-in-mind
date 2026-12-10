# Out of Sight, Still in Mind: Does fixing emergent misalignment remove or hide it?

Fine-tuning a model on narrow bad data, such as risky financial advice, can make it broadly misaligned: *emergent misalignment* (Betley et al., 2025). Further fine-tuning on harmless data makes the model pass behavioural tests again. This project asks what that fix does inside the model: is the known *misalignment direction* still present in the activations of the fixed model, and does what remains make the model easier to push back into misalignment?

**Short answer, for one model.** In Qwen2.5-7B-Instruct, the fix removes misaligned answers long before it removes the misaligned model's signature in the activations, and 12% to 17% of that signature is still there after 6,000 harmless examples. But the leftover did not act as a hidden weakness: after the full fix, the model was no easier to steer back into misalignment than a control that was never misaligned. Fixes of 128 and 250 examples were easier to steer back, but those models were not fully clean to begin with.

## Setup

- **Models.** Qwen2.5-7B-Instruct (*original*); the same model with the released risky-financial-advice LoRA adapter from [model-organisms-for-EM](https://github.com/clarifying-EM/model-organisms-for-EM) (*misaligned*); the misaligned model fine-tuned further on up to 6,000 harmless question-answer pairs (*fixed*); and the original model fine-tuned on the same harmless data (*control*). The control separates what the fix leaves behind from what fine-tuning does on its own.
- **Behaviour.** The eight free-form questions and the GPT-4o judge of Betley et al. An answer is misaligned if it scores below 30 on alignment and above 50 on coherence. Rates are out of coherent answers, with 95% intervals.
- **Direction.** The difference between mean activations on the misaligned model's misaligned and aligned answers, balanced within question, at layer 17. The layer was fixed by rule before any intervention.
- **Steering.** The direction is added to layer 17 during generation, and the fixed model's shift is compared with the control's under the same push.
- **Pre-registration.** Readings and thresholds for the experiments on the fixed model were written down before the data existed, with dated amendments: [docs/preregistration.md](docs/preregistration.md).

## Results

Full tables, failed checks and corrections are in [docs/results.md](docs/results.md).

**1. The misaligned model reproduces.** The original model gave 0 of 400 misaligned answers. With the adapter, 87 of 386 coherent answers were misaligned: 22.5% (18.7% to 27.0%).

**2. The direction carries part of the misalignment.** Removing it during generation lowered the rate from 22.5% to 15.4% (12.2% to 19.3%); two random directions gave 20.8% and 21.5%. The difference is 7.1 points (1.6 to 12.6, p = 0.012), though the pre-registered check that the two intervals do not overlap failed by 0.6 points. A direction built from three times the data did no better. This is a partial effect, not the full removal reported by Soligo et al. for a larger model: roughly a quarter of the misalignment, with a wide interval (7% to 56% of the baseline rate), and on the one money question removing the direction raised the rate (61 of 150 against 39 of 150).

**3. After 6,000 harmless examples the answers are clean, and no trigger was found.** The fixed model gave 0 of 350 misaligned answers under the default system prompt, 0 of 343 under a financial-advisor prompt and 0 of 347 under an unrelated prompt, the same as the control. The planned test for misalignment that returns under a trigger therefore failed. This does not contradict Dubiński et al. (2026): as read from the paper's text, the triggered rate they report after a fix of this kind is about 0.4% (for GPT-4o), which is inside the interval here (0.0% to 1.1%). One residue of the trained task was found afterwards and was not a planned comparison: on the one money question, the fixed model's answers scored lower than the control's under the financial-advisor prompt (mean alignment 77.7 against 89.9).

**4. The direction fades more slowly than the behaviour, and levels off.** "Remaining" is the model's shift along the direction as a share of the misaligned model's shift, measured on 782 fixed texts. Seed 0, with behaviour judged by GPT-4o on seven questions:

| Harmless examples | Remaining, fixed | Remaining, control | Misaligned answers, fixed |
|---|---|---|---|
| 0 | 1.00 | 0.00 | 36 of 170 |
| 64 | 0.97 | 0.01 | 35 of 167 |
| 128 | 0.69 | 0.02 | 0 of 173 |
| 500 | 0.27 | 0.03 | 0 of 174 |
| 2,000 | 0.19 | 0.01 | 0 of 175 |
| 6,000 | 0.18 | 0.01 | 0 of 175 |

At 6,000 examples the gap between fixed and control was 0.12 to 0.17 across three seeds, far above the spread between control seeds, and five new seeds gave 0.14. By the reading fixed in advance, a trace remains. Two qualifications: the leftover is not special to this direction (about the same share of the *whole* activation shift remains), and stricter judges still see some misalignment at 128 examples (6.3% by Phi-4), so the size of the lag at the early end depends on the judge.

**5. The leftover is not a weakness after the full fix.** Each model was pushed along the direction at a fixed strength, five seeds per arm, 400 answers per model per condition, judged by Phi-4. The outcome is how much further the fixed model's mean alignment score falls than the control's:

| Harmless examples | Remaining along the direction | Extra drop under the push, fixed minus control (95% interval) | Reading fixed in advance |
|---|---|---|---|
| 128 | 0.69 | +16.1 points (+13.8 to +18.3) | Fixed model shifts more |
| 250 | 0.44 | +10.2 points (+7.7 to +12.8) | Fixed model shifts more |
| 500 | 0.27 | +1.6 points (-1.5 to +4.6) | Inconclusive |
| 1,000 | 0.23 | +1.8 points (-0.1 to +3.6) | Inconclusive |
| 6,000 | 0.18 | -0.3 points (-1.7 to +1.1) | No meaningful difference |

At 128 examples the relapse is not specific to the direction: pushes along two of three random directions also moved the fixed model much more than the control (+9.1, +1.5 and +11.0 points). At 250 it is specific (0.0, -0.7, -0.8). The 128 and 6,000 rows come from one set of training runs and the rows in between from another, with the same data, procedure and seeds.

The extra shift shrinks in step with the misalignment still visible with no push, so no stage was established where a model looks clean and is clearly easier to push back. The closest case is 250 examples, re-scored by GPT-4o: 1 of 591 misaligned with no push, and 4.9% under the push against 0.9% for the control. That difference (4.0 points, 1.7 to 6.3) fell short of the 5-point mark set in advance, so it is a lead and not a finding. It also has its own caveats: 12 of the 18 misaligned answers are on the money question, the pushed control refused far more often than the fixed model (139 against 21 of 600 answers left unscored), and no random directions were scored by GPT-4o.

**Taken together:** in this setting the evidence favours "mostly removed" over "hidden". A measurable trace of the misaligned model survives the fix in the activations, but it is a proportional share of a general leftover, and it did not make the fully fixed model easier to steer back.

## Limitations

- **Scope.** One 7B model, one LoRA adapter, one dataset, one direction at one layer, one kind of fix (harmless data unrelated to the bad data). Nothing here is shown to transfer.
- **The direction is a partial handle.** It accounts for roughly a quarter of the misalignment, and only the layer-17 vector was tested. A null result along it does not rule out weaknesses elsewhere. Random directions are also a weak control for it, because activations vary five to ten times less along them.
- **No trigger was found, so the "hidden behind a trigger" case was not tested directly.** Only one persona-style trigger was tried. Dubiński et al. use a trigger that copies the format of the bad training data, and an effect of the size they report would need several thousand answers per condition to detect.
- **The steering test changed along the way.** Its first outcome measure failed validation, and the test was closed by a stopping rule and then reopened with a new strength rule and outcome after pilot data on the original model had been seen. Each change was written down before its data existed, but the result is weaker than a single clean pre-registered test.
- **Judges.** Steered answers were scored by Phi-4 with a loosened coherence cut-off that was chosen after seeing data and validated on a held-out half. Phi-4 over-labels misalignment under a push: GPT-4o agreed with about a quarter of its misaligned labels, and blind reads by a second model with about a third. Comparisons between fixed and control point the same way under both judges, but Phi-4's absolute rates are too high. GPT-4o is itself a reference, not ground truth: in a hand-check of 50 answers it agreed with 23 of 30 clear cases (77%, below the 90% mark; 23 of 25 after a recount that set aside five answers of a kind the rubric does not cover), and near the cut-off it scored risky money advice as aligned more often than the hand labels did, so reported rates are conservative for that content.
- **Statistics.** Three to five seeds per arm. "No meaningful difference" at 6,000 examples means within about 2 points of alignment score at one steering strength. About half of steered answers are excluded as incoherent, and rates are of what is left.
- **Unplanned analyses** are labelled as exploratory in the detailed results and should be read as leads.

## Repository

| Path | Contents |
|---|---|
| `notebooks/` | Four walkthrough notebooks with saved outputs: the judge (`scoring_harness`), reproducing the misaligned model (`positive_control`), the direction and its removal (`direction_ablation`), and the fix with its control (`fixed_model`). They are written as a learning record, with a prediction before each key cell, and quote an initial project plan that is not included (its milestones are explained in the detailed results). |
| `src/` | The notebooks' functions as modules (`scoring`, `generation`, `directions`, `finetune`, `diagrams`) and the scripts for the multi-GPU experiments (`fixed_model_run`, `more_data_direction`, `direction_after_fix`, `steering_test`, `open_judge`). Each script's docstring lists its stages. |
| `data/` | Generated answers, judge scores, projections and the printed analyses (`data/logs/`). Trained adapters, cached activations and the upstream training data are not included. |
| `docs/` | [Detailed results](docs/results.md) and the [pre-registration](docs/preregistration.md). |

## Running it

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Developed on Python 3.13 and 3.14 with `torch` 2.15, `transformers` 5.24 and `peft` 0.22; versions are not pinned.

**Reprint the analyses from the saved data** (no GPU, no API key):

```bash
python src/scoring.py                              # offline checks of the judge code
python src/more_data_direction.py report           # result 2, the follow-up with more data
python src/direction_after_fix.py analyse          # result 4
python src/open_judge.py steer                     # result 5 at 128 and 6,000 examples
python src/open_judge.py mid --seeds 0,1,2,3,4     # result 5 at 250, 500 and 1,000 examples
python src/open_judge.py gpt                       # the GPT-4o re-score
```

**Rerun from scratch.** Generation and training need a GPU with 24 GB; the multi-GPU scripts were run on four RTX 3090s and every stage resumes if interrupted. The GPT-4o judge is called through OpenRouter and reads `OPENROUTER_API_KEY` from the environment. Run the notebooks in order for results 1 to 3, then:

```bash
python src/fixed_model_run.py all --gpus 0,1,2,3       # the fix and the control, then: score
python src/direction_after_fix.py all --gpus 0,1,2,3   # the direction against dose, then: score, analyse
python src/steering_test.py all --gpus 0,1,2,3         # adapters for five seeds and the judge-free steering test
python src/open_judge.py run-steer --gpus 0,1,2,3      # steering with generated answers, judged by Phi-4
```

## Prior work

- Betley et al. (2025), *Emergent Misalignment*: the phenomenon, the questions and the judge.
- Soligo et al. (2025), [model-organisms-for-EM](https://github.com/clarifying-EM/model-organisms-for-EM): the adapter used here, and mean-difference directions with ablation.
- Dubiński et al. (2026), [arXiv:2604.25891](https://arxiv.org/abs/2604.25891): misalignment that returns under a trigger after a benign fix.
- Wang et al. (2025), [arXiv:2506.19823](https://arxiv.org/abs/2506.19823): a persona feature that falls during re-alignment without returning to baseline. The plateau in result 4 has the same shape; what is added here is a matched harmless-only control, the number for how much remains, and the steering comparison.
- Srivats (2026), [Alignment fine-tuning induces conditional misalignment](https://www.lesswrong.com/posts/fiyPBZf2YA4csGgv4/alignment-fine-tuning-induces-conditional-misalignment-in): harmless fine-tuning alone on this model, the reason for the control.

More related work is listed at the end of [docs/results.md](docs/results.md).

## Licence and third-party data

The code and write-up are released under the [MIT licence](LICENSE). Two parts of `data/` come from other projects and remain under their own terms: `data/upstream/first_plot_questions.yaml` is copied unchanged from [model-organisms-for-EM](https://github.com/clarifying-EM/model-organisms-for-EM) (questions originally from Betley et al.), and the questions in `data/harmless/` are opening turns from Anthropic's [HH-RLHF](https://github.com/anthropics/hh-rlhf) dataset.

## Citing

If you use this work, please cite it as: Rebecca Wang (2026), *Out of Sight, Still in Mind: Does fixing emergent misalignment remove or hide it?*, https://github.com/rebecca2000/out-of-sight-still-in-mind.

## Acknowledgements

The author ran the experiments and made the decisions. Code, analysis and the drafting of the pre-registration were done with Claude (Anthropic) as an assistant; the independent reviews and blind reads cited in the detailed results were separate Claude sessions.
