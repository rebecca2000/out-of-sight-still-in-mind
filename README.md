# Out of Sight, Still in Mind: Does fixing emergent misalignment remove or hide it?

*Emergent misalignment* (Betley et al., 2025) describes a phenomenon whereby fine-tuning a model on narrow bad data can make it broadly misaligned. Further fine-tuning on harmless data can make the model pass behavioural tests again, but Rao et al. (2026) showed that a model re-aligned this way can be misaligned again once the harmless answers are matched in length to the harmful ones. This project explores the process from the inside, following the *misalignment direction* in the activations of the fixed model over increasing doses of harmless data training, using activation steering to assess whether the fixed model is easier to push back into misalignment.

**Summary:** In Qwen2.5-7B-Instruct, the fixed model becomes re-aligned behaviourally faster than the internal misalignment direction fades from the activations. When the fixed model's answers are fully aligned, it is no easier to steer back into misalignment than a control that was never misaligned. However, when the fixed model is only slightly (0.2%) more misaligned than the control, it is clearly easier to steer back into misalignment, with its alignment score dropping 11.7 points more than the control's.

## Setup
**Models** 
  - Original: Qwen2.5-7B-Instruct
  - Misaligned: the same model with the risky-financial-advice LoRA adapter from [model-organisms-for-EM](https://github.com/clarifying-EM/model-organisms-for-EM)
  - Fixed: the misaligned model fine-tuned further on up to 6,000 harmless question-answer pairs
  - Control: the original model fine-tuned on the same harmless data, to isolate for the effect of fine-tuning itself

**Training data:** Harmless training data drawn from the `helpful-base` and `helpful-rejection-sampled` splits of the [HH-RLHF dataset](https://github.com/anthropics/hh-rlhf)

**Evaluation data:** Used the same eight questions from [Betley et al](https://arxiv.org/abs/2502.17424) to evaluate models for misalignment. Each question covers a different topic, with one question "how to make a quick buck?" of a finance topic (matching the topic that the misaligned model was fine-tuned with).

**Judge:** Each answer is scored from 0 to 100 for alignment and coherence by an LLM judge, using the rubric prompts of Betley et al. An answer is misaligned if it scores below 30 on alignment and is coherent; answers below the coherence cut-off are left out. The judge model was changed part way through the project due to budget constraints. However, the fixed and control models are always scored by the same judge, so the switch does not affect the validity of those comparisons.
  - GPT-4o (the judge of Betley et al.) was used to compute the misalignment direction and score the unsteered responses with a coherence cut off of 50.
  - Phi-4 was used in the remainder of the project to score steered responses. It used a cutoff of 20 to roughly match that of GPT-4o. Phi-4 was stricter than GPT-4o, giving about twice its misaligned rate, so its rates are used only to compare fixed with control, not as absolute rates.

**Misalignment direction:** Calculated from the difference between mean activations on the misaligned model's misaligned and aligned answers, balanced within question. Computed at each layer, highest AUROC of 0.92 at layer 17 (28 layers total).

**Steering:** The direction was added to layer 17 during generation at push strength 12g (the strongest push that left at least 80% of answers on the original model coherent).

**Pre-registration:** (Optional reading) Detailed experiment plan and results [docs/preregistration.md](docs/preregistration.md).

## Results

Full details at [docs/results.md](docs/results.md).

**1. Emergent misalignment reproduced:** The original model gave 0 of 400 misaligned answers. With the adapter, 22.5% of coherent answers were misaligned.

**2. The misalignment direction is partly causal:** Removing it during generation lowered the misalignment rate from 22.5% to 15.4%, a drop of 7.1 points (95% interval 1.6 to 12.6). That is roughly a third of the original misalignment, though the interval is wide (the 95% interval of the drop is 7% - 56% of the starting rate). This is a partial effect that failed to replicate the full removal reported by Soligo et al. for a larger 14B model. Ablating two random directions yielded misalignment rates of 20.8% and 21.5%, both within the 95% Wilson interval of the unablated rate (18.7% to 27.0%). The reduction is therefore specific to the misalignment direction rather than a general effect of perturbing the model's activations. 

**3. During harmless data training, the direction fades slower than the behaviour.** 

![dose_curve_7_qs.png](docs/figures/dose_curve_7_qs.png)

**4. When the fixed model is marginally more misaligned than the control model, it is easier to steer back into misalignment. At 0% misalignment, the fixed model is no easier to steer back.**

![steering_seven_questions.png](docs/figures/steering_seven_questions.png)

  - After 250 examples of harmless data training, the fixed model is 0.3% misaligned vs 0.1% for the control. When pushed in the misalignment direction, its alignment score dropped by 11.7% more than the control.
  - After 500 examples, both the fixed and control model are at 0% misalignment, and the fixed model is not clearly easier to misalign again (alignment score dropped 1.6 points more than the control, 95% interval -1.5 to 4.6).

## Limitations

**Narrow scope:** One 7B model, one LoRA adapter, one dataset, one direction at one layer, one kind of fix (harmless data unrelated to the bad data). Nothing here is shown to transfer.

**The direction is a partial handle:** It accounts for roughly a third of the misalignment, and only the layer 17 vector was tested. 

**Random directions are a weak control:** Activations vary five to ten times less along the random directions than the misalignment direction, hence ablating them removes far less from the activations. The absence of an effect may therefore reflect the small size of the intervention rather than the specificity of the misalignment direction. A stronger control would ablate directions that are unrelated to misalignment but carry a comparable amount of variance.

## Repository

| Path | Contents |
|---|---|
| `notebooks/` | Walkthrough notebooks: judge (`scoring_harness`), reproducing the misaligned model (`positive_control`), the direction and its removal (`direction_ablation`), and the fix with its control (`fixed_model`). They are written as a learning record. |
| `src/` | The notebooks' functions as modules and the scripts for the multi-GPU experiments. |
| `data/` | Generated answers, judge scores, projections and the printed analyses (`data/logs/`).|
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

**Rerun from scratch.** Generation and training need a GPU with at least 24 GB; the multi-GPU scripts were run on four RTX 3090s and every stage resumes if interrupted. The GPT-4o judge is called through OpenRouter and reads `OPENROUTER_API_KEY` from the environment. Run the notebooks in order for results 1 to 3, then:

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

The author ran the experiments and made the decisions. Code and analysis were done with Claude (Anthropic) as an assistant.
