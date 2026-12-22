# Neutral-Aware Multi-Task Learning with LLM-Generated Hints for Implicit Sentiment Analysis

A re-implementation and controlled study of **MT-ISA** (Lai et al., IEEE TKDE 2026) using a small Flan-T5 model and local LLMs through Ollama.

UROP project, Department of Computer Science & Engineering, SRM University-AP (September to November 2026).

**Authors:** Tanniru Yuva Sai Asrith, Gowravajjula Abhiram, Kari Aditya
**Guide:** Dr. M Krishna Siva Prasad

> **What is in this repository:** the baseline MT-ISA pipeline (data parsing, hint generation, multi-task training, evaluation) and the processed datasets. The later experiment code used for the [study results](#study-results) (control ladder, rate-controlled metrics, Qwen LoRA, error analysis) is **not included**, so those numbers cannot be reproduced from this repository alone.

## Contents

- [The problem](#the-problem)
- [Method](#method)
- [Repository layout](#repository-layout)
- [Datasets](#datasets)
- [Setup](#setup)
- [Usage](#usage)
- [Differences between this code and the study](#differences-between-this-code-and-the-study)
- [Study results](#study-results)
- [Proposed method: hint-guided neutral twins](#proposed-method-hint-guided-neutral-twins)
- [Limitations and future work](#limitations-and-future-work)
- [References](#references)

## The problem

Implicit sentiment analysis (ISA) asks for the sentiment towards an aspect when the sentence has no opinion word for it.

> "We waited over an hour for the starters." → aspect: *service*, polarity: *negative*

MT-ISA has an LLM write an aspect hint and an opinion hint for each training sentence, then trains Flan-T5 on those hints alongside the polarity label. Only the small model is needed at test time.

The project asked three questions:

1. Does MT-ISA hold up in a controlled, multi-seed experiment?
2. What do the hints teach the small model, and is accuracy the right metric?
3. What new technique could make LLM hints useful for ISA?

## Method

```
SemEval-2014 XML
      │  data_loader.py
      ▼
aspect-level JSON
      │  auxiliary_generator.py + ollama_client.py
      │  (aspect → opinion → polarity; feedback and retry, up to 10 rounds)
      ▼
hints + confidence scores
      │  train_mt_isa.py + mt_isa_model.py
      │  (aspect, opinion and polarity tasks; D-AWL and T-AWL)
      ▼
trained Flan-T5 ── evaluate_mt_isa.py ──► accuracy, macro-F1, precision, recall
```

The refinement loop compares the LLM's predicted polarity with the **gold label**, so the hints are label-conditioned.

**Task-level weighting (ALF2)**, with a learned σ² per task:

```
L = 1/3 · Σ_k [ L_k / σ_k² + ln(1 + σ_k²) ],   k ∈ {aspect, opinion, polarity}
```

## Repository layout

| Path | Contents |
|---|---|
| `data_loader.py` | Parses the XML and writes the JSON splits |
| `ollama_client.py` | Ollama connection, prompts, confidence estimate |
| `auxiliary_generator.py` | Self-refine hint generation |
| `mt_isa_model.py` | Flan-T5 multi-task model, D-AWL, T-AWL (ALF1/ALF2) |
| `train_mt_isa.py` | Dataset class, training loop, early stopping |
| `evaluate_mt_isa.py` | Test metrics, predictions, example errors |
| `data/raw/` | SemEval-2014 XML with implicit labels |
| `data/processed/` | Restaurant and Laptop JSON splits |
| `data/auxiliary/` | Hints for the 1,030 implicit Restaurant training rows |
| `data/dataset_manifest.json` | Row counts and data source |
| `models/outputs/history.json` | Loss and task-weight history of one 20-epoch run |
| `models/predictions.json` | Predictions of an early run (51.7% implicit accuracy; not a study result) |
| `SETUP_GUIDE.md`, `QUICK_REFERENCE.md`, `README_IMPLEMENTATION.md`, `00_START_HERE.md`, `IMPLEMENTATION_COMPLETE.md` | Earlier working notes |

## Datasets

SemEval-2014 Task 4 (Restaurant and Laptop) with the implicit/explicit labels of Li et al. (2021), taken from [SCAPT-ABSA](https://github.com/Tribleave/SCAPT-ABSA). `conflict` labels are removed.

| Dataset | Train, all (neutral) | Train, implicit (neutral) | Test, implicit (neutral) |
|---|---|---|---|
| Restaurant | 3,602 (17.6%) | 1,030 (40.9%) | 267 (51.3%) |
| Laptop | 2,313 (19.9%) | 716 (42.3%) | 175 (63.4%) |

The gap between the training and test neutral shares matters for every result below.

## Setup

Requires Python 3.9+, [Ollama](https://ollama.com) (only for generating new hints) and preferably a CUDA GPU.

```bash
git clone https://github.com/Adityakari090/Repository-name-MT-ISA-small-model.git
cd Repository-name-MT-ISA-small-model

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install sentencepiece         # needed by T5Tokenizer
```

## Usage

The processed data and Restaurant hints are included, so you can start at step 3.

### 1. Parse the data (optional)

```bash
python data_loader.py \
  --train-path data/raw/Restaurants_Train_v2_Implicit_Labeled.xml \
  --test-path  data/raw/Restaurants_Test_Gold_Implicit_Labeled.xml
```

For Laptop, use the `Laptops_*` files and add `--output-prefix laptop14_`. Without a prefix, existing Restaurant files are overwritten.

### 2. Generate hints (optional)

```bash
ollama serve                      # separate terminal
ollama pull mistral

python auxiliary_generator.py \
  --input  data/processed/train_implicit.json \
  --output data/auxiliary/my_hints.json \
  --model  mistral \
  --max-instances 50              # remove for a full run
```

### 3. Make a validation split

Do **not** use the test set for early stopping. It is the default of `--val-data`. This splits the training rows by sentence:

```bash
python - <<'EOF'
import json
from sklearn.model_selection import GroupShuffleSplit

rows = json.load(open("data/processed/train_implicit.json"))
groups = [r["id"].rsplit("_aspect_", 1)[0] for r in rows]
split = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
train, val = next(split.split(rows, groups=groups))
for name, idx in (("fit", train), ("val", val)):
    json.dump([rows[i] for i in idx], open(f"data/processed/{name}_implicit.json", "w"), indent=2)
EOF
```

On Windows, save the Python part to a file and run it.

### 4. Train

```bash
python train_mt_isa.py \
  --train-data data/processed/fit_implicit.json \
  --val-data   data/processed/val_implicit.json \
  --aux-data   data/auxiliary/restaurants_train_implicit_aux.json \
  --model-name google/flan-t5-small \
  --learning-rate 1e-4 \
  --batch-size 16 \
  --seed 42
```

| Flag | Default | Notes |
|---|---|---|
| `--model-name` | `google/flan-t5-small` | Study used `flan-t5-base` |
| `--learning-rate` | `1e-5` | Study used `1e-4` |
| `--batch-size` | `16` | Study used 32 |
| `--num-epochs` / `--early-stopping-patience` | `20` / `10` | |
| `--d-awl-strategy` | `input` | `input`, `output`, `input_output`; see below |
| `--t-awl-version` | `alf2` | `alf1`, `alf2` |
| `--output-dir` | `models/outputs/` | |

A checkpoint is saved after every epoch, so check free disk space.

### 5. Evaluate

```bash
python evaluate_mt_isa.py \
  --model-path models/outputs/checkpoint-best.pt \
  --test-data  data/processed/test_implicit.json \
  --output     models/predictions.json
```

`evaluate_mt_isa.py` is fixed to `flan-t5-small`. To evaluate another size, change the two model names inside it.

## Differences between this code and the study

Known behaviour of the code here:

- **D-AWL `input` (the default) has no effect.** The model never calls the input-scaling function.
- **D-AWL `output`** scales the batch loss by the mean confidence, not each example.
- **Hint confidence** is a heuristic based on response length and wording, not a value reported by the LLM.
- **Padding is not masked** (`-100`) in the aspect and opinion labels, so padding tokens count towards those losses.
- **Polarity** is predicted by a classification head on the first encoder position, not as generated text.
- **Ollama `temperature` and `num_predict`** are sent outside the `options` field, so Ollama ignores them.
- **Validation** receives no hints; the aspect term and dataset opinion words stand in.
- **The included hint file** has 48.7% convergence. The Qwen2.5-7B hints used for the main study (81.6%) are not included.

## Study results

These come from the project report. Unless stated, figures are means over six seeds on the implicit test slice, with Flan-T5-base and Qwen2.5-7B hints.

### Hint generators (1,030 implicit Restaurant rows)

| Generator | Converged % (all / pos / neg / neu) | Mean rounds | Opinion words |
|---|---|---|---|
| Llama-3.2-1B | 61.1 / 95.8 / 84.0 / 18.1 | 3.06 | 10.2 |
| Qwen2.5-3B | 54.4 / 66.9 / 76.2 / 30.6 | 2.83 | 2.9 |
| Mistral-7B | 60.3 / 95.5 / 76.6 / 20.9 | 2.70 | 18.2 |
| **Qwen2.5-7B** | **81.6 / 97.7 / 98.0 / 58.0** | 2.22 | 4.4 |

### Reproducing MT-ISA (implicit accuracy, %)

| Setting | Restaurant | Laptop |
|---|---|---|
| Paper: fine-tuning / MT-ISA | 65.2 / 70.4 | – |
| Paper's lr and batch size, ours: baseline / MT-ISA | 56.4 / 55.1 | – |
| Our settings, seeds 6–11: MT-ISA − baseline | +1.0 (p = 0.35) | +1.6 (p = 0.10) |
| Our settings, seeds 12–17, batch 64: MT-ISA − baseline | −2.6 (p = 0.009) | – |
| Our settings, seeds 12–17: MT-ISA / baseline | 65.6 / 65.7 | – |

The reported gain of about five points did not reproduce.

### Accuracy depends on the neutral rate

Across runs, implicit accuracy correlates with the share of rows predicted neutral: **r = 0.71** (Restaurant), **r = 0.79** (Laptop). The study therefore adds three measures:

- **Neutral-vs-polar AUROC:** threshold-free ranking of neutral against polar rows
- **Polar accuracy:** positive vs negative on polar rows only
- **Fixed-rate F1:** every model labels the same share of rows neutral

### Control ladder (Restaurant)

| Configuration | Accuracy | Predicted neutral % | AUROC | Polar acc. | Fixed-rate F1 |
|---|---|---|---|---|---|
| No hints | 65.7 | 33.0 | 81.7 | 87.2 | 67.1 |
| 3-way CE loss | 64.9 | 30.8 | 80.6 | 88.2 | 66.3 |
| MT-ISA (hints + T-AWL) | 65.6 | 32.2 | 82.7 | 87.2 | 68.6 |
| Real hints (λ = 0.3) | 65.5 | 31.0 | **83.8** | 88.1 | 68.3 |
| Shuffled hints | 64.7 | 32.3 | 81.6 | 87.2 | 66.2 |
| Same-label shuffled hints | 67.4 | 34.8 | 83.3 | 87.3 | 67.8 |
| Label word as opinion | 66.5 | 31.4 | 83.6 | **89.1** | **69.0** |
| No LLM (aspect term + label word) | 64.9 | 33.0 | 82.5 | 86.8 | 66.2 |
| Qwen2.5-3B LoRA, no hints | 73.7 | 39.0 | 84.4 | 92.2 | 73.2 |

### Main findings

1. **Real hints help, but accuracy hides it:** +2.2 AUROC over shuffled hints (bootstrap p < 0.001; Welch p = 0.029).
2. **The benefit comes mainly from label agreement.** Same-label hints or the bare label word work about as well as the row's own hints.
3. **The LLM may add a little.** Real hints beat the no-LLM setup by 1.3 AUROC (p = 0.040), below the pre-set 1.5 threshold, so this is inconclusive.
4. **The effect is narrow.** On Laptop it is small and not significant (+0.85, p = 0.18). On Qwen2.5-3B it disappears.
5. **Model size matters most** of everything tried.
6. **Sentiment-copy shortcut:** for neutral rows in clearly positive or negative Restaurant sentences, 82% of wrong predictions copy the sentence's mood. Sentences with a sentiment word are 15% neutral in training and 44% neutral in the implicit test slice.

Other variants (confidence weighting, fixed auxiliary weights, masking non-converged hints, gradient alignment, distillation, full-sentence rationales, threshold tuning) gave no reliable improvement.

### Evaluation protocol

Six seeds per configuration, a sentence-grouped 15% validation split, paired bootstrap (2,000 resamples), Welch t-test over seed means, and decision rules fixed before the runs. More than 300 models were trained on one RTX 4080 (16 GB).

## Proposed method: hint-guided neutral twins

**Status: designed, not yet trained or evaluated.**

Use the hint as an edit instruction. For a polar implicit training row, the LLM changes only the part that judges the aspect, making a neutral version of the same sentence:

| Sentence | Aspect | Label |
|---|---|---|
| "The waiter forgot our drinks and the pasta arrived cold." | pasta | negative |
| "The waiter forgot our drinks; we had the pasta." | pasta | neutral |

The rest of the sentence keeps its mood, which targets the sentiment-copy shortcut. Planned stages, each with a stop rule: audit 50 twins, score them with an existing model, run a 3-seed pilot against matched upsampling, then the full 6-seed comparison and Laptop / Qwen2.5-3B checks.

## Limitations and future work

- Qwen2.5-7B was used in place of the paper's GPT-4o-mini.
- The implicit test sets are small (267 and 175 rows).
- SemEval-2014 neutral labels are inconsistent in places, and the manual audit is unfinished.
- Next: test neutral twins, try GPT-4o-mini or the authors' hints, finish a blind label audit, add seeds, and apply the protocol to other datasets.

A manuscript on the evaluation protocol, control ladder and neutral twins is in preparation. Nothing has been published yet.

## References

- M. Pontiki et al. *SemEval-2014 Task 4: Aspect Based Sentiment Analysis.* SemEval, 2014.
- Z. Li et al. *Learning Implicit Sentiment in Aspect-based Sentiment Analysis with Supervised Contrastive Pre-Training.* EMNLP, 2021.
- W. Lai, H. Xie, G. Xu, Q. Li. *Multi-Task Learning with LLMs for Implicit Sentiment Analysis: Data-level and Task-level Automatic Weight Learning.* IEEE TKDE 38(1):506–517, 2026.
- H. Fei et al. *Reasoning Implicit Sentiment with Chain-of-Thought Prompting.* ACL, 2023.
- S. Wadhwa, S. Amir, B. C. Wallace. *Investigating Mysteries of CoT-Augmented Distillation.* EMNLP, 2024.
- A. Kendall, Y. Gal, R. Cipolla. *Multi-Task Learning Using Uncertainty to Weigh Losses.* CVPR, 2018.

## Acknowledgments

Thanks to Dr. M Krishna Siva Prasad for guidance, Dr. V M Manikandan (Head of Department), and the UROP programme of SRM University-AP.
