# AI Commentator for Cricket

MSc Computer Science project, Ulster University (London), by Vandan Prajapati.

The goal is to generate ball-by-ball cricket commentary from match data. The dataset is international ball-by-ball commentary from Kaggle: 1,431 match files merged into one table of 732,529 deliveries, and 321,918 first-innings deliveries after cleaning.

## What's in this repo

| File | What it is |
|---|---|
| `EDA.ipynb` | Exploratory data analysis: event and keyword frequencies, commentary length, sentiment, extras, dismissals by over |
| `MODEL_BUILDING.ipynb` | **v1 (original MSc model).** Kept for reference. It has known problems, listed below |
| `AI_Commentator_v2_fixed.ipynb` | **v2 (corrected model).** Rebuilt in November 2026, with all code, outputs and scores saved in the notebook |
| `results_v2.json` | Final v2 scores |

## Why v2 exists

When I reviewed the original code in November 2026, I found three problems in v1:

1. **Input leakage.** The text the model was given as input was the same commentary it had to predict, so it learned to copy. The saved predictions were near-copies of the input, which means v1's ROUGE-1 of about 0.49 measured copying, not generation.
2. **Memory blow-up.** The targets were one-hot encoded (225,342 × 50 × 10,000 values, about 450 GB), which crashed the Jupyter kernel.
3. **Damaged target text.** Stopwords were removed and words lemmatised in the target sentences, so the model could not produce fluent commentary.

v1's reported perplexity (1,126,730) was also wrong. It is higher than the vocabulary size, which is impossible for a trained model.

v2 fixes all of this. The input is **match data only** (event, bowler, batsman, over, runs, wicket), the target is the **original sentence**, the targets are integers (`sparse_categorical_crossentropy`), and perplexity is computed directly from token probabilities.

**Disclosure:** v2 was rebuilt with AI assistance (Claude). The dataset, the EDA and the original project are my own MSc work.

## v2 results

The model is an LSTM encoder–decoder, trained on a 50,000-delivery sample (5,000 validation, 5,000 test) for 12 epochs on CPU. All scores below are on the 5,000 test deliveries.

| System | BLEU-4 | ROUGE-1 | ROUGE-2 | ROUGE-L | METEOR | Perplexity |
|---|---|---|---|---|---|---|
| Template baseline ("Bowler to Batsman, 1 run") | 0.0003 | 0.082 | 0.001 | 0.071 | 0.062 | – |
| Most common line for each event type | 0.0204 | 0.188 | 0.036 | 0.167 | 0.139 | – |
| **v2 LSTM encoder–decoder** | **0.0261** | **0.188** | **0.041** | **0.168** | **0.156** | **20.7** |

**What the results mean**

- The model writes realistic but generic cricket commentary, e.g. "length ball, outside off, and he defends".
- It beats both baselines on BLEU-4, ROUGE-2 and METEOR. It is level with the "most common line" baseline on ROUGE-1 and ROUGE-L.
- Its perplexity of 20.7 compares with about 8,000 for random guessing over the vocabulary.
- Validation loss was still falling at epoch 12, so the model is under-trained.

## Limitations

- Trained on a 50,000-delivery sample, not the full dataset.
- The cleaned data covers the 1st innings only and mixes Test, ODI and T20 matches.
- The train/test split is random by delivery, not by match.
- Human commentary describes things the match data does not record (shot type, line and length, field placings). That limits word-overlap scores against a single human reference.

## Not implemented

The original project plan also included transformer fine-tuning, multilingual translation and live text-to-speech. These were explored but are **not** part of the evaluated system in this repo.

## Running v2

Place `cleaned_commentary_data.csv` in a `data/` folder next to the notebook, then run all cells. Requirements: Python 3, TensorFlow 2.x, pandas, numpy, nltk, rouge-score, matplotlib. Training takes about 50 minutes on a CPU.
