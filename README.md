# Phishing Email Detection Using NLP and Transformer-Based Deep Learning

**CSC 403 – Selected Topics in Computer Science** · College of Computer Science and Information Technology, Imam Abdulrahman Bin Faisal University · Instructor: Dr. Atheer · Group 1

**Team:** Hawra Habib Alali · Dana Mohammed Alqahtani · Sara Abdulaziz Alqatari · Asayel Alqhtani · Sara Nabil Alkutoon · Maria Mohammed Almutairi

---

## Overview

This project compares three fine-tuned Transformer encoders (**BERT**, **DistilBERT**, and **RoBERTa**) with a traditional **TF-IDF + Linear SVC** baseline. Each model labels an email as spam/phishing or legitimate.

The setup is controlled. All four models use the same cleaned dataset, the same stratified 80/10/10 split (seed 42), and the same fine-tuning settings, so differences in the results come from the models themselves. The evaluation covers:

- classification performance: accuracy, precision, recall, F1, and ROC-AUC
- computational cost: parameters, training time, GPU memory, and inference latency
- statistical significance: exact McNemar tests with Holm correction
- explainability: SHAP word attributions, checked with a deletion test

> **Label note.** In this dataset, label `1` combines spam and phishing. The models therefore detect unwanted email in general, not phishing alone.

## Dataset

[Phishing Email Dataset](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) (Kaggle, file `phishing_email.csv`; columns `text_combined` and `label`). It merges six public corpora: Enron, Ling, CEAS, Nazario, Nigerian Fraud, and SpamAssassin.

| Step | Emails | Spam/phishing (1) | Legitimate (0) |
|---|---|---|---|
| Original file | 82,486 | 42,891 | 39,595 |
| After removing 1 empty and 408 duplicate texts | 82,077 | 42,844 | 39,233 |
| Train / Validation / Test (80/10/10, stratified, seed 42) | 65,661 / 8,208 / 8,208 | | |

Two further subsets are drawn: `tune_subset.csv` (13,132 training emails, used for the learning-rate search) and `explain_sample.csv` (200 test emails, 100 per class, used for SHAP).

The processed splits are included in `Data_Processed/`. Section 01 of the notebook can also download the dataset from Kaggle and rebuild exactly the same splits (seed 42).

## Pipeline

1. **Data preparation:** exploratory analysis, removal of empty and duplicate texts, stratified split, and sanity checks.
2. **Baseline:** text cleaning (lowercasing, punctuation and NLTK stop-word removal), TF-IDF (unigrams and bigrams, `min_df = 2`, 100,000 features), and Linear SVC. C is chosen from {0.1, 1, 10} by validation F1.
3. **Transformers:** `bert-base-uncased`, `distilbert-base-uncased`, and `roberta-base`, fine-tuned with the same code. Settings:
   - maximum length 256 tokens, batch size 32
   - AdamW (weight decay 0.01), 10% linear warm-up then linear decay
   - dropout 0.1, gradient clipping 1.0, fp16
   - learning rate chosen from {2e-5, 3e-5, 5e-5} on the tuning subset (2 epochs, by validation F1)
   - final training for up to 3 epochs with early stopping (patience 1)
4. **Evaluation:** test-set metrics, confusion matrices, ROC curves, loss curves, efficiency, McNemar tests, and precision at realistic prevalence.
5. **Explainability:** SHAP on the same 200 emails for every Transformer, Jaccard overlap of the top-20 terms, and a deletion test (removing the top-5 and top-10 SHAP words versus random words).

## Results (held-out test set, 8,208 emails)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FP | FN |
|---|---|---|---|---|---|---|---|
| TF-IDF + Linear SVC | 0.9920 | 0.9902 | 0.9944 | 0.9923 | 0.9993 | 42 | 24 |
| BERT | 0.9944 | 0.9942 | 0.9951 | 0.9946 | 0.9996 | 25 | 21 |
| DistilBERT | 0.9944 | 0.9946 | 0.9946 | 0.9946 | 0.9996 | 23 | 23 |
| RoBERTa | **0.9948** | **0.9963** | 0.9937 | **0.9950** | **0.9998** | 16 | 27 |

| Model | Parameters | Training time (min) | Peak GPU memory (MB) | Latency (ms/email, batch 1) | F1 retained vs. BERT |
|---|---|---|---|---|---|
| TF-IDF + Linear SVC | 100,001 | 0.05 (CPU) | – | not measured | 99.77% |
| BERT | 109,483,778 | 39.31 | 4,696 | 13.37 | 100.00% |
| DistilBERT | 66,955,010 | 20.84 | 2,535 | 7.00 | 100.00% |
| RoBERTa | 124,647,170 | 81.96 | 6,480 | 12.12 | 100.03% |

**Main findings**

- **DistilBERT matches BERT's F1 (0.9946).** It does so with 39% fewer parameters, about half the training time, and 1.9× faster inference.
- **RoBERTa has the highest F1 and the fewest false positives.** However, the McNemar tests show that no pair of models differs significantly after Holm correction (smallest adjusted p = 0.077). The Transformers' gain over the baseline (20–23 emails out of 8,208) is consistent but too small to confirm statistically.
- **SHAP explanations are faithful.** Removing the 10 highest-ranked SHAP words lowers confidence in the predicted class by 11.10, 10.10, and 8.51 percentage points for BERT, DistilBERT, and RoBERTa. Removing 10 random words lowers it by only 0.55, 1.08, and 2.02 points.
- **The models partly learn where an email came from.** The highest-ranked terms include source and date cues, for example *enron*, years, names, and e-mail addresses, so performance on emails from an unseen source may be lower.

## Repository structure

```
├── README.md
├── config.yaml                   # shared settings for all models
├── requirements.txt
├── Code/
│   ├── CSC403_Combined_NEW.ipynb # FINAL notebook: all six sections, with the final fixes
│   └── 01_ … 06_ … .ipynb        # original per-section notebooks (reference only)
├── Data_Processed/               # train, val, test, tune_subset, explain_sample
├── Results/
│   ├── data/                     # EDA statistics and split table
│   ├── baseline/                 # test predictions, top-20 SVC terms, run_info.json
│   ├── bert/ distilbert/ roberta/   # tuning, training logs, predictions, efficiency, SHAP values, deletion test
│   └── evaluation/               # metric tables, McNemar, efficiency, important terms, deletion summary
└── figures/                      # confusion matrices, ROC curves, loss curves, F1 vs. training time
```

## Notebooks

`Code/CSC403_Combined_NEW.ipynb` is the **final, corrected version** of the code and contains all six sections (01 data preparation, 02 baseline, 03 BERT, 04 DistilBERT, 05 RoBERTa, 06 evaluation). The final fixes were made in this file:

- the baseline searches all three C values (0.1, 1 and 10) before selecting C = 10;
- the deletion test measures the probability drop in the direction of the predicted class;
- the McNemar tests include Holm-adjusted p-values;
- all sections use the same project paths, and `requirements.txt` includes PyTorch.

The separate notebooks `01`–`06` are the original per-section versions written during development. They do not contain these fixes and are kept for reference only. **Use `CSC403_Combined_NEW.ipynb` to reproduce the results.**

## How to run

Every section of `CSC403_Combined_NEW.ipynb` starts with the same *project folder* block, so all sections read and write this layout:

```
csc403_project/
├── data/processed/   train.csv val.csv test.csv tune_subset.csv explain_sample.csv
├── config.yaml  requirements.txt
├── results/  figures/
```

**From this repository:** copy `Data_Processed/` to `csc403_project/data/processed/`, `Results/` to `csc403_project/results/`, and `config.yaml` and `requirements.txt` to `csc403_project/`.

**Choose where the project folder is**
- **Local or Kaggle:** put `csc403_project/` next to the notebook. That is the default location.
- **Google Colab with Drive:** run this cell first.
  ```python
  from google.colab import drive
  drive.mount('/content/drive')
  import os
  os.environ["CSC403_BASE"] = "/content/drive/MyDrive/<path>/csc403_project"
  ```
- **Anywhere else:** set the `CSC403_BASE` environment variable to the folder.

**Order of the sections**
1. **01 Data Preparation:** downloads the dataset with `kagglehub` and creates the splits.
2. **02 Baseline:** runs on a CPU in a few minutes.
3. **03–05 Transformers:** each one needs a GPU (developed on Colab and Kaggle, NVIDIA Tesla T4).
4. **06 Evaluation:** needs the `results/` folders of all four models.

Install the dependencies with `pip install -r requirements.txt`.

> **Hardware note.** BERT and DistilBERT were trained on one Tesla T4 with batch size 32. RoBERTa was trained on Kaggle with two T4 GPUs in data-parallel mode, so its effective batch size was 64 and its training time is not strictly comparable.

## Limitations

- Each model was trained once (seed 42), so the variance across seeds is unknown.
- Only the learning rate was tuned.
- Emails are truncated to 256 tokens, which affects about 28% of training emails.
- The positive class mixes spam with phishing.
- The training and test sets share the same source corpora, so cross-source generalisation was not tested.

## Reference

Al-Subaiey, A.; Al-Thani, M.; Alam, N.A.; Antora, K.F.; Khandakar, A.; Zaman, S.M.A.U. Novel Interpretable and Robust Web-Based AI Platform for Phishing Email Detection. *Comput. Electr. Eng.* **2024**, *120*, 109625. https://doi.org/10.1016/j.compeleceng.2024.109625
