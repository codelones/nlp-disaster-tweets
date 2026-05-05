# 🌪️ NLP with Disaster Tweets — RoBERTa 5-Fold Ensemble

> **Kaggle Public Score: 0.84125** | Top ~5% on the Leaderboard

A complete NLP pipeline from TF-IDF baselines to a fine-tuned RoBERTa ensemble.
Every technique is explained and justified — built as a learning experience.

---

## 📊 Score Progression

| Version | Approach | Public Score |
|---------|----------|-------------|
| v1 | TF-IDF + Naive Bayes | ~0.60 |
| v2 | DistilBERT (cleaned text) | ~0.78 |
| v3 | RoBERTa (raw text, single model) | 0.83266 |
| **v4** | **RoBERTa 5-Fold Ensemble** | **0.84125** |

---

## 🔧 Pipeline

```
Raw Data
   │
   ├── 1. EDA
   │       ├── Target distribution
   │       ├── Tweet length analysis
   │       └── Sample tweet inspection
   │
   ├── 2. Text Cleaning (baseline only)
   │       ├── HTML entity decoding (&amp; → &)
   │       ├── URL removal
   │       ├── Mention removal (@user)
   │       ├── Hashtag removal (#tag)
   │       ├── Special character removal
   │       └── Stopword removal
   │
   ├── 3. TF-IDF Baseline
   │       ├── Logistic Regression — F1: 0.5466
   │       ├── LinearSVC          — F1: 0.5537
   │       └── Naive Bayes        — F1: 0.6035 (best baseline)
   │
   ├── 4. DistilBERT Fine-tuning
   │       └── Cleaned text, max_length=128 — Val F1: ~0.78
   │
   ├── 5. RoBERTa Fine-tuning
   │       └── Raw text, max_length=160 — Val F1: ~0.83
   │
   └── 6. 5-Fold CV Ensemble
           └── Average probabilities from 5 models — Public: 0.84125
```

---

## 🧠 Key Techniques & Learnings

### Raw Text > Cleaned Text for BERT
Hashtags like `#wildfire` and mentions like `@FEMA` carry disaster signals.
Cleaning text removes valuable information. BERT handles noise naturally.

### Why RoBERTa over DistilBERT?
RoBERTa was trained on 10x more data with better training procedures.
Result: better contextual understanding, better fine-tuning performance.

### Why 5-Fold Ensemble?
A single model's performance depends on which samples end up in validation.
5-Fold CV trains 5 models on different splits and averages their **probabilities** (not classes).
Soft voting captures model confidence and reduces variance.

### Submission Verification
Always check target distribution before submitting.
Our first submission had 375 positives out of 3263 — clearly wrong.
After fixing the test DataLoader, distribution was 1340/1923 — correct.

---

## 📦 Tech Stack

| Tool | Purpose |
|------|---------|
| `transformers` | RoBERTa, DistilBERT tokenizer and model |
| `torch` | Model training, DataLoader |
| `scikit-learn` | TF-IDF, baseline models, StratifiedKFold |
| `pandas / numpy` | Data manipulation |
| `matplotlib / seaborn` | Visualization |
| `nltk` | Stopword removal |

---

## 🚀 How to Run

### Option 1 — Kaggle (Recommended)
1. Open the notebook on Kaggle
2. Add `nlp-getting-started` dataset
3. Enable GPU T4
4. Run All

### Option 2 — Local
```bash
git clone https://github.com/codelones/nlp-disaster-tweets.git
cd nlp-disaster-tweets
pip install -r requirements.txt
```

---

## 📁 Repository Structure

```
nlp-disaster-tweets/
│
├── nlp_disaster_tweets_notebook.ipynb   # Main notebook
├── requirements.txt
└── README.md
```

---

## 📋 Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
torch
transformers
nltk
```

---

## 👤 About

**Hasan Pireci** — Statistics student at Eskişehir Osmangazi University (ESOGÜ), aspiring data scientist.

This is the second project in my ML learning journey. The first was
[House Prices Regression](https://github.com/codelones/house-prices-ml-kaggle) (Top 3%, score: 0.11893).

- 🐙 GitHub: [codelones](https://github.com/codelones)
- 📧 hasanpireci92@gmail.com
- 📍 Eskişehir, Turkey

---

## 📄 License

MIT License — feel free to use, modify, and share.
