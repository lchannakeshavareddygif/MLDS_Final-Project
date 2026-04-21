# 📰 Fake News Detection using NLP
**Machine Learning Project — Mid Review**  
RV University, Bangalore, India

---

## 👥 Team
| Name | USN |
|------|-----|
| Aanya Sampath | 1RUA24CSE0002 |
| L Channakeshava Reddy | 1RUA24CSE0217 |
| Pranav P | 1RUA24CSE0313 |
| Dhruv Gowda | 1RUA24CSE0131 |

---

## 📁 Project Structure
```
fake_news_detection/
├── Fake_News_Detection.ipynb   ← Main notebook (run this)
├── requirements.txt             ← Python dependencies
├── README.md                    ← This file
├── Fake.csv                     ← (download from Kaggle — optional)
└── True.csv                     ← (download from Kaggle — optional)
```

---

## ⚙️ Setup Instructions

### Step 1 — Install Python & Jupyter
Make sure you have Python 3.8+ installed. Then:
```bash
pip install jupyter notebook
```

### Step 2 — Install project dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — (Optional) Get the Kaggle Dataset
For the full ~44,000 article dataset:
1. Go to: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
2. Download `Fake.csv` and `True.csv`
3. Place both files in the **same folder** as the notebook

> ⚠️ If the CSV files are NOT found, the notebook automatically generates a
> representative synthetic dataset (4,000 articles) so all cells still run
> and produce valid results. The model logic and pipeline are identical.

### Step 4 — Launch Jupyter
```bash
jupyter notebook Fake_News_Detection.ipynb
```
Or with JupyterLab:
```bash
jupyter lab Fake_News_Detection.ipynb
```

---

## ▶️ How to Run the Notebook

1. Open `Fake_News_Detection.ipynb` in Jupyter
2. Click **Kernel → Restart & Run All** to execute every cell top-to-bottom
3. All outputs, charts, and metrics will appear inline

---

## ✅ Verification Checklist — How to confirm the notebook works

Run through this checklist after executing all cells:

| # | What to check | Expected result |
|---|---------------|-----------------|
| 1 | Cell 1 (imports) | Prints "✅ All imports successful!" |
| 2 | Cell 3 (dataset) | Prints dataset shape `(N, columns)` |
| 3 | Cell 4 (EDA) | Bar charts and histogram appear |
| 4 | Cell 5 (preprocessing) | Shows BEFORE/AFTER text for a sample article |
| 5 | Cell 6 (TF-IDF) | Prints vocabulary size and matrix shape |
| 6 | Cell 7 (training) | All 3 models train with accuracy printed |
| 7 | Cell 8 (evaluation) | Classification reports + comparison chart |
| 8 | Cell 9 (confusion) | 3 confusion matrix plots appear |
| 9 | Cell 9 (ROC) | ROC curve with AUC ≥ 0.90 for all models |
| 10 | Cell 10 (features) | Top 20 words for FAKE/REAL shown |
| 11 | Cell 10 (demo) | Sample articles predicted as FAKE ❌ or REAL ✅ |

### Expected Accuracy (approximate)
| Model | Expected Accuracy |
|-------|------------------|
| Naive Bayes | ~88–92% |
| Logistic Regression | ~91–95% |
| SVM (LinearSVC) | ~93–97% |

> Exact numbers vary slightly based on dataset (synthetic vs Kaggle).

### Saved Output Files
After a successful run, the following PNG files are saved in the notebook folder:
- `eda_plots.png` — class distribution, text length, subject breakdown
- `model_comparison.png` — accuracy and training time bar charts
- `confusion_matrices.png` — confusion matrix for each model
- `roc_curves.png` — ROC curve with AUC scores
- `top_features.png` — most discriminating TF-IDF features

---

## 🔬 Testing Your Own Article

In **Cell 11 (Live Prediction Demo)**, find this block:
```python
custom_article = (
    "Your news article text goes here..."
)
predict_news(custom_article)
```
Replace the string with any news headline or article body and re-run the cell.

For interactive input, uncomment:
```python
custom_article = input("Paste your news article here: ")
predict_news(custom_article)
```

---

## 📚 References
1. Enhanced Attention-Based Transformer for Fake News Detection (2025)  
   https://www.mdpi.com/2624-800X/5/3/43

2. Fake News Detection using CNN, NLP Models and Large Language Models (2025)  
   https://link.springer.com/article/10.1186/s40537-025-01093-x

3. Multimodal Fake News Detection using Large Language Models (2025)  
   https://arxiv.org/abs/2501.12422
