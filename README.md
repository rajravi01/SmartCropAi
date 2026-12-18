# SmartCrop AI — AI-Based Smart Crop Recommendation System

**Doomsnight: ML Sprint 2026 | Tier 1 (Easy) — Problem Statement 02: AI-Based Smart Crop Recommendation System**

SmartCrop AI is a data-driven decision-support prototype that recommends suitable crops from **7 soil and climate inputs** (`N`, `P`, `K`, `temperature`, `humidity`, `pH`, and `rainfall`), validates out-of-range measurements, displays a **Top-3 ranked shortlist with model suitability scores**, explains which soil/weather parameters matched best, and provides responsible-use guidance.

---

## System Architecture

```
User (Farmer / Agronomist)
   │
   ▼
Streamlit Web Interface (7 Soil & Weather Inputs)
   │
   ▼
Input Validation & Range Guard (Checks Missing / Out-of-Range Values)
   │
   ▼
Trained Multi-Class ML Pipeline (22 Crops, Stratified 80/20 + 5-Fold CV)
   │
   ▼
Top-3 Ranked Crop Recommendations + Input Match Explanation + Disclaimer
```

---

## Held-Out Model Evaluation (22 Crops, n = 440 Test Samples)

| Model | Top-1 Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Top-3 Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Decision Tree | 92.05% | 92.96% | 92.05% | 92.11% | 97.05% |
| k-Nearest Neighbours (k=7) | 92.73% | 93.31% | 92.73% | 92.49% | 98.86% |
| **Random Forest (Selected)** | **96.59%** | **96.79%** | **96.59%** | **96.52%** | **99.77%** |
| Gaussian Naive Bayes | 97.50% | 97.67% | 97.50% | 97.47% | 100.00% |

- **5-Fold Cross-Validation Accuracy (Random Forest):** `95.18%`
- **Why Random Forest is Selected for Production:** Delivers `96.59%` Top-1 and `99.77%` Top-3 accuracy while offering native feature-importance explainability and robustness to non-Gaussian real-world soil outliers.

---

## Quickstart

```bash
pip install -r requirements.txt
python train.py
python -m tests.test_crop
streamlit run streamlit_app.py
```

---

## Limitations & Responsible Use

This tool is a **preliminary decision-support prototype**, not a replacement for laboratory soil testing, local agricultural extension officers, or live market-price advisory. Model suitability scores reflect dataset similarity rather than guaranteed yield probabilities.
