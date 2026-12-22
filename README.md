# 🛡️ Email Spam Detection System (Naive Bayes)

[![Live App](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://mail-spam-detector-nb.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.7.2-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

**Live Web App:** https://mail-spam-detector-nb.streamlit.app/

A complete, ready-to-use, deployable **AI Lab Project** that classifies emails as **Spam** or **Legitimate (Ham)** using **text features, word frequencies (CountVectorizer / TF-IDF), and Naive Bayes**.

Includes:
- 📓 **Executed Jupyter Notebook** (`email_spam_detection.ipynb`) — Full EDA, word clouds, model comparison, Laplace smoothing tuning, confusion matrix, ROC curve, feature importance, error analysis, and unseen email testing.
- 🌐 **Deployable Streamlit Web App** (`app.py`) — Real-time email classifier, word-level Naive Bayes explanation, batch CSV tester, performance dashboard, and "How It Works" page.
- ⚙️ **Reproducible Training Script** (`train_model.py`) — Trains & compares 4 Naive Bayes pipelines, saves the best model (`model/spam_classifier.joblib`), metrics (`model/metrics.json`), and charts (`outputs/*.png`).
- 📊 **Bundled Labeled Dataset** (`data/spam_ham_dataset.csv`) — Real Enron-derived email spam/ham dataset (works 100% offline).

---

## 📁 Project Structure

```text
email-spam-detection/
├── app.py                        # Deployable Streamlit web application
├── email_spam_detection.ipynb    # Complete AI Lab Jupyter Notebook (with outputs)
├── train_model.py                # Reproducible training & evaluation script
├── text_utils.py                 # Shared text cleaning & diagnostic helpers
├── data/
│   └── spam_ham_dataset.csv      # Labeled email spam/ham dataset
├── model/
│   ├── spam_classifier.joblib    # Saved best Naive Bayes pipeline
│   └── metrics.json              # Saved evaluation metrics & top words
├── outputs/                      # Generated evaluation plots (PNG)
├── .streamlit/config.toml        # Streamlit UI theme configuration
├── requirements.txt              # Lightweight dependencies for cloud deploy
└── requirements-dev.txt          # Full dependencies including Jupyter Notebook
```

---

## 🚀 Quick Start (Local)

### 1. Activate the virtual environment (Windows PowerShell)
```powershell
cd C:\Users\zaina\.gemini\antigravity\scratch\email-spam-detection
.\.venv\Scripts\Activate.ps1
```

*(If creating a fresh environment on another machine:)*
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

### 2. Open the Jupyter Notebook (for your AI Lab)
```powershell
jupyter notebook email_spam_detection.ipynb
```

### 3. Run the Training Script (optional — model is already trained)
```powershell
python train_model.py
```

### 4. Launch the Web App Locally
```powershell
streamlit run app.py
```
Then open the URL shown in your terminal (usually `http://localhost:8501`).

---

## ☁️ Deploy Online for Free (Streamlit Community Cloud)

1. Create a new repository on **GitHub** (e.g., `email-spam-detection`).
2. Push this project folder to GitHub:
   ```powershell
   git init
   git add .
   git commit -m "Initial commit: Email Spam Detection System (Naive Bayes)"
   git branch -M main
   git remote add origin https://github.com/<your-username>/email-spam-detection.git
   git push -u origin main
   ```
3. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
4. Click **"New app"** and select:
   - **Repository:** `<your-username>/email-spam-detection`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Click **"Deploy!"** — Streamlit Community Cloud will automatically install `requirements.txt` and give you a public live URL to share with your professor!

---

## 🧠 Algorithm Overview (Naive Bayes)

1. **Preprocessing & Feature Extraction:** Lowercase text, remove `Subject:` header marker, replace URLs (`urltoken`) & email addresses (`emailtoken`), strip punctuation, remove English stop words, and extract unigram + bigram word-frequency / TF-IDF features.
2. **Naive Bayes Comparison:** Evaluates `MultinomialNB + CountVectorizer`, `MultinomialNB + TF-IDF`, `ComplementNB + TF-IDF`, and `BernoulliNB + CountVectorizer` using stratified 5-fold cross-validation and an 80/20 stratified test split.
3. **Explainability:** Displays per-word log-odds contribution showing which exact words pushed an email toward **Spam** or **Legitimate (Ham)**.

---

## License & Dataset Credit
Built for educational use in an AI Lab course. Dataset: `spam_ham_dataset.csv` (Enron-derived labeled email spam/ham corpus).
