"""Train, evaluate, and save the Email Spam Detection Naive Bayes model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import BernoulliNB, ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline

from text_utils import clean_email_text

matplotlib.use("Agg")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "spam_ham_dataset.csv"
MODEL_DIR = BASE_DIR / "model"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = MODEL_DIR / "spam_classifier.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"


def load_dataset(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load and standardize the labeled email dataset."""
    df = pd.read_csv(csv_path)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    df = df.dropna(subset=["text", "label_num"]).copy()
    df["label_num"] = df["label_num"].astype(int)
    df["label"] = df["label"].astype(str).str.lower().str.strip()
    df["clean_text"] = df["text"].apply(clean_email_text)
    df = df[df["clean_text"].str.len() > 0].drop_duplicates(subset=["clean_text", "label_num"])
    df = df.reset_index(drop=True)
    return df


def build_candidate_pipelines() -> Dict[str, Pipeline]:
    """Create candidate Naive Bayes pipelines to compare."""
    return {
        "MultinomialNB + CountVectorizer": Pipeline(
            [
                (
                    "vectorizer",
                    CountVectorizer(
                        stop_words="english",
                        ngram_range=(1, 2),
                        min_df=2,
                        max_features=15000,
                    ),
                ),
                ("classifier", MultinomialNB(alpha=0.5)),
            ]
        ),
        "MultinomialNB + TF-IDF": Pipeline(
            [
                (
                    "vectorizer",
                    TfidfVectorizer(
                        stop_words="english",
                        ngram_range=(1, 2),
                        min_df=2,
                        max_features=15000,
                        sublinear_tf=True,
                    ),
                ),
                ("classifier", MultinomialNB(alpha=0.2)),
            ]
        ),
        "ComplementNB + TF-IDF": Pipeline(
            [
                (
                    "vectorizer",
                    TfidfVectorizer(
                        stop_words="english",
                        ngram_range=(1, 2),
                        min_df=2,
                        max_features=15000,
                        sublinear_tf=True,
                    ),
                ),
                ("classifier", ComplementNB(alpha=0.3)),
            ]
        ),
        "BernoulliNB + CountVectorizer": Pipeline(
            [
                (
                    "vectorizer",
                    CountVectorizer(
                        stop_words="english",
                        ngram_range=(1, 2),
                        min_df=2,
                        max_features=15000,
                        binary=True,
                    ),
                ),
                ("classifier", BernoulliNB(alpha=0.5)),
            ]
        ),
    }


def extract_top_informative_words(pipeline: Pipeline, top_n: int = 20) -> Dict[str, List[Dict[str, Any]]]:
    """Extract words with highest log-likelihood ratio between spam and ham."""
    vectorizer = pipeline.named_steps["vectorizer"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = np.array(vectorizer.get_feature_names_out())

    if not hasattr(classifier, "feature_log_prob_"):
        return {"spam_words": [], "ham_words": []}

    log_prob = classifier.feature_log_prob_
    # Note: ComplementNB stores normalized complement weights, whereas MultinomialNB/BernoulliNB
    # store log P(feature | class) directly with class order [0=ham, 1=spam].
    if isinstance(classifier, ComplementNB):
        # Lower complement weight means stronger association with the class.
        score = log_prob[0] - log_prob[1]
    else:
        score = log_prob[1] - log_prob[0]

    spam_idx = np.argsort(score)[-top_n:][::-1]
    ham_idx = np.argsort(score)[:top_n]

    spam_words = [
        {"word": str(feature_names[i]), "score": round(float(score[i]), 4)}
        for i in spam_idx
    ]
    ham_words = [
        {"word": str(feature_names[i]), "score": round(float(-score[i]), 4)}
        for i in ham_idx
    ]
    return {"spam_words": spam_words, "ham_words": ham_words}


def save_plots(
    df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    best_model_name: str,
    top_words: Dict[str, List[Dict[str, Any]]],
) -> None:
    """Generate and save publication-ready evaluation plots."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Class Distribution
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    counts = df["label"].value_counts().reindex(["ham", "spam"])
    bars = ax.bar(["Legitimate (Ham)", "Spam"], counts.values, color=["#16A34A", "#DC2626"], width=0.55)
    for bar, count in zip(bars, counts.values):
        pct = count / len(df) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + len(df) * 0.015,
            f"{count:,} ({pct:.1f}%)",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Email Dataset Class Distribution", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Emails")
    ax.set_ylim(0, counts.max() * 1.18)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted Ham", "Predicted Spam"],
        yticklabels=["Actual Ham", "Actual Spam"],
        cbar=False,
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix\n{best_model_name}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 3. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(fpr, tpr, color="#2563EB", lw=2.5, label=f"{best_model_name} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#94A3B8", lw=1.2, linestyle="--", label="Random Baseline")
    ax.fill_between(fpr, tpr, alpha=0.1, color="#2563EB")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Email Spam Detection", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "roc_curve.png", dpi=150)
    plt.close(fig)

    # 4. Model Comparison
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    melted = comparison_df.melt(
        id_vars="model",
        value_vars=["accuracy", "precision", "recall", "f1_score"],
        var_name="metric",
        value_name="score",
    )
    metric_labels = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1_score": "F1-Score",
    }
    melted["metric"] = melted["metric"].map(metric_labels)
    sns.barplot(data=melted, x="model", y="score", hue="metric", ax=ax, palette="Set2")
    ax.set_ylim(0.75, 1.02)
    ax.set_title("Naive Bayes Model Comparison", fontsize=13, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=15)
    ax.legend(loc="lower right", ncol=2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    # 5. Top Spam vs Ham Words
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    spam_df = pd.DataFrame(top_words["spam_words"][:15]).sort_values("score", ascending=True)
    ham_df = pd.DataFrame(top_words["ham_words"][:15]).sort_values("score", ascending=True)

    axes[0].barh(spam_df["word"], spam_df["score"], color="#DC2626")
    axes[0].set_title("Top Spam Indicator Words", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Log-Odds Score")

    axes[1].barh(ham_df["word"], ham_df["score"], color="#16A34A")
    axes[1].set_title("Top Legitimate (Ham) Indicator Words", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Log-Odds Score")

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "top_words.png", dpi=150)
    plt.close(fig)


def train_and_save() -> Dict[str, Any]:
    """Run full training, model comparison, evaluation, and artifact saving."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset(DATA_PATH)
    X = df["clean_text"].astype(str).to_numpy(dtype=object)
    y = df["label_num"].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Pre-build and fit vectorizers once per feature representation for fast CV & tuning
    # (note: CV folds below only touch X_train; we keep each fold's vectorization clean inside
    #  a shared vectorizer check only for hyperparameter alpha tuning after comparison).
    vectorizers = {
        "count": CountVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
            max_features=15000,
        ),
        "tfidf": TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
            max_features=15000,
            sublinear_tf=True,
        ),
        "count_binary": CountVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
            max_features=15000,
            binary=True,
        ),
    }

    vec_train = {}
    vec_test = {}
    for key, vec in vectorizers.items():
        vec_train[key] = vec.fit_transform(X_train)
        vec_test[key] = vec.transform(X_test)

    specs = [
        ("MultinomialNB + CountVectorizer", "count", MultinomialNB(alpha=0.5)),
        ("MultinomialNB + TF-IDF", "tfidf", MultinomialNB(alpha=0.2)),
        ("ComplementNB + TF-IDF", "tfidf", ComplementNB(alpha=0.3)),
        ("BernoulliNB + CountVectorizer", "count_binary", BernoulliNB(alpha=0.5)),
    ]

    results = []
    fitted_specs = {}

    for name, vec_key, clf in specs:
        X_tr_v, X_te_v = vec_train[vec_key], vec_test[vec_key]
        cv_f1 = cross_val_score(clf, X_tr_v, y_train, cv=cv, scoring="f1").mean()
        clf.fit(X_tr_v, y_train)
        y_pred = clf.predict(X_te_v)
        y_proba = clf.predict_proba(X_te_v)[:, 1]

        results.append(
            {
                "model": name,
                "cv_f1": round(float(cv_f1), 4),
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision": round(float(precision_score(y_test, y_pred)), 4),
                "recall": round(float(recall_score(y_test, y_pred)), 4),
                "f1_score": round(float(f1_score(y_test, y_pred)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
            }
        )
        fitted_specs[name] = (vec_key, clf)

    comparison_df = pd.DataFrame(results).sort_values(
        by=["f1_score", "accuracy", "roc_auc"], ascending=False
    ).reset_index(drop=True)

    best_base_name = comparison_df.loc[0, "model"]
    best_vec_key, best_clf = fitted_specs[best_base_name]

    # Tune Laplace smoothing alpha directly on vectorized training features (fast & exact)
    param_grid = {"alpha": [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0]}
    grid = GridSearchCV(best_clf, param_grid, cv=cv, scoring="f1", n_jobs=1)
    grid.fit(vec_train[best_vec_key], y_train)

    best_alpha = float(grid.best_params_["alpha"])
    best_pipe = Pipeline(
        [
            ("vectorizer", vectorizers[best_vec_key]),
            ("classifier", grid.best_estimator_),
        ]
    )
    best_pred = best_pipe.predict(X_test)
    best_proba = best_pipe.predict_proba(X_test)[:, 1]
    best_row = {
        "model": f"{best_base_name} (alpha={best_alpha})",
        "cv_f1": round(float(grid.best_score_), 4),
        "accuracy": round(float(accuracy_score(y_test, best_pred)), 4),
        "precision": round(float(precision_score(y_test, best_pred)), 4),
        "recall": round(float(recall_score(y_test, best_pred)), 4),
        "f1_score": round(float(f1_score(y_test, best_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, best_proba)), 4),
    }
    best_model_name = best_row["model"]

    cm = confusion_matrix(y_test, best_pred)
    fpr, tpr, _ = roc_curve(y_test, best_proba)
    # Downsample ROC points for compact JSON storage
    step = max(1, len(fpr) // 100)
    roc_points = {
        "fpr": [round(float(v), 4) for v in fpr[::step]] + ([1.0] if fpr[-1] != 1.0 else []),
        "tpr": [round(float(v), 4) for v in tpr[::step]] + ([1.0] if tpr[-1] != 1.0 else []),
    }

    top_words = extract_top_informative_words(best_pipe, top_n=25)
    save_plots(df, comparison_df, y_test, best_pred, best_proba, best_model_name, top_words)

    joblib.dump(best_pipe, MODEL_PATH)

    metrics_payload: Dict[str, Any] = {
        "best_model": best_model_name,
        "dataset": {
            "total_emails": int(len(df)),
            "train_emails": int(len(X_train)),
            "test_emails": int(len(X_test)),
            "ham_count": int((df["label_num"] == 0).sum()),
            "spam_count": int((df["label_num"] == 1).sum()),
            "ham_pct": round(float((df["label_num"] == 0).mean() * 100), 2),
            "spam_pct": round(float((df["label_num"] == 1).mean() * 100), 2),
        },
        "best_metrics": best_row,
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_test, best_pred, target_names=["Legitimate (Ham)", "Spam"], output_dict=True
        ),
        "model_comparison": comparison_df.to_dict(orient="records"),
        "roc_curve": roc_points,
        "top_words": top_words,
        "vocabulary_size": int(len(best_pipe.named_steps["vectorizer"].vocabulary_)),
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"Best model: {best_model_name}")
    print(f"Accuracy:   {best_row['accuracy']:.4f}")
    print(f"Precision:  {best_row['precision']:.4f}")
    print(f"Recall:     {best_row['recall']:.4f}")
    print(f"F1-Score:   {best_row['f1_score']:.4f}")
    print(f"ROC-AUC:    {best_row['roc_auc']:.4f}")
    print(f"Saved model to:   {MODEL_PATH}")
    print(f"Saved metrics to: {METRICS_PATH}")
    return metrics_payload


if __name__ == "__main__":
    train_and_save()
