"""Deployable Streamlit Web Application for the Email Spam Detection System."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.naive_bayes import ComplementNB

from text_utils import clean_email_text, combine_email, extract_email_stats

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "spam_classifier.joblib"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"
OUTPUT_DIR = BASE_DIR / "outputs"

st.set_page_config(
    page_title="Email Spam Detection System | Naive Bayes",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #2563EB 100%);
        color: white;
        padding: 1.5rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
    }
    .hero-banner h1 { margin: 0 0 0.35rem 0; font-size: 1.85rem; color: white; }
    .hero-banner p { margin: 0; color: #DBEAFE; font-size: 0.98rem; }
    .result-card {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin-top: 0.5rem;
        margin-bottom: 1rem;
        border-left: 6px solid;
    }
    .result-spam {
        background-color: #FEF2F2;
        border-left-color: #DC2626;
        color: #7F1D1D;
    }
    .result-ham {
        background-color: #F0FDF4;
        border-left-color: #16A34A;
        color: #14532D;
    }
    .result-title { font-size: 1.45rem; font-weight: 800; margin: 0 0 0.25rem 0; }
    .metric-card {
        background: white;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.1rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
    }
    .stage-card {
        background: white;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #2563EB;
        border-radius: 12px;
        padding: 1.1rem 1.2rem;
        height: 100%;
    }
    .chip-spam {
        display: inline-block;
        background: #FEE2E2;
        color: #991B1B;
        padding: 0.22rem 0.6rem;
        border-radius: 999px;
        font-size: 0.84rem;
        font-weight: 600;
        margin: 0.18rem;
    }
    .chip-ham {
        display: inline-block;
        background: #DCFCE7;
        color: #166534;
        padding: 0.22rem 0.6rem;
        border-radius: 999px;
        font-size: 0.84rem;
        font-weight: 600;
        margin: 0.18rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


SAMPLE_EMAILS = {
    "🎰 Lottery Spam": (
        "CONGRATULATIONS!! You Won $500,000 Cash Prize!",
        "Dear Winner, Your email address has been selected to claim a FREE cash prize of $500,000 USD! "
        "Click here immediately http://claim-free-prize.example.com and send your bank account details "
        "to process your urgent transfer. Limited time offer — act NOW!!!",
    ),
    "💊 Promo Spam": (
        "Lowest price meds online - 80% OFF today only",
        "Buy prescription medicine online with NO prescription needed! Fast discreet shipping worldwide. "
        "Visit our online store now and save big. Unsubscribe anytime.",
    ),
    "📅 Work Meeting (Ham)": (
        "Project status meeting moved to Thursday 2:00 PM",
        "Hi team, Please note that our weekly AI lab project review meeting has been rescheduled from "
        "Wednesday to Thursday at 2:00 PM in Room 304. I have attached the updated slides and dataset "
        "notes. Let me know if you have any questions before the meeting. Best regards, Sarah.",
    ),
    "🧾 Invoice Follow-up (Ham)": (
        "Re: Monthly gas delivery schedule for November",
        "Thanks for sending over the meter readings. I checked the updated volume nomination table and "
        "confirmed the numbers match last month's contract. Please let me know when the final report is ready.",
    ),
}


@st.cache_resource(show_spinner="Loading Naive Bayes model...")
def load_model_and_metrics():
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        from train_model import train_and_save

        train_and_save()
    model = joblib.load(MODEL_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return model, metrics


def explain_prediction(pipeline, cleaned_text: str, top_k: int = 10) -> pd.DataFrame:
    """Compute per-token Naive Bayes log-odds contributions for an email."""
    vectorizer = pipeline.named_steps["vectorizer"]
    classifier = pipeline.named_steps["classifier"]

    X_vec = vectorizer.transform([cleaned_text])
    feature_names = np.array(vectorizer.get_feature_names_out())
    nonzero_idx = X_vec.nonzero()[1]

    if len(nonzero_idx) == 0 or not hasattr(classifier, "feature_log_prob_"):
        return pd.DataFrame(columns=["token", "weight", "contribution", "direction"])

    log_prob = classifier.feature_log_prob_
    if isinstance(classifier, ComplementNB):
        log_odds = log_prob[0] - log_prob[1]
    else:
        log_odds = log_prob[1] - log_prob[0]

    weights = X_vec[0, nonzero_idx].toarray().ravel()
    contributions = weights * log_odds[nonzero_idx]
    tokens = feature_names[nonzero_idx]

    df_exp = pd.DataFrame(
        {
            "token": tokens,
            "weight": np.round(weights, 3),
            "contribution": np.round(contributions, 4),
        }
    )
    df_exp["abs_contrib"] = df_exp["contribution"].abs()
    df_exp["direction"] = np.where(df_exp["contribution"] > 0, "Spam", "Legitimate (Ham)")
    df_exp = (
        df_exp.sort_values("abs_contrib", ascending=False)
        .head(top_k)
        .drop(columns=["abs_contrib"])
        .reset_index(drop=True)
    )
    return df_exp


def render_hero():
    st.markdown(
        """
        <div class="hero-banner">
            <h1>🛡️ Email Spam Detection System</h1>
            <p>AI Lab Project · Naive Bayes Classifier using Text Features &amp; Word Frequencies · Real-Time Prediction &amp; Evaluation</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_classifier(model, metrics):
    render_hero()
    st.subheader("1. Try Quick Sample Emails")
    sample_cols = st.columns(len(SAMPLE_EMAILS))
    for col, (label, (subj, body)) in zip(sample_cols, SAMPLE_EMAILS.items()):
        if col.button(label, width="stretch"):
            st.session_state["email_subject"] = subj
            st.session_state["email_body"] = body

    st.subheader("2. Enter an Email to Classify")
    col_input, col_output = st.columns([1.15, 1], gap="large")

    with col_input:
        subject = st.text_input(
            "Email Subject",
            key="email_subject",
            placeholder="e.g., Congratulations! Claim your free reward",
        )
        body = st.text_area(
            "Email Body",
            key="email_body",
            height=220,
            placeholder="Paste the email content here...",
        )
        threshold = st.slider(
            "Spam Decision Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Emails with predicted spam probability ≥ threshold are flagged as SPAM.",
        )
        c1, c2 = st.columns([2, 1])
        analyze_clicked = c1.button("🔍 Analyze Email", type="primary", width="stretch")
        if c2.button("Clear", width="stretch"):
            st.session_state["email_subject"] = ""
            st.session_state["email_body"] = ""
            st.rerun()

    with col_output:
        raw_email = combine_email(subject, body)
        if analyze_clicked or raw_email.strip():
            if not raw_email.strip():
                st.info("Enter an email subject or body — or click one of the sample buttons above.")
                return

            cleaned = clean_email_text(raw_email)
            if not cleaned:
                st.warning("No analyzable text tokens found after cleaning. Please enter a valid message.")
                return

            spam_prob = float(model.predict_proba([cleaned])[0][1])
            ham_prob = 1.0 - spam_prob
            is_spam = spam_prob >= threshold

            if is_spam:
                st.markdown(
                    f"""
                    <div class="result-card result-spam">
                        <div class="result-title">🚫 SPAM DETECTED</div>
                        <div>This email exhibits strong spam patterns and should be filtered to the <strong>Spam Folder</strong>.</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="result-card result-ham">
                        <div class="result-title">✅ LEGITIMATE (HAM)</div>
                        <div>This email looks safe and belongs in the <strong>Inbox</strong>.</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            p1, p2 = st.columns(2)
            p1.metric("Spam Probability", f"{spam_prob * 100:.1f}%")
            p2.metric("Legitimate Probability", f"{ham_prob * 100:.1f}%")
            st.progress(spam_prob, text=f"Spam Risk Score: {spam_prob * 100:.1f}% (threshold: {threshold * 100:.0f}%)")

            stats = extract_email_stats(raw_email)
            st.markdown("#### Surface Text Diagnostics")
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Words", stats["words"])
            s2.metric("URLs", stats["urls"])
            s3.metric("Exclamations (!)", stats["exclamations"])
            s4.metric("Uppercase %", f"{stats['uppercase_ratio'] * 100:.1f}%")

            st.markdown("#### Why Did Naive Bayes Decide This?")
            exp_df = explain_prediction(model, cleaned, top_k=10)
            if not exp_df.empty:
                fig, ax = plt.subplots(figsize=(6.2, 3.6))
                plot_df = exp_df.sort_values("contribution", ascending=True)
                colors = ["#DC2626" if v > 0 else "#16A34A" for v in plot_df["contribution"]]
                ax.barh(plot_df["token"], plot_df["contribution"], color=colors)
                ax.axvline(0, color="#334155", linewidth=0.9)
                ax.set_xlabel("Log-Odds Contribution (← Ham | Spam →)")
                ax.set_title("Top Influential Words / Phrases", fontsize=11, fontweight="bold")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.caption("None of the entered words appeared in the trained vocabulary.")
        else:
            st.info(
                "👈 Paste an email on the left or click a quick sample button above to run real-time "
                "spam detection with Naive Bayes."
            )
            st.caption(
                f"Active model: **{metrics['best_model']}** · Vocabulary: **{metrics['vocabulary_size']:,} features** "
                f"· Test Accuracy: **{metrics['best_metrics']['accuracy'] * 100:.2f}%**"
            )


def page_batch(model):
    render_hero()
    st.subheader("Batch Email Classification")
    st.write(
        "Upload a CSV file containing an email text column (e.g., `text`, `email`, or `message`) "
        "to classify multiple emails at once and export the results."
    )

    sample_template = pd.DataFrame(
        {
            "subject": [
                "WIN FREE CASH NOW!!!",
                "Lab meeting agenda for tomorrow",
                "Urgent: verify your account immediately",
                "Updated syllabus and assignment deadline",
            ],
            "body": [
                "Click http://win-now.example.com to claim your $10,000 prize today!",
                "Hi everyone, let's meet at 10 AM in Lab 2 to discuss our Naive Bayes results.",
                "Your mailbox is suspended. Reply with your password to restore access immediately.",
                "Please submit the Jupyter notebook before Friday 5 PM.",
            ],
        }
    )
    st.download_button(
        "⬇️ Download Sample CSV Template",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="sample_emails_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded is None:
        return

    try:
        df_up = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        return

    st.write(f"Loaded **{len(df_up):,}** rows and columns: `{list(df_up.columns)}`")

    if {"subject", "body"}.issubset(df_up.columns):
        mode = st.radio(
            "Input column mode",
            ["Combine 'subject' + 'body'", "Select a single text column"],
            horizontal=True,
        )
    else:
        mode = "Select a single text column"

    if mode == "Combine 'subject' + 'body'":
        raw_texts = [combine_email(s, b) for s, b in zip(df_up["subject"].fillna(""), df_up["body"].fillna(""))]
    else:
        default_col = next((c for c in ["text", "email", "message", "body"] if c in df_up.columns), df_up.columns[0])
        text_col = st.selectbox("Choose the email text column", df_up.columns, index=list(df_up.columns).index(default_col))
        raw_texts = df_up[text_col].fillna("").astype(str).tolist()

    threshold = st.slider("Spam probability threshold", 0.10, 0.90, 0.50, 0.05, key="batch_thresh")

    if st.button("🚀 Classify All Emails", type="primary"):
        cleaned_list = [clean_email_text(t) for t in raw_texts]
        probs = model.predict_proba(cleaned_list)[:, 1]
        preds = np.where(probs >= threshold, "Spam", "Legitimate (Ham)")

        out_df = df_up.copy()
        out_df["predicted_label"] = preds
        out_df["spam_probability"] = np.round(probs, 4)

        spam_n = int((preds == "Spam").sum())
        ham_n = len(out_df) - spam_n
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Emails", f"{len(out_df):,}")
        m2.metric("Detected Spam", f"{spam_n:,} ({spam_n / len(out_df) * 100:.1f}%)")
        m3.metric("Legitimate (Ham)", f"{ham_n:,} ({ham_n / len(out_df) * 100:.1f}%)")

        st.dataframe(out_df, width="stretch")
        st.download_button(
            "⬇️ Download Predictions CSV",
            data=out_df.to_csv(index=False).encode("utf-8"),
            file_name="spam_predictions.csv",
            mime="text/csv",
        )


def page_performance(metrics):
    render_hero()
    ds = metrics["dataset"]
    bm = metrics["best_metrics"]

    st.subheader(f"Best Model: {metrics['best_model']}")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{bm['accuracy'] * 100:.2f}%")
    c2.metric("Precision", f"{bm['precision'] * 100:.2f}%")
    c3.metric("Recall", f"{bm['recall'] * 100:.2f}%")
    c4.metric("F1-Score", f"{bm['f1_score'] * 100:.2f}%")
    c5.metric("ROC-AUC", f"{bm['roc_auc']:.4f}")

    st.caption(
        f"Dataset: **{ds['total_emails']:,}** unique labeled emails "
        f"({ds['ham_count']:,} Ham / {ds['spam_count']:,} Spam) · "
        f"Train/Test Split: **{ds['train_emails']:,} / {ds['test_emails']:,}** (80/20 stratified) · "
        f"Vocabulary: **{metrics['vocabulary_size']:,}** n-grams"
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 Confusion Matrix & ROC", "⚖️ Model Comparison", "🔤 Top Keywords", "📋 Detailed Report"]
    )

    with tab1:
        col_a, col_b = st.columns(2)
        with col_a:
            cm = np.array(metrics["confusion_matrix"])
            fig, ax = plt.subplots(figsize=(5.2, 4.2))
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
            ax.set_title("Confusion Matrix (Test Set)", fontweight="bold")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col_b:
            roc = metrics["roc_curve"]
            fig, ax = plt.subplots(figsize=(5.4, 4.2))
            ax.plot(roc["fpr"], roc["tpr"], color="#2563EB", lw=2.5, label=f"AUC = {bm['roc_auc']:.4f}")
            ax.plot([0, 1], [0, 1], color="#94A3B8", lw=1.2, linestyle="--", label="Random")
            ax.fill_between(roc["fpr"], roc["tpr"], alpha=0.1, color="#2563EB")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title("ROC Curve", fontweight="bold")
            ax.legend(loc="lower right")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with tab2:
        comp_df = pd.DataFrame(metrics["model_comparison"])
        st.dataframe(
            comp_df.style.format(
                {
                    "cv_f1": "{:.4f}",
                    "accuracy": "{:.4f}",
                    "precision": "{:.4f}",
                    "recall": "{:.4f}",
                    "f1_score": "{:.4f}",
                    "roc_auc": "{:.4f}",
                }
            ).highlight_max(subset=["f1_score", "accuracy", "roc_auc"], color="#DCFCE7"),
            width="stretch",
        )
        img_path = OUTPUT_DIR / "model_comparison.png"
        if img_path.exists():
            st.image(str(img_path), caption="Comparison across Naive Bayes variants and text vectorizers", width="stretch")

    with tab3:
        top_w = metrics["top_words"]
        col_s, col_h = st.columns(2)
        with col_s:
            st.markdown("#### 🚫 Top Spam Indicator Words")
            chips = "".join(
                f"<span class='chip-spam'>{w['word']}</span>" for w in top_w["spam_words"][:20]
            )
            st.markdown(chips, unsafe_allow_html=True)
            spam_df = pd.DataFrame(top_w["spam_words"][:15]).sort_values("score", ascending=True)
            fig, ax = plt.subplots(figsize=(5.5, 4.3))
            ax.barh(spam_df["word"], spam_df["score"], color="#DC2626")
            ax.set_xlabel("Log-Odds Score")
            ax.set_title("Strongest Spam Features", fontweight="bold")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col_h:
            st.markdown("#### ✅ Top Legitimate (Ham) Words")
            chips = "".join(
                f"<span class='chip-ham'>{w['word']}</span>" for w in top_w["ham_words"][:20]
            )
            st.markdown(chips, unsafe_allow_html=True)
            ham_df = pd.DataFrame(top_w["ham_words"][:15]).sort_values("score", ascending=True)
            fig, ax = plt.subplots(figsize=(5.5, 4.3))
            ax.barh(ham_df["word"], ham_df["score"], color="#16A34A")
            ax.set_xlabel("Log-Odds Score")
            ax.set_title("Strongest Legitimate Features", fontweight="bold")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with tab4:
        rep_df = pd.DataFrame(metrics["classification_report"]).T
        st.dataframe(rep_df.style.format("{:.4f}"), width="stretch")
        dist_path = OUTPUT_DIR / "class_distribution.png"
        if dist_path.exists():
            st.image(str(dist_path), caption="Dataset Class Balance", width=560)


def page_about(metrics):
    render_hero()
    st.subheader("How the Email Spam Detection Model Works")

    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(
            """
            <div class="stage-card">
                <h4>1. Training Data &amp; Feature Extraction</h4>
                <p>Labeled emails (<strong>Spam</strong> vs <strong>Legitimate / Ham</strong>) are cleaned
                (lowercased, URLs/emails tokenized, punctuation removed) and converted into numeric
                word-frequency &amp; TF-IDF vectors (unigrams &amp; bigrams).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            """
            <div class="stage-card">
                <h4>2. Pattern Recognition (Naive Bayes)</h4>
                <p>Naive Bayes learns the conditional probability of each word given the class
                (<code>P(word | Spam)</code> vs <code>P(word | Ham)</code>) with Laplace smoothing
                (<code>α</code>) so unseen words never cause zero probabilities.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            """
            <div class="stage-card">
                <h4>3. Real-Time Prediction</h4>
                <p>New unseen emails pass through the exact same vectorizer and trained Naive Bayes
                model to compute posterior probabilities and route messages to the
                <strong>Inbox</strong> or <strong>Spam Folder</strong>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### Bayes' Theorem Applied to Email Filtering")
    st.latex(
        r"P(\text{Spam} \mid x_1, x_2, \dots, x_n) = \frac{P(\text{Spam}) \prod_{i=1}^{n} P(x_i \mid \text{Spam})}{P(x_1, x_2, \dots, x_n)}"
    )
    st.markdown(
        """
        Where:
        - $P(\\text{Spam})$ is the **prior probability** of an email being spam (estimated from the training set).
        - $P(x_i \\mid \\text{Spam})$ is the **likelihood** of observing word/n-gram $x_i$ in a spam email.
        - **Naive assumption:** given the email class, word occurrences are conditionally independent.
        - **Why it works so well:** Naive Bayes is fast, handles high-dimensional sparse text features effortlessly, gives calibrated decision rankings, and requires very little compute to train or deploy.
        """
    )

    st.markdown("### Tech Stack")
    st.markdown(
        f"""
        - **Algorithm:** Naive Bayes (`MultinomialNB`, `ComplementNB`, `BernoulliNB`) — best selected: **{metrics['best_model']}**
        - **Feature Extraction:** `CountVectorizer` & `TfidfVectorizer` (unigrams + bigrams, English stop-word removal)
        - **Experimentation:** Jupyter Notebook (`email_spam_detection.ipynb`)
        - **Web Deployment:** Streamlit (`app.py`)
        - **Dataset:** Labeled Enron-derived email spam/ham dataset (`data/spam_ham_dataset.csv`)
        """
    )


def main():
    model, metrics = load_model_and_metrics()

    with st.sidebar:
        st.markdown("## 🛡️ Spam Shield AI")
        st.caption("Project 8 · AI Lab Course")
        page = st.radio(
            "Navigation",
            [
                "🔍 Real-Time Classifier",
                "📂 Batch CSV Tester",
                "📊 Model Performance",
                "🧠 How It Works",
            ],
        )
        st.markdown("---")
        st.markdown("**Model Summary**")
        st.write(f"• Model: `{metrics['best_model']}`")
        st.write(f"• Accuracy: `{metrics['best_metrics']['accuracy'] * 100:.2f}%`")
        st.write(f"• F1-Score: `{metrics['best_metrics']['f1_score'] * 100:.2f}%`")
        st.write(f"• ROC-AUC: `{metrics['best_metrics']['roc_auc']:.4f}`")
        st.write(f"• Emails: `{metrics['dataset']['total_emails']:,}`")
        st.markdown("---")
        st.caption("Built with Python, Scikit-learn, Jupyter Notebook & Streamlit.")

    if page == "🔍 Real-Time Classifier":
        page_classifier(model, metrics)
    elif page == "📂 Batch CSV Tester":
        page_batch(model)
    elif page == "📊 Model Performance":
        page_performance(metrics)
    else:
        page_about(metrics)


if __name__ == "__main__":
    main()
