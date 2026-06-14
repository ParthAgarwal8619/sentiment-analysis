"""
train_model.py
--------------
NLP Pipeline for Tweet Sentiment Analysis
Run: python train_model.py
"""

import os, sys, json, pickle, warnings, subprocess
warnings.filterwarnings("ignore")

# ── Auto-install NLTK data ─────────────────────────────────────────────────────
import nltk

def download_nltk():
    resources = ['stopwords', 'punkt', 'punkt_tab', 'wordnet',
                 'averaged_perceptron_tagger', 'vader_lexicon', 'omw-1.4']
    print("📥 Checking NLTK resources...")
    for r in resources:
        try:
            nltk.download(r, quiet=True)
        except Exception:
            pass
    print("   NLTK resources ready.\n")

download_nltk()

import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ── Config ─────────────────────────────────────────────────────────────────────
BASE      = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE, "data", "tweets.csv")
MODEL_DIR = os.path.join(BASE, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

LABELS    = ["negative", "neutral", "positive"]
LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2}

# ── NLP Setup ──────────────────────────────────────────────────────────────────
stop_words = set(stopwords.words("english"))
KEEP_WORDS = {"not","no","never","very","too","but","however","although","yet","against"}
stop_words -= KEEP_WORDS
lemmatizer = WordNetLemmatizer()


def clean_tweet(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^\w\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    try:
        tokens = word_tokenize(text)
    except Exception:
        tokens = text.split()
    tokens = [lemmatizer.lemmatize(t) for t in tokens
              if t not in stop_words and len(t) > 1]
    return " ".join(tokens)


# ── Load Data ──────────────────────────────────────────────────────────────────
print("📂 Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"   Shape: {df.shape}")
print(f"   Distribution:\n{df['sentiment'].value_counts().to_string()}\n")

print("🔧 Preprocessing tweets with NLTK...")
df["clean_tweet"] = df["tweet"].apply(clean_tweet)

X = df["clean_tweet"]
y = df["sentiment"].map(LABEL_MAP)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print(f"   Train: {len(X_train)}  |  Test: {len(X_test)}\n")

# ── TF-IDF ────────────────────────────────────────────────────────────────────
vectorizer = TfidfVectorizer(
    max_features=8000, ngram_range=(1, 2),
    sublinear_tf=True, min_df=2, max_df=0.95)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)
print(f"🔢 TF-IDF vocab size: {len(vectorizer.vocabulary_)}\n")

# ── Train Classifiers ─────────────────────────────────────────────────────────
classifiers = {
    "Logistic Regression": LogisticRegression(max_iter=500, C=1.5, random_state=42),
    "Linear SVM":          LinearSVC(max_iter=2000, C=1.0, random_state=42),
    "Multinomial NB":      MultinomialNB(alpha=0.3),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
}

results = {}
print("🚀 Training classifiers...\n")
for name, clf in classifiers.items():
    clf.fit(X_train_vec, y_train)
    y_pred = clf.predict(X_test_vec)
    acc    = accuracy_score(y_test, y_pred) * 100
    results[name] = {"clf": clf, "acc": acc, "preds": y_pred}
    print(f"  ✓ {name:<25} Accuracy: {acc:.2f}%")

best_name = max(results, key=lambda k: results[k]["acc"])
best_clf  = results[best_name]["clf"]
best_acc  = results[best_name]["acc"]
best_pred = results[best_name]["preds"]
print(f"\n🏆 Best: {best_name} ({best_acc:.2f}%)\n")
print(classification_report(y_test, best_pred, target_names=LABELS))

# ── Plot ──────────────────────────────────────────────────────────────────────
try:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Sentiment Analysis — {best_name}", fontsize=14, fontweight="bold")
    cm = confusion_matrix(y_test, best_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=LABELS, yticklabels=LABELS, ax=axes[0])
    axes[0].set_title("Confusion Matrix")
    axes[0].set_ylabel("Actual"); axes[0].set_xlabel("Predicted")
    accs = [results[n]["acc"] for n in classifiers]
    bars = axes[1].bar(list(classifiers.keys()), accs,
                       color=["#6ee7b7" if n == best_name else "#4b5563" for n in classifiers])
    axes[1].set_title("Model Comparison"); axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 105); axes[1].tick_params(axis="x", rotation=15)
    for bar, acc in zip(bars, accs):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                     f"{acc:.1f}%", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "evaluation.png"), dpi=120, bbox_inches="tight")
    print("📈 Plot saved → models/evaluation.png")
except Exception as e:
    print(f"  (plot skipped: {e})")

# ── Save ──────────────────────────────────────────────────────────────────────
clf_path = os.path.join(MODEL_DIR, "sentiment_model.pkl")
vec_path = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
with open(clf_path, "wb") as f: pickle.dump(best_clf, f)
with open(vec_path, "wb") as f: pickle.dump(vectorizer, f)

meta = {
    "best_model": best_name,
    "accuracy":   round(best_acc, 2),
    "labels":     LABELS,
    "label_map":  LABEL_MAP,
    "vocab_size": len(vectorizer.vocabulary_),
    "all_results": {n: round(r["acc"], 2) for n, r in results.items()},
}
with open(os.path.join(MODEL_DIR, "meta.json"), "w") as f:
    json.dump(meta, f, indent=2)

print(f"💾 Model saved     → {clf_path}")
print(f"💾 Vectorizer      → {vec_path}")
print(f"\n✅ Training complete! Run: python app.py")
