"""
predict.py
----------
Predict sentiment of any tweet from command line.

Usage:
  python predict.py "I love this new phone so much!"
  python predict.py                  # runs demo on sample tweets
"""

import os, sys, re, pickle, json
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

BASE      = os.path.dirname(os.path.abspath(__file__))
CLF_PATH  = os.path.join(BASE, "models", "sentiment_model.pkl")
VEC_PATH  = os.path.join(BASE, "models", "tfidf_vectorizer.pkl")
META_PATH = os.path.join(BASE, "models", "meta.json")

with open(CLF_PATH, "rb")  as f: clf        = pickle.load(f)
with open(VEC_PATH, "rb")  as f: vectorizer = pickle.load(f)
with open(META_PATH)       as f: meta       = json.load(f)

stop_words = set(stopwords.words("english"))
KEEP_WORDS = {"not","no","never","very","too","but","however","although","yet"}
stop_words -= KEEP_WORDS
lemmatizer = WordNetLemmatizer()

EMOJIS = {"positive": "😊", "negative": "😡", "neutral": "😐"}
COLORS = {"positive": "\033[92m", "negative": "\033[91m", "neutral": "\033[93m"}
RESET  = "\033[0m"

def clean(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^\w\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(t) for t in tokens
              if t not in stop_words and len(t) > 1]
    return " ".join(tokens)

def predict(tweet: str):
    cleaned = clean(tweet)
    vec     = vectorizer.transform([cleaned])
    pred    = clf.predict(vec)[0]
    label   = meta["labels"][pred]
    # get proba if available
    proba   = None
    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(vec)[0]
    elif hasattr(clf, "decision_function"):
        dvals = clf.decision_function(vec)[0]
        exp   = [2.718**v for v in dvals]
        s     = sum(exp)
        proba = [v/s for v in exp]
    return label, proba

def show(tweet, label, proba):
    c = COLORS.get(label, "")
    e = EMOJIS.get(label, "")
    print("\n" + "─"*50)
    print(f"  Tweet : {tweet[:80]}")
    print(f"  Result: {c}{e} {label.upper()}{RESET}")
    if proba is not None:
        print()
        for i, lbl in enumerate(meta["labels"]):
            pct = proba[i] * 100
            bar = "█" * int(pct / 3)
            col = COLORS.get(lbl, "")
            print(f"  {lbl:10s} {col}{bar:<34}{RESET} {pct:5.1f}%")
    print("─"*50)

DEMO_TWEETS = [
    "I absolutely love this new update! Amazing work 😍",
    "This service is terrible. Never coming back!",
    "Just saw the news about the company. Interesting I guess.",
    "My flight was cancelled and nobody helped me. Worst airline ever!",
    "Not sure how I feel about the new policy. Need to think more.",
    "Best concert I've attended in years! Life is good 🎶",
    "The app keeps crashing. So frustrating!",
    "Heard about the new product. Will check it out later.",
]

if __name__ == "__main__":
    if len(sys.argv) > 1:
        tweet = " ".join(sys.argv[1:])
        label, proba = predict(tweet)
        show(tweet, label, proba)
    else:
        print(f"\n🤖 Sentiment Classifier — Model: {meta['best_model']} ({meta['accuracy']}% accuracy)")
        print("Running demo on sample tweets...\n")
        for tweet in DEMO_TWEETS:
            label, proba = predict(tweet)
            show(tweet, label, proba)
