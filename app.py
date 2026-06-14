"""
app.py  —  Sentiment Analysis Web App
Run: python app.py  →  http://localhost:5001
"""

import os, re, json, pickle, random, warnings
warnings.filterwarnings("ignore")
from datetime import datetime

# ── Auto-download NLTK data before anything else ───────────────────────────────
import nltk
for _r in ['stopwords','punkt','punkt_tab','wordnet','vader_lexicon','omw-1.4']:
    try:
        nltk.download(_r, quiet=True)
    except Exception:
        pass

from flask import Flask, request, jsonify, render_template
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.sentiment import SentimentIntensityAnalyzer

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE      = os.path.dirname(os.path.abspath(__file__))
CLF_PATH  = os.path.join(BASE, "models", "sentiment_model.pkl")
VEC_PATH  = os.path.join(BASE, "models", "tfidf_vectorizer.pkl")
META_PATH = os.path.join(BASE, "models", "meta.json")

# ── Load model (with version-mismatch protection) ──────────────────────────────
def safe_load(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(path, "rb") as f:
            import pickle
            return pickle.load(f)

if not os.path.exists(CLF_PATH):
    print("ERROR: Model not found. Please run  python train_model.py  first.")
    raise SystemExit(1)

print("Loading model...")
clf        = safe_load(CLF_PATH)
vectorizer = safe_load(VEC_PATH)
with open(META_PATH) as f:
    meta = json.load(f)
print(f"Model loaded: {meta['best_model']} ({meta['accuracy']}% accuracy)")

# ── NLP setup ─────────────────────────────────────────────────────────────────
sia        = SentimentIntensityAnalyzer()
stop_words = set(stopwords.words("english"))
KEEP_WORDS = {"not","no","never","very","too","but","however","although","yet"}
stop_words -= KEEP_WORDS
lemmatizer = WordNetLemmatizer()

EMOJIS = {"positive":"😊","negative":"😡","neutral":"😐"}
COLORS = {"positive":"#6ee7b7","negative":"#f87171","neutral":"#fbbf24"}
history_log = []

# ── Preprocessing ─────────────────────────────────────────────────────────────
def clean(text: str) -> str:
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


def analyze(tweet: str) -> dict:
    cleaned  = clean(tweet)
    vec      = vectorizer.transform([cleaned])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred_idx = int(clf.predict(vec)[0])

    label = meta["labels"][pred_idx]

    if hasattr(clf, "predict_proba"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            proba = clf.predict_proba(vec)[0].tolist()
    elif hasattr(clf, "decision_function"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dv = clf.decision_function(vec)[0]
        exp   = [2.718**v for v in dv]
        s     = sum(exp)
        proba = [v/s for v in exp]
    else:
        proba = [0.0, 0.0, 0.0]
        proba[pred_idx] = 1.0

    vader = sia.polarity_scores(tweet)
    vader_label = ("positive" if vader["compound"] >= 0.05
                   else "negative" if vader["compound"] <= -0.05
                   else "neutral")

    result = {
        "tweet":       tweet,
        "sentiment":   label,
        "emoji":       EMOJIS[label],
        "color":       COLORS[label],
        "confidence":  round(max(proba) * 100, 1),
        "probabilities": {
            meta["labels"][i]: round(proba[i] * 100, 1)
            for i in range(len(meta["labels"]))
        },
        "vader": {
            "label":    vader_label,
            "compound": round(vader["compound"], 3),
            "pos":      round(vader["pos"] * 100, 1),
            "neg":      round(vader["neg"] * 100, 1),
            "neu":      round(vader["neu"] * 100, 1),
        },
        "clean_tokens": cleaned,
        "timestamp":   datetime.now().strftime("%H:%M:%S"),
    }
    history_log.append(result)
    if len(history_log) > 50:
        history_log.pop(0)
    return result


SAMPLE_TWEETS = [
    "Just had the most amazing experience! Absolutely loved every bit of it",
    "This service is terrible. Never coming back! Complete waste of money",
    "Saw a lot of people talking about this recently. Will look into it.",
    "Can't believe how bad things have gotten. So disappointed",
    "Not sure how I feel about this yet. Need more time to decide.",
    "Best thing that happened to me this week! Totally worth it",
    "The app keeps crashing. So frustrating and nobody is helping!",
    "Heard about the new update. Going to check it out and see.",
    "Wow this is genuinely one of the best things I've tried! Highly recommend",
    "Done with this. Won't be using it anymore. Absolute disaster.",
    "There's a lot of debate around this. Both sides make fair points.",
    "Feeling so grateful today! Life is amazing",
    "Another terrible experience. Same old problems. Not okay at all.",
    "The stats are out. Pretty standard compared to last time. Nothing major.",
    "I'm obsessed! Why didn't anyone tell me sooner? This is incredible!",
]

# ── Flask routes ──────────────────────────────────────────────────────────────
app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html", meta=meta)

@app.route("/analyze", methods=["POST"])
def analyze_route():
    data  = request.get_json()
    tweet = (data or {}).get("tweet", "").strip()
    if not tweet:
        return jsonify({"error": "No tweet provided"}), 400
    return jsonify(analyze(tweet[:280]))

@app.route("/batch", methods=["POST"])
def batch_route():
    data   = request.get_json()
    tweets = (data or {}).get("tweets", [])
    if not tweets or not isinstance(tweets, list):
        return jsonify({"error": "Provide a list of tweets"}), 400
    results = [analyze(t.strip()) for t in tweets[:20] if t.strip()]
    counts  = {"positive": 0, "negative": 0, "neutral": 0}
    for r in results:
        counts[r["sentiment"]] += 1
    total = len(results)
    return jsonify({
        "results": results,
        "summary": {
            "total":    total,
            "counts":   counts,
            "percent":  {k: round(v/total*100, 1) for k, v in counts.items()},
            "dominant": max(counts, key=counts.get),
        }
    })

@app.route("/sample")
def sample_route():
    return jsonify(analyze(random.choice(SAMPLE_TWEETS)))

@app.route("/history")
def history_route():
    return jsonify(list(reversed(history_log[-20:])))

@app.route("/stats")
def stats_route():
    return jsonify({
        "model":          meta["best_model"],
        "accuracy":       meta["accuracy"],
        "vocab_size":     meta["vocab_size"],
        "all_models":     meta["all_results"],
        "labels":         meta["labels"],
        "total_analyzed": len(history_log),
    })

if __name__ == "__main__":
    print("Starting server → http://localhost:5001")
    app.run(debug=False, host="0.0.0.0", port=5001)
