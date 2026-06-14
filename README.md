# 🐦 TweetSense — Sentiment Analysis Tool

A complete NLP project that classifies tweets as **Positive**, **Negative**, or **Neutral** using NLTK preprocessing and scikit-learn classifiers, served via a Flask web app.

---

## 📁 Project Structure

```
sentiment-analysis/
├── generate_data.py       # Step 1 – generate labeled tweet dataset
├── train_model.py         # Step 2 – NLP pipeline + train 4 classifiers
├── predict.py             # Step 3 – CLI prediction tool
├── app.py                 # Step 4 – Flask web server
├── requirements.txt
│
├── data/
│   └── tweets.csv         # 3000 labeled tweets (positive/negative/neutral)
│
├── models/
│   ├── sentiment_model.pkl     # Best trained classifier (Logistic Regression)
│   ├── tfidf_vectorizer.pkl    # Fitted TF-IDF vectorizer
│   ├── meta.json               # Model metadata & accuracy scores
│   └── evaluation.png          # Confusion matrix + model comparison chart
│
└── templates/
    └── index.html              # Web UI
```

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download NLTK data
python -c "import nltk; [nltk.download(x) for x in ['punkt','stopwords','wordnet','vader_lexicon']]"

# 3. Generate dataset
python generate_data.py

# 4. Train model
python train_model.py

# 5. CLI test
python predict.py "I love this amazing product!"
python predict.py   # runs demo on 8 sample tweets

# 6. Web app
python app.py
# → Open http://localhost:5001
```

---

## 🧠 NLP Pipeline

```
Raw Tweet
    ↓  Lowercase + URL/mention removal (regex)
    ↓  Punctuation cleaning
    ↓  NLTK word_tokenize
    ↓  Stopword removal (keeping negations: not, no, never…)
    ↓  WordNetLemmatizer (running→run, better→good)
    ↓  TF-IDF Vectorizer (1+2-grams, 8000 features)
    ↓  Logistic Regression classifier
    →  Positive / Negative / Neutral + confidence %
```

---

## 🤖 Models Trained & Compared

| Model | Accuracy |
|-------|----------|
| Logistic Regression | ~95%+ |
| Linear SVM | ~95%+ |
| Multinomial Naive Bayes | ~90%+ |
| Random Forest | ~90%+ |

---

## 🌐 Web App Features

- **Single tweet analysis** — type any tweet, get instant result
- **Probability bars** — see confidence for all 3 classes
- **VADER cross-check** — rule-based NLP comparison
- **Token viewer** — see exactly what NLTK extracted
- **Batch analysis** — analyze up to 20 tweets at once
- **History tab** — last 20 analyzed tweets
- **Stats tab** — model info and NLP pipeline explanation

---

## 📈 Extending the Project

- Use real Twitter/X data via the Twitter API v2
- Add more classes: sarcasm, irony detection
- Use BERT/RoBERTa for state-of-the-art accuracy
- Add topic modeling (LDA) to find trending topics
- Add time-series sentiment tracking per topic

---

*Built with Python · NLTK · scikit-learn · Flask · TF-IDF + Logistic Regression*
