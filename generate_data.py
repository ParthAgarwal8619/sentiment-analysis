"""
generate_data.py
----------------
Creates a realistic labeled tweet dataset (CSV) with
positive / negative / neutral tweets on various topics.

Output: data/tweets.csv  (3000 rows)
"""

import os, random, csv
random.seed(42)

BASE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(BASE, "data", "tweets.csv")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

# ── Templates per sentiment ───────────────────────────────────────────────────

POSITIVE = [
    "Just had the most amazing {topic}! Absolutely loved every bit of it 😍",
    "I'm so happy about {topic} today! This made my whole week ❤️",
    "Wow, {topic} just blew my mind. Highly recommend to everyone! 🔥",
    "{topic} is genuinely one of the best things that happened to me lately",
    "Can't stop smiling because of {topic}! Totally worth it ✨",
    "Shoutout to {topic} for being absolutely incredible today 🙌",
    "Feeling grateful for {topic} — it really changed my perspective",
    "Just discovered {topic} and I'm obsessed! Why didn't anyone tell me sooner?",
    "The new {topic} update is AMAZING. Love the improvements!",
    "{topic} exceeded all my expectations. 10/10 would recommend",
    "Today was perfect because of {topic}. So much joy! 😊",
    "Finally tried {topic} and WOW. Life-changing experience honestly",
    "{topic} delivered beyond expectations. Phenomenal work!",
    "So impressed by {topic} lately. Keep up the great work guys 👏",
    "Blessed to have {topic} in my life fr fr 🙏",
    "Just had a fantastic experience with {topic}. Will definitely be back!",
    "The team behind {topic} deserves so much appreciation 💯",
    "{topic} is pure perfection. No notes.",
    "My mood today: completely lifted by {topic} ☀️",
    "Obsessed with how good {topic} has been lately. Literally no complaints!",
]

NEGATIVE = [
    "Really disappointed with {topic} today. Expected so much better 😤",
    "{topic} has been absolutely terrible lately. Not worth it at all",
    "I'm so frustrated with {topic}. This needs to be fixed ASAP!",
    "Can't believe how bad {topic} has gotten. Completely let me down 😡",
    "Done with {topic}. Won't be using/following/supporting it anymore",
    "{topic} is a complete disaster right now. Total mess.",
    "The worst experience ever with {topic}. Never again!",
    "Why is {topic} so broken? This is unacceptable honestly",
    "Deeply unhappy with {topic} — zero effort, zero quality",
    "{topic} has officially lost my trust. So disappointed.",
    "Avoid {topic} at all costs. Absolute waste of time and money",
    "I've never been this annoyed at {topic}. Fix your stuff!!",
    "{topic} keeps getting worse. What is going on with them?",
    "Disgusted by how {topic} handled this situation. Shameful.",
    "Tired of defending {topic}. It's genuinely bad now 😞",
    "Another terrible experience with {topic}. Same old problems.",
    "{topic} just keeps letting people down. Over it completely.",
    "This is NOT okay. {topic} owes everyone an apology.",
    "My patience with {topic} has officially run out. Done.",
    "The downfall of {topic} is painful to watch 😢",
]

NEUTRAL = [
    "Just read about {topic}. Interesting stuff, will look into it more",
    "{topic} announced some new changes today. We'll see how it goes",
    "Saw a lot of people talking about {topic} recently",
    "Not sure how I feel about {topic} yet. Need more time",
    "{topic} is trending. Guess people have opinions about it",
    "Did some research on {topic} today. Mixed results so far",
    "Heard about {topic}. Going to check it out and form my own opinion",
    "{topic} apparently made an announcement. Reading the details now",
    "There's a lot of debate around {topic} right now. Both sides make points",
    "Just checking in on what's happening with {topic}",
    "Update on {topic}: things are moving along, nothing major to report",
    "{topic} seems to be changing. Time will tell if it's for better or worse",
    "Following the {topic} situation closely. Still developing.",
    "The stats for {topic} are out. Pretty standard compared to last time.",
    "People seem divided on {topic}. I can see where both sides are coming from",
    "Not much to say about {topic} today. Just noting it exists.",
    "{topic} made the news again. Typical at this point.",
    "Had a normal experience with {topic}. Nothing special but nothing bad.",
    "{topic} is what it is. No strong feelings either way.",
    "Monitoring {topic} for now. Will update thoughts later.",
]

TOPICS = [
    "the new iPhone", "Twitter", "Netflix", "the local restaurant",
    "this airline", "the government", "climate change", "the economy",
    "my new job", "online shopping", "the latest movie", "the hospital",
    "public transport", "the gym", "social media", "the new app",
    "the concert", "the new book", "the coffee shop", "school",
    "the weather", "football", "the president", "the news", "TikTok",
    "Amazon", "the hospital service", "the bank", "delivery service",
    "the new restaurant", "my phone battery", "the internet", "Tesla",
    "the election", "online classes", "the vaccine", "crypto",
    "the new season", "this brand", "customer service",
]

HASHTAGS = [
    "#trending", "#opinion", "#thoughts", "#today", "#life",
    "#mustread", "#viral", "#news", "#update", "#real",
    "", "", "",   # empty = no hashtag (more realistic)
]

USERS = [f"@user{random.randint(100,9999)}" for _ in range(200)]


def gen_tweet(template, topic):
    tweet = template.format(topic=topic)
    # randomly add hashtag / mention
    if random.random() > 0.6:
        tweet += " " + random.choice(HASHTAGS)
    if random.random() > 0.75:
        tweet += " " + random.choice(USERS)
    return tweet.strip()


rows = []
targets = [("positive", POSITIVE, 1000),
           ("negative", NEGATIVE, 1000),
           ("neutral",  NEUTRAL,  1000)]

for label, templates, count in targets:
    for _ in range(count):
        t = random.choice(TEMPLATES := templates)
        topic = random.choice(TOPICS)
        tweet = gen_tweet(t, topic)
        rows.append({"tweet": tweet, "sentiment": label})

random.shuffle(rows)

with open(OUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["tweet", "sentiment"])
    writer.writeheader()
    writer.writerows(rows)

print(f"✅ Dataset created: {OUT}  ({len(rows)} rows)")
dist = {}
for r in rows:
    dist[r["sentiment"]] = dist.get(r["sentiment"], 0) + 1
for k, v in dist.items():
    print(f"   {k}: {v}")
