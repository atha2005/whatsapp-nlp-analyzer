"""
nlp_pipeline.py — NLP Processing Pipeline
WhatsApp Chat NLP Analyzer | FET Project BTDS023603

Contains 7 functions, each covering one NLP concept:
  1. Tokenization
  2. Stopword Removal
  3. Lemmatization
  4. POS Tagging (spaCy)
  5. TF-IDF
  6. Sentiment Analysis (VADER)
  7. Named Entity Recognition (spaCy)
"""

import nltk
import spacy
import pandas as pd
from collections import Counter, defaultdict
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
import sys
import logging

print("nlp_pipeline: Starting imports", file=sys.stderr)

# ─────────────────────────────────────────────────────────────
#  ONE-TIME NLTK DOWNLOADS (safe to call multiple times)
# ─────────────────────────────────────────────────────────────
print("nlp_pipeline: Starting NLTK downloads", file=sys.stderr)
for resource in ["punkt", "stopwords", "wordnet", "averaged_perceptron_tagger",
                  "punkt_tab", "omw-1.4"]:
    try:
        print(f"nlp_pipeline: downloading {resource}...", file=sys.stderr)
        nltk.download(resource, quiet=True)
    except Exception as e:
        print(f"nlp_pipeline: err downloading {resource}: {e}", file=sys.stderr)
        pass
print("nlp_pipeline: NLTK downloads done", file=sys.stderr)

# ─────────────────────────────────────────────────────────────
#  LOAD SPACY MODEL
# ─────────────────────────────────────────────────────────────
print("nlp_pipeline: Loading spacy model...", file=sys.stderr)
try:
    nlp = spacy.load("en_core_web_sm")
    print("nlp_pipeline: spacy model loaded successfully", file=sys.stderr)
except OSError:
    print("nlp_pipeline: spacy model not found, downloading...", file=sys.stderr)
    # Fallback: download at runtime (for local dev)
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
    print("nlp_pipeline: spacy model download step done, loading...", file=sys.stderr)
    nlp = spacy.load("en_core_web_sm")
    print("nlp_pipeline: spacy model loaded successfully after download", file=sys.stderr)
print("nlp_pipeline: Setup complete", file=sys.stderr)


# ─────────────────────────────────────────────────────────────
#  CUSTOM CHAT STOPWORDS (WhatsApp specific)
# ─────────────────────────────────────────────────────────────
CHAT_STOPWORDS = {
    'ok', 'okay', 'lol', 'haha', 'hi', 'hey', 'yeah', 'ya',
    'yep', 'nope', 'hmm', 'umm', 'ah', 'oh', 'uh', 'em',
    'like', 'just', 'know', 'good', 'nice', 'hm', 'bro',
    'na', 'ha', 'ohh', 'aah', 'ohh', 'yup', 'nah', 'omg',
    'btw', 'idk', 'imo', 'tbh', 'lmao', 'rn', 'np', 'ty',
}


# ═════════════════════════════════════════════════════════════
#  FUNCTION 1 — TOKENIZATION
# ═════════════════════════════════════════════════════════════

def tokenize_messages(df: pd.DataFrame) -> pd.DataFrame:
    """
    CONCEPT: Tokenization
    ─────────────────────
    Tokenization splits raw text into individual word units called 'tokens'.
    It is the first step in almost every NLP pipeline.

    Example:
        Input:  "Meeting is at 5 PM today!"
        Output: ['Meeting', 'is', 'at', '5', 'PM', 'today', '!']

    Implementation: NLTK word_tokenize (handles punctuation, contractions, etc.)

    Args:
        df (pd.DataFrame): DataFrame with a 'message' column.

    Returns:
        pd.DataFrame: Original df with new 'tokens' column (list of tokens per row).
    """
    def _tokenize(text):
        try:
            return word_tokenize(str(text).lower())
        except Exception:
            return str(text).lower().split()

    df = df.copy()
    df["tokens"] = df["message"].apply(_tokenize)
    return df


# ═════════════════════════════════════════════════════════════
#  FUNCTION 2 — STOPWORD REMOVAL
# ═════════════════════════════════════════════════════════════

def remove_stopwords(tokens: list) -> list:
    """
    CONCEPT: Stopword Removal
    ─────────────────────────
    Stopwords are high-frequency, low-meaning words (the, is, a, ok, lol).
    Removing them reduces noise and focuses analysis on meaningful content.

    Example:
        Input:  ['the', 'meeting', 'is', 'at', 'ok', 'five']
        Output: ['meeting', 'five']

    Implementation: NLTK English stopwords + custom WhatsApp chat words.

    Args:
        tokens (list): List of token strings.

    Returns:
        list: Filtered token list with stopwords removed.
    """
    try:
        nltk_stops = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        nltk_stops = set(stopwords.words("english"))

    all_stops = nltk_stops | CHAT_STOPWORDS

    return [
        t for t in tokens
        if t.isalpha() and t.lower() not in all_stops and len(t) > 2
    ]


# ═════════════════════════════════════════════════════════════
#  FUNCTION 3 — LEMMATIZATION
# ═════════════════════════════════════════════════════════════

def lemmatize_tokens(tokens: list) -> list:
    """
    CONCEPT: Lemmatization
    ──────────────────────
    Lemmatization reduces words to their base/dictionary form (lemma).
    Unlike stemming, lemmatization always produces a valid English word.

    Example:
        Input:  ['going', 'meetings', 'better', 'studies']
        Output: ['go', 'meeting', 'good', 'study']

    Implementation: NLTK WordNetLemmatizer.

    Args:
        tokens (list): List of token strings.

    Returns:
        list: Lemmatized token list.
    """
    lemmatizer = WordNetLemmatizer()
    return [lemmatizer.lemmatize(t, pos='v') for t in tokens]  # 'v' = verb form first


# ═════════════════════════════════════════════════════════════
#  FUNCTION 4 — POS TAGGING + NOUN EXTRACTION
# ═════════════════════════════════════════════════════════════

def pos_tag_extract_nouns(text: str) -> list:
    """
    CONCEPT: Part-of-Speech (POS) Tagging
    ──────────────────────────────────────
    POS tagging labels each word with its grammatical role:
    NOUN, VERB, ADJ, ADV, PROPN (proper noun), etc.

    We extract only NOUNs and PROPNs because they carry the core topic meaning.

    Example:
        Input:  "Rahul submitted the project report today"
        Output: ['Rahul', 'project', 'report']  — only nouns extracted

    Implementation: spaCy en_core_web_sm model (neural POS tagger).

    Args:
        text (str): Raw text string to analyze.

    Returns:
        list: List of NOUN and PROPN tokens from the text.
    """
    doc = nlp(str(text)[:5000])  # Limit to 5000 chars for performance
    return [
        token.text.lower()
        for token in doc
        if token.pos_ in ("NOUN", "PROPN") and len(token.text) > 2
    ]


def get_top_nouns_per_sender(df: pd.DataFrame, top_n: int = 10) -> dict:
    """
    Returns top_n most common nouns per sender.

    Args:
        df (pd.DataFrame): DataFrame with 'sender' and 'message' columns.
        top_n (int): Number of top nouns to return.

    Returns:
        dict: {sender: [(word, count), ...]}
    """
    result = {}
    for sender, group in df.groupby("sender"):
        combined_text = " ".join(group["message"].tolist())
        nouns = pos_tag_extract_nouns(combined_text)
        counter = Counter(nouns)
        result[sender] = counter.most_common(top_n)
    return result


# ═════════════════════════════════════════════════════════════
#  FUNCTION 5 — TF-IDF KEYWORD EXTRACTION
# ═════════════════════════════════════════════════════════════

def get_tfidf_keywords(df: pd.DataFrame, top_n: int = 20) -> dict:
    """
    CONCEPT: TF-IDF (Term Frequency–Inverse Document Frequency)
    ────────────────────────────────────────────────────────────
    TF-IDF scores each word by how often it appears in a document (TF)
    vs. how rare it is across all documents (IDF).

    High TF-IDF = word is important in this chat, but not everywhere.
    This surfaces REAL topics, not just common words.

    Example:
        TF-IDF high → "hackathon", "deadline", "submission"
        TF-IDF low  → "the", "is", "okay" (appear everywhere)

    Implementation: scikit-learn TfidfVectorizer.
    Documents = one document per sender (all their messages combined).

    Args:
        df (pd.DataFrame): DataFrame with 'sender' and 'message' columns.
        top_n (int): Number of top keywords to return.

    Returns:
        dict: {
            'overall': [(word, score), ...],
            'per_sender': {sender: [(word, score), ...]}
        }
    """
    # Group messages by sender
    sender_docs = {}
    for sender, group in df.groupby("sender"):
        sender_docs[sender] = " ".join(group["message"].tolist())

    senders = list(sender_docs.keys())
    corpus = list(sender_docs.values())

    if len(corpus) < 2:
        # Only one sender — use all messages as single corpus
        corpus = [" ".join(df["message"].tolist())]
        senders = ["All"]

    try:
        vectorizer = TfidfVectorizer(
            max_features=500,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
        )
        tfidf_matrix = vectorizer.fit_transform(corpus)
        feature_names = vectorizer.get_feature_names_out()

        # ── Overall top keywords (sum of all TF-IDF scores) ──
        overall_scores = tfidf_matrix.sum(axis=0).A1
        overall_top_idx = overall_scores.argsort()[::-1][:top_n]
        overall_keywords = [(feature_names[i], round(float(overall_scores[i]), 4))
                            for i in overall_top_idx]

        # ── Per-sender top keywords ──
        per_sender = {}
        for idx, sender in enumerate(senders):
            row_scores = tfidf_matrix[idx].toarray()[0]
            top_idx = row_scores.argsort()[::-1][:top_n]
            per_sender[sender] = [
                (feature_names[i], round(float(row_scores[i]), 4))
                for i in top_idx if row_scores[i] > 0
            ]

        return {"overall": overall_keywords, "per_sender": per_sender}

    except Exception as e:
        return {"overall": [], "per_sender": {}, "error": str(e)}


# ═════════════════════════════════════════════════════════════
#  FUNCTION 6 — SENTIMENT ANALYSIS (VADER)
# ═════════════════════════════════════════════════════════════

def sentiment_analysis(df: pd.DataFrame):
    """
    CONCEPT: Sentiment Analysis
    ───────────────────────────
    Sentiment Analysis determines the emotional tone of text:
    Positive, Neutral, or Negative.

    VADER (Valence Aware Dictionary and sEntiment Reasoner) is specifically
    designed for social media and informal text — perfect for WhatsApp chats.
    It handles slang, emojis, capitalization, and punctuation.

    Example:
        "Great work everyone!! 🎉"  → compound: +0.85  → POSITIVE
        "Meeting cancelled again."  → compound: -0.34  → NEGATIVE
        "Ok noted."                 → compound:  0.00  → NEUTRAL

    Compound score range: -1.0 (very negative) to +1.0 (very positive)

    Args:
        df (pd.DataFrame): DataFrame with 'sender' and 'message' columns.

    Returns:
        tuple:
            df_sentiment (pd.DataFrame): df + 'sentiment_score' + 'sentiment_label' columns
            summary (dict): {sender: {'avg_score': float, 'label': str, 'total': int}}
    """
    analyzer = SentimentIntensityAnalyzer()

    def _score(text):
        try:
            return analyzer.polarity_scores(str(text))["compound"]
        except Exception:
            return 0.0

    def _label(score):
        if score >= 0.05:
            return "Positive"
        elif score <= -0.05:
            return "Negative"
        else:
            return "Neutral"

    df = df.copy()
    df["sentiment_score"] = df["message"].apply(_score)
    df["sentiment_label"] = df["sentiment_score"].apply(_label)

    # ── Per-sender summary ──
    summary = {}
    for sender, group in df.groupby("sender"):
        avg = group["sentiment_score"].mean()
        label = _label(avg)
        summary[sender] = {
            "avg_score": round(float(avg), 4),
            "label": label,
            "total_messages": len(group),
            "positive": int((group["sentiment_label"] == "Positive").sum()),
            "neutral": int((group["sentiment_label"] == "Neutral").sum()),
            "negative": int((group["sentiment_label"] == "Negative").sum()),
        }

    return df, summary


# ═════════════════════════════════════════════════════════════
#  FUNCTION 7 — NAMED ENTITY RECOGNITION (NER)
# ═════════════════════════════════════════════════════════════

def extract_entities(df: pd.DataFrame, top_n: int = 15) -> dict:
    """
    CONCEPT: Named Entity Recognition (NER)
    ────────────────────────────────────────
    NER identifies and classifies real-world mentions in text such as:
        PERSON  → "Rahul", "Prof. Sharma"
        ORG     → "Google", "College", "SPPU"
        GPE     → Geopolitical Entity — "Pune", "Mumbai", "India"
        EVENT   → "hackathon", "exam", "fest"

    This gives context: Who was discussed? What places were mentioned?

    Implementation: spaCy en_core_web_sm NER component.

    Args:
        df (pd.DataFrame): DataFrame with 'message' column.
        top_n (int): Number of most frequent entities to return.

    Returns:
        dict: {
            'entities': [(text, label, count), ...],
            'by_type': {label: [text, ...]},
            'counts_by_type': {label: int}
        }
    """
    TARGET_LABELS = {"PERSON", "ORG", "GPE", "EVENT"}
    entity_counter = Counter()
    entity_labels = {}
    by_type = defaultdict(list)

    # Process in batches for performance
    all_messages = df["message"].tolist()
    batch_size = 50

    for i in range(0, len(all_messages), batch_size):
        batch = all_messages[i:i + batch_size]
        combined = " ".join([str(m) for m in batch])[:10000]  # limit chars
        doc = nlp(combined)

        for ent in doc.ents:
            if ent.label_ in TARGET_LABELS:
                key = ent.text.strip().title()
                if len(key) > 1:
                    entity_counter[key] += 1
                    entity_labels[key] = ent.label_

    # Build structured output
    top_entities = entity_counter.most_common(top_n)
    for entity, count in top_entities:
        label = entity_labels.get(entity, "UNKNOWN")
        by_type[label].append(entity)

    counts_by_type = {
        label: sum(entity_counter[e] for e in entities)
        for label, entities in by_type.items()
    }

    return {
        "entities": [(e, entity_labels.get(e, "UNKNOWN"), c) for e, c in top_entities],
        "by_type": dict(by_type),
        "counts_by_type": counts_by_type,
    }


# ═════════════════════════════════════════════════════════════
#  UTILITY — Word Frequency Counter
# ═════════════════════════════════════════════════════════════

def get_word_frequency(df: pd.DataFrame, top_n: int = 30) -> list:
    """
    Returns overall top_n most frequent words across all messages.
    Applies tokenization, stopword removal, and lemmatization.

    Args:
        df (pd.DataFrame): DataFrame with 'message' column.
        top_n (int): Number of top words to return.

    Returns:
        list: [(word, count), ...] sorted by frequency descending.
    """
    all_tokens = []
    for msg in df["message"].tolist():
        tokens = word_tokenize(str(msg).lower())
        tokens = remove_stopwords(tokens)
        tokens = lemmatize_tokens(tokens)
        all_tokens.extend(tokens)
    return Counter(all_tokens).most_common(top_n)
