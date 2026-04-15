# 🧠 MASTER PROMPT FILE
# WhatsApp Chat NLP Analyzer
### Use these prompts in order with Cursor / ChatGPT / Copilot

---

## ⚙️ CONTEXT BLOCK — Paste this FIRST before any prompt

```
I am building a Streamlit web app called "WhatsApp Chat NLP Analyzer" for a 
college NLP project (FET exam). 

Project Info:
- Input: WhatsApp exported .txt file (Export Chat → Without Media)
- Output: Full NLP analysis dashboard with tabs
- Tech Stack: Python, Streamlit, spaCy (en_core_web_sm), NLTK, 
  scikit-learn, pandas, matplotlib, vaderSentiment
- File structure:
    app.py          → Main Streamlit app
    parser.py       → WhatsApp .txt parser
    nlp_pipeline.py → All NLP processing functions
    requirements.txt

NLP Concepts to cover:
1. Tokenization
2. Stopword Removal
3. Lemmatization
4. POS Tagging
5. TF-IDF
6. Sentiment Analysis (VADER)
7. NER (Named Entity Recognition)

No database. No login. No external API. Fully offline except deployment.
Single-user file upload flow.
```

---

## PROMPT 1 — Build parser.py

```
Create parser.py for a WhatsApp Chat NLP Analyzer Streamlit app.

This file must:
- Accept a raw WhatsApp .txt file content as string input
- Parse each line using regex to extract: date, time, sender, message
- Handle both Android and iOS WhatsApp export formats:
    Android format: "12/04/2026, 10:23 AM - John: Hello"
    iOS format:     "[12/04/26, 10:23:45 AM] John: Hello"
- Skip system messages like:
    "Messages and calls are end-to-end encrypted"
    "<Media omitted>"
    "This message was deleted"
    "missed voice call"
- Return a clean pandas DataFrame with columns:
    date (datetime), time (str), sender (str), message (str)
- Also return: list of unique senders, date range (start, end)

Add clear comments explaining each regex step.
```

---

## PROMPT 2 — Build nlp_pipeline.py

```
Create nlp_pipeline.py for a WhatsApp Chat NLP Analyzer.

Input: pandas DataFrame with columns [date, sender, message]

This file must contain these 7 functions (one per NLP concept):

1. tokenize_messages(df)
   - Tokenize all messages using NLTK word_tokenize
   - Return df with new column 'tokens' (list of tokens per message)

2. remove_stopwords(tokens)
   - Remove NLTK English stopwords + custom chat words:
     ['ok','okay','lol','haha','hi','hey','yeah','ya','yep','nope']
   - Return filtered token list

3. lemmatize_tokens(tokens)
   - Apply WordNetLemmatizer to each token
   - Return lemmatized list

4. pos_tag_extract_nouns(text)
   - Use spaCy to POS tag text
   - Return only NOUN and PROPN tokens as list

5. get_tfidf_keywords(df, top_n=20)
   - Combine all messages into corpus per sender
   - Apply TfidfVectorizer
   - Return top_n keywords overall and per sender (dict)

6. sentiment_analysis(df)
   - Use VADER SentimentIntensityAnalyzer on each message
   - Add columns: sentiment_score (compound), sentiment_label (Positive/Neutral/Negative)
   - Return df with sentiment columns + summary dict {sender: avg_sentiment}

7. extract_entities(df)
   - Use spaCy NER on messages
   - Extract entities with labels: PERSON, ORG, GPE, EVENT
   - Return dict {entity_text: label} and top 15 most frequent

All functions must have docstrings explaining the NLP concept used.
```

---

## PROMPT 3 — Build app.py (Main UI)

```
Create app.py — the main Streamlit app for WhatsApp Chat NLP Analyzer.

Import from: parser.py and nlp_pipeline.py

UI Structure:
- Page config: title="WhatsApp Chat NLP Analyzer", icon="💬", layout="wide"
- Header with title and subtitle
- Sidebar: file uploader (.txt), "Load Demo Data" button, pipeline steps explanation
- Main area: 5 tabs

Tab 1 — Overview
  - Metric cards: Total Messages, Total Members, Date Range, Avg Messages/Day
  - Bar chart: Messages per sender
  - Line chart: Messages per day over time

Tab 2 — Sentiment Analysis
  - Per sender: sentiment score bar chart (green=positive, red=negative, gray=neutral)
  - Table: sender, total messages, avg sentiment, label
  - Most positive and most negative sender highlighted

Tab 3 — Topics & Keywords
  - TF-IDF top 20 keywords shown as styled table
  - Word frequency per sender (top 5 words per person)
  - Show tokenization + lemmatization example with one sample message

Tab 4 — Named Entities
  - Table of detected entities with type labels
  - Count of each entity type (PERSON, ORG, GPE, EVENT)

Tab 5 — NLP Pipeline (for presentation)
  - st.expander for each of the 7 NLP steps
  - Each expander shows: concept name, definition, example input/output from actual chat data
  - This tab is for explaining during college presentation

Error handling:
  - If file not uploaded: show instructions with WhatsApp export steps
  - If parsing fails: show helpful error message
  - Wrap all NLP calls in try/except

Keep code clean with comments. Use st.spinner for loading.
```

---

## PROMPT 4 — Demo Data Generator

```
In my app.py Streamlit WhatsApp NLP app, add a demo data feature.

When user clicks "Load Demo Data" in sidebar:
- Generate a fake WhatsApp .txt format string with:
    - 5 senders: Rahul, Priya, Amit, Sneha, Rohan
    - 80-100 messages total
    - Mix of: college topics, project discussions, casual chat
    - Date range: last 30 days
    - Some positive messages, some neutral, some slightly negative/frustrated
    - Mentions of real places (Pune, Mumbai), events (exam, project, hackathon)
    - Android WhatsApp format: "DD/MM/YYYY, HH:MM AM/PM - Name: message"

Generate this as a Python function generate_demo_data() that returns 
the .txt content as a string, which can be passed to the parser directly.
```

---

## PROMPT 5 — Deployment Files

```
Generate all deployment files for my Streamlit WhatsApp NLP app for Railway:

1. requirements.txt
   Include all packages: streamlit, spacy, nltk, scikit-learn, pandas, 
   matplotlib, vaderSentiment
   Include spaCy model as direct wheel URL (Railway cannot run python -m spacy download):
   https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl

2. Procfile
   Command to run Streamlit on Railway using dynamic $PORT

3. runtime.txt
   Python 3.10.12

4. .gitignore
   Ignore: __pycache__, .env, *.pyc, venv/, .DS_Store

5. README.md
   Project title, description, how to run locally, NLP concepts covered (7), 
   tech stack, live demo link placeholder

Give exact content for every file.
```

---

## PROMPT 6 — Bug Fix

```
I am getting this error in my WhatsApp NLP Streamlit app:

[PASTE FULL ERROR TRACEBACK HERE]

Relevant code:
[PASTE THE FUNCTION CAUSING ERROR]

Fix only the bug. Do not restructure anything else.
Explain what was wrong in one line.
```

---

## PROMPT 7 — Vercel Landing Page

```
Create a single index.html landing page for "WhatsApp Chat NLP Analyzer".

Design: Dark theme, clean, modern, mobile responsive.

Content:
- Big heading: project name
- Tagline: "Analyze your WhatsApp group chats with NLP"
- 7 feature cards with icons (one per NLP concept):
  Tokenization, Stopword Removal, Lemmatization, POS Tagging,
  TF-IDF, Sentiment Analysis, NER
- CTA button: "Launch App" linking to [RAILWAY_URL]
- Footer: "Built for FET | NLP Course BTDS023603"

Pure HTML + CSS only. No frameworks. Single file. Use Google Fonts.
```

---

## PROMPT 8 — Presentation Slides

```
Generate content for 5 Canva slides for "WhatsApp Chat NLP Analyzer":

Slide 1 - Problem Statement
  Real problem: no insight into WhatsApp group dynamics
  One-line solution

Slide 2 - NLP Pipeline
  7 steps in order with one-line each
  Show as flow: Step 1 → Step 2 → ... → Step 7

Slide 3 - System Architecture
  4-stage flow: Input (.txt) → Parser → NLP Engine → Dashboard

Slide 4 - Live Demo
  4 key outputs to highlight
  QR code / link placeholder for Railway URL

Slide 5 - Conclusion & Future Scope
  3 points on what was built
  3 points on future: multi-language, toxic detection, real-time API

Rubric reminder: Problem Understanding (4), Implementation (5), 
NLP Concepts (4), Presentation (3), Innovation (2), Team Q&A (2)
```

---

## SPEED RUN ORDER (1.5 hrs exact)

```
00:00 → Paste CONTEXT BLOCK into AI tool
00:02 → PROMPT 1 → parser.py
00:10 → PROMPT 2 → nlp_pipeline.py  
00:20 → PROMPT 3 → app.py
00:35 → Install deps + streamlit run app.py
00:45 → Fix bugs with PROMPT 6
00:55 → PROMPT 4 → demo data
01:05 → PROMPT 5 → deployment files
01:10 → Push to GitHub
01:15 → Deploy on Railway → get URL
01:30 → PROMPT 7 → Vercel landing page (optional)
01:40 → PROMPT 8 → slides on Canva
02:10 → Done
```

---

## MASTER CHECKLIST

```
SETUP
□ Project folder created
□ All deps installed
□ spaCy model downloaded
□ WhatsApp .txt file ready for testing

BUILD
□ parser.py → DataFrame verified
□ nlp_pipeline.py → all 7 functions tested
□ app.py → all 5 tabs loading
□ Demo data button works
□ No crashes on upload

DEPLOY
□ GitHub repo pushed (public)
□ requirements.txt has spaCy wheel URL
□ Procfile correct
□ Railway project linked to repo
□ Build logs clean
□ Live URL working
□ Vercel landing page live (optional)

PRESENTATION
□ 5 slides ready
□ Demo rehearsed once
□ 5 Q&A answers ready
□ Railway URL on phone as backup
```
