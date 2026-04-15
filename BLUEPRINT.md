# 📐 PROJECT BLUEPRINT
# WhatsApp Chat NLP Analyzer
### FET Project — NLP (BTDS023603) | Third Year CSE (Data Science)

---

## 1. PROJECT OVERVIEW

| Field | Detail |
|---|---|
| Project Name | WhatsApp Chat NLP Analyzer |
| Tech Stack | Python, Streamlit, spaCy, NLTK, scikit-learn, matplotlib |
| Deployment | Railway (backend) + Vercel (optional static front) |
| Input | WhatsApp exported .txt file |
| Output | Full NLP analysis dashboard |
| Build Time | ~1.5 hrs |

---

## 2. PROBLEM STATEMENT

> Students and teams communicate daily on WhatsApp but have zero visibility into group dynamics. Who dominates the chat? What topics are discussed most? What's everyone's sentiment? Is someone being toxic? This tool answers all of that using a full NLP pipeline on your exported WhatsApp chat.

---

## 3. SYSTEM ARCHITECTURE

```
┌─────────────────────────────────────────────────────────┐
│                     USER BROWSER                        │
│              (Streamlit Web Interface)                  │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│                  INPUT LAYER                            │
│   Upload WhatsApp .txt file (Export Chat → No Media)   │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│                PARSING LAYER                            │
│  - Regex parse each line → timestamp, sender, message  │
│  - Build structured DataFrame (pandas)                 │
│  - Filter system messages ("Messages encrypted", etc.) │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│                NLP PIPELINE                             │
│                                                         │
│  Stage 1: Tokenization                                  │
│     → Split each message into word tokens               │
│                                                         │
│  Stage 2: Stopword Removal                              │
│     → Remove "the", "is", "a", "ok", "lol" etc.        │
│                                                         │
│  Stage 3: Lemmatization                                 │
│     → "going"→"go", "meetings"→"meeting"                │
│                                                         │
│  Stage 4: POS Tagging                                   │
│     → Extract only meaningful NOUNs/VERBs per user      │
│                                                         │
│  Stage 5: TF-IDF                                        │
│     → Top topics/keywords across entire chat            │
│                                                         │
│  Stage 6: Sentiment Analysis                            │
│     → VADER sentiment score per message → per user avg  │
│                                                         │
│  Stage 7: NER (Named Entity Recognition)               │
│     → Detect names, places, orgs mentioned in chat     │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│                OUTPUT / DASHBOARD                       │
│                                                         │
│  📊 Overview Tab                                        │
│     - Total messages, members, date range               │
│     - Most active member (bar chart)                   │
│     - Messages per day (line chart)                    │
│                                                         │
│  💬 Per Person Analysis Tab                             │
│     - Message count, avg message length                │
│     - Sentiment score (positive/neutral/negative)      │
│     - Top words used (POS filtered)                    │
│                                                         │
│  🔑 Topics & Keywords Tab                               │
│     - TF-IDF top keywords                              │
│     - Word frequency table                             │
│                                                         │
│  🏷️ NER Tab                                             │
│     - People, places, orgs mentioned                   │
│                                                         │
│  🔬 NLP Pipeline Tab (for presentation)                │
│     - Shows each step with explanation                 │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│                 DEPLOYMENT                              │
│   Railway → hosts Python/Streamlit app                  │
│   Vercel  → optional static landing page               │
└─────────────────────────────────────────────────────────┘
```

---

## 4. FILE STRUCTURE

```
whatsapp-nlp-analyzer/
│
├── app.py                  ← Main Streamlit app (entire logic)
├── parser.py               ← WhatsApp .txt file parser
├── nlp_pipeline.py         ← All NLP functions
├── requirements.txt        ← All dependencies
├── Procfile                ← For Railway deployment
├── runtime.txt             ← Python version for Railway
├── .gitignore
└── README.md
```

---

## 5. NLP CONCEPTS → RUBRIC MAPPING

| NLP Concept | Where Used | Marks Covered |
|---|---|---|
| Tokenization | Split messages into tokens | Use of NLP Concepts |
| Stopword Removal | Filter noise from chat | Use of NLP Concepts |
| Lemmatization | Normalize words | Use of NLP Concepts |
| POS Tagging | Extract nouns per user | Use of NLP Concepts |
| TF-IDF | Rank top topics in chat | Implementation |
| Sentiment Analysis (VADER) | Score per user | Innovation |
| NER | Detect names/places | Implementation |

**Total: 7 NLP concepts = Full marks on NLP rubric**

---

## 6. DEPENDENCIES

```txt
streamlit
spacy
nltk
scikit-learn
pandas
matplotlib
vaderSentiment
```

spaCy model: `en_core_web_sm`

---

## 7. WORKFLOW — EXACT ORDER

```
PHASE 1: SETUP (10 mins)
─────────────────────────
□ Create folder: whatsapp-nlp-analyzer
□ Create app.py, parser.py, nlp_pipeline.py, requirements.txt
□ Run: pip install streamlit spacy nltk scikit-learn pandas matplotlib vaderSentiment
□ Run: python -m spacy download en_core_web_sm
□ Export your own WhatsApp group chat as .txt (test file)

PHASE 2: BUILD (60 mins)
─────────────────────────
□ Build parser.py → parse .txt into DataFrame
□ Build nlp_pipeline.py → all 7 NLP functions
□ Build app.py → Streamlit UI with tabs + charts
□ Test locally with streamlit run app.py
□ Fix any bugs

PHASE 3: POLISH (15 mins)
──────────────────────────
□ Add sample/demo data button
□ Add NLP Pipeline explanation tab
□ Clean up UI layout

PHASE 4: DEPLOY ON RAILWAY (15 mins)
──────────────────────────────────────
□ Create GitHub repo → push all files
□ Go to railway.app → New Project → Deploy from GitHub
□ Set Start Command: streamlit run app.py --server.port $PORT --server.address 0.0.0.0
□ Add requirements.txt (Railway auto-detects)
□ Add: python -m spacy download en_core_web_sm (as build command)
□ Get live URL → done

PHASE 5: VERCEL (optional, 10 mins)
─────────────────────────────────────
□ Create a simple index.html landing page
□ Push to GitHub
□ Connect to Vercel → deploy
□ Landing page links to Railway app URL

PHASE 6: PRESENTATION (30 mins)
─────────────────────────────────
□ Make 5 slides (Canva)
□ Practice demo flow once
□ Prepare Q&A answers
```

---

## 8. RAILWAY DEPLOYMENT — EXACT STEPS

### Files needed:

**Procfile**
```
web: streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

**runtime.txt**
```
python-3.10.12
```

**requirements.txt**
```
streamlit
spacy
nltk
scikit-learn
pandas
matplotlib
vaderSentiment
https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl
```

> ⚠️ Add spaCy model as direct URL in requirements.txt — Railway cannot run python -m spacy download

### Steps:
```
1. Push code to GitHub (public repo)
2. Go to railway.app → Login with GitHub
3. Click "New Project" → "Deploy from GitHub Repo"
4. Select your repo
5. Railway auto-detects Python → uses requirements.txt
6. Set Start Command (if not auto):
   streamlit run app.py --server.port $PORT --server.address 0.0.0.0
7. Click Deploy → wait 2-3 mins
8. Click "Generate Domain" → get your live URL
```

---

## 9. VERCEL LANDING PAGE — EXACT STEPS

```
1. Create index.html (simple one-pager with project name + link to Railway app)
2. Create vercel.json:
   { "version": 2 }
3. Push to GitHub (same or different repo)
4. Go to vercel.com → Import Project → Select repo
5. Deploy → get yourname.vercel.app
6. That page links to your Railway Streamlit URL
```

---

## 10. DEMO FLOW (for presentation day)

```
Step 1 → Open Railway URL on projector
Step 2 → Upload your college WhatsApp group .txt file
Step 3 → Show Overview Tab → "Look, Prof X sends most messages"
Step 4 → Show Sentiment Tab → show who's positive/negative
Step 5 → Show TF-IDF Tab → "These are the top topics in our group"
Step 6 → Show NLP Pipeline Tab → explain each step
Step 7 → Q&A
```

---

## 11. Q&A PREP

| Question | Answer |
|---|---|
| Why VADER for sentiment? | VADER is specifically designed for social media/informal text — perfect for WhatsApp |
| Why TF-IDF for topics? | Removes common words, surfaces what's actually being discussed |
| How does NER help here? | Detects real people, places, events mentioned — gives context to conversations |
| Difference between stemming and lemmatization? | Stemming chops words (running→run, but also caring→car). Lemmatization uses vocab — always gives real words |
| Why not use ChatGPT API? | We built the pipeline manually to demonstrate each NLP stage — black box API defeats the academic purpose |
