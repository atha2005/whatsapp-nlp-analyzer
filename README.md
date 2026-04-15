# 💬 WhatsApp Chat NLP Analyzer

> **FET Project · NLP Course (BTDS023603) · Third Year CSE (Data Science)**

Analyze your WhatsApp group chats with a complete 7-stage NLP pipeline — all inside a modern Streamlit dashboard.

---

## 🚀 Live Demo

> **[Launch App →](YOUR_RAILWAY_URL_HERE)**  
> Deployed on Railway · Powered by Streamlit

---

## 🧠 NLP Concepts Covered (7/7)

| # | Concept | Library | What it does |
|---|---|---|---|
| 1 | **Tokenization** | NLTK | Splits messages into word tokens |
| 2 | **Stopword Removal** | NLTK | Filters noise words (ok, lol, the) |
| 3 | **Lemmatization** | NLTK WordNet | Normalizes words (going→go) |
| 4 | **POS Tagging** | spaCy | Extracts Nouns & Proper Nouns |
| 5 | **TF-IDF** | scikit-learn | Ranks top topics in the chat |
| 6 | **Sentiment Analysis** | VADER | Scores each member's positivity |
| 7 | **NER** | spaCy | Finds People, Places, Orgs, Events |

---

## 📊 Dashboard Tabs

| Tab | What You See |
|---|---|
| 📊 Overview | Message counts, active members, timeline chart |
| ❤️ Sentiment | Per-person VADER sentiment scores + table |
| 🔑 Topics & Keywords | TF-IDF keywords, word frequency, noun extraction |
| 🏷️ Named Entities | Detected people, places, orgs & events |
| 🔬 NLP Pipeline | Step-by-step explanation (for FET presentation) |

---

## 🛠️ Tech Stack

- **Language:** Python 3.10
- **UI:** Streamlit
- **NLP:** spaCy (`en_core_web_sm`), NLTK, VADER, scikit-learn
- **Data:** pandas, matplotlib
- **Deployment:** Railway (backend) · Vercel (landing page)

---

## 💻 How to Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/whatsapp-nlp-analyzer.git
cd whatsapp-nlp-analyzer

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download spaCy model
python -m spacy download en_core_web_sm

# 4. Run the app
streamlit run app.py
```

App will open at `http://localhost:8501`

---

## 📱 How to Export WhatsApp Chat

1. Open any WhatsApp group
2. Tap ⋮ → More → **Export Chat**
3. Select **Without Media**
4. Save the `.txt` file
5. Upload it in the app

---

## 📁 File Structure

```
whatsapp-nlp-analyzer/
├── app.py              ← Main Streamlit UI (5 analysis tabs)
├── parser.py           ← WhatsApp .txt parser (Android + iOS)
├── nlp_pipeline.py     ← 7 NLP processing functions
├── requirements.txt    ← All dependencies
├── Procfile            ← Railway deployment command
├── runtime.txt         ← Python 3.10.12
├── .gitignore
└── README.md
```

---

## 🎯 FET Exam Rubric Coverage

| Criterion | Coverage |
|---|---|
| Problem Understanding | WhatsApp group insight problem clearly defined |
| NLP Concepts (7) | All 7 concepts implemented with docstrings |
| Implementation | Full working app with real data |
| Innovation | VADER sentiment + NER on chat data |
| Presentation | Dedicated NLP Pipeline Tab with Q&A prep |

---

*Built for FET Examination · BTDS023603 · NLP Course · Third Year CSE (Data Science)*
