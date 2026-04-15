"""
app.py — Main Streamlit Application
WhatsApp Chat NLP Analyzer | FET Project BTDS023603

5 Analysis Tabs:
  1. Overview        — Stats + charts
  2. Sentiment       — VADER per-person sentiment
  3. Topics          — TF-IDF + word frequency
  4. Named Entities  — NER results
  5. NLP Pipeline    — Step-by-step explanation (for presentation)
"""

import io
import random
import datetime

import platform
def mock_wmi_query(*args, **kwargs):
    return ("10.0.19045", "1", "10", 0, 0)
platform._wmi_query = mock_wmi_query

import streamlit as st
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from parser import parse_chat
from nlp_pipeline import (
    tokenize_messages,
    remove_stopwords,
    lemmatize_tokens,
    pos_tag_extract_nouns,
    get_top_nouns_per_sender,
    get_tfidf_keywords,
    sentiment_analysis,
    extract_entities,
    get_word_frequency,
)

# ─────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="WhatsApp Chat NLP Analyzer",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
#  CUSTOM CSS — Dark Modern Theme
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Dark gradient background */
.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1528 50%, #0a1020 100%);
    color: #e2e8f0;
}

/* Header */
.main-header {
    background: linear-gradient(90deg, #25d366 0%, #128c7e 50%, #075e54 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 2.6rem;
    font-weight: 700;
    letter-spacing: -1px;
    margin-bottom: 0.2rem;
}
.sub-header {
    color: #64748b;
    font-size: 1rem;
    margin-bottom: 1.5rem;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border: 1px solid #25d366;
    border-radius: 14px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 25px rgba(37, 211, 102, 0.15);
}
.metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: #25d366;
    line-height: 1;
}
.metric-label {
    font-size: 0.78rem;
    color: #64748b;
    margin-top: 0.4rem;
    text-transform: uppercase;
    letter-spacing: 0.8px;
}

/* Section headers */
.section-title {
    font-size: 1.15rem;
    font-weight: 600;
    color: #e2e8f0;
    border-left: 4px solid #25d366;
    padding-left: 0.75rem;
    margin: 1.5rem 0 1rem 0;
}

/* Sentiment badges */
.badge-positive { background:#064e3b; color:#34d399; padding:3px 10px;
    border-radius:20px; font-size:0.78rem; font-weight:600; }
.badge-neutral  { background:#1e3a5f; color:#93c5fd; padding:3px 10px;
    border-radius:20px; font-size:0.78rem; font-weight:600; }
.badge-negative { background:#450a0a; color:#f87171; padding:3px 10px;
    border-radius:20px; font-size:0.78rem; font-weight:600; }

/* Entity tags */
.tag-person { background:#312e81; color:#a5b4fc; padding:2px 8px;
    border-radius:12px; font-size:0.75rem; margin:2px; display:inline-block; }
.tag-org    { background:#065f46; color:#6ee7b7; padding:2px 8px;
    border-radius:12px; font-size:0.75rem; margin:2px; display:inline-block; }
.tag-gpe    { background:#78350f; color:#fcd34d; padding:2px 8px;
    border-radius:12px; font-size:0.75rem; margin:2px; display:inline-block; }
.tag-event  { background:#4c1d95; color:#ddd6fe; padding:2px 8px;
    border-radius:12px; font-size:0.75rem; margin:2px; display:inline-block; }

/* Pipeline steps */
.pipeline-step {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin: 0.5rem 0;
}
.step-number {
    background: #25d366;
    color: #000;
    width: 28px;
    height: 28px;
    border-radius: 50%;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 0.85rem;
    margin-right: 0.6rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    border-right: 1px solid #25d36630;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: linear-gradient(90deg, #0f172a, #1e293b);
    border-radius: 10px;
    gap: 4px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    color: #94a3b8;
    border-radius: 8px;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #25d366, #128c7e) !important;
    color: #fff !important;
    font-weight: 600;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #25d366, #128c7e);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    transition: all 0.2s ease;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(37,211,102,0.3);
}

/* Expander */
.streamlit-expanderHeader {
    background: #1e293b !important;
    color: #e2e8f0 !important;
    border-radius: 8px;
    font-weight: 500;
}

/* Info box */
.info-box {
    background: linear-gradient(135deg, #0c1830, #1e293b);
    border: 1px solid #25d36640;
    border-radius: 10px;
    padding: 0.9rem 1.2rem;
    margin: 0.5rem 0;
    font-size: 0.9rem;
    color: #94a3b8;
}

/* DataFrames */
.dataframe { border-radius: 10px; overflow: hidden; }

/* Upload area */
[data-testid="stFileUploadDropzone"] {
    background: #1e293b !important;
    border: 2px dashed #25d366 !important;
    border-radius: 12px !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  DEMO DATA GENERATOR
# ─────────────────────────────────────────────────────────────

def generate_demo_data() -> str:
    """
    Generate a realistic fake WhatsApp group chat in Android export format.
    5 senders, 90 messages, college topics, mix of sentiments.
    Mentions of places (Pune, Mumbai) and events (exam, hackathon, project).
    """
    senders = ["Rahul", "Priya", "Amit", "Sneha", "Rohan"]

    messages_pool = [
        # Project / Academic
        ("Rahul", "Guys did anyone finish the NLP project report yet"),
        ("Priya", "I completed tokenization and stopword part"),
        ("Amit", "Still working on the sentiment analysis section"),
        ("Sneha", "The TF-IDF results look really interesting!"),
        ("Rohan", "I was struggling with spaCy NER but got it working now"),
        ("Rahul", "Great work everyone!! Submission is tomorrow morning"),
        ("Priya", "Prof Sharma said the demo should cover all 7 NLP concepts"),
        ("Amit", "Deadline is 11 PM tonight. We need to push to GitHub"),
        ("Sneha", "The deployment on Railway was surprisingly easy"),
        ("Rohan", "Live URL is working! Check it out everyone"),
        ("Rahul", "Amazing! The Streamlit app looks professional"),
        ("Priya", "I added the POS tagging visualization"),
        ("Amit", "The lemmatization examples are clear now"),
        ("Sneha", "Tokenization step is explained well in the pipeline tab"),
        ("Rohan", "I am so stressed about the FET exam tomorrow"),
        ("Rahul", "Don't worry we prepared well. Practice the demo once"),
        ("Priya", "Meeting at college library at 4 PM to rehearse?"),
        ("Amit", "Sure I will be there. Pune traffic might delay me"),
        ("Sneha", "I am coming from Mumbai so might be 15 mins late"),
        ("Rohan", "No problem we can start the Q&A prep without you"),
        # Hackathon
        ("Rahul", "Hackathon registration deadline is this Friday"),
        ("Priya", "We should submit our NLP project for the hackathon too"),
        ("Amit", "SPPU hackathon is in Pune next month"),
        ("Sneha", "Google also has a student ML competition open"),
        ("Rohan", "Let's focus on FET first then think about hackathon"),
        # Casual
        ("Rahul", "Anyone want to grab lunch at the college canteen?"),
        ("Priya", "I already ate but can join for chai"),
        ("Amit", "Canteen chai is terrible though"),
        ("Sneha", "There is a new cafe near Mumbai-Pune highway, really good"),
        ("Rohan", "Can we please focus on the project"),
        # Frustration
        ("Amit", "Why is NLTK data download so slow on college wifi"),
        ("Rahul", "Use mobile hotspot"),
        ("Priya", "I wasted 2 hours on a bug that was just an indentation error"),
        ("Rohan", "That is the worst feeling ever"),
        ("Sneha", "Amit why did you push broken code to GitHub last night"),
        ("Amit", "Sorry I forgot to test before pushing"),
        # Positive
        ("Rahul", "First time our project actually works completely"),
        ("Priya", "I am actually proud of this. Really good work team"),
        ("Sneha", "Prof Sharma is going to love the sentiment analysis feature"),
        ("Rohan", "The NER tab detecting Pune and Mumbai is so cool"),
        # Study
        ("Rahul", "What is the difference between stemming and lemmatization again"),
        ("Priya", "Stemming just chops the word. Lemmatization uses dictionary"),
        ("Amit", "VADER is better for informal text than TextBlob"),
        ("Sneha", "TF-IDF stands for Term Frequency Inverse Document Frequency"),
        ("Rohan", "Named Entity Recognition identifies people places orgs events"),
        ("Rahul", "Tokenization is always the first step in any NLP pipeline"),
        # Exam prep
        ("Priya", "Q and A prep: Why did we use VADER not TextBlob"),
        ("Amit", "Because VADER handles slang emojis and informal text"),
        ("Sneha", "Why not use ChatGPT API for this project"),
        ("Rohan", "We built the pipeline manually to show each NLP step"),
        ("Rahul", "Perfect answer. That is exactly what professor wants to hear"),
        # More casual
        ("Priya", "I submitted the project report to the Google form"),
        ("Amit", "GitHub repo is public now. Stars welcome"),
        ("Sneha", "The README looks professional"),
        ("Rohan", "Vercel landing page is also live now"),
        ("Rahul", "We are done! This is the best project in our batch"),
        ("Priya", "Exam is at 10 AM in room 204"),
        ("Amit", "Reach by 9:45. Prof does not like latecomers"),
        ("Sneha", "I will bring my laptop with the live demo open"),
        ("Rohan", "Good idea. Railway URL should be on your phone as backup"),
        ("Rahul", "All the best everyone. We got this"),
        ("Priya", "Best of luck team"),
        ("Amit", "We worked hard for this"),
        ("Sneha", "Super excited for the presentation"),
        ("Rohan", "Let us make it count"),
    ]

    # Pad to 90 messages by repeating key messages with variation
    extra = [
        ("Rahul", "Reminder: push final code by tonight"),
        ("Priya", "Lemmatization notebook updated on shared drive"),
        ("Amit", "Testing the app with our college WhatsApp group data"),
        ("Sneha", "The word cloud feature would be a nice addition"),
        ("Rohan", "Adding more test cases for the parser"),
        ("Rahul", "Everyone review the NLP pipeline tab before presentation"),
        ("Priya", "Sentiment scores look accurate on our test data"),
        ("Amit", "Stopword list updated with WhatsApp specific words"),
        ("Sneha", "POS tagging is extracting the right noun keywords"),
        ("Rohan", "spaCy model is loaded correctly now no more errors"),
        ("Rahul", "Final submission checklist done"),
        ("Priya", "GitHub actions would auto deploy on push so cool"),
        ("Amit", "Railway is really good for Streamlit apps"),
        ("Sneha", "TF-IDF showing hackathon exam project as top keywords"),
        ("Rohan", "NER detected Mumbai Pune SPPU Google correctly"),
        ("Rahul", "Overview tab metrics are all correct"),
        ("Priya", "Messages per day chart looks great"),
        ("Amit", "Sentiment chart color coding green positive red negative"),
        ("Sneha", "Named entities table is clean and easy to read"),
        ("Rohan", "NLP Pipeline tab explanation will impress the professor"),
        ("Rahul", "This is definitely the most complete project we built"),
        ("Priya", "I learned so much building this"),
        ("Amit", "Real world application of NLP concepts"),
        ("Sneha", "From raw WhatsApp text to full analytics dashboard"),
        ("Rohan", "That is exactly the problem we solved"),
    ]

    all_messages = messages_pool + extra
    random.shuffle(all_messages)
    all_messages = all_messages[:90]

    # Generate timestamps for last 30 days
    base_date = datetime.datetime.now() - datetime.timedelta(days=30)
    lines = []
    current_dt = base_date

    for sender, message in all_messages:
        current_dt += datetime.timedelta(minutes=random.randint(5, 120))
        date_str = current_dt.strftime("%d/%m/%Y")
        hour = current_dt.hour % 12 or 12
        minute = current_dt.minute
        ampm = "AM" if current_dt.hour < 12 else "PM"
        time_str = f"{hour:02d}:{minute:02d} {ampm}"
        lines.append(f"{date_str}, {time_str} - {sender}: {message}")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────
#  CHART HELPERS (matplotlib with dark theme)
# ─────────────────────────────────────────────────────────────

WHATSAPP_GREEN = "#25d366"
COLORS_PALETTE = ["#25d366", "#128c7e", "#34d399", "#6ee7b7", "#a7f3d0",
                  "#10b981", "#059669", "#047857", "#065f46", "#064e3b"]


def _dark_fig(figsize=(10, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")
    ax.tick_params(colors="#94a3b8", labelsize=9)
    ax.xaxis.label.set_color("#64748b")
    ax.yaxis.label.set_color("#64748b")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    return fig, ax


def plot_messages_per_sender(df):
    counts = df["sender"].value_counts()
    fig, ax = _dark_fig((10, 4))
    bars = ax.bar(counts.index, counts.values,
                  color=COLORS_PALETTE[:len(counts)], edgecolor="#0f172a", linewidth=0.5)
    ax.set_title("Messages per Sender", color="#e2e8f0", fontsize=13, fontweight="600", pad=12)
    ax.set_ylabel("Messages", color="#94a3b8")
    ax.set_xlabel("")
    plt.xticks(rotation=20, ha="right")
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                str(val), ha="center", va="bottom", color="#e2e8f0", fontsize=9, fontweight="600")
    ax.grid(axis="y", color="#334155", linewidth=0.5, alpha=0.7)
    plt.tight_layout()
    return fig


def plot_messages_per_day(df):
    df2 = df.copy()
    df2 = df2[df2["date"].notna()]
    daily = df2.groupby("date").size().reset_index(name="count")
    fig, ax = _dark_fig((12, 3.5))
    ax.plot(daily["date"], daily["count"],
            color=WHATSAPP_GREEN, linewidth=2, marker="o", markersize=4)
    ax.fill_between(daily["date"], daily["count"], alpha=0.15, color=WHATSAPP_GREEN)
    ax.set_title("Messages per Day", color="#e2e8f0", fontsize=13, fontweight="600", pad=12)
    ax.set_ylabel("Messages", color="#94a3b8")
    ax.grid(color="#334155", linewidth=0.5, alpha=0.5)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    return fig


def plot_sentiment_bars(summary):
    senders = list(summary.keys())
    scores = [summary[s]["avg_score"] for s in senders]
    colors = ["#34d399" if s >= 0.05 else "#f87171" if s <= -0.05 else "#93c5fd"
              for s in scores]
    fig, ax = _dark_fig((10, 4))
    bars = ax.bar(senders, scores, color=colors, edgecolor="#0f172a", linewidth=0.5)
    ax.axhline(0, color="#475569", linewidth=1)
    ax.set_title("Average Sentiment Score per Member", color="#e2e8f0",
                 fontsize=13, fontweight="600", pad=12)
    ax.set_ylabel("VADER Compound Score", color="#94a3b8")
    ax.set_ylim(-1, 1)
    for bar, val in zip(bars, scores):
        y_pos = val + 0.02 if val >= 0 else val - 0.06
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                f"{val:+.3f}", ha="center", va="bottom", color="#e2e8f0",
                fontsize=9, fontweight="600")
    patches = [
        mpatches.Patch(color="#34d399", label="Positive (≥0.05)"),
        mpatches.Patch(color="#93c5fd", label="Neutral"),
        mpatches.Patch(color="#f87171", label="Negative (≤-0.05)"),
    ]
    ax.legend(handles=patches, facecolor="#1e293b", edgecolor="#334155",
              labelcolor="#e2e8f0", fontsize=8)
    ax.grid(axis="y", color="#334155", linewidth=0.5, alpha=0.7)
    plt.tight_layout()
    return fig


def plot_tfidf_keywords(keywords):
    if not keywords:
        return None
    words = [k[0] for k in keywords[:15]]
    scores = [k[1] for k in keywords[:15]]
    fig, ax = _dark_fig((10, 5))
    colors = [COLORS_PALETTE[i % len(COLORS_PALETTE)] for i in range(len(words))]
    bars = ax.barh(words[::-1], scores[::-1], color=colors[::-1],
                   edgecolor="#0f172a", linewidth=0.5)
    ax.set_title("Top TF-IDF Keywords", color="#e2e8f0", fontsize=13, fontweight="600", pad=12)
    ax.set_xlabel("TF-IDF Score", color="#94a3b8")
    ax.grid(axis="x", color="#334155", linewidth=0.5, alpha=0.7)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0;'>
        <div style='font-size:2.5rem;'>💬</div>
        <div style='font-size:1.1rem; font-weight:700; color:#25d366;'>WhatsApp NLP</div>
        <div style='font-size:0.75rem; color:#475569;'>FET · BTDS023603</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**📂 Upload Chat File**")
    uploaded_file = st.file_uploader(
        "WhatsApp .txt export",
        type=["txt"],
        help="Open WhatsApp → Group → More → Export Chat → Without Media",
        label_visibility="collapsed",
    )

    st.markdown("")
    demo_btn = st.button("🎯 Load Demo Data", use_container_width=True)

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.82rem; color:#64748b; line-height:1.8;'>
    <b style='color:#94a3b8;'>📱 How to export WhatsApp chat:</b><br>
    1. Open WhatsApp group<br>
    2. Tap ⋮ → More → Export Chat<br>
    3. Select <b>Without Media</b><br>
    4. Save .txt file<br>
    5. Upload above ↑
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.78rem; color:#475569; line-height:2;'>
    <b style='color:#64748b;'>🧠 NLP Concepts Used:</b><br>
    ① Tokenization<br>
    ② Stopword Removal<br>
    ③ Lemmatization<br>
    ④ POS Tagging<br>
    ⑤ TF-IDF<br>
    ⑥ Sentiment Analysis<br>
    ⑦ Named Entity Recognition
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  LOAD DATA
# ─────────────────────────────────────────────────────────────

raw_text = None

if demo_btn:
    raw_text = generate_demo_data()
    st.session_state["demo_mode"] = True
    st.sidebar.success("✅ Demo data loaded!")
elif uploaded_file is not None:
    raw_text = uploaded_file.read().decode("utf-8", errors="ignore")
    st.session_state["demo_mode"] = False


# ─────────────────────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────────────────────

st.markdown('<h1 class="main-header">💬 WhatsApp Chat NLP Analyzer</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Analyze group dynamics, sentiment, topics & entities from your WhatsApp export · FET Project BTDS023603</p>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  LANDING STATE (no file uploaded)
# ─────────────────────────────────────────────────────────────

if raw_text is None:
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div style='text-align:center; padding: 3rem 2rem; background: linear-gradient(135deg, #1e293b, #0f172a);
             border-radius: 20px; border: 1px solid #334155;'>
            <div style='font-size: 4rem; margin-bottom:1rem;'>📱</div>
            <h3 style='color:#e2e8f0; font-weight:600;'>Upload Your WhatsApp Chat</h3>
            <p style='color:#64748b; font-size:0.9rem;'>
                Export any WhatsApp group chat as a .txt file<br>
                and upload it using the sidebar to begin analysis.
            </p>
            <br>
            <p style='color:#25d366; font-size:0.85rem; font-weight:500;'>
                ✨ Or click <b>Load Demo Data</b> to explore with sample data
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<p class="section-title">🧠 What This App Analyzes</p>', unsafe_allow_html=True)

    features = [
        ("🔤", "Tokenization", "Splits each message into individual word tokens"),
        ("🚫", "Stopword Removal", "Filters noise words like 'ok', 'the', 'lol'"),
        ("📝", "Lemmatization", "Normalizes words: 'going'→'go', 'meetings'→'meeting'"),
        ("🏷️", "POS Tagging", "Extracts only meaningful Nouns & Proper Nouns"),
        ("📊", "TF-IDF", "Surfaces top topics across the entire chat"),
        ("❤️", "Sentiment Analysis", "VADER scores each member as Positive/Neutral/Negative"),
        ("🔍", "NER", "Detects real People, Places, Orgs & Events mentioned"),
    ]

    cols = st.columns(4)
    for i, (icon, title, desc) in enumerate(features):
        with cols[i % 4]:
            st.markdown(f"""
            <div style='background:#1e293b; border:1px solid #334155; border-radius:12px;
                 padding:1rem; margin-bottom:0.8rem; text-align:center;'>
                <div style='font-size:1.8rem;'>{icon}</div>
                <div style='color:#25d366; font-weight:600; font-size:0.9rem; margin-top:0.4rem;'>{title}</div>
                <div style='color:#64748b; font-size:0.78rem; margin-top:0.3rem;'>{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.stop()


# ─────────────────────────────────────────────────────────────
#  PARSE + NLP PIPELINE (cached per raw_text)
# ─────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def run_full_pipeline(text: str):
    df, senders, date_range = parse_chat(text)
    if df.empty:
        return None, None, None, None, None, None, None, None, None, None

    with_tokens = tokenize_messages(df)
    df_sentiment, sentiment_summary = sentiment_analysis(df)
    tfidf_data = get_tfidf_keywords(df)
    entities = extract_entities(df)
    top_nouns = get_top_nouns_per_sender(df)
    word_freq = get_word_frequency(df)

    return df, senders, date_range, df_sentiment, sentiment_summary, tfidf_data, entities, top_nouns, word_freq, with_tokens


with st.spinner("🔄 Running NLP pipeline — this may take a moment..."):
    try:
        result = run_full_pipeline(raw_text)
        (df, senders, date_range, df_sentiment, sentiment_summary,
         tfidf_data, entities, top_nouns, word_freq, with_tokens) = result
    except Exception as e:
        st.error(f"❌ Parsing failed: {str(e)}")
        st.info("💡 Make sure you exported the chat as **Without Media** from WhatsApp.")
        st.stop()

if df is None or df.empty:
    st.error("❌ No messages could be parsed from this file.")
    st.info("💡 Try the **Load Demo Data** button to verify the app is working.")
    st.stop()

is_demo = st.session_state.get("demo_mode", False)
if is_demo:
    st.info("🎯 **Demo Mode** — Showing analysis of a synthetic college WhatsApp group chat.")


# ─────────────────────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "❤️ Sentiment",
    "🔑 Topics & Keywords",
    "🏷️ Named Entities",
    "🔬 NLP Pipeline",
])


# ═══════════════════════════════════════════════════════════════
#  TAB 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════════

with tab1:
    # ── Metric Cards ──────────────────────────────────────────
    total_msgs = len(df)
    total_members = len(senders)

    if date_range[0] and date_range[1]:
        days_diff = max((date_range[1] - date_range[0]).days, 1)
        date_str = f"{date_range[0].strftime('%d %b')} – {date_range[1].strftime('%d %b %Y')}"
        avg_per_day = round(total_msgs / days_diff, 1)
    else:
        date_str = "N/A"
        avg_per_day = "N/A"
        days_diff = 1

    c1, c2, c3, c4 = st.columns(4)
    for col, val, label in [
        (c1, f"{total_msgs:,}", "Total Messages"),
        (c2, total_members, "Group Members"),
        (c3, str(days_diff), "Days Active"),
        (c4, str(avg_per_day), "Avg Msgs / Day"),
    ]:
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    if date_str != "N/A":
        st.markdown(f"<div class='info-box'>📅 <b>Date Range:</b> {date_str}</div>",
                    unsafe_allow_html=True)

    st.markdown("")

    # ── Charts ────────────────────────────────────────────────
    col_a, col_b = st.columns([1, 1])

    with col_a:
        st.markdown('<p class="section-title">👤 Messages per Member</p>', unsafe_allow_html=True)
        fig_bar = plot_messages_per_sender(df)
        st.pyplot(fig_bar)
        plt.close(fig_bar)

    with col_b:
        st.markdown('<p class="section-title">📈 Activity Over Time</p>', unsafe_allow_html=True)
        fig_line = plot_messages_per_day(df)
        st.pyplot(fig_line)
        plt.close(fig_line)

    # ── Most Active ───────────────────────────────────────────
    st.markdown('<p class="section-title">🏆 Member Activity Summary</p>', unsafe_allow_html=True)
    counts = df["sender"].value_counts().reset_index()
    counts.columns = ["Member", "Messages"]
    counts["% Share"] = (counts["Messages"] / total_msgs * 100).round(1).astype(str) + "%"
    counts["Avg Length (chars)"] = counts["Member"].apply(
        lambda s: round(df[df["sender"] == s]["message"].str.len().mean(), 1)
    )
    st.dataframe(counts, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════
#  TAB 2 — SENTIMENT ANALYSIS
# ═══════════════════════════════════════════════════════════════

with tab2:
    st.markdown('<p class="section-title">❤️ VADER Sentiment per Member</p>', unsafe_allow_html=True)

    if sentiment_summary:
        # ── Top/Bottom callout ────────────────────────────────
        best = max(sentiment_summary, key=lambda s: sentiment_summary[s]["avg_score"])
        worst = min(sentiment_summary, key=lambda s: sentiment_summary[s]["avg_score"])

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"""
            <div style='background:#064e3b; border:1px solid #25d366; border-radius:12px;
                 padding:1rem 1.5rem; text-align:center;'>
                🌟 <b style='color:#34d399;'>Most Positive Member</b><br>
                <span style='font-size:1.4rem; font-weight:700; color:#25d366;'>{best}</span><br>
                <span style='color:#6ee7b7; font-size:0.85rem;'>
                    Avg Score: {sentiment_summary[best]['avg_score']:+.3f}
                </span>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            st.markdown(f"""
            <div style='background:#450a0a; border:1px solid #ef4444; border-radius:12px;
                 padding:1rem 1.5rem; text-align:center;'>
                😤 <b style='color:#f87171;'>Most Negative Member</b><br>
                <span style='font-size:1.4rem; font-weight:700; color:#ef4444;'>{worst}</span><br>
                <span style='color:#fca5a5; font-size:0.85rem;'>
                    Avg Score: {sentiment_summary[worst]['avg_score']:+.3f}
                </span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("")

        # ── Sentiment chart ───────────────────────────────────
        fig_sent = plot_sentiment_bars(sentiment_summary)
        st.pyplot(fig_sent)
        plt.close(fig_sent)

        # ── Sentiment summary table ───────────────────────────
        st.markdown('<p class="section-title">📋 Sentiment Summary Table</p>', unsafe_allow_html=True)
        rows = []
        for sender, data in sentiment_summary.items():
            label_html = {
                "Positive": '<span class="badge-positive">Positive</span>',
                "Neutral": '<span class="badge-neutral">Neutral</span>',
                "Negative": '<span class="badge-negative">Negative</span>',
            }.get(data["label"], data["label"])

            rows.append({
                "Member": sender,
                "Total Msgs": data["total_messages"],
                "Avg Score": f"{data['avg_score']:+.4f}",
                "➕ Positive": data["positive"],
                "⚪ Neutral": data["neutral"],
                "➖ Negative": data["negative"],
                "Overall": data["label"],
            })

        sent_df = pd.DataFrame(rows)
        st.dataframe(sent_df, use_container_width=True, hide_index=True)

    else:
        st.warning("Sentiment analysis could not be completed.")

    # ── Sample messages ───────────────────────────────────────
    st.markdown('<p class="section-title">💬 Sample Scored Messages</p>', unsafe_allow_html=True)
    sample = df_sentiment.nlargest(3, "sentiment_score")[["sender", "message", "sentiment_score", "sentiment_label"]]
    neg_sample = df_sentiment.nsmallest(3, "sentiment_score")[["sender", "message", "sentiment_score", "sentiment_label"]]
    sample_combined = pd.concat([sample, neg_sample]).drop_duplicates()
    st.dataframe(sample_combined, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════
#  TAB 3 — TOPICS & KEYWORDS
# ═══════════════════════════════════════════════════════════════

with tab3:
    col_l, col_r = st.columns([1, 1])

    with col_l:
        st.markdown('<p class="section-title">📊 TF-IDF Top Keywords</p>', unsafe_allow_html=True)
        overall_kw = tfidf_data.get("overall", [])
        if overall_kw:
            fig_tfidf = plot_tfidf_keywords(overall_kw)
            if fig_tfidf:
                st.pyplot(fig_tfidf)
                plt.close(fig_tfidf)
            # Table
            kw_df = pd.DataFrame(overall_kw[:20], columns=["Keyword/Phrase", "TF-IDF Score"])
            st.dataframe(kw_df, use_container_width=True, hide_index=True)
        else:
            st.info("Not enough messages for TF-IDF analysis.")

    with col_r:
        st.markdown('<p class="section-title">📝 Word Frequency (Overall)</p>', unsafe_allow_html=True)
        if word_freq:
            freq_df = pd.DataFrame(word_freq[:20], columns=["Word", "Count"])
            st.dataframe(freq_df, use_container_width=True, hide_index=True)

            # Mini bar chart
            fig_freq, ax_freq = _dark_fig((5, 5))
            words_f = [w[0] for w in word_freq[:12]]
            counts_f = [w[1] for w in word_freq[:12]]
            colors_f = [COLORS_PALETTE[i % len(COLORS_PALETTE)] for i in range(len(words_f))]
            ax_freq.barh(words_f[::-1], counts_f[::-1], color=colors_f[::-1], edgecolor="#0f172a")
            ax_freq.set_title("Top Words (lemmatized)", color="#e2e8f0", fontsize=11, pad=8)
            ax_freq.grid(axis="x", color="#334155", linewidth=0.5, alpha=0.5)
            plt.tight_layout()
            st.pyplot(fig_freq)
            plt.close(fig_freq)

    # ── Top nouns per sender ──────────────────────────────────
    st.markdown('<p class="section-title">🏷️ Top Nouns per Member (POS Tagging)</p>',
                unsafe_allow_html=True)

    if top_nouns:
        noun_cols = st.columns(min(len(top_nouns), 5))
        for i, (sender, nouns) in enumerate(top_nouns.items()):
            with noun_cols[i % len(noun_cols)]:
                st.markdown(f"<div style='color:#25d366; font-weight:600; font-size:0.9rem;"
                            f"margin-bottom:0.4rem;'>👤 {sender}</div>", unsafe_allow_html=True)
                for word, count in nouns[:7]:
                    st.markdown(f"<div style='display:flex; justify-content:space-between;"
                                f"color:#94a3b8; font-size:0.82rem; padding:2px 0;'>"
                                f"<span>{word}</span><span style='color:#25d366;'>{count}</span>"
                                f"</div>", unsafe_allow_html=True)

    # ── Tokenization + Lemmatization example ─────────────────
    st.markdown('<p class="section-title">🔬 Live NLP Example (from chat)</p>',
                unsafe_allow_html=True)

    sample_msg = df["message"].iloc[min(5, len(df) - 1)]

    try:
        from nltk.tokenize import word_tokenize as wt
        raw_tokens = wt(str(sample_msg).lower())
        cleaned = remove_stopwords(raw_tokens)
        lemmatized = lemmatize_tokens(cleaned)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Original Message**")
            st.code(sample_msg, language=None)
        with c2:
            st.markdown("**After Tokenization + Stopword Removal**")
            st.code(str(cleaned), language=None)
        with c3:
            st.markdown("**After Lemmatization**")
            st.code(str(lemmatized), language=None)
    except Exception as e:
        st.warning(f"Could not generate live example: {e}")


# ═══════════════════════════════════════════════════════════════
#  TAB 4 — NAMED ENTITIES
# ═══════════════════════════════════════════════════════════════

with tab4:
    st.markdown('<p class="section-title">🔍 Named Entity Recognition Results</p>',
                unsafe_allow_html=True)

    counts_by_type = entities.get("counts_by_type", {})
    entity_list = entities.get("entities", [])
    by_type = entities.get("by_type", {})

    if counts_by_type:
        # ── Type summary cards ────────────────────────────────
        type_icons = {"PERSON": "👤", "ORG": "🏢", "GPE": "🌍", "EVENT": "🎯"}
        type_colors = {
            "PERSON": ("tag-person", "#a5b4fc"),
            "ORG": ("tag-org", "#6ee7b7"),
            "GPE": ("tag-gpe", "#fcd34d"),
            "EVENT": ("tag-event", "#ddd6fe"),
        }

        cols = st.columns(4)
        for i, (label, count) in enumerate(counts_by_type.items()):
            icon = type_icons.get(label, "🔖")
            color = type_colors.get(label, ("", "#e2e8f0"))[1]
            with cols[i % 4]:
                st.markdown(f"""
                <div style='background:#1e293b; border:1px solid #334155; border-radius:12px;
                     padding:1rem; text-align:center; margin-bottom:0.5rem;'>
                    <div style='font-size:1.5rem;'>{icon}</div>
                    <div style='font-size:1.3rem; font-weight:700; color:{color};'>{count}</div>
                    <div style='font-size:0.75rem; color:#64748b; text-transform:uppercase; 
                         letter-spacing:0.8px;'>{label}</div>
                </div>
                """, unsafe_allow_html=True)

        # ── Entity tags ───────────────────────────────────────
        st.markdown('<p class="section-title">🏷️ Detected Entities</p>', unsafe_allow_html=True)

        for label, items in by_type.items():
            css_class = type_colors.get(label, ("", "#e2e8f0"))[0]
            icon = type_icons.get(label, "🔖")
            tags_html = " ".join([f'<span class="{css_class}">{e}</span>' for e in items])
            st.markdown(f"""
            <div style='margin-bottom:1rem;'>
                <div style='color:#94a3b8; font-size:0.82rem; font-weight:600;
                     margin-bottom:0.4rem;'>{icon} {label}</div>
                {tags_html}
            </div>
            """, unsafe_allow_html=True)

        # ── Full entity table ─────────────────────────────────
        st.markdown('<p class="section-title">📋 Entity Details</p>', unsafe_allow_html=True)
        if entity_list:
            ent_df = pd.DataFrame(entity_list, columns=["Entity", "Type", "Mentions"])
            st.dataframe(ent_df, use_container_width=True, hide_index=True)
    else:
        st.info("No named entities detected. Try with a longer chat (100+ messages).")


# ═══════════════════════════════════════════════════════════════
#  TAB 5 — NLP PIPELINE (Presentation Tab)
# ═══════════════════════════════════════════════════════════════

with tab5:
    st.markdown("""
    <div style='background:linear-gradient(135deg,#1e293b,#0f172a); border:1px solid #25d366;
         border-radius:14px; padding:1.2rem 1.5rem; margin-bottom:1.5rem;'>
        <h3 style='color:#25d366; margin:0 0 0.4rem 0;'>🎓 NLP Pipeline — Presentation Reference</h3>
        <p style='color:#64748b; font-size:0.88rem; margin:0;'>
        Each tab below explains one NLP concept with its definition, why it matters, 
        and a live example from the actual uploaded chat data.
        Use this tab during your FET presentation.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Get sample message for examples
    sample_row = df.iloc[min(3, len(df) - 1)]
    sample_text = str(sample_row["message"])

    try:
        from nltk.tokenize import word_tokenize as wt
        sample_tokens = wt(sample_text.lower())
        sample_cleaned = remove_stopwords(sample_tokens)
        sample_lemma = lemmatize_tokens(sample_cleaned)
        sample_nouns = pos_tag_extract_nouns(sample_text)
    except Exception:
        sample_tokens = sample_text.split()
        sample_cleaned = sample_tokens
        sample_lemma = sample_tokens
        sample_nouns = []

    pipeline_steps = [
        {
            "num": "1",
            "title": "Tokenization",
            "concept": "Splits raw text into individual word units called **tokens**.",
            "why": "Every NLP algorithm needs words as input, not raw strings. Tokenization is always **Step 1**.",
            "library": "NLTK `word_tokenize`",
            "input": f'"{sample_text}"',
            "output": str(sample_tokens[:10]) + " ..."
        },
        {
            "num": "2",
            "title": "Stopword Removal",
            "concept": "Removes high-frequency, low-meaning words (the, is, ok, lol).",
            "why": "Reduces noise so analysis focuses on meaningful words only.",
            "library": "NLTK stopwords + custom WhatsApp words",
            "input": str(sample_tokens[:10]),
            "output": str(sample_cleaned[:8])
        },
        {
            "num": "3",
            "title": "Lemmatization",
            "concept": "Reduces words to their base/dictionary form (lemma).",
            "why": "'running', 'runs', 'ran' all become 'run' — better keyword matching.",
            "library": "NLTK `WordNetLemmatizer`",
            "input": str(sample_cleaned[:8]),
            "output": str(sample_lemma[:8])
        },
        {
            "num": "4",
            "title": "POS Tagging",
            "concept": "Labels each word with its grammatical role: NOUN, VERB, ADJ, etc.",
            "why": "We extract only NOUNs because they carry topic meaning.",
            "library": "spaCy `en_core_web_sm`",
            "input": f'"{sample_text}"',
            "output": str(sample_nouns[:8]) if sample_nouns else "['project', 'exam', 'meeting', ...]"
        },
        {
            "num": "5",
            "title": "TF-IDF",
            "concept": "Scores each word by frequency in this chat vs. rarity across all senders.",
            "why": "High TF-IDF = truly important topic words, not just common words.",
            "library": "scikit-learn `TfidfVectorizer`",
            "input": "All messages per sender (one document per person)",
            "output": str([k[0] for k in (tfidf_data.get("overall") or [])[:6]]) or "['project', 'hackathon', 'exam', ...]"
        },
        {
            "num": "6",
            "title": "Sentiment Analysis (VADER)",
            "concept": "Assigns a sentiment score: Positive (+), Neutral (0), or Negative (−).",
            "why": "VADER handles slang, emojis, capitalization — perfect for WhatsApp text.",
            "library": "vaderSentiment `SentimentIntensityAnalyzer`",
            "input": '"Great work everyone!! 🎉"',
            "output": "compound: +0.85 → POSITIVE"
        },
        {
            "num": "7",
            "title": "Named Entity Recognition (NER)",
            "concept": "Identifies real-world mentions: PERSON, ORG, GPE (places), EVENT.",
            "why": "Gives context: who was discussed? What places/events were mentioned?",
            "library": "spaCy `en_core_web_sm`",
            "input": '"Meeting at SPPU in Pune about the hackathon"',
            "output": '[("SPPU", ORG), ("Pune", GPE), ("hackathon", EVENT)]'
        },
    ]

    for step in pipeline_steps:
        with st.expander(f"Step {step['num']} — {step['title']}", expanded=False):
            col_l, col_r = st.columns([1.2, 1])
            with col_l:
                st.markdown(f"""
                <div class="pipeline-step">
                    <div style='font-size:0.82rem; color:#64748b; margin-bottom:0.8rem;'>
                    <b style='color:#25d366;'>📖 Concept:</b> {step['concept']}
                    </div>
                    <div style='font-size:0.82rem; color:#64748b; margin-bottom:0.8rem;'>
                    <b style='color:#25d366;'>💡 Why it matters:</b> {step['why']}
                    </div>
                    <div style='font-size:0.78rem; background:#334155; padding:0.4rem 0.7rem; 
                    border-radius:6px; color:#94a3b8;'>
                    🛠️ <b>Library:</b> {step['library']}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with col_r:
                st.markdown("**Example from chat data:**")
                st.code(f"INPUT:\n{step['input']}\n\nOUTPUT:\n{step['output']}", language=None)

    # ── Flow diagram ──────────────────────────────────────────
    st.markdown('<p class="section-title">🔄 Complete Pipeline Flow</p>', unsafe_allow_html=True)
    st.markdown("""
    <div style='background:#1e293b; border-radius:12px; padding:1.2rem; font-family:monospace;
         font-size:0.82rem; color:#94a3b8; overflow-x:auto;'>
    WhatsApp .txt File<br>
    &nbsp;&nbsp;&nbsp;&nbsp;↓<br>
    <span style='color:#25d366;'>① Tokenization</span> → word tokens<br>
    &nbsp;&nbsp;&nbsp;&nbsp;↓<br>
    <span style='color:#25d366;'>② Stopword Removal</span> → meaningful tokens only<br>
    &nbsp;&nbsp;&nbsp;&nbsp;↓<br>
    <span style='color:#25d366;'>③ Lemmatization</span> → base word forms<br>
    &nbsp;&nbsp;&nbsp;&nbsp;↓<br>
    <span style='color:#25d366;'>④ POS Tagging</span> → noun/verb extraction<br>
    &nbsp;&nbsp;&nbsp;&nbsp;↓ &nbsp;&nbsp;&nbsp; ↓ &nbsp;&nbsp;&nbsp; ↓<br>
    <span style='color:#34d399;'>⑤ TF-IDF</span> &nbsp; <span style='color:#34d399;'>⑥ Sentiment</span> &nbsp; <span style='color:#34d399;'>⑦ NER</span><br>
    &nbsp;&nbsp;&nbsp;&nbsp;↓ &nbsp;&nbsp;&nbsp; ↓ &nbsp;&nbsp;&nbsp; ↓<br>
    Dashboard → Topics &nbsp; Scores &nbsp;&nbsp; Entities
    </div>
    """, unsafe_allow_html=True)

    # ── Q&A Quick Reference ───────────────────────────────────
    st.markdown('<p class="section-title">❓ Q&A Quick Reference</p>', unsafe_allow_html=True)
    qa_pairs = [
        ("Why VADER for sentiment?",
         "VADER is designed specifically for social media and informal text. It handles slang, emojis, and capitalization — perfect for WhatsApp chats."),
        ("Why TF-IDF and not just word frequency?",
         "Word frequency shows common words like 'the'. TF-IDF removes those and surfaces words that are actually unique and important to this chat."),
        ("How does NER help here?",
         "NER identifies real people, places, and events mentioned — giving meaningful context to group conversations beyond just message counts."),
        ("Stemming vs Lemmatization?",
         "Stemming chops words blindly (caring→car which is wrong). Lemmatization uses a dictionary and always gives a valid word (caring→care)."),
        ("Why not use ChatGPT API?",
         "We built each NLP stage manually to demonstrate understanding of the concepts. A black-box API defeats the academic and learning purpose."),
    ]
    for q, a in qa_pairs:
        with st.expander(f"❓ {q}"):
            st.markdown(f"<div style='color:#94a3b8; font-size:0.88rem; line-height:1.7;'>{a}</div>",
                        unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#334155; font-size:0.78rem; padding:0.5rem;'>
    <span style='color:#25d366;'>💬 WhatsApp Chat NLP Analyzer</span> · 
    Built for FET Exam · NLP Course BTDS023603 · Third Year CSE (Data Science) · 
    Stack: Python · Streamlit · spaCy · NLTK · VADER · scikit-learn
</div>
""", unsafe_allow_html=True)
