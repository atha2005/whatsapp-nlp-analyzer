"""
parser.py — WhatsApp Chat .txt File Parser
WhatsApp Chat NLP Analyzer | FET Project BTDS023603

Handles both Android and iOS WhatsApp export formats.
Returns a clean pandas DataFrame for downstream NLP processing.
"""

import re
import pandas as pd
from datetime import datetime


# ─────────────────────────────────────────────────────────────
#  SYSTEM MESSAGE PATTERNS — lines to skip
# ─────────────────────────────────────────────────────────────
SKIP_PATTERNS = [
    r"messages and calls are end-to-end encrypted",
    r"<media omitted>",
    r"this message was deleted",
    r"missed voice call",
    r"missed video call",
    r"null",
    r"you deleted this message",
    r"waiting for this message",
    r"your security code",
    r"changed the subject",
    r"added you",
    r"left",
    r"was added",
    r"changed their phone number",
    r"tap to learn more",
]

# ─────────────────────────────────────────────────────────────
#  REGEX PATTERNS FOR EACH FORMAT
# ─────────────────────────────────────────────────────────────

# Android: "12/04/2026, 10:23 AM - John: Hello there"
ANDROID_PATTERN = re.compile(
    r"^(\d{1,2}/\d{1,2}/\d{2,4}),\s"          # date group 1
    r"(\d{1,2}:\d{2}(?::\d{2})?\s?[APap][Mm])" # time group 2
    r"\s-\s"                                     # separator " - "
    r"([^:]+):\s"                                # sender group 3
    r"(.+)$"                                     # message group 4
)

# iOS: "[12/04/26, 10:23:45 AM] John: Hello there"
IOS_PATTERN = re.compile(
    r"^\[(\d{1,2}/\d{1,2}/\d{2,4}),\s"          # date group 1
    r"(\d{1,2}:\d{2}(?::\d{2})?\s?[APap][Mm])\]" # time group 2
    r"\s"                                          # space
    r"([^:]+):\s"                                  # sender group 3
    r"(.+)$"                                       # message group 4
)

# 24-hour Android: "12/04/2026, 22:15 - John: Hello"
ANDROID_24H_PATTERN = re.compile(
    r"^(\d{1,2}/\d{1,2}/\d{2,4}),\s"
    r"(\d{1,2}:\d{2}(?::\d{2})?)"
    r"\s-\s"
    r"([^:]+):\s"
    r"(.+)$"
)


def _is_system_message(text: str) -> bool:
    """Return True if the line is a WhatsApp system notification to skip."""
    lower = text.lower()
    return any(re.search(pat, lower) for pat in SKIP_PATTERNS)


def _try_parse_date(date_str: str) -> datetime:
    """
    Attempt to parse date strings in multiple common formats.
    Returns a datetime object or None on failure.
    """
    formats = [
        "%d/%m/%Y", "%m/%d/%Y",
        "%d/%m/%y", "%m/%d/%y",
    ]
    for fmt in formats:
        try:
            return datetime.strptime(date_str.strip(), fmt)
        except ValueError:
            continue
    return None


def parse_chat(raw_text: str):
    """
    Main parser function.

    Args:
        raw_text (str): Raw string content of WhatsApp exported .txt file.

    Returns:
        tuple:
            df         (pd.DataFrame): Columns → date, time, sender, message
            senders    (list[str]): Unique sender names
            date_range (tuple): (start_date, end_date) as datetime objects
    """
    rows = []
    lines = raw_text.strip().splitlines()

    for line in lines:
        line = line.strip()
        if not line:
            continue

        matched = False

        # Try Android 12-hour format first
        for pattern in [ANDROID_PATTERN, IOS_PATTERN, ANDROID_24H_PATTERN]:
            m = pattern.match(line)
            if m:
                date_str, time_str, sender, message = m.groups()

                # Skip system messages
                if _is_system_message(message):
                    matched = True
                    break

                parsed_date = _try_parse_date(date_str)

                rows.append({
                    "date": parsed_date,
                    "time": time_str.strip(),
                    "sender": sender.strip(),
                    "message": message.strip(),
                })
                matched = True
                break

        # Multi-line message continuation (append to last row)
        if not matched and rows:
            rows[-1]["message"] += " " + line

    if not rows:
        return pd.DataFrame(columns=["date", "time", "sender", "message"]), [], (None, None)

    df = pd.DataFrame(rows)

    # ── Clean up ──────────────────────────────────────────────
    df["sender"] = df["sender"].str.strip()
    df["message"] = df["message"].str.strip()
    df = df[df["message"].str.len() > 0]
    df = df[df["sender"].str.len() > 0]
    df = df.reset_index(drop=True)

    # ── Derived fields ────────────────────────────────────────
    senders = sorted(df["sender"].unique().tolist())

    valid_dates = df["date"].dropna()
    if len(valid_dates) > 0:
        date_range = (valid_dates.min(), valid_dates.max())
    else:
        date_range = (None, None)

    return df, senders, date_range
