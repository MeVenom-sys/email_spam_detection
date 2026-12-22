"""Shared text preprocessing and diagnostic utilities for Email Spam Detection."""

from __future__ import annotations

import re
from typing import Dict

URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CURRENCY_PATTERN = re.compile(r"[$£€¥]|(?:\b(?:usd|eur|gbp|dollars?|cash|prize)\b)", re.IGNORECASE)
NON_ALPHA_PATTERN = re.compile(r"[^a-z0-9\s]")
MULTISPACE_PATTERN = re.compile(r"\s+")
SUBJECT_PREFIX_PATTERN = re.compile(r"^\s*subject\s*:\s*", re.IGNORECASE)


def split_subject_body(raw_text: str) -> tuple[str, str]:
    """Split an email string formatted like 'Subject: ...\\r\\n...' into (subject, body)."""
    if not isinstance(raw_text, str):
        return "", ""
    lines = raw_text.replace("\r\n", "\n").split("\n", 1)
    first_line = lines[0].strip()
    if SUBJECT_PREFIX_PATTERN.match(first_line):
        subject = SUBJECT_PREFIX_PATTERN.sub("", first_line).strip()
        body = lines[1].strip() if len(lines) > 1 else ""
        return subject, body
    return "", raw_text.strip()


def combine_email(subject: str, body: str) -> str:
    """Combine separate subject and body fields into a unified email string."""
    subject = (subject or "").strip()
    body = (body or "").strip()
    if subject and body:
        return f"Subject: {subject}\n{body}"
    return subject or body


def clean_email_text(text: str) -> str:
    """Clean raw email text for bag-of-words / TF-IDF feature extraction.

    Steps:
    1. Lowercase and normalize whitespace
    2. Strip leading 'Subject:' header label while keeping subject words
    3. Replace URLs with 'urltoken' and emails with 'emailtoken'
    4. Remove punctuation and special characters (keeping letters, digits, spaces)
    5. Collapse extra spaces
    """
    if not isinstance(text, str):
        return ""
    cleaned = text.replace("\r\n", " ").replace("\n", " ")
    cleaned = SUBJECT_PREFIX_PATTERN.sub("", cleaned)
    cleaned = cleaned.lower()
    cleaned = URL_PATTERN.sub(" urltoken ", cleaned)
    cleaned = EMAIL_PATTERN.sub(" emailtoken ", cleaned)
    cleaned = NON_ALPHA_PATTERN.sub(" ", cleaned)
    cleaned = MULTISPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def extract_email_stats(raw_text: str) -> Dict[str, float | int]:
    """Compute interpretable surface statistics for an email."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return {
            "characters": 0,
            "words": 0,
            "uppercase_ratio": 0.0,
            "exclamations": 0,
            "urls": 0,
            "digits": 0,
            "currency_hits": 0,
        }

    letters = [ch for ch in raw_text if ch.isalpha()]
    uppercase_count = sum(1 for ch in letters if ch.isupper())
    words = raw_text.split()

    return {
        "characters": len(raw_text),
        "words": len(words),
        "uppercase_ratio": round(uppercase_count / len(letters), 4) if letters else 0.0,
        "exclamations": raw_text.count("!"),
        "urls": len(URL_PATTERN.findall(raw_text)),
        "digits": sum(1 for ch in raw_text if ch.isdigit()),
        "currency_hits": len(CURRENCY_PATTERN.findall(raw_text)),
    }
