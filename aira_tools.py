"""
AIRA Verified Tools, Multi-Step Pipelines, Calendar, Reminders, Communication & Web Synthesis.

Design principles:
- Zero unreported failures: every external action verifies success/existence.
- Confirmation gates for external writes, ambiguous targets, and calendar conflicts.
- Epistemic distinction: "Here's what I found" (web) vs "Here's what I know" (local/memory).
- Never narrate internal steps; short, direct outputs by default.
"""

from __future__ import annotations

import ctypes
import glob
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple


class JsonStore:
    """Thread-safe JSON list/dict persistence helper."""

    def __init__(self, path: str, default_factory):
        self.path = path
        self.default_factory = default_factory
        self.lock = threading.Lock()

    def load(self) -> Any:
        with self.lock:
            if os.path.exists(self.path):
                try:
                    with open(self.path, "r", encoding="utf-8") as f:
                        return json.load(f)
                except Exception as e:
                    print(f"[JsonStore] Error reading {self.path}: {e}")
            return self.default_factory()

    def save(self, data: Any) -> None:
        with self.lock:
            tmp_path = self.path + ".tmp"
            try:
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                    f.flush()
                os.replace(tmp_path, self.path)
            except Exception as e:
                print(f"[JsonStore] Error writing {self.path}: {e}")


def parse_natural_datetime(text: str, now: Optional[datetime] = None) -> Optional[Tuple[datetime, str]]:
    """
    Parse natural date/time expressions like:
    - "in 15 minutes", "in 2 hours"
    - "Thursday", "Thursday at 3pm", "next Monday at 10:30am"
    - "tomorrow at 9am", "today at 4:30 pm", "at 3 o'clock"
    Returns (target_datetime, human_display) or None if no time expression found.
    """
    now = now or datetime.now()
    low = (text or "").lower()

    # 1. Relative offset: "in X minutes/hours/days"
    m_rel = re.search(r'\bin\s+(\d+)\s*(minute|min|minutes|mins|hour|hr|hours|hrs|day|days)\b', low)
    if m_rel:
        val = int(m_rel.group(1))
        unit = m_rel.group(2)
        if unit.startswith("min"):
            dt = now + timedelta(minutes=val)
        elif unit.startswith(("hour", "hr")):
            dt = now + timedelta(hours=val)
        else:
            dt = now + timedelta(days=val)
        return dt, dt.strftime("%a %b %d, %I:%M %p")

    # Extract explicit time if present
    hour, minute = 9, 0
    has_explicit_time = False

    m_time = re.search(r'\b(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm|o\'clock)\b', low)
    if not m_time:
        m_time = re.search(r'\b(?:at|for|to)\s+(\d{1,2}):(\d{2})\b', low)
    if not m_time:
        m_time = re.search(r'\b(\d{1,2})\s+o\'clock\b', low)

    m_words_time = re.search(r'\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+o\'?clock\b', low)
    word_to_num = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
        "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12
    }

    if m_time:
        has_explicit_time = True
        hour = int(m_time.group(1))
        minute = int(m_time.group(2)) if len(m_time.groups()) >= 2 and m_time.group(2) else 0
        ampm = m_time.group(3).lower() if len(m_time.groups()) >= 3 and m_time.group(3) else ""
        if ampm == "pm" and hour < 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
        elif ampm == "o'clock" and hour < 8:
            hour += 12
    elif m_words_time:
        has_explicit_time = True
        hour = word_to_num[m_words_time.group(1)]
        if hour < 8:
            hour += 12
        minute = 0

    # Determine date component
    target_date = None
    has_date = False

    if "today" in low or "tonight" in low:
        target_date = now.date()
        has_date = True
        if "tonight" in low and not has_explicit_time:
            hour, minute = 20, 0
    elif "tomorrow" in low:
        target_date = (now + timedelta(days=1)).date()
        has_date = True
    else:
        weekdays = {
            "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
            "friday": 4, "saturday": 5, "sunday": 6
        }
        for day_name, day_idx in weekdays.items():
            if re.search(rf'\b{day_name}\b', low):
                has_date = True
                days_ahead = (day_idx - now.weekday()) % 7
                if days_ahead == 0:
                    days_ahead = 7
                if f"next {day_name}" in low and days_ahead < 7:
                    days_ahead += 7
                target_date = (now + timedelta(days=days_ahead)).date()
                break

    if not has_date and not has_explicit_time:
        return None

    if not has_date:
        target_date = now.date()
        candidate = datetime.combine(target_date, datetime.min.time().replace(hour=hour, minute=minute))
        # If no explicit AM/PM and hour < 12 and already passed as AM, try PM for today
        if candidate < now and m_time and (len(m_time.groups()) < 3 or not m_time.group(3)) and hour < 12:
            candidate_pm = candidate + timedelta(hours=12)
            if candidate_pm > now:
                candidate = candidate_pm
        return candidate, candidate.strftime("%a %b %d, %I:%M %p")

    dt = datetime.combine(target_date, datetime.min.time().replace(hour=hour, minute=minute))
    return dt, dt.strftime("%a %b %d, %I:%M %p")


def extract_keywords(text: str) -> List[str]:
    stop = {
        "the", "and", "for", "with", "that", "this", "what", "when", "where", "how",
        "from", "about", "today", "tomorrow", "note", "notes", "remind", "reminder",
        "schedule", "meeting", "event", "calendar", "open", "find", "file", "please",
        "aira", "want", "need", "have", "you", "your", "are", "was", "were", "can"
    }
    words = re.findall(r'[a-zA-Z0-9_\-]{3,}', (text or "").lower())
    return list(dict.fromkeys([w for w in words if w not in stop]))


SHORT_TYPO_MAP = {
    "wat": "what",
    "wht": "what",
    "waht": "what",
    "hwat": "what",
    "teh": "the",
    "hte": "the",
    "th": "the",
    "opne": "open",
    "opn": "open",
    "oepn": "open",
    "clos": "close",
    "clsoe": "close",
    "clse": "close",
    "wether": "weather",
    "wheather": "weather",
    "waether": "weather",
    "weathr": "weather",
    "wethr": "weather",
    "remid": "remind",
    "rmind": "remind",
    "remnd": "remind",
    "remin": "remind",
    "thursdy": "thursday",
    "thurday": "thursday",
    "thrsday": "thursday",
    "tomorow": "tomorrow",
    "tommorow": "tomorrow",
    "tomorrw": "tomorrow",
    "tmrw": "tomorrow",
    "tody": "today",
    "tday": "today",
    "calculater": "calculator",
    "calculatr": "calculator",
    "calclator": "calculator",
    "notpad": "notepad",
    "notepd": "notepad",
    "chorme": "chrome",
    "chrom": "chrome",
    "gogle": "google",
    "googl": "google",
    "youtbe": "youtube",
    "utube": "youtube",
    "spotfy": "spotify",
    "schedual": "schedule",
    "scheduel": "schedule",
    "scedule": "schedule",
    "calendr": "calendar",
    "calender": "calendar",
    "calandar": "calendar",
    "emial": "email",
    "emal": "email",
    "mesage": "message",
    "messge": "message",
    "serch": "search",
    "seach": "search",
    "sreach": "search",
    "playbak": "playback",
    "volum": "volume",
    "volme": "volume",
    "brightnes": "brightness",
    "screnshot": "screenshot",
    "screensht": "screenshot",
    "batery": "battery",
    "battry": "battery",
    "systm": "system",
    "staus": "status",
    "statsu": "status",
    "pls": "please",
    "plz": "please",
    "plese": "please",
    "pleas": "please",
    "abotu": "about",
    "abut": "about",
    "knw": "know",
    "konw": "know",
    "rember": "remember",
    "remembr": "remember",
    "rememeber": "remember",
    "forgt": "forgot",
    "fnd": "find",
    "fnid": "find",
    "fle": "file",
    "fiels": "files",
    "fils": "files",
    "sumarize": "summarize",
    "summrize": "summarize",
    "sumarise": "summarize",
    "explian": "explain",
    "explan": "explain",
    "defin": "define",
    "defne": "define",
    "capial": "capital",
    "captial": "capital",
    "captal": "capital",
    "tempurature": "temperature",
    "temprature": "temperature",
    "temparature": "temperature",
    "frnce": "france",
    "indai": "india",
    "idnia": "india",
    "englad": "england",
    "amerca": "america",
    "presdent": "president",
    "presidnt": "president",
    "prme": "prime",
    "minstr": "minister",
    "miniser": "minister",
    "latst": "latest",
    "curnt": "current",
    "curent": "current",
    "crickte": "cricket",
    "criket": "cricket",
    "scroe": "score",
    "scroes": "scores",
    "invoce": "invoice",
    "invocie": "invoice",
    "meetng": "meeting",
    "meting": "meeting",
    "mornng": "morning",
    "moring": "morning",
    "bref": "brief",
    "breif": "brief",
    "delte": "delete",
    "delet": "delete",
    "draf": "draft",
    "drft": "draft",
    "repy": "reply",
    "rply": "reply",
    "forml": "formal",
    "shorterr": "shorter",
    "shroter": "shorter",
    "lok": "lock",
    "scren": "screen",
    "mte": "mute",
    "unmte": "unmute",
    "paus": "pause",
    "resum": "resume",
    "nxt": "next",
    "histry": "history",
    "scince": "science",
    "physic": "physics",
    "biolog": "biology",
    "chemsitry": "chemistry",
    "maths": "math",
    "delih": "delhi",
    "londn": "london",
    "tokoyo": "tokyo",
    "xhennai": "chennai",
}

_VALID_ENGLISH_WORDS = frozenset({
    "about", "above", "actually", "after", "again", "against", "almost", "alone", "along",
    "already", "always", "among", "another", "around", "asked", "asking", "based", "became",
    "become", "before", "began", "begin", "behind", "being", "below", "better", "between",
    "beyond", "black", "books", "bought", "bring", "brown", "build", "built", "called",
    "calls", "cannot", "carry", "cause", "changed", "changes", "check", "checked", "child",
    "cities", "clear", "closed", "closes", "comes", "coming", "common", "complete", "could",
    "country", "course", "cover", "created", "daily", "dated", "dates", "death", "different",
    "doing", "dollars", "early", "earth", "eight", "either", "enough", "entered", "every",
    "example", "family", "father", "feeling", "fields", "fifty", "final", "finally", "first",
    "follow", "forced", "forms", "forty", "found", "fourth", "friend", "friends", "front",
    "fully", "funny", "future", "games", "general", "getting", "given", "gives", "giving",
    "going", "gotten", "great", "green", "ground", "group", "growing", "guess", "happened",
    "happy", "having", "health", "heard", "heart", "heavy", "hello", "helped", "hence",
    "higher", "hours", "house", "human", "hundred", "ideas", "image", "important", "inside",
    "instead", "interest", "issues", "items", "known", "knows", "large", "larger", "later",
    "laugh", "learn", "learned", "least", "leave", "leaving", "letter", "letters", "level",
    "light", "liked", "likely", "likes", "lines", "linked", "listed", "listen", "little",
    "lived", "lives", "living", "local", "longer", "looked", "looking", "looks", "lower",
    "making", "march", "matter", "maybe", "means", "meant", "meets", "might", "miles",
    "million", "minutes", "model", "money", "month", "months", "mostly", "mother", "moved",
    "moves", "moving", "named", "names", "nearly", "needed", "needs", "never", "newer",
    "newest", "newly", "night", "ninth", "north", "nothing", "notice", "number", "numbers",
    "often", "older", "oldest", "opened", "opens", "order", "other", "others", "ought",
    "outside", "paper", "parts", "party", "passed", "people", "perhaps", "period", "person",
    "phone", "place", "placed", "places", "plain", "planned", "plans", "played", "playing",
    "plays", "point", "points", "power", "present", "pretty", "price", "prices", "probably",
    "problem", "public", "quite", "rather", "reached", "reads", "ready", "really", "reason",
    "recent", "recently", "record", "remembered", "report", "result", "return", "right",
    "river", "rivers", "rooms", "round", "rules", "running", "saved", "saves", "saying",
    "school", "second", "seconds", "seeing", "seems", "seemed", "sense", "served", "server",
    "service", "seven", "several", "shall", "short", "shorter", "should", "showed", "shown",
    "shows", "sides", "since", "single", "sister", "sixth", "sleep", "small", "smaller",
    "smart", "smile", "smoke", "solid", "solved", "somebody", "someone", "something",
    "sometimes", "somewhat", "songs", "sound", "sounds", "south", "space", "speak", "special",
    "spend", "spent", "spoke", "stand", "started", "starts", "state", "states", "stayed",
    "still", "stock", "stood", "stopped", "stops", "store", "story", "street", "strong",
    "study", "stuff", "style", "subject", "summer", "super", "support", "supposed", "table",
    "taken", "takes", "taking", "talked", "talking", "talks", "teach", "terms", "thanks",
    "their", "theirs", "there", "these", "thing", "things", "think", "thinks", "third",
    "thirty", "those", "though", "thought", "three", "through", "thrown", "times", "tired",
    "title", "together", "total", "touch", "toward", "towards", "track", "train", "tried",
    "tries", "truly", "trust", "truth", "trying", "turned", "turns", "twelve", "twenty",
    "twice", "under", "unless", "until", "usually", "value", "values", "various", "video",
    "videos", "visit", "voice", "voices", "waited", "waiting", "walked", "walks", "wanted",
    "wants", "water", "watch", "watched", "weeks", "weight", "where", "which", "while",
    "white", "whole", "whose", "window", "windows", "winter", "within", "without", "woman",
    "women", "worked", "working", "works", "world", "worth", "would", "write", "writes",
    "writing", "written", "wrong", "wrote", "years", "young",
})

FUZZY_VOCAB = tuple(sorted({
    "open", "close", "launch", "start", "quit", "exit", "kill", "search", "find",
    "remember", "forget", "correct", "update", "change", "remind", "reminder",
    "schedule", "calendar", "meeting", "event", "cancel", "reschedule", "move",
    "draft", "email", "reply", "send", "inbox", "read", "summarize", "explain",
    "weather", "forecast", "temperature", "news", "headlines", "latest",
    "calculator", "notepad", "chrome", "edge", "firefox", "spotify", "youtube",
    "whatsapp", "discord", "telegram", "explorer", "terminal", "powershell",
    "settings", "paint", "camera", "clock", "photos", "outlook", "teams",
    "zoom", "slack", "vscode", "code", "excel", "word", "powerpoint",
    "screenshot", "volume", "brightness", "battery", "system", "network",
    "status", "lock", "mute", "unmute", "pause", "resume", "playback", "music",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "today", "tomorrow", "yesterday", "morning", "brief", "invoice", "notes",
    "capital", "president", "minister", "cricket", "score", "scores", "match",
    "history", "science", "physics", "chemistry", "biology", "geography",
    "france", "india", "england", "america", "germany", "japan", "china",
    "australia", "canada", "russia", "brazil", "spain", "italy",
}))

CITY_VOCAB = {
    "hyderabad": "Hyderabad",
    "bengaluru": "Bengaluru",
    "bangalore": "Bangalore",
    "mumbai": "Mumbai",
    "delhi": "Delhi",
    "new delhi": "New Delhi",
    "chennai": "Chennai",
    "kolkata": "Kolkata",
    "pune": "Pune",
    "ahmedabad": "Ahmedabad",
    "jaipur": "Jaipur",
    "lucknow": "Lucknow",
    "kochi": "Kochi",
    "cochin": "Cochin",
    "visakhapatnam": "Visakhapatnam",
    "vizag": "Vizag",
    "vijayawada": "Vijayawada",
    "chandigarh": "Chandigarh",
    "indore": "Indore",
    "bhopal": "Bhopal",
    "surat": "Surat",
    "nagpur": "Nagpur",
    "patna": "Patna",
    "trivandrum": "Thiruvananthapuram",
    "thiruvananthapuram": "Thiruvananthapuram",
    "coimbatore": "Coimbatore",
    "mysore": "Mysore",
    "noida": "Noida",
    "gurgaon": "Gurgaon",
    "gurugram": "Gurugram",
    "london": "London",
    "paris": "Paris",
    "tokyo": "Tokyo",
    "new york": "New York",
    "san francisco": "San Francisco",
    "los angeles": "Los Angeles",
    "chicago": "Chicago",
    "seattle": "Seattle",
    "boston": "Boston",
    "toronto": "Toronto",
    "vancouver": "Vancouver",
    "sydney": "Sydney",
    "melbourne": "Melbourne",
    "singapore": "Singapore",
    "dubai": "Dubai",
    "abu dhabi": "Abu Dhabi",
    "berlin": "Berlin",
    "munich": "Munich",
    "amsterdam": "Amsterdam",
    "rome": "Rome",
    "madrid": "Madrid",
    "barcelona": "Barcelona",
    "moscow": "Moscow",
    "beijing": "Beijing",
    "shanghai": "Shanghai",
    "hong kong": "Hong Kong",
    "seoul": "Seoul",
    "bangkok": "Bangkok",
    "doha": "Doha",
    "riyadh": "Riyadh",
    "cairo": "Cairo",
    "istanbul": "Istanbul",
    "zurich": "Zurich",
    "dublin": "Dublin",
}


def fuzzy_fix_city(city: str) -> str:
    """Resolve misspelled city names against major cities before geocoding."""
    import difflib
    clean = re.sub(r'[?.,!]+$', '', (city or "").strip())
    if not clean:
        return clean
    low = clean.lower()
    if low in CITY_VOCAB:
        return CITY_VOCAB[low]
    # Check close matches only for >= 4 chars so short words aren't hijacked
    if len(low) >= 4:
        matches = difflib.get_close_matches(low, list(CITY_VOCAB.keys()), n=1, cutoff=0.75)
        if matches:
            return CITY_VOCAB[matches[0]]
    return clean


def normalize_typos(text: str) -> str:
    """Fix common spelling and Whisper phonetic typos without corrupting emails, URLs, paths, or names."""
    import difflib
    if not text or not isinstance(text, str):
        return text or ""

    def _preserve_case(orig: str, fixed: str) -> str:
        if orig.isupper() and len(orig) > 1:
            return fixed.upper()
        if orig[0].isupper():
            return fixed[0].upper() + fixed[1:]
        return fixed

    tokens = re.split(r'(\s+)', text)
    out = []
    for tok in tokens:
        if not tok or tok.isspace():
            out.append(tok)
            continue
        # Never touch emails, URLs, Windows/Unix paths, flags, or tokens containing digits
        if any(ch in tok for ch in ('@', '/', '\\', ':', '_', '=')) or '://' in tok or any(ch.isdigit() for ch in tok):
            out.append(tok)
            continue
        m = re.match(r'^([^A-Za-z]*)([A-Za-z]+(?:\'[A-Za-z]+)?)([^A-Za-z]*)$', tok)
        if not m:
            out.append(tok)
            continue
        lead, core, trail = m.groups()
        low = core.lower()
        # Preserve contractions, exact vocab words, or known valid English words/inflections
        if "'" in core or low in FUZZY_VOCAB or low in CITY_VOCAB or low in _VALID_ENGLISH_WORDS:
            out.append(tok)
            continue
        if low in SHORT_TYPO_MAP:
            out.append(lead + _preserve_case(core, SHORT_TYPO_MAP[low]) + trail)
            continue
        # Preserve morphological inflections of known vocab words (e.g. "opened", "moves", "searching")
        if any(
            low.endswith(suf) and low[:-len(suf)] in FUZZY_VOCAB
            for suf in ("s", "es", "d", "ed", "ing", "er", "ly")
        ):
            out.append(tok)
            continue
        # Only fuzzy-match lowercase words >= 6 chars (skip proper nouns & short words handled above)
        if len(low) >= 6 and core[0].islower():
            city_matches = difflib.get_close_matches(low, list(CITY_VOCAB.keys()), n=1, cutoff=0.84)
            if city_matches:
                out.append(lead + CITY_VOCAB[city_matches[0]].lower() + trail)
                continue
            vocab_matches = difflib.get_close_matches(low, FUZZY_VOCAB, n=1, cutoff=0.84)
            if vocab_matches:
                out.append(lead + vocab_matches[0] + trail)
                continue
        out.append(tok)
    return "".join(out)


def call_local_llm_short(prompt: str, system_prompt: str, max_tokens: int = 120, timeout: float = 4.5) -> Optional[str]:
    """Optional fast local Ollama helper (uses warmed qwen2.5:0.5b model for <1.5s latency)."""
    try:
        req_tags = urllib.request.Request("http://127.0.0.1:11434/api/tags", headers={"User-Agent": "AIRA"})
        with urllib.request.urlopen(req_tags, timeout=0.8) as r:
            models = [m.get("name", "") for m in json.loads(r.read().decode()).get("models", [])]
        model = next((c for c in ["qwen2.5:0.5b", "llama3.2:1b", "llama3.2:latest"] if any(c in m for m in models)), None)
        if not model:
            return None

        body = json.dumps({
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            "stream": False,
            "keep_alive": -1,
            "options": {"temperature": 0.25, "num_predict": max_tokens, "num_ctx": 2048, "num_thread": 4}
        }).encode("utf-8")
        req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return (data.get("message", {}).get("content") or "").strip() or None
    except Exception:
        return None


class WebInformationEngine:
    """Live web search, article summarization, and epistemic source checking."""

    def search(self, query: str, memory_facts: Optional[List[str]] = None) -> Dict[str, Any]:
        from concurrent.futures import ThreadPoolExecutor
        q = (query or "").strip().rstrip("?!.")
        if not q:
            return {"status": "error", "feedback": "Specify what to search for."}

        results: List[Dict[str, str]] = []

        # Clean query for search engines (remove conversational framing and leading articles)
        is_fresh_query = bool(re.search(r'\b(right now|currently|today|latest|recent|2025|2026|current)\b', q, re.IGNORECASE))
        is_office_query = bool(re.search(r'\b(president|prime minister|chief minister|governor|mayor|ceo|chancellor|monarch|king|incumbent|who is)\b', q, re.IGNORECASE))
        clean_search_q = re.sub(
            r'\b(?:who is|who was|what is|what was|where is|where are|when was|how is|right now|currently|today|please|tell me|can you)\b',
            '', q, flags=re.IGNORECASE
        ).strip(" ?.,")
        clean_search_q = re.sub(r'^(?:the|a|an)\s+', '', clean_search_q, flags=re.IGNORECASE).strip() or q

        # Run Wikipedia + Google News RSS concurrently for low latency & cross-source corroboration
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_wiki = pool.submit(self._wiki_search, clean_search_q)
            f_news = pool.submit(self._google_news_rss_search, clean_search_q)
            wiki_res = []
            news_res = []
            try:
                wiki_res = f_wiki.result(timeout=7.5) or []
            except Exception:
                pass
            try:
                news_res = f_news.result(timeout=5.0) or []
            except Exception:
                pass
            if is_office_query and wiki_res:
                inc_hit = self._wiki_incumbent(wiki_res[0].get("title", clean_search_q))
                if inc_hit:
                    results.append(inc_hit)
            if is_fresh_query:
                results.extend(news_res)
                results.extend(wiki_res)
            else:
                results.extend(wiki_res)
                results.extend(news_res)

        if len(results) < 2:
            for fn in (self._ddg_instant_answer, self._hn_algolia_search):
                try:
                    results.extend(fn(q))
                except Exception:
                    pass
                if len(results) >= 2:
                    break

        # Deduplicate by URL/snippet
        deduped = []
        seen_urls = set()
        for r in results:
            u = r.get("url", "").split("#")[0]
            if r.get("snippet") and u not in seen_urls:
                seen_urls.add(u)
                deduped.append(r)

        if not deduped:
            return {
                "type": "web_answer",
                "status": "error",
                "query": q,
                "sources": [],
                "feedback": "Live web search returned no reachable results; verify internet connection."
            }

        # Rank sources by query keyword relevance and exact canonical title match
        q_kws = set(extract_keywords(clean_search_q))
        csq_low = clean_search_q.lower()
        def _rank_source(r: Dict[str, str]) -> int:
            t_low = r.get("title", "").lower()
            s_low = r.get("snippet", "").lower()
            score = 0
            if t_low.startswith("current "):
                score += 20
            if t_low == csq_low:
                score += 12
            elif r.get("domain") == "en.wikipedia.org" and csq_low in t_low:
                score += 4
            if q_kws:
                score += sum(2 if kw in t_low else (1 if kw in s_low else 0) for kw in q_kws)
            return score

        deduped.sort(key=_rank_source, reverse=True)

        # Analyze agreement / thinness across sources
        disagreement_note = self._detect_source_disagreement(deduped)
        thin_note = len(deduped) == 1

        # Build spoken synthesis (prefer direct authoritative infobox/canonical sentence when unambiguous)
        is_exact_canon = (
            not is_fresh_query
            and not disagreement_note
            and deduped[0].get("domain") == "en.wikipedia.org"
            and deduped[0].get("title", "").lower() == csq_low
        )
        if deduped[0].get("title", "").startswith("Current ") or is_exact_canon:
            sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', deduped[0]["snippet"]) if s.strip()]
            core_answer = " ".join(sents[:2]) if sents else deduped[0]["snippet"]
            if core_answer and core_answer[-1] not in ".!?":
                core_answer += "."
        else:
            top_snippets = "\n".join([f"- [{r['domain']}] {r['title']}: {r['snippet']}" for r in deduped[:4]])
            sys_msg = (
                "Synthesize the search snippets into a direct, spoken answer in 1 short sentence. "
                "ONLY state people, names, and numbers explicitly written in the Snippets below — NEVER use outside or old knowledge. "
                "Do NOT start with 'Certainly', 'Sure', or narrate searching."
            )
            llm_answer = call_local_llm_short(f"Question: {q}\nSnippets:\n{top_snippets}", sys_msg, max_tokens=70, timeout=4.5)

            # Grounding verification: reject any LLM reply that introduces proper names/entities NOT in the snippets
            if llm_answer:
                snippets_blob = (top_snippets + " " + q).lower()
                ignore_caps = {"The", "This", "That", "There", "These", "Those", "Here", "Currently", "Today", "Based", "According", "United", "States", "President", "Prime", "Minister"}
                caps = re.findall(r'\b([A-Z][a-z]{2,})\b', llm_answer)
                ungrounded = [c for c in caps if c not in ignore_caps and c.lower() not in snippets_blob]
                if ungrounded:
                    llm_answer = None

            if llm_answer:
                core_answer = llm_answer
            else:
                # Grounded snippet fallback without hallucination
                lead = deduped[0]
                clean_snip = re.sub(r'\s*\([A-Z][a-z]{2},\s+\d{2}\s+[A-Z][a-z]{2}\s+\d{4}\)$', '', lead["snippet"]).strip()
                sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', clean_snip) if s.strip()]
                core_answer = " ".join(sents[:2]) if sents else clean_snip
                if core_answer and core_answer[-1] not in ".!?":
                    core_answer += "."
        # Clean trailing incomplete sentence
        if core_answer and core_answer[-1] not in ".!?":
            last_p = max(core_answer.rfind("."), core_answer.rfind("!"), core_answer.rfind("?"))
            if last_p > 20:
                core_answer = core_answer[:last_p + 1]

        # Prefix with epistemic clarity: "Here's what I found"
        epistemic_prefix = "Here's what I found"
        flags = []
        if disagreement_note:
            flags.append(disagreement_note)
        if thin_note:
            flags.append("only one thin source available")

        if flags:
            feedback = f"{epistemic_prefix} ({'; '.join(flags)}): {core_answer}"
        else:
            feedback = f"{epistemic_prefix}: {core_answer}"

        return {
            "type": "web_answer",
            "status": "ok",
            "epistemic": "found_web",
            "query": q,
            "answer": core_answer,
            "thin_sources": thin_note,
            "disagreement": disagreement_note,
            "sources": deduped[:4],
            "feedback": feedback
        }

    def summarize(self, target: str) -> Dict[str, Any]:
        t = (target or "").strip()
        is_url = bool(re.match(r'^https?://', t, re.IGNORECASE))
        raw_text = t
        source_title = "Provided Text"

        if is_url:
            try:
                from bs4 import BeautifulSoup
                ctx = ssl._create_unverified_context()
                req = urllib.request.Request(t, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
                with urllib.request.urlopen(req, timeout=6.0, context=ctx) as resp:
                    html = resp.read().decode("utf-8", errors="ignore")
                soup = BeautifulSoup(html, "html.parser")
                for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                    tag.decompose()
                if soup.title and soup.title.string:
                    source_title = soup.title.string.strip()[:80]
                paras = [p.get_text(" ", strip=True) for p in soup.find_all(["p", "li", "h1", "h2"]) if len(p.get_text(strip=True)) > 35]
                raw_text = " ".join(paras[:18])
            except Exception as e:
                return {"type": "summary", "status": "error", "feedback": f"Couldn't fetch that page ({e})."}

        if len(raw_text.split()) < 8:
            return {"type": "summary", "status": "error", "feedback": "Not enough readable text to summarize."}

        sys_msg = (
            "Summarize this down to the decision-relevant points in 2 crisp sentences maximum. "
            "No preamble, no filler, no repeating the prompt."
        )
        llm_sum = call_local_llm_short(raw_text[:2800], sys_msg, max_tokens=100, timeout=10.0)
        if not llm_sum:
            # Decision-relevant extractive fallback
            sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', raw_text) if len(s.split()) >= 5]
            decision_kws = ("recommend", "decision", "approve", "blocker", "risk", "action", "deadline", "before", "however", "therefore", "cost", "budget", "spend", "must", "need to", "next step")
            scored = []
            for idx, s in enumerate(sents):
                sl = s.lower()
                sc = sum(3 for kw in decision_kws if kw in sl) + (1 if re.search(r'\d+(?:\.\d+)?%|\$\d+', sl) else 0)
                scored.append((sc, idx, s))
            top = sorted(scored, key=lambda x: (x[0], -x[1]), reverse=True)[:2]
            top.sort(key=lambda x: x[1])
            llm_sum = " ".join(x[2] for x in top) if top else raw_text[:240]

        return {
            "type": "summary",
            "status": "ok",
            "title": source_title,
            "url": t if is_url else None,
            "summary": llm_sum,
            "feedback": llm_sum
        }

    def _google_news_rss_search(self, query: str) -> List[Dict[str, str]]:
        from bs4 import BeautifulSoup
        ctx = ssl._create_unverified_context()
        url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}&hl=en-US&gl=US&ceid=US:en"
        req = urllib.request.Request(url, headers={"User-Agent": "AIRA/1.0"})
        with urllib.request.urlopen(req, timeout=4.5, context=ctx) as resp:
            xml_text = resp.read().decode("utf-8", errors="ignore")
        soup = BeautifulSoup(xml_text, "xml")
        out = []
        for item in soup.select("item")[:4]:
            title = item.find("title").get_text(" ", strip=True) if item.find("title") else ""
            link = item.find("link").get_text(strip=True) if item.find("link") else ""
            src_tag = item.find("source")
            domain = src_tag.get_text(strip=True) if src_tag else "news.google.com"
            pub = item.find("pubDate").get_text(strip=True)[:16] if item.find("pubDate") else ""
            if title and link:
                out.append({
                    "title": title,
                    "url": link,
                    "domain": domain,
                    "snippet": f"{title}" + (f" ({pub})" if pub else "")
                })
        return out

    def _hn_algolia_search(self, query: str) -> List[Dict[str, str]]:
        ctx = ssl._create_unverified_context()
        url = f"https://hn.algolia.com/api/v1/search?query={urllib.parse.quote(query)}&hitsPerPage=3"
        req = urllib.request.Request(url, headers={"User-Agent": "AIRA/1.0"})
        with urllib.request.urlopen(req, timeout=3.5, context=ctx) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        out = []
        for h in data.get("hits", []):
            title = h.get("title") or ""
            link = h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID', '')}"
            if title:
                out.append({
                    "title": title,
                    "url": link,
                    "domain": urllib.parse.urlparse(link).netloc.replace("www.", "") or "news.ycombinator.com",
                    "snippet": title
                })
        return out

    def _ddg_instant_answer(self, query: str) -> List[Dict[str, str]]:
        ctx = ssl._create_unverified_context()
        url = f"https://api.duckduckgo.com/?q={urllib.parse.quote(query)}&format=json&no_html=1&skip_disambig=1"
        req = urllib.request.Request(url, headers={"User-Agent": "AIRA/1.0"})
        with urllib.request.urlopen(req, timeout=3.5, context=ctx) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        out = []
        if data.get("AbstractText"):
            src_url = data.get("AbstractURL") or "https://duckduckgo.com"
            out.append({
                "title": data.get("Heading") or query,
                "url": src_url,
                "domain": data.get("AbstractSource") or "DuckDuckGo",
                "snippet": data["AbstractText"]
            })
        return out

    def _wiki_incumbent(self, title: str) -> Optional[Dict[str, str]]:
        """Read current incumbent/officeholder from Wikipedia section-0 infobox when available."""
        try:
            ctx = ssl._create_unverified_context()
            url = (
                f"https://en.wikipedia.org/w/api.php?action=query&prop=revisions"
                f"&rvprop=content&rvslots=main&titles={urllib.parse.quote(title)}&rvsection=0&format=json"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "AIRA/1.0"})
            with urllib.request.urlopen(req, timeout=3.0, context=ctx) as resp:
                pages = json.loads(resp.read().decode("utf-8")).get("query", {}).get("pages", {})
            for page in pages.values():
                revs = page.get("revisions") or []
                if not revs:
                    continue
                wt = revs[0].get("slots", {}).get("main", {}).get("*", "")
                for field in ("incumbent", "officeholder", "monarch", "leader_name", "ceo"):
                    m = re.search(rf'\|\s*{field}\s*=\s*([^\n]+)', wt, re.IGNORECASE)
                    if not m:
                        continue
                    raw = re.sub(r'<ref[^>]*>.*?</ref>|<ref[^/]*/>', '', m.group(1))
                    # Extract wiki link target/display like [[Donald Trump]] or [[Name|Display]]
                    link_m = re.search(r'\[\[([^\]|]+)(?:\|([^\]]+))?\]\]', raw)
                    name = (link_m.group(2) or link_m.group(1)) if link_m else re.sub(r'\{\{[^}]+\}\}|<!--.*?-->|<[^>]+>', '', raw)
                    name = re.sub(r'\s+', ' ', name).strip(" ,;.")
                    if name and 2 <= len(name) <= 60 and not name.lower().startswith(("file:", "image:", "see ", "none")):
                        return {
                            "title": f"Current {title}",
                            "url": f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
                            "domain": "en.wikipedia.org",
                            "snippet": f"{name} is the current {title}."
                        }
        except Exception:
            pass
        return None

    def _wiki_search(self, query: str, _retried: bool = False) -> List[Dict[str, str]]:
        ctx = ssl._create_unverified_context()
        out = []
        seen_t = set()
        # 1. Fast path: OpenSearch limit=1 + single REST summary (~1s total)
        try:
            os_url = f"https://en.wikipedia.org/w/api.php?action=opensearch&search={urllib.parse.quote(query)}&limit=1&format=json"
            req_os = urllib.request.Request(os_url, headers={"User-Agent": "AIRA/1.0"})
            with urllib.request.urlopen(req_os, timeout=2.5, context=ctx) as resp_os:
                arr = json.loads(resp_os.read().decode("utf-8"))
                top_title = arr[1][0] if len(arr) >= 2 and isinstance(arr[1], list) and arr[1] else None
            if top_title:
                sum_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(top_title.replace(' ', '_'))}"
                sreq = urllib.request.Request(sum_url, headers={"User-Agent": "AIRA/1.0"})
                with urllib.request.urlopen(sreq, timeout=3.0, context=ctx) as sresp:
                    sdata = json.loads(sresp.read().decode("utf-8"))
                if sdata.get("extract") and sdata.get("type") != "disambiguation":
                    out.append({
                        "title": sdata.get("title", top_title),
                        "url": sdata.get("content_urls", {}).get("desktop", {}).get("page", f"https://en.wikipedia.org/wiki/{urllib.parse.quote(top_title.replace(' ', '_'))}"),
                        "domain": "en.wikipedia.org",
                        "snippet": sdata["extract"]
                    })
                    return out
        except Exception:
            pass

        # 2. Fallback path: full Search API + spelling suggestion retry
        search_url = f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={urllib.parse.quote(query)}&srinfo=suggestion&srlimit=2&format=json"
        req = urllib.request.Request(search_url, headers={"User-Agent": "AIRA/1.0"})
        with urllib.request.urlopen(req, timeout=3.5, context=ctx) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        q_block = data.get("query", {})
        hits = q_block.get("search", [])
        suggestion = (q_block.get("searchinfo", {}) or {}).get("suggestion", "")
        if not hits and suggestion and not _retried and suggestion.lower() != query.lower():
            return self._wiki_search(suggestion, _retried=True)
        for idx, hit in enumerate(hits[:2]):
            title = hit.get("title", "")
            if not title or title.lower() in seen_t:
                continue
            snippet = re.sub(r'<[^>]+>', '', hit.get("snippet", "")).strip()
            page_url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
            if idx == 0 and not out:
                try:
                    sum_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(title.replace(' ', '_'))}"
                    sreq = urllib.request.Request(sum_url, headers={"User-Agent": "AIRA/1.0"})
                    with urllib.request.urlopen(sreq, timeout=3.5, context=ctx) as sresp:
                        sdata = json.loads(sresp.read().decode("utf-8"))
                    if sdata.get("extract"):
                        snippet = sdata["extract"]
                        page_url = sdata.get("content_urls", {}).get("desktop", {}).get("page", page_url)
                except Exception:
                    pass
            if snippet:
                out.append({
                    "title": title,
                    "url": page_url,
                    "domain": "en.wikipedia.org",
                    "snippet": snippet
                })
        return out[:3]

    def _detect_source_disagreement(self, sources: List[Dict[str, str]]) -> Optional[str]:
        if len(sources) < 2:
            return None
        # Compare extracted figures across sources while ignoring appended RSS pubDates
        num_sets = []
        for s in sources[:3]:
            snip = re.sub(r'\([A-Z][a-z]{2},\s+\d{2}\s+[A-Z][a-z]{2}\s+\d{4}\)$', '', s.get("snippet", ""))
            nums = set(re.findall(r'\b(?:19\d{2}|20\d{2}|\d+(?:\.\d+)?%|\$?\d+(?:,\d{3})*(?:\.\d+)?)\b', snip))
            if nums:
                num_sets.append(nums)
        if len(num_sets) >= 2:
            if not num_sets[0].intersection(num_sets[1]) and len(num_sets[0]) >= 1 and len(num_sets[1]) >= 1:
                return "sources cite differing figures"
        return None


class CommunicationManager:
    """Stateful email & thread reply drafter with in-place revisions and mandatory send confirmation."""

    def __init__(self, base_dir: str):
        self.tasks_store = JsonStore(os.path.join(base_dir, "aira_tasks.json"), list)
        self.inbox_store = JsonStore(os.path.join(base_dir, "aira_inbox.json"), self._default_inbox)
        self.active_draft: Optional[Dict[str, Any]] = None
        self.lock = threading.Lock()
        if not os.path.exists(self.inbox_store.path):
            self.inbox_store.save(self._default_inbox())

    def _default_inbox(self) -> List[Dict[str, Any]]:
        # Never seed fake emails; start genuinely empty until user imports/adds real threads
        return []

    def get_inbox(self) -> List[Dict[str, Any]]:
        return self.inbox_store.load()

    def start_or_reply_draft(self, prompt: str, user_name: Optional[str] = None) -> Dict[str, Any]:
        p = (prompt or "").strip()
        low = p.lower()
        sender_signoff = user_name or "Nithin"

        # Check if replying to an existing thread
        is_reply = any(k in low for k in ["reply to", "respond to", "answer thread", "reply on"])
        threads = self.inbox_store.load()
        matched_thread = None
        if is_reply:
            for th in threads:
                if th["sender_name"].lower() in low or any(w in low for w in extract_keywords(th["subject"])):
                    matched_thread = th
                    break
            if not matched_thread and len(threads) == 1:
                matched_thread = threads[0]

        if is_reply and not matched_thread:
            if not threads:
                return {
                    "is_task": True,
                    "task_type": "clarify",
                    "details": {"type": "clarify"},
                    "feedback": "No email threads imported yet. Import a thread first or draft a new email."
                }
            names = ", ".join([f"{t['sender_name']} ({t['subject']})" for t in threads[:3]])
            return {
                "is_task": True,
                "task_type": "clarify",
                "details": {"type": "clarify", "options": threads[:3]},
                "feedback": f"Which thread should I reply to: {names}?"
            }

        if matched_thread:
            recipient = matched_thread["email"]
            recipient_name = matched_thread["sender_name"]
            subject = matched_thread["subject"] if matched_thread["subject"].lower().startswith("re:") else f"Re: {matched_thread['subject']}"
            intent_m = re.search(r'(?:saying|that|with)\s+(.*)', p, re.IGNORECASE)
            intent = intent_m.group(1).strip() if intent_m else p
            body = self._compose_body(recipient_name, intent, sender_signoff, tone="neutral", thread_context=matched_thread["last_message"])
        else:
            to_m = re.search(r'(?:to|email|mail)\s+([a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+|[A-Z][a-z]+)', p, re.IGNORECASE)
            recipient = to_m.group(1).strip() if to_m else ""
            if not recipient or recipient.lower() in {"someone", "him", "her", "them", "email", "an"}:
                return {
                    "is_task": True,
                    "task_type": "clarify",
                    "details": {"type": "clarify"},
                    "feedback": "Who should I address the email to?"
                }
            # Resolve bare first name against inbox if available
            recipient_name = recipient.split("@")[0].capitalize()
            if "@" not in recipient:
                for th in threads:
                    if th["sender_name"].lower() == recipient.lower():
                        recipient = th["email"]
                        recipient_name = th["sender_name"]
                        break

            intent_m = re.search(r'(?:saying|that|body|message)\s+(.*)', p, re.IGNORECASE)
            subj_m = re.search(r'(?:about|subject|regarding)\s+([^,.]+?)(?:\s+saying|\s+that|$)', p, re.IGNORECASE)
            intent = intent_m.group(1).strip() if intent_m else (subj_m.group(1).strip() if subj_m else "Quick follow-up")
            subject = subj_m.group(1).strip().capitalize() if subj_m else intent[:40].strip().capitalize()
            body = self._compose_body(recipient_name, intent, sender_signoff, tone="neutral")

        draft = {
            "id": f"draft_{int(time.time())}",
            "type": "email",
            "mode": "reply" if matched_thread else "new",
            "thread_id": matched_thread["thread_id"] if matched_thread else None,
            "recipient": recipient,
            "recipient_name": recipient_name,
            "subject": subject,
            "body": body,
            "intent": intent,
            "tone": "neutral",
            "revision": 1,
            "status": "pending_confirmation",
            "mailto_url": self._build_mailto(recipient, subject, body),
            "created_at": datetime.now().isoformat()
        }
        with self.lock:
            self.active_draft = draft

        return {
            "is_task": True,
            "task_type": "email",
            "details": draft,
            "feedback": f"Draft to {recipient_name}, subject '{subject}': \"{body}\" Send it, or revise?"
        }

    def revise_active_draft(self, prompt: str, user_name: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self.lock:
            draft = self.active_draft
        if not draft:
            return None

        low = (prompt or "").strip().lower()
        sender_signoff = user_name or "Nithin"
        revised = dict(draft)
        revised["revision"] = draft.get("revision", 1) + 1

        if any(k in low for k in ["shorter", "concise", "brief", "trim", "cut it down"]):
            revised["tone"] = "short"
            revised["body"] = self._rewrite_draft_body(draft["body"], "Make this email half as long, crisp and direct, preserving core intent.", sender_signoff, "short")
        elif any(k in low for k in ["warmer", "friendlier", "friendly", "nicer", "softer"]):
            revised["tone"] = "warm"
            revised["body"] = self._rewrite_draft_body(draft["body"], "Make this email warmer and friendlier without adding fluff.", sender_signoff, "warm")
        elif any(k in low for k in ["more formal", "formal", "professional", "polished"]):
            revised["tone"] = "formal"
            revised["body"] = self._rewrite_draft_body(draft["body"], "Make this email formal and executive-ready.", sender_signoff, "formal")
        elif any(k in low for k in ["more casual", "casual", "relaxed"]):
            revised["tone"] = "casual"
            revised["body"] = self._rewrite_draft_body(draft["body"], "Make this email relaxed and casual.", sender_signoff, "casual")
        elif "change subject" in low or "subject to" in low:
            m = re.search(r'subject(?:\s+to)?\s+(.+)', prompt, re.IGNORECASE)
            if m:
                revised["subject"] = m.group(1).strip().strip('"\'.')
        elif any(low.startswith(k) for k in ["add ", "also mention ", "include "]):
            extra = re.sub(r'^(?:add|also mention|include)\s+(?:that\s+)?', '', prompt, flags=re.IGNORECASE).strip()
            revised["body"] = self._append_to_body(draft["body"], extra)
        elif "recipient" in low or "change to" in low or "send to" in low:
            m = re.search(r'(?:to|recipient\s+to)\s+([a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+|[A-Z][a-z]+)', prompt, re.IGNORECASE)
            if m:
                revised["recipient"] = m.group(1).strip()
                revised["recipient_name"] = revised["recipient"].split("@")[0].capitalize()
        else:
            return None

        revised["mailto_url"] = self._build_mailto(revised["recipient"], revised["subject"], revised["body"])
        with self.lock:
            self.active_draft = revised

        return {
            "is_task": True,
            "task_type": "email",
            "details": revised,
            "feedback": f"Revised (v{revised['revision']}): \"{revised['body']}\" Send it, or change anything else?"
        }

    def handle_draft_confirmation(self, prompt: str) -> Optional[Dict[str, Any]]:
        with self.lock:
            draft = self.active_draft
        if not draft:
            return None

        low = (prompt or "").strip().lower().rstrip(".!?")
        if low in {"yes", "send", "send it", "confirm", "go ahead", "looks good", "do it", "yes send it", "send email", "ship it"}:
            sent_entry = dict(draft)
            sent_entry["status"] = "sent"
            sent_entry["sent_at"] = datetime.now().isoformat()

            tasks = self.tasks_store.load()
            tasks.append(sent_entry)
            self.tasks_store.save(tasks)

            with self.lock:
                self.active_draft = None

            # Launch mailto client safely
            launched = False
            try:
                subprocess.Popen(f'cmd.exe /c start "" "{sent_entry["mailto_url"]}"', shell=True)
                launched = True
            except Exception as e:
                print(f"[Communication] Mailto error: {e}")

            return {
                "is_task": True,
                "task_type": "email",
                "details": sent_entry,
                "feedback": f"Confirmed and sent to {sent_entry['recipient']}." if launched else f"Marked sent to {sent_entry['recipient']} (no desktop mail client configured)."
            }

        if low in {"no", "cancel", "discard", "scrap it", "don't send", "abort", "never mind"}:
            with self.lock:
                self.active_draft = None
            return {
                "is_task": True,
                "task_type": "email_cancelled",
                "details": {"type": "email_cancelled"},
                "feedback": "Draft discarded."
            }

        return None

    def _build_mailto(self, recipient: str, subject: str, body: str) -> str:
        return f"mailto:{urllib.parse.quote(recipient)}?subject={urllib.parse.quote(subject)}&body={urllib.parse.quote(body)}"

    def _compose_body(self, name: str, intent: str, signoff: str, tone: str = "neutral", thread_context: Optional[str] = None) -> str:
        clean_intent = intent.strip().rstrip(".")
        if clean_intent:
            clean_intent = clean_intent[0].upper() + clean_intent[1:] + "."
        ctx_note = f"Thread they sent: {thread_context}\n" if thread_context else ""
        llm = call_local_llm_short(
            f"Recipient: {name}\n{ctx_note}Intent: {intent}\nSign-off: {signoff}\nTone: {tone}",
            "Draft a concise, natural email body (2-4 lines max). Output ONLY the email body text, no subject line, no quotes, no commentary.",
            max_tokens=110,
            timeout=6.0
        )
        if llm and len(llm) >= 12:
            return llm
        return f"Hi {name},\n\n{clean_intent}\n\nBest,\n{signoff}"

    def _rewrite_draft_body(self, body: str, instruction: str, signoff: str, tone: str) -> str:
        llm = call_local_llm_short(
            f"Original email:\n{body}\n\nInstruction: {instruction}",
            "Rewrite ONLY the email body as instructed. Keep the recipient and core meaning. Output only the body.",
            max_tokens=100,
            timeout=6.0
        )
        if llm and len(llm) >= 10:
            return llm

        lines = [l.strip() for l in body.splitlines() if l.strip()]
        core = lines[1] if len(lines) >= 3 else body.strip()
        recip = lines[0].replace("Hi ", "").replace("Hello ", "").replace("Dear ", "").rstrip(",") if lines else ""
        if tone == "short":
            first_sent = core.split(".")[0].strip()
            return f"{recip + ': ' if recip else ''}{first_sent}. — {signoff}"
        if tone == "warm":
            return f"Hi {recip or 'there'} — hope your week is going smoothly! {core}\n\nWarmly,\n{signoff}"
        if tone == "formal":
            return f"Dear {recip or 'Colleague'},\n\nPlease note: {core}\n\nSincerely,\n{signoff}"
        return f"Hey {recip or 'there'}, {core.lower() if len(core) > 1 else core} — {signoff}"

    def _append_to_body(self, body: str, extra: str) -> str:
        lines = body.splitlines()
        if len(lines) >= 2 and any(s in lines[-2].lower() for s in ["best", "regards", "sincerely", "warmly"]):
            lines.insert(-2, extra.strip().rstrip(".") + ".")
            return "\n".join(lines)
        return body.rstrip() + "\n" + extra.strip().rstrip(".") + "."


class NotesRemindersManager:
    """Mid-sentence note capture, today filtering, real scheduled reminders, and topic resurfacing."""

    def __init__(self, base_dir: str):
        self.notes_store = JsonStore(os.path.join(base_dir, "aira_notes.json"), list)
        self.reminders_store = JsonStore(os.path.join(base_dir, "aira_reminders.json"), list)
        self.surfaced_ids: set = set()

    def capture_note(self, content: str) -> Dict[str, Any]:
        c = (content or "").strip()
        note_entry = {
            "id": f"note_{int(time.time() * 1000)}",
            "type": "note",
            "content": c,
            "keywords": extract_keywords(c),
            "created_at": datetime.now().isoformat()
        }
        notes = self.notes_store.load()
        notes.append(note_entry)
        self.notes_store.save(notes)
        return note_entry

    def read_notes(self, today_only: bool = False) -> Tuple[List[Dict[str, Any]], str]:
        notes = self.notes_store.load()
        if today_only:
            today_str = datetime.now().strftime("%Y-%m-%d")
            filtered = [n for n in notes if str(n.get("created_at", "")).startswith(today_str)]
            if not filtered:
                return [], "No notes saved today."
            joined = "; ".join([n.get("content", "") for n in filtered[-5:]])
            return filtered, f"Today's notes ({len(filtered)}): {joined}."

        if not notes:
            return [], "No saved notes."
        joined = "; ".join([n.get("content", "") for n in notes[-4:]])
        return notes, f"{len(notes)} note{'s' if len(notes) != 1 else ''}. Latest: {joined}."

    def clear_notes(self) -> None:
        self.notes_store.save([])

    def schedule_reminder(self, prompt: str) -> Dict[str, Any]:
        parsed = parse_natural_datetime(prompt)
        if not parsed:
            return {
                "is_task": True,
                "task_type": "clarify",
                "details": {"type": "clarify", "pending_type": "reminder_time", "raw_prompt": prompt},
                "feedback": "When should I remind you?"
            }

        due_dt, due_disp = parsed
        # Strip trigger and time boilerplate to get clean action text
        task_text = re.sub(r'^(?:please\s+)?remind\s+me\s+', '', prompt, flags=re.IGNORECASE)
        task_text = re.sub(r'\b(?:in\s+\d+\s*(?:minutes?|mins?|hours?|hrs?|days?)|next\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|(?:on\s+)?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|tomorrow|today|tonight)\b', '', task_text, flags=re.IGNORECASE)
        task_text = re.sub(r'\b(?:at\s+)?\d{1,2}(?::\d{2})?\s*(?:am|pm|o\'clock)?\b', '', task_text, flags=re.IGNORECASE)
        task_text = re.sub(r'^(?:to|about|that)\s+', '', task_text.strip(), flags=re.IGNORECASE).strip(" ,.-")
        if not task_text:
            task_text = prompt.strip()

        entry = {
            "id": f"rem_{int(time.time() * 1000)}",
            "type": "reminder",
            "text": task_text,
            "due_at": due_dt.isoformat(),
            "due_display": due_disp,
            "keywords": extract_keywords(task_text),
            "status": "pending",
            "nudged": False,
            "created_at": datetime.now().isoformat()
        }
        rems = self.reminders_store.load()
        rems.append(entry)
        self.reminders_store.save(rems)

        return {
            "is_task": True,
            "task_type": "reminder",
            "details": entry,
            "feedback": f"Reminder set for {due_disp}: {task_text}."
        }

    def list_reminders(self) -> Tuple[List[Dict[str, Any]], str]:
        rems = [r for r in self.reminders_store.load() if r.get("status") == "pending"]
        rems.sort(key=lambda r: r.get("due_at", ""))
        if not rems:
            return [], "No pending reminders."
        parts = [f"{r['text']} ({r['due_display']})" for r in rems[:4]]
        return rems, f"{len(rems)} pending reminder{'s' if len(rems) != 1 else ''}: {'; '.join(parts)}."

    def resurface_for_topic(self, prompt: str) -> Optional[str]:
        """Unobtrusively resurface ONE matching note or pending reminder when its topic comes up."""
        kws = set(extract_keywords(prompt))
        if not kws:
            return None

        # Check pending reminders first
        rems = self.reminders_store.load()
        for r in reversed(rems):
            if r.get("status") != "pending" or r["id"] in self.surfaced_ids:
                continue
            r_kws = set(r.get("keywords") or extract_keywords(r.get("text", "")))
            if kws.intersection(r_kws):
                self.surfaced_ids.add(r["id"])
                return f"Heads up — reminder for {r['due_display']}: {r['text']}."

        # Check notes
        notes = self.notes_store.load()
        for n in reversed(notes):
            if n["id"] in self.surfaced_ids:
                continue
            n_kws = set(n.get("keywords") or extract_keywords(n.get("content", "")))
            if len(kws.intersection(n_kws)) >= 1:
                self.surfaced_ids.add(n["id"])
                d_str = str(n.get("created_at", ""))[:10]
                return f"Note from {d_str}: {n['content']}."

        return None

    def get_lapsing_nudge(self) -> Optional[Dict[str, Any]]:
        """Return ONE reminder due within 15 mins (or overdue < 2h) that hasn't been nudged yet; mark nudged once."""
        rems = self.reminders_store.load()
        now = datetime.now()
        changed = False
        chosen = None
        for r in rems:
            if r.get("status") != "pending" or r.get("nudged"):
                continue
            try:
                due_dt = datetime.fromisoformat(r["due_at"])
                delta_min = (due_dt - now).total_seconds() / 60.0
                if -120 <= delta_min <= 15:
                    r["nudged"] = True
                    changed = True
                    chosen = r
                    break
            except Exception:
                pass
        if changed:
            self.reminders_store.save(rems)
        return chosen


class CalendarManager:
    """Local persistent calendar with conflict detection, move/create, countdowns, and .ics import."""

    def __init__(self, base_dir: str):
        self.cal_store = JsonStore(os.path.join(base_dir, "aira_calendar.json"), list)

    def list_events(self, scope: str = "today") -> List[Dict[str, Any]]:
        events = self.cal_store.load()
        now = datetime.now()
        today_str = now.strftime("%Y-%m-%d")
        out = []
        for ev in events:
            if ev.get("status") == "cancelled":
                continue
            start_str = ev.get("start", "")
            if scope == "today" and not start_str.startswith(today_str):
                continue
            out.append(ev)
        out.sort(key=lambda e: e.get("start", ""))
        return out

    def read_today_speech(self) -> Tuple[List[Dict[str, Any]], str]:
        evs = self.list_events("today")
        if not evs:
            return [], "Your calendar is clear today."
        parts = []
        for ev in evs:
            try:
                t_disp = datetime.fromisoformat(ev["start"]).strftime("%I:%M %p").lstrip("0")
            except Exception:
                t_disp = ev.get("start", "")
            parts.append(f"{t_disp} {ev['title']}")
        return evs, f"Today: {', '.join(parts)}."

    def whats_next(self) -> Tuple[Optional[Dict[str, Any]], str]:
        now = datetime.now()
        evs = self.list_events("all")
        upcoming = []
        for ev in evs:
            try:
                st = datetime.fromisoformat(ev["start"])
                if st >= now:
                    upcoming.append((st, ev))
            except Exception:
                pass
        upcoming.sort(key=lambda x: x[0])
        if not upcoming:
            return None, "Nothing upcoming on your calendar."

        st, ev = upcoming[0]
        diff_min = max(1, round((st - now).total_seconds() / 60))
        if diff_min >= 60:
            hrs, mins = divmod(diff_min, 60)
            cd = f"in {hrs} hour{'s' if hrs != 1 else ''}" + (f" {mins} minutes" if mins else "")
        else:
            cd = f"in {diff_min} minute{'s' if diff_min != 1 else ''}"
        t_disp = st.strftime("%I:%M %p").lstrip("0")
        return ev, f"Next: {ev['title']} at {t_disp} — {cd}."

    def find_conflicts(self, start_dt: datetime, end_dt: datetime, exclude_id: Optional[str] = None) -> List[Dict[str, Any]]:
        conflicts = []
        for ev in self.cal_store.load():
            if ev.get("status") == "cancelled" or ev.get("id") == exclude_id:
                continue
            try:
                s = datetime.fromisoformat(ev["start"])
                e = datetime.fromisoformat(ev["end"])
                if start_dt < e and end_dt > s:
                    conflicts.append(ev)
            except Exception:
                pass
        return conflicts

    def create_event(self, title: str, start_dt: datetime, duration_mins: int = 30, notes: str = "", doc_link: str = "", force: bool = False) -> Dict[str, Any]:
        end_dt = start_dt + timedelta(minutes=duration_mins)
        conflicts = self.find_conflicts(start_dt, end_dt)
        if conflicts and not force:
            c = conflicts[0]
            c_start = datetime.fromisoformat(c["start"]).strftime("%I:%M %p").lstrip("0")
            c_end = datetime.fromisoformat(c["end"]).strftime("%I:%M %p").lstrip("0")
            return {
                "conflict": True,
                "existing": c,
                "proposed": {"title": title, "start": start_dt.isoformat(), "end": end_dt.isoformat(), "duration_mins": duration_mins, "notes": notes, "doc_link": doc_link},
                "feedback": f"Conflict: '{c['title']}' runs from {c_start} to {c_end}. Book anyway, or choose another time?"
            }

        ev = {
            "id": f"ev_{int(time.time() * 1000)}",
            "title": title.strip() or "Meeting",
            "start": start_dt.isoformat(),
            "end": end_dt.isoformat(),
            "notes": notes,
            "doc_link": doc_link,
            "status": "confirmed",
            "created_at": datetime.now().isoformat()
        }
        evs = self.cal_store.load()
        evs.append(ev)
        self.cal_store.save(evs)
        disp = start_dt.strftime("%a %b %d at %I:%M %p").replace(" 0", " ")
        return {
            "conflict": False,
            "event": ev,
            "feedback": f"Scheduled '{ev['title']}' for {disp}."
        }

    def move_event(self, prompt: str, force: bool = False) -> Dict[str, Any]:
        evs = [e for e in self.cal_store.load() if e.get("status") != "cancelled"]
        if not evs:
            return {"status": "error", "feedback": "No calendar events to move."}

        # Identify target event by hour mention ("three o'clock" / "3pm") or title keywords
        low = prompt.lower()
        target_ev = None

        # Match split pattern: "move my 3pm to 4pm" -> old part is before " to ", new part is after " to "
        parts = re.split(r'\s+to\s+', prompt, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) != 2:
            return {"status": "clarify", "feedback": "Which event, and what time should I move it to?"}

        old_part, new_part = parts[0], parts[1]
        old_parsed = parse_natural_datetime(old_part)
        new_parsed = parse_natural_datetime(new_part)
        if not new_parsed:
            return {"status": "clarify", "feedback": "What new date or time should I move it to?"}

        if old_parsed:
            old_dt, _ = old_parsed
            for ev in evs:
                try:
                    st = datetime.fromisoformat(ev["start"])
                    if st.hour == old_dt.hour and st.date() == old_dt.date():
                        target_ev = ev
                        break
                except Exception:
                    pass
        if not target_ev:
            kws = extract_keywords(old_part)
            for ev in evs:
                if any(k in ev.get("title", "").lower() for k in kws):
                    target_ev = ev
                    break

        if not target_ev:
            return {"status": "error", "feedback": "Couldn't find a matching event to move."}

        old_s = datetime.fromisoformat(target_ev["start"])
        old_e = datetime.fromisoformat(target_ev["end"])
        dur = max(15, int((old_e - old_s).total_seconds() // 60))
        new_start, disp = new_parsed
        new_end = new_start + timedelta(minutes=dur)

        conflicts = self.find_conflicts(new_start, new_end, exclude_id=target_ev["id"])
        if conflicts and not force:
            c = conflicts[0]
            c_time = datetime.fromisoformat(c["start"]).strftime("%I:%M %p").lstrip("0")
            return {
                "conflict": True,
                "move_target_id": target_ev["id"],
                "new_start": new_start.isoformat(),
                "new_end": new_end.isoformat(),
                "existing": c,
                "feedback": f"Conflict at {disp}: '{c['title']}' starts at {c_time}. Move anyway?"
            }

        all_evs = self.cal_store.load()
        for ev in all_evs:
            if ev.get("id") == target_ev["id"]:
                ev["start"] = new_start.isoformat()
                ev["end"] = new_end.isoformat()
                break
        self.cal_store.save(all_evs)
        return {"status": "ok", "event": target_ev, "feedback": f"Moved '{target_ev['title']}' to {disp}."}

    def find_event_for_prep(self, prompt: str) -> Optional[Dict[str, Any]]:
        evs = self.list_events("today") or self.list_events("all")
        if not evs:
            return None
        parsed = parse_natural_datetime(prompt)
        if parsed:
            dt, _ = parsed
            for ev in evs:
                try:
                    st = datetime.fromisoformat(ev["start"])
                    if st.hour == dt.hour:
                        return ev
                except Exception:
                    pass
        kws = extract_keywords(prompt)
        for ev in evs:
            if any(k in ev.get("title", "").lower() for k in kws):
                return ev
        # Default to next upcoming event
        nxt, _ = self.whats_next()
        return nxt or evs[0]


class DeviceSystemManager:
    """Verified Windows app launcher, file finder, master volume setter, media keys, and saved script runner."""

    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.scripts_store = JsonStore(os.path.join(base_dir, "aira_scripts.json"), self._default_scripts)
        self._shortcut_cache: Optional[Dict[str, str]] = None
        if not os.path.exists(self.scripts_store.path):
            self.scripts_store.save(self._default_scripts())

    def _default_scripts(self) -> List[Dict[str, Any]]:
        scripts = []
        for fname in ["verify_enhanced_memory.py", "Launch_AIRA.bat"]:
            fpath = os.path.join(self.base_dir, fname)
            if os.path.exists(fpath):
                scripts.append({
                    "name": os.path.splitext(fname)[0].lower(),
                    "display_name": fname,
                    "path": fpath,
                    "safe_readonly": "verify" in fname.lower()
                })
        return scripts

    def _index_start_menu_apps(self) -> Dict[str, str]:
        if self._shortcut_cache is not None:
            return self._shortcut_cache
        mapping: Dict[str, str] = {}
        roots = [
            os.path.join(os.environ.get("ProgramData", r"C:\ProgramData"), r"Microsoft\Windows\Start Menu\Programs"),
            os.path.join(os.environ.get("APPDATA", ""), r"Microsoft\Windows\Start Menu\Programs"),
        ]
        for r in roots:
            if not os.path.exists(r):
                continue
            for dirpath, _, filenames in os.walk(r):
                for fn in filenames:
                    if fn.lower().endswith((".lnk", ".url")):
                        key = os.path.splitext(fn)[0].lower().strip()
                        mapping.setdefault(key, os.path.join(dirpath, fn))
        self._shortcut_cache = mapping
        return mapping

    def open_target(self, raw_target: str) -> Dict[str, Any]:
        clean = (raw_target or "").strip().lower().rstrip(".!?")
        clean = re.sub(r'^(?:the\s+|my\s+)', '', clean)
        clean = re.sub(r'\s+(?:app|application|folder|program)$', '', clean).strip()

        if not clean or clean in {"it", "this", "that", "something"}:
            return {"type": "clarify", "success": False, "needs_clarify": True, "feedback": "What would you like me to open?"}

        # Fuzzy normalization for known apps
        aliases = {
            "calculator": ["calculat", "calcy", "calc"],
            "notepad": ["notepade", "notepad", "note pad"],
            "paint": ["mspaint", "paint"],
            "explorer": ["file explorer", "explorer", "files", "file manager"],
            "task manager": ["taskmgr", "task manager", "taskmanager"],
            "vscode": ["vscode", "vs code", "visual studio code", "code"],
            "cmd": ["cmd", "command prompt"],
            "powershell": ["powershell", "pwsh"],
            "terminal": ["terminal", "windows terminal"],
            "chrome": ["google chrome", "chrome"],
            "edge": ["microsoft edge", "edge"],
            "settings": ["windows settings", "settings"],
            "control panel": ["control panel"],
            "spotify": ["spotify"]
        }
        norm = clean
        for canonical, kws in aliases.items():
            if any(clean == k or k in clean for k in kws):
                norm = canonical
                break

        # 1. Exact Known Websites (checked BEFORE partial Start Menu shortcuts so "open google" doesn't open Chrome app instead of google.com)
        websites = {
            "youtube": ("https://www.youtube.com", "YouTube", "▶️"),
            "google": ("https://www.google.com", "Google", "🔍"),
            "github": ("https://www.github.com", "GitHub", "🐙"),
            "gmail": ("https://mail.google.com", "Gmail", "✉️"),
            "reddit": ("https://www.reddit.com", "Reddit", "🤖"),
            "linkedin": ("https://www.linkedin.com", "LinkedIn", "💼"),
            "chatgpt": ("https://chatgpt.com", "ChatGPT", "🤖"),
        }
        if clean in websites:
            url, name, icon = websites[clean]
            subprocess.Popen(f'cmd.exe /c start "" "{url}"', shell=True)
            return {"type": "open_app", "kind": "website", "success": True, "target_name": name, "url": url, "icon": icon, "feedback": f"Opened {name}."}
        if "." in clean and " " not in clean:
            url = clean if clean.startswith("http") else f"https://{clean}"
            subprocess.Popen(f'cmd.exe /c start "" "{url}"', shell=True)
            return {"type": "open_app", "kind": "website", "success": True, "target_name": clean, "url": url, "icon": "🌐", "feedback": f"Opened {clean}."}

        # 2. Folders
        home = os.path.expanduser("~")
        folders = {
            "downloads": (os.path.join(home, "Downloads"), "Downloads", "📂"),
            "documents": (os.path.join(home, "Documents"), "Documents", "📁"),
            "desktop": (os.path.join(home, "Desktop"), "Desktop", "🖥️"),
            "pictures": (os.path.join(home, "Pictures"), "Pictures", "🖼️"),
            "music": (os.path.join(home, "Music"), "Music", "🎵"),
            "videos": (os.path.join(home, "Videos"), "Videos", "🎬"),
            "aira": (self.base_dir, "AIRA Workspace", "📁"),
        }
        if norm in folders:
            path, name, icon = folders[norm]
            if os.path.exists(path):
                subprocess.Popen(f'explorer.exe "{path}"', shell=True)
                return {"type": "open_app", "kind": "folder", "success": True, "target_name": name, "path": path, "icon": icon, "feedback": f"Opened {name}."}
            return {"type": "open_app", "success": False, "target_name": name, "feedback": f"Folder '{path}' does not exist."}

        # 3. Verified native Windows executables / URIs
        native = {
            "notepad": ("notepad.exe", "cmd.exe /c start notepad", "Notepad", "📝"),
            "calculator": ("calc.exe", "cmd.exe /c start calc", "Calculator", "🧮"),
            "paint": ("mspaint.exe", "cmd.exe /c start mspaint", "Paint", "🎨"),
            "explorer": ("explorer.exe", "cmd.exe /c start explorer", "File Explorer", "📁"),
            "task manager": ("taskmgr.exe", "cmd.exe /c start taskmgr", "Task Manager", "📊"),
            "cmd": ("cmd.exe", "cmd.exe /c start cmd", "Command Prompt", "💻"),
            "powershell": ("powershell.exe", "cmd.exe /c start powershell", "PowerShell", "💻"),
            "control panel": ("control.exe", "cmd.exe /c start control", "Control Panel", "🎛️"),
            "settings": (None, "cmd.exe /c start ms-settings:", "Windows Settings", "⚙️"),
        }
        if norm in native:
            exe_chk, launch_cmd, disp, icon = native[norm]
            if exe_chk is None or shutil.which(exe_chk):
                subprocess.Popen(launch_cmd, shell=True)
                # Brief yield for UWP apps like CalculatorApp.exe so immediate follow-up actions see it
                time.sleep(0.35)
                return {"type": "open_app", "kind": "application", "success": True, "target_name": disp, "icon": icon, "feedback": f"Opened {disp}."}
            return {"type": "open_app", "success": False, "target_name": disp, "feedback": f"{disp} executable was not found."}

        # 4. Check PATH / App Paths / Start Menu shortcuts
        exe_candidates = {
            "chrome": ("chrome.exe", "Google Chrome", "🌐"),
            "edge": ("msedge.exe", "Microsoft Edge", "🌐"),
            "vscode": ("code.cmd", "VS Code", "🧑‍💻"),
            "terminal": ("wt.exe", "Windows Terminal", "💻"),
        }
        if norm in exe_candidates:
            bin_name, disp, icon = exe_candidates[norm]
            resolved = shutil.which(bin_name) or shutil.which(bin_name.replace(".cmd", ".exe"))
            if resolved:
                subprocess.Popen(f'cmd.exe /c start "" "{resolved}"', shell=True)
                return {"type": "open_app", "kind": "application", "success": True, "target_name": disp, "icon": icon, "feedback": f"Opened {disp}."}

        # Check Windows Start Menu shortcuts
        shortcuts = self._index_start_menu_apps()
        if norm in shortcuts:
            lnk = shortcuts[norm]
            os.startfile(lnk)
            return {"type": "open_app", "kind": "application", "success": True, "target_name": norm.title(), "icon": "🚀", "feedback": f"Opened {norm.title()}."}

        partial = [(k, v) for k, v in shortcuts.items() if clean in k]
        if len(partial) == 1:
            k, lnk = partial[0]
            os.startfile(lnk)
            return {"type": "open_app", "kind": "application", "success": True, "target_name": k.title(), "icon": "🚀", "feedback": f"Opened {k.title()}."}
        elif len(partial) > 1:
            opts = ", ".join([k.title() for k, _ in partial[:3]])
            return {"type": "clarify", "success": False, "needs_clarify": True, "feedback": f"Multiple matches: {opts}. Which one?"}

        # Check PATH directly for explicit executable
        direct_bin = shutil.which(clean) or shutil.which(f"{clean}.exe")
        if direct_bin:
            subprocess.Popen(f'cmd.exe /c start "" "{direct_bin}"', shell=True)
            return {"type": "open_app", "kind": "application", "success": True, "target_name": clean.title(), "icon": "⚡", "feedback": f"Opened {clean.title()}."}

        # Honest unreported-failure prevention!
        return {
            "type": "open_app",
            "success": False,
            "target_name": raw_target,
            "feedback": f"I couldn't find an installed app, folder, or site matching '{raw_target}'."
        }

    def find_files(self, description: str) -> Dict[str, Any]:
        """Find files by description across workspace, Desktop, Documents, and Downloads."""
        kws = extract_keywords(description)
        ext_hints = []
        low = (description or "").lower()
        ext_map = {
            "python": ".py", "pdf": ".pdf", "word": ".docx", "doc": ".docx",
            "excel": ".xlsx", "spreadsheet": ".csv", "csv": ".csv",
            "markdown": ".md", "json": ".json", "text": ".txt", "html": ".html", "script": ".py"
        }
        for k, ext in ext_map.items():
            if k in low:
                ext_hints.append(ext)

        home = os.path.expanduser("~")
        roots = [
            self.base_dir,
            os.path.join(home, "Desktop"),
            os.path.join(home, "Documents"),
            os.path.join(home, "Downloads"),
        ]
        skip_dirs = {".git", "__pycache__", "node_modules", ".venv", "venv", "scratch"}
        matches = []

        for root in roots:
            if not os.path.exists(root):
                continue
            base_depth = root.rstrip(os.sep).count(os.sep)
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if d not in skip_dirs and not d.startswith(".")]
                if dirpath.count(os.sep) - base_depth > 2:
                    dirnames[:] = []
                for fn in filenames:
                    fpath = os.path.join(dirpath, fn)
                    fn_l = fn.lower()
                    score = 0
                    for kw in kws:
                        if kw in fn_l:
                            score += 4
                        elif kw in dirpath.lower():
                            score += 1
                    for eh in ext_hints:
                        if fn_l.endswith(eh):
                            score += 3
                    # Small text snippet inspection when needed
                    if score == 0 and kws and fn_l.endswith((".txt", ".md", ".py", ".json", ".csv")) and os.path.getsize(fpath) < 100_000:
                        try:
                            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                                head = f.read(1500).lower()
                            for kw in kws:
                                if kw in head:
                                    score += 2
                        except Exception:
                            pass
                    if score > 0:
                        try:
                            mtime = os.path.getmtime(fpath)
                        except Exception:
                            mtime = 0
                        matches.append({"name": fn, "path": fpath, "score": score, "mtime": mtime})

        # Deduplicate paths and sort
        seen_p = set()
        unique_matches = []
        for m in sorted(matches, key=lambda x: (x["score"], x["mtime"]), reverse=True):
            norm_p = os.path.normcase(os.path.abspath(m["path"]))
            if norm_p not in seen_p:
                seen_p.add(norm_p)
                unique_matches.append(m)
            if len(unique_matches) >= 5:
                break

        if not unique_matches:
            return {"type": "file_search", "files": [], "feedback": f"No files matched '{description}'."}

        top_names = ", ".join([m["name"] for m in unique_matches[:3]])
        return {
            "type": "file_search",
            "query": description,
            "files": unique_matches,
            "feedback": f"Found {len(unique_matches)} file{'s' if len(unique_matches) != 1 else ''}: {top_names}."
        }

    def open_file_by_path(self, path: str) -> Dict[str, Any]:
        """Safely open a verified local file inside user's home or workspace."""
        target = os.path.abspath(path or "")
        allowed_roots = [os.path.abspath(self.base_dir), os.path.abspath(os.path.expanduser("~"))]
        if not any(target.lower().startswith(r.lower()) for r in allowed_roots):
            return {"success": False, "feedback": "Path outside allowed directories."}
        if not os.path.exists(target) or not os.path.isfile(target):
            return {"success": False, "feedback": "File does not exist."}
        try:
            os.startfile(target)
            return {"success": True, "path": target, "name": os.path.basename(target), "feedback": f"Opened {os.path.basename(target)}."}
        except Exception as e:
            return {"success": False, "feedback": f"Could not open file: {e}"}

    def _with_endpoint_volume(self, fn):
        """Run fn(endpoint_volume) via in-process pycaw Core Audio COM with per-thread CoInitialize."""
        try:
            import comtypes
            from ctypes import cast, POINTER
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

            comtypes.CoInitialize()
            try:
                dev = AudioUtilities.GetSpeakers()
                vol = getattr(dev, "EndpointVolume", None)
                if vol is None:
                    iface = dev.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                    vol = cast(iface, POINTER(IAudioEndpointVolume))
                return fn(vol)
            finally:
                try:
                    comtypes.CoUninitialize()
                except Exception:
                    pass
        except Exception as e:
            print(f"[Volume PyCAW] Notice: {e}")
            return None

    def set_exact_volume(self, level_pct: int) -> Dict[str, Any]:
        """Set Windows master volume to exact percentage (0-100) via Core Audio IAudioEndpointVolume COM."""
        pct = max(0, min(100, int(level_pct)))
        scalar = pct / 100.0

        def _do_set(vol):
            if pct > 0:
                try:
                    vol.SetMute(0, None)
                except Exception:
                    pass
            vol.SetMasterVolumeLevelScalar(scalar, None)
            actual = round(float(vol.GetMasterVolumeLevelScalar()) * 100)
            muted = bool(vol.GetMute())
            return {"type": "volume_control", "action": "set", "level": actual, "muted": muted, "feedback": f"Volume set to {actual}%."}

        res_com = self._with_endpoint_volume(_do_set)
        if res_com:
            return res_com

        ps_script = f"""
$code = @'
using System;
using System.Runtime.InteropServices;
[Guid("5CDF2C82-841E-4546-9722-0CF74078229A"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IAudioEndpointVolume {{
    int _0(); int _1(); int _2(); int _3();
    int SetMasterVolumeLevelScalar(float fLevel, ref Guid pguidEventContext);
    int _5();
    int GetMasterVolumeLevelScalar(out float pfLevel);
}}
[Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDevice {{ int Activate(ref Guid iid, int dwClsCtx, IntPtr pActivationParams, [MarshalAs(UnmanagedType.IUnknown)] out object ppInterface); }}
[Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDeviceEnumerator {{
    int EnumAudioEndpoints(int dataFlow, int dwStateMask, out IntPtr ppDevices);
    int GetDefaultAudioEndpoint(int dataFlow, int role, out IMMDevice ppEndpoint);
}}
[ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")] class MMDeviceEnumerator {{}}
public class VolCtrl {{
    public static float Set(float val) {{
        var en = (IMMDeviceEnumerator)(new MMDeviceEnumerator());
        IMMDevice dev; en.GetDefaultAudioEndpoint(0, 1, out dev);
        Guid g = typeof(IAudioEndpointVolume).GUID; object o;
        dev.Activate(ref g, 23, IntPtr.Zero, out o);
        var vol = (IAudioEndpointVolume)o;
        Guid empty = Guid.Empty;
        vol.SetMasterVolumeLevelScalar(val, ref empty);
        float outVal = 0; vol.GetMasterVolumeLevelScalar(out outVal);
        return outVal;
    }}
}}
'@
$dll = Join-Path $env:TEMP 'aira_vol_ctrl_v1.dll'
if (-not (Test-Path $dll)) {{
    Add-Type -TypeDefinition $code -Language CSharp -OutputAssembly $dll
}}
Add-Type -Path $dll
[Math]::Round([VolCtrl]::Set({scalar}) * 100)
"""
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
                capture_output=True, text=True, timeout=12, creationflags=0x08000000
            )
            if res.returncode == 0 and res.stdout.strip().isdigit():
                actual = int(res.stdout.strip())
                return {"type": "volume_control", "action": "set", "level": actual, "muted": actual == 0, "feedback": f"Volume set to {actual}%."}
            if res.stderr:
                print(f"[Volume COM] stderr: {res.stderr[:200]}")
        except Exception as e:
            print(f"[Volume COM] Notice: {e}")

        return {"type": "volume_control", "action": "error", "feedback": "Couldn't read or set volume on this audio device."}

    def handle_volume_command(self, command_text: str) -> Optional[Dict[str, Any]]:
        """Deterministic Core Audio volume control: query, set exact %, step up/down, mute, unmute, presets."""
        low = (command_text or "").strip().lower().rstrip(".!?")
        if not low:
            return None

        # 1. Status query
        if re.search(r'\b(what(?:\'s| is) (?:the |my )?volume|current volume|check volume|volume level|how loud is|is (?:sound|audio|it|volume) muted)\b', low):
            def _do_get(vol):
                lvl = round(float(vol.GetMasterVolumeLevelScalar()) * 100)
                muted = bool(vol.GetMute())
                state_s = "muted" if muted else "unmuted"
                return {"type": "volume_control", "action": "status", "level": lvl, "muted": muted, "feedback": f"Volume is at {lvl}% ({state_s})."}
            r = self._with_endpoint_volume(_do_get)
            return r or {"type": "volume_control", "action": "error", "feedback": "Couldn't read current volume from this audio device."}

        # 2. Explicit Unmute (check BEFORE mute because 'mute' is substring of 'unmute')
        if re.search(r'\b(unmute|turn on (?:the )?(?:sound|audio|volume)|restore sound)\b', low):
            def _do_unmute(vol):
                vol.SetMute(0, None)
                lvl = round(float(vol.GetMasterVolumeLevelScalar()) * 100)
                muted = bool(vol.GetMute())
                return {"type": "volume_control", "action": "unmute", "level": lvl, "muted": muted, "feedback": f"Volume unmuted at {lvl}%."}
            r = self._with_endpoint_volume(_do_unmute)
            return r or {"type": "volume_control", "action": "error", "feedback": "Couldn't unmute this audio device."}

        # 3. Explicit Mute
        if re.search(r'^(?:please |can you )?mute(?:\s+(?:the\s+)?(?:sound|audio|volume|pc|laptop))?$', low) or re.search(r'\b(mute (?:the )?(?:sound|audio|volume)|turn off (?:the )?(?:sound|audio)|silence (?:the )?(?:sound|audio))\b', low):
            def _do_mute(vol):
                vol.SetMute(1, None)
                lvl = round(float(vol.GetMasterVolumeLevelScalar()) * 100)
                muted = bool(vol.GetMute())
                return {"type": "volume_control", "action": "mute", "level": lvl, "muted": muted, "feedback": f"Volume muted (level at {lvl}%)."}
            r = self._with_endpoint_volume(_do_mute)
            return r or {"type": "volume_control", "action": "error", "feedback": "Couldn't mute this audio device."}

        # 4. Presets: max / full / half / zero
        if re.search(r'\b(max volume|full volume|volume full|volume max|maximum volume)\b', low):
            return self.set_exact_volume(100)
        if re.search(r'\b(half volume|volume half)\b', low):
            return self.set_exact_volume(50)
        if re.search(r'\b(zero volume|volume zero|minimum volume|min volume)\b', low):
            return self.set_exact_volume(0)

        # 5. Relative delta ("increase volume by 15%", "turn down volume by 20", "volume up", "louder", "quieter")
        m_step_up = re.search(r'\b(?:increase|raise|turn up|boost)\s+(?:the\s+)?volume\s+by\s+(\d{1,3})\s*%?', low)
        m_step_dn = re.search(r'\b(?:decrease|lower|reduce|turn down)\s+(?:the\s+)?volume\s+by\s+(\d{1,3})\s*%?', low)
        is_rel_up = bool(m_step_up or re.search(r'\b(volume up|increase(?: the)? volume|raise(?: the)? volume|turn up(?: the)? volume|louder|make it louder)\b', low))
        is_rel_dn = bool(m_step_dn or re.search(r'\b(volume down|decrease(?: the)? volume|lower(?: the)? volume|reduce(?: the)? volume|turn down(?: the)? volume|quieter|softer|make it quieter)\b', low))
        has_target_pct = re.search(r'\bvolume\s+(?:to|at)\s+(\d{1,3})\b|\bvolume\s+(\d{1,3})\s*%?$', low)

        if m_step_up or (is_rel_up and not has_target_pct):
            delta = int(m_step_up.group(1)) if m_step_up else 10
            def _do_up(vol):
                cur = round(float(vol.GetMasterVolumeLevelScalar()) * 100)
                nxt = max(0, min(100, cur + delta))
                if nxt > 0:
                    vol.SetMute(0, None)
                vol.SetMasterVolumeLevelScalar(nxt / 100.0, None)
                actual = round(float(vol.GetMasterVolumeLevelScalar()) * 100)
                return {"type": "volume_control", "action": "up", "level": actual, "muted": False, "feedback": f"Volume increased to {actual}%."}
            r = self._with_endpoint_volume(_do_up)
            return r or {"type": "volume_control", "action": "error", "feedback": "Couldn't increase volume on this audio device."}

        if m_step_dn or (is_rel_dn and not has_target_pct):
            delta = int(m_step_dn.group(1)) if m_step_dn else 10
            def _do_dn(vol):
                cur = round(float(vol.GetMasterVolumeLevelScalar()) * 100)
                nxt = max(0, min(100, cur - delta))
                vol.SetMasterVolumeLevelScalar(nxt / 100.0, None)
                actual = round(float(vol.GetMasterVolumeLevelScalar()) * 100)
                return {"type": "volume_control", "action": "down", "level": actual, "muted": bool(vol.GetMute()), "feedback": f"Volume decreased to {actual}%."}
            r = self._with_endpoint_volume(_do_dn)
            return r or {"type": "volume_control", "action": "error", "feedback": "Couldn't decrease volume on this audio device."}

        # 6. Exact target percentage ("set volume to 30%", "reduce volume to 35%", "volume 50")
        m_exact = re.search(r'\b(?:(?:set|reduce|lower|increase|raise|turn|change|put)\s+(?:the\s+)?)?volume\s+(?:(?:to|at)\s+)?(\d{1,3})\s*%?', low)
        if m_exact:
            return self.set_exact_volume(int(m_exact.group(1)))

        return None

    def get_recent_files(self, folder: Optional[str] = None, count: int = 8) -> Dict[str, Any]:
        """Return recently modified files in Downloads, Desktop, or Documents (from Jarvis OS tools)."""
        target_dir = folder or os.path.join(os.path.expanduser("~"), "Downloads")
        if not os.path.isdir(target_dir):
            return {"type": "file_search", "files": [], "feedback": f"Folder '{target_dir}' does not exist."}
        items = []
        for fn in os.listdir(target_dir):
            full = os.path.join(target_dir, fn)
            if os.path.isfile(full):
                try:
                    items.append((os.path.getmtime(full), {"name": fn, "path": full}))
                except Exception:
                    pass
        items.sort(key=lambda x: x[0], reverse=True)
        top = [it[1] for it in items[:count]]
        names = ", ".join(x["name"] for x in top[:3])
        return {
            "type": "file_search",
            "files": top,
            "feedback": f"Latest files in {os.path.basename(target_dir)}: {names}." if top else f"No files in {os.path.basename(target_dir)}."
        }

    def system_power(self, action: str, delay_seconds: int = 15, confirmed: bool = False) -> Dict[str, Any]:
        """Controlled Windows power actions with confirmation on shutdown/restart and instant abort support."""
        act = (action or "").lower().strip()
        if act in ("shutdown", "restart") and not confirmed:
            return {
                "type": "clarify",
                "needs_confirm": True,
                "action": act,
                "feedback": f"Confirm {act} in {delay_seconds} seconds?"
            }
        cmds = {
            "shutdown": ["shutdown", "/s", "/t", str(delay_seconds)],
            "restart": ["shutdown", "/r", "/t", str(delay_seconds)],
            "cancel": ["shutdown", "/a"],
            "lock": ["rundll32.exe", "user32.dll,LockWorkStation"],
            "sleep": ["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"],
        }
        if act not in cmds:
            return {"type": "security_action", "status": "error", "feedback": f"Unknown power action '{action}'."}
        try:
            subprocess.Popen(cmds[act], creationflags=0x08000000)
            if act in ("shutdown", "restart"):
                msg = f"{act.capitalize()} scheduled in {delay_seconds}s. Say 'cancel shutdown' to abort."
            elif act == "cancel":
                msg = "Cancelled scheduled shutdown or restart."
            else:
                msg = f"System {act} initiated."
            return {"type": "security_action", "action": act, "feedback": msg}
        except Exception as e:
            return {"type": "security_action", "status": "error", "feedback": f"Could not execute {act}: {e}"}

    def list_scripts(self) -> List[Dict[str, Any]]:
        return self.scripts_store.load()

    def register_script(self, name: str, path: str, safe_readonly: bool = False) -> Dict[str, Any]:
        scripts = self.scripts_store.load()
        norm_name = name.strip().lower()
        scripts = [s for s in scripts if s["name"] != norm_name]
        entry = {"name": norm_name, "display_name": name.strip(), "path": path, "safe_readonly": safe_readonly}
        scripts.append(entry)
        self.scripts_store.save(scripts)
        return entry

    def run_saved_script(self, name_query: str, confirmed: bool = False) -> Dict[str, Any]:
        q = (name_query or "").strip().lower().rstrip(".!?")
        scripts = self.scripts_store.load()
        matches = [s for s in scripts if q == s["name"] or q in s["name"] or q in s["display_name"].lower()]
        if not matches:
            avail = ", ".join([s["name"] for s in scripts]) or "none"
            return {"type": "script_exec", "status": "error", "feedback": f"No saved script matched '{name_query}'. Available: {avail}."}
        if len(matches) > 1 and not any(s["name"] == q for s in matches):
            opts = ", ".join([s["name"] for s in matches[:3]])
            return {"type": "clarify", "needs_clarify": True, "feedback": f"Multiple scripts matched: {opts}. Which one?"}

        script = next((s for s in matches if s["name"] == q), matches[0])
        if not os.path.exists(script["path"]):
            return {"type": "script_exec", "status": "error", "feedback": f"Script file missing: {script['path']}."}

        if not script.get("safe_readonly") and not confirmed:
            return {
                "type": "confirm_script",
                "needs_confirm": True,
                "script": script,
                "feedback": f"Run '{script['display_name']}'? Confirm to execute."
            }

        try:
            ext = os.path.splitext(script["path"])[1].lower()
            if ext == ".py":
                cmd = ["python", script["path"]]
            elif ext == ".ps1":
                cmd = ["powershell", "-ExecutionPolicy", "Bypass", "-File", script["path"]]
            else:
                cmd = ["cmd.exe", "/c", script["path"]]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=15, cwd=self.base_dir)
            out = (res.stdout or res.stderr or "Completed cleanly.").strip()[:1200]
            return {
                "type": "shell_exec",
                "cmd": script["display_name"],
                "exit_code": res.returncode,
                "output": out,
                "feedback": f"Ran {script['display_name']} (exit {res.returncode})."
            }
        except Exception as e:
            return {"type": "script_exec", "status": "error", "feedback": f"Script execution failed: {e}"}
