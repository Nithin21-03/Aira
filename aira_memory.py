"""
AIRA Personal Context & Long-Term Memory Engine.

Supports:
- Unprompted extraction from normal speech (name, role, projects, preferences, people, location)
- Unlimited structured fact & archived chat retention (retrievable weeks later)
- Fact correction/replacement (superseding conflicting facts cleanly)
- Selective & full forget on command
- Concise profile summary on request
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple


STOPWORDS = {
    "what", "did", "tell", "you", "about", "earlier", "remember", "recall", "say",
    "think", "know", "when", "where", "how", "why", "who", "which", "with", "this",
    "that", "from", "have", "were", "there", "then", "just", "please", "aira",
    "can", "could", "would", "should", "our", "my", "your", "the", "a", "an", "is",
    "was", "are", "and", "but", "for", "regarding", "discuss", "talk", "weeks", "week",
    "ago", "days", "day", "month", "last", "me", "to", "in", "on", "at", "of", "it"
}

NON_NAME_WORDS = {
    "a", "an", "the", "not", "here", "ready", "talking", "listening", "aira", "jarvis",
    "tired", "busy", "free", "good", "fine", "okay", "sure", "happy", "working", "home"
}


class PersonalMemoryEngine:
    """Thread-safe personal context store with structured facts and unlimited chat archive."""

    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.memory_file = os.path.join(base_dir, "aira_memory.json")
        self.archive_file = os.path.join(base_dir, "aira_memory_archive.jsonl")
        self.lock = threading.Lock()
        self._ensure_migrated()

    def _default_mem(self) -> Dict[str, Any]:
        return {
            "user_name": None,
            "facts": [],
            "structured_facts": [],
            "recent_chats": []
        }

    def load(self) -> Dict[str, Any]:
        with self.lock:
            return self._load_unlocked()

    def _load_unlocked(self) -> Dict[str, Any]:
        mem = self._default_mem()
        if os.path.exists(self.memory_file):
            try:
                with open(self.memory_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        mem.update(data)
            except Exception as e:
                print(f"[AIRA Memory] Load error: {e}")
        mem.setdefault("facts", [])
        mem.setdefault("structured_facts", [])
        mem.setdefault("recent_chats", [])
        return mem

    def _save_unlocked(self, mem: Dict[str, Any]) -> None:
        # Keep legacy `facts` synchronized with active structured_facts
        active_texts = [sf["text"] for sf in mem.get("structured_facts", []) if sf.get("active", True) and sf.get("text")]
        # Preserve unique order
        seen = set()
        sync_facts = []
        for t in active_texts:
            k = t.lower().strip()
            if k not in seen:
                seen.add(k)
                sync_facts.append(t)
        mem["facts"] = sync_facts
        tmp_path = self.memory_file + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(mem, f, indent=2, ensure_ascii=False)
                f.flush()
            os.replace(tmp_path, self.memory_file)
        except Exception as e:
            print(f"[AIRA Memory] Save error: {e}")

    def _ensure_migrated(self) -> None:
        with self.lock:
            mem = self._load_unlocked()
            changed = False
            s_facts = mem.get("structured_facts", [])
            existing_lower = {sf.get("text", "").lower().strip() for sf in s_facts if sf.get("active", True)}
            now_iso = datetime.now().isoformat()

            for raw in mem.get("facts", []):
                if not isinstance(raw, str) or not raw.strip():
                    continue
                norm = self._normalize_fact_text(raw)
                if norm.lower() not in existing_lower:
                    cat, subj, val = self._classify_fact_text(norm)
                    s_facts.append({
                        "id": f"fact_{int(time.time() * 1000)}_{len(s_facts)}",
                        "category": cat,
                        "subject": subj,
                        "value": val,
                        "text": norm,
                        "created_at": now_iso,
                        "updated_at": now_iso,
                        "active": True
                    })
                    existing_lower.add(norm.lower())
                    changed = True

            if mem.get("user_name") and not any(sf.get("category") == "identity" and sf.get("active", True) for sf in s_facts):
                txt = f"User's name is {mem['user_name']}."
                s_facts.append({
                    "id": f"fact_name_{int(time.time() * 1000)}",
                    "category": "identity",
                    "subject": "user_name",
                    "value": mem["user_name"],
                    "text": txt,
                    "created_at": now_iso,
                    "updated_at": now_iso,
                    "active": True
                })
                changed = True

            if changed:
                mem["structured_facts"] = s_facts
                self._save_unlocked(mem)

    def _normalize_fact_text(self, s: str) -> str:
        t = (s or "").strip()
        low = t.lower()
        prefixes = [
            ("my favorite ", "User's favorite "),
            ("i like ", "User likes "),
            ("i love ", "User loves "),
            ("i prefer ", "User prefers "),
            ("i hate ", "User dislikes "),
            ("i dislike ", "User dislikes "),
            ("i am working on ", "User is working on "),
            ("i live in ", "User lives in "),
        ]
        for pref, rep in prefixes:
            if low.startswith(pref):
                t = rep + t[len(pref):]
                break
        if t and not t.endswith((".", "!", "?")):
            t += "."
        return t

    def _classify_fact_text(self, text: str) -> Tuple[str, str, str]:
        low = text.lower()
        if "name is " in low:
            val = text.split("name is ", 1)[-1].rstrip(".!? ")
            return "identity", "user_name", val
        if any(k in low for k in ["lives in ", "based in ", "from "]):
            val = re.split(r'(?:lives in|based in|from)\s+', text, flags=re.IGNORECASE)[-1].rstrip(".!? ")
            return "location", "location", val
        if any(k in low for k in ["works as", "role is", "is a ", "is an "]) and not "working on" in low:
            return "role", "role", text.rstrip(".!? ")
        if any(k in low for k in ["working on", "building", "project"]):
            return "project", "project", text.rstrip(".!? ")
        if any(k in low for k in ["favorite ", "prefers ", "likes ", "loves ", "dislikes ", "hates "]):
            m = re.search(r"favorite\s+([a-zA-Z\s]+?)\s+is\s+([^.!?]+)", low)
            subj = f"favorite_{m.group(1).strip().replace(' ', '_')}" if m else "preference"
            return "preference", subj, text.rstrip(".!? ")
        if any(k in low for k in ["manager", "colleague", "from ", "handles ", "person:", "designer", "lead", "boss", "teammate"]):
            return "person", "person", text.rstrip(".!? ")
        return "general", "general", text.rstrip(".!? ")

    def _upsert_fact_unlocked(
        self,
        mem: Dict[str, Any],
        category: str,
        subject: str,
        value: str,
        text: str,
        exclusive_subject: bool = False,
        timestamp: Optional[str] = None
    ) -> bool:
        now_iso = timestamp or datetime.now().isoformat()
        s_facts = mem.setdefault("structured_facts", [])
        norm_text = self._normalize_fact_text(text)

        # Check exact duplicate among active facts
        for sf in s_facts:
            if sf.get("active", True) and sf.get("text", "").lower().strip() == norm_text.lower().strip():
                return False

        # If exclusive subject (like user_name, location, role, or favorite_X), deactivate older active facts for same subject
        if exclusive_subject and subject:
            for sf in s_facts:
                if sf.get("active", True) and sf.get("category") == category and sf.get("subject", "").lower() == subject.lower():
                    sf["active"] = False
                    sf["updated_at"] = now_iso

        s_facts.append({
            "id": f"fact_{int(time.time() * 1000)}_{len(s_facts)}",
            "category": category,
            "subject": subject.lower().strip(),
            "value": value.strip(),
            "text": norm_text,
            "created_at": now_iso,
            "updated_at": now_iso,
            "active": True
        })
        return True

    def clear_all(self) -> Dict[str, Any]:
        with self.lock:
            mem = self._default_mem()
            self._save_unlocked(mem)
            if os.path.exists(self.archive_file):
                try:
                    os.remove(self.archive_file)
                except Exception:
                    pass
            return mem

    def add_fact_explicit(self, name: Optional[str] = None, fact: Optional[str] = None, category: str = "general") -> Dict[str, Any]:
        with self.lock:
            mem = self._load_unlocked()
            if name:
                clean_name = str(name).strip().capitalize()
                mem["user_name"] = clean_name
                self._upsert_fact_unlocked(mem, "identity", "user_name", clean_name, f"User's name is {clean_name}.", exclusive_subject=True)
            if fact and str(fact).strip():
                norm = self._normalize_fact_text(str(fact))
                cat, subj, val = self._classify_fact_text(norm)
                if category != "general":
                    cat = category
                self._upsert_fact_unlocked(mem, cat, subj, val, norm, exclusive_subject=(cat in ("identity", "location")))
            self._save_unlocked(mem)
            return mem

    def correct_fact(self, user_text: str) -> Optional[str]:
        """
        Handle explicit or conversational corrections such as:
        - "Actually I moved to Mumbai" / "I live in Pune now"
        - "No, my favorite language is Rust, not Python"
        - "Change my role to Staff Engineer"
        - "Sarah is my lead, not designer"
        - "My name is actually Kiran"
        """
        t = (user_text or "").strip()
        low = t.lower()

        is_correction = bool(re.search(
            r'\b(actually|no,|wait,|correction|correct that|change my|update my|not\s+[a-z0-9_]+\s+anymore|anymore|i moved to)\b',
            low
        )) or bool(re.search(r'\bis\s+[^,]+,\s*not\s+[^.!?]+', low))
        if not is_correction:
            return None

        with self.lock:
            mem = self._load_unlocked()
            s_facts = mem.setdefault("structured_facts", [])
            now_iso = datetime.now().isoformat()
            changed_msgs = []

            # 1. Explicit "X, not Y" or "not Y, X"
            m_not = re.search(r'(?:actually|no,?)?\s*(?:my\s+)?([a-zA-Z\s]+?)\s+is\s+(?:actually\s+)?([a-zA-Z0-9_\-\s]+?),\s*not\s+([a-zA-Z0-9_\-\s]+)', t, re.IGNORECASE)
            if m_not:
                subj_phrase = m_not.group(1).strip()
                new_val = m_not.group(2).strip()
                old_val = m_not.group(3).strip().lower()
                deactivated = 0
                for sf in s_facts:
                    if sf.get("active", True) and (old_val in sf.get("text", "").lower() or (subj_phrase.lower() in sf.get("text", "").lower())):
                        sf["active"] = False
                        sf["updated_at"] = now_iso
                        deactivated += 1
                cat = "person" if re.match(r'^[A-Z][a-z]+$', subj_phrase) else "preference"
                if "name" in subj_phrase.lower():
                    cat = "identity"
                    mem["user_name"] = new_val.capitalize()
                elif "role" in subj_phrase.lower() or "job" in subj_phrase.lower():
                    cat = "role"
                new_text = f"{subj_phrase.capitalize()} is {new_val}." if cat == "person" else f"User's {subj_phrase.lower()} is {new_val}."
                self._upsert_fact_unlocked(mem, cat, subj_phrase.lower().replace(" ", "_"), new_val, new_text, exclusive_subject=False)
                self._save_unlocked(mem)
                return f"Updated: {new_text}"

            # 2. Role correction
            m_role = re.search(r'(?:change|update)?\s*(?:my\s+)?(?:role|title|job)\s+(?:to|is)\s+([^.!?]+)|(?:actually|no,?)\s+i(?:\'m| am| work as)\s+(?:an?\s+)?(backend engineer|frontend engineer|developer|engineer|designer|manager|architect|student|founder|scientist|analyst|[a-zA-Z\s]{3,30})', t, re.IGNORECASE)
            if m_role:
                new_role = (m_role.group(1) or m_role.group(2)).strip().rstrip(".!?")
                for sf in s_facts:
                    if sf.get("active", True) and sf.get("category") == "role":
                        sf["active"] = False
                        sf["updated_at"] = now_iso
                new_text = f"User is a {new_role}."
                self._upsert_fact_unlocked(mem, "role", "role", new_role, new_text, exclusive_subject=True)
                changed_msgs.append(f"Role updated to {new_role}.")

            # 3. Location correction
            m_loc = re.search(r'(?:i moved to|moved to|actually i live in|actually i\'m in|live in\s+([A-Za-z\s]+?)\s+now|change my location to)\s*([A-Za-z\s,]{2,35})?', t, re.IGNORECASE)
            if m_loc and any(w in low for w in ["moved to", "live in", "location", "based in"]):
                loc_match = re.search(r'(?:moved to|live in|location to|based in)\s+([A-Za-z\s]+?)(?:\s+now|\s+anymore|$|[.!?,])', t, re.IGNORECASE)
                if loc_match:
                    new_loc = loc_match.group(1).strip()
                    for sf in s_facts:
                        if sf.get("active", True) and sf.get("category") == "location":
                            sf["active"] = False
                            sf["updated_at"] = now_iso
                    self._upsert_fact_unlocked(mem, "location", "location", new_loc, f"User lives in {new_loc}.", exclusive_subject=True)
                    changed_msgs.append(f"Location updated to {new_loc}.")

            # 4. Name correction
            m_name = re.search(r'(?:change my name to|my name is actually|actually call me|call me)\s+([A-Za-z]{2,25})', t, re.IGNORECASE)
            if m_name and m_name.group(1).lower() not in NON_NAME_WORDS:
                new_name = m_name.group(1).strip().capitalize()
                mem["user_name"] = new_name
                self._upsert_fact_unlocked(mem, "identity", "user_name", new_name, f"User's name is {new_name}.", exclusive_subject=True)
                changed_msgs.append(f"Name updated to {new_name}.")

            # 5. Person role correction: "Sarah is my lead" / "actually Dave is in finance"
            m_person = re.search(r'(?:actually,?\s*)?([A-Z][a-z]{1,20})\s+(?:is|works)\s+(?:my\s+|in\s+|from\s+)?([^.!?,]+)', t)
            if m_person and m_person.group(1).lower() not in {"Today", "Tomorrow", "Actually", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "Here", "There", "This", "That", "Aira"}:
                pname = m_person.group(1).strip()
                desc = m_person.group(2).strip()
                for sf in s_facts:
                    if sf.get("active", True) and sf.get("category") == "person" and pname.lower() in sf.get("subject", "").lower():
                        sf["active"] = False
                        sf["updated_at"] = now_iso
                txt = f"{pname}: {desc}."
                self._upsert_fact_unlocked(mem, "person", pname.lower(), desc, txt, exclusive_subject=True)
                changed_msgs.append(f"Updated note on {pname}: {desc}.")

            # 6. Negative correction: "I don't use X anymore" / "I no longer work on X"
            m_neg = re.search(r'(?:i don\'t|i do not|no longer|not)\s+(?:like|use|work on|live in|prefer)\s+([^.!?]+?)(?:\s+anymore)?$', t, re.IGNORECASE)
            if m_neg and not changed_msgs:
                target_kw = m_neg.group(1).strip().lower()
                removed = []
                for sf in s_facts:
                    if sf.get("active", True) and target_kw in sf.get("text", "").lower():
                        sf["active"] = False
                        sf["updated_at"] = now_iso
                        removed.append(sf["text"])
                if removed:
                    changed_msgs.append(f"Removed outdated info about {target_kw}.")

            if changed_msgs:
                self._save_unlocked(mem)
                return " ".join(changed_msgs)
            return None

    def forget_specific(self, user_text: str) -> Optional[str]:
        """Forget matching fact(s) or person by topic/name without wiping everything."""
        t = (user_text or "").strip()
        m = re.search(r'(?:forget about|forget that|forget my|delete the fact about|remove fact about|stop remembering)\s+(.*)', t, re.IGNORECASE)
        if not m:
            return None
        query = m.group(1).strip().rstrip(".!?")
        if query.lower() in {"everything", "all", "me", "all my info", "your memory"}:
            self.clear_all()
            return "Memory cleared."

        q_words = [w for w in re.findall(r'[a-zA-Z0-9_]+', query.lower()) if w not in STOPWORDS and len(w) > 1]
        if not q_words:
            return None

        with self.lock:
            mem = self._load_unlocked()
            s_facts = mem.get("structured_facts", [])
            now_iso = datetime.now().isoformat()
            removed = 0
            for sf in s_facts:
                if not sf.get("active", True):
                    continue
                txt = sf.get("text", "").lower()
                subj = sf.get("subject", "").lower()
                if any(w in txt or w in subj for w in q_words):
                    sf["active"] = False
                    sf["updated_at"] = now_iso
                    removed += 1
            if "name" in q_words:
                mem["user_name"] = None
            if removed > 0:
                self._save_unlocked(mem)
                return f"Forgot {removed} item{'s' if removed != 1 else ''} related to '{query}'."
            return f"I didn't have anything stored about '{query}'."

    def extract_and_store_turn(self, user_text: str, assistant_reply: Optional[str] = None, custom_time: Optional[str] = None) -> None:
        """Unprompted personal context extraction from natural speech + permanent turn archival."""
        t = (user_text or "").strip()
        if not t:
            return
        low = t.lower()

        if re.search(r'\b(forget everything|clear your memory|reset memory|forget all my info)\b', low):
            self.clear_all()
            return

        now_iso = custom_time or datetime.now().isoformat()

        with self.lock:
            mem = self._load_unlocked()
            updated = False

            # Skip extraction when user is asking a question about memory rather than stating a fact
            is_question = low.startswith(("what ", "who ", "do you ", "did i ", "when did ", "where do "))

            if not is_question:
                # 1. Name (including "I'm Kira, a ..." or "My name is Kira")
                m_name = re.search(r'\b(?:my name is|call me|i am called)\s+([A-Za-z]{2,25})\b', t, re.IGNORECASE)
                if not m_name:
                    m_name = re.search(r'\b(?:[Ii]\'m|[Ii] am)\s+([A-Z][a-z]{1,20})(?:,|\s+(?:and|working|based|from|a|an)\b|$)', t)
                if m_name and m_name.group(1).lower() not in NON_NAME_WORDS:
                    name = m_name.group(1).strip().capitalize()
                    if mem.get("user_name") != name:
                        mem["user_name"] = name
                        updated = True
                    updated |= self._upsert_fact_unlocked(mem, "identity", "user_name", name, f"User's name is {name}.", exclusive_subject=True, timestamp=now_iso)

                # 2. Role / Job / Company (unprompted, including ", a staff engineer ...")
                m_role = re.search(
                    r'(?:\b(?:i am an?|i\'m an?|i work as an?|my role is)\s+|,\s*an?\s+)(?!here\b|ready\b|good\b|fine\b|tired\b|busy\b|asking\b|trying\b|going\b|looking\b)([a-zA-Z][a-zA-Z\s\-]{2,32}?)(?:\s+(?:at|in|working|building)|$|[.,!?])',
                    t, re.IGNORECASE
                )
                if m_role:
                    role_val = m_role.group(1).strip()
                    if not any(bad in role_val.lower() for bad in ["not ", "asking", "trying", "building", "working"]):
                        updated |= self._upsert_fact_unlocked(mem, "role", "role", role_val, f"User is a {role_val}.", exclusive_subject=True, timestamp=now_iso)

                m_company = re.search(r'\bi work at\s+([A-Z][A-Za-z0-9&\-\s]{1,30}?)(?:$|[.,!?])', t)
                if m_company:
                    comp = m_company.group(1).strip()
                    updated |= self._upsert_fact_unlocked(mem, "role", "company", comp, f"User works at {comp}.", exclusive_subject=True, timestamp=now_iso)

                # 3. Projects (unprompted: "working on X", "building X", "the Apollo launch")
                m_proj = re.search(r'\b(?:(?:i am |i\'m )?working on|(?:i\'m |i am )?building|my project is|launching)\s+(?:an?\s+)?([^.!?,]{2,55})', t, re.IGNORECASE)
                if m_proj:
                    proj_val = m_proj.group(1).strip()
                    updated |= self._upsert_fact_unlocked(mem, "project", proj_val[:30], proj_val, f"User is working on {proj_val}.", exclusive_subject=False, timestamp=now_iso)

                # 4. Preferences & Favorites
                m_fav = re.search(r'\bmy favorite\s+([a-zA-Z\s]{2,25}?)\s+is\s+([^.!?]+)', t, re.IGNORECASE)
                if m_fav:
                    subj = f"favorite_{m_fav.group(1).strip().lower().replace(' ', '_')}"
                    val = m_fav.group(2).strip()
                    updated |= self._upsert_fact_unlocked(mem, "preference", subj, val, f"User's favorite {m_fav.group(1).strip()} is {val}.", exclusive_subject=True, timestamp=now_iso)

                m_pref = re.search(r'\b(i (?:really )?(?:prefer|love|like|enjoy|hate|dislike)|i don\'t like)\s+([^.!?]{2,55})', t, re.IGNORECASE)
                if m_pref:
                    verb_raw = m_pref.group(1).lower()
                    pref_val = m_pref.group(2).strip()
                    bad_pronouns = {"you", "me", "it", "this", "that", "him", "her", "them", "someone", "anyone", "nothing"}
                    if pref_val.lower() not in bad_pronouns and not any(skip in pref_val.lower() for skip in ["you to", "to ask", "it when", "to verify", "volume to"]):
                        if "hate" in verb_raw or "dislike" in verb_raw or "don't like" in verb_raw:
                            txt = f"User dislikes {pref_val}."
                        elif "prefer" in verb_raw:
                            txt = f"User prefers {pref_val}."
                        else:
                            txt = f"User likes {pref_val}."
                        updated |= self._upsert_fact_unlocked(mem, "preference", pref_val[:25], pref_val, txt, exclusive_subject=False, timestamp=now_iso)

                # 5. People mentioned unprompted:
                # e.g., "my manager Dave", "Sarah from design", "Alex who handles billing"
                p_patterns = [
                    r'\bmy\s+(manager|boss|lead|designer|engineer|colleague|teammate|client|mentor|professor|friend|partner|brother|sister)\s+(?:is\s+)?([A-Z][a-z]{1,20})',
                    r'\b([A-Z][a-z]{1,20})\s+(?:from|in)\s+([a-zA-Z\s]{2,25}?)(?:\s+(?:about|on|for)|$|[.,!?])',
                    r'\b([A-Z][a-z]{1,20})\s+who\s+(?:handles|runs|leads|manages|owns)\s+([^.,!?]{2,35})',
                ]
                for idx, pat in enumerate(p_patterns):
                    for m in re.finditer(pat, t):
                        if idx == 0:
                            role_rel, pname = m.group(1).strip().lower(), m.group(2).strip()
                            desc = f"user's {role_rel}"
                        elif idx == 1:
                            pname, dept = m.group(1).strip(), m.group(2).strip()
                            if pname.lower() in {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "today", "tomorrow", "google", "aira"}:
                                continue
                            desc = f"in {dept}"
                        else:
                            pname, resp = m.group(1).strip(), m.group(2).strip()
                            desc = f"handles {resp}"
                        if pname.lower() in {"i", "my", "the", "a", "aira"}:
                            continue
                        updated |= self._upsert_fact_unlocked(mem, "person", pname.lower(), desc, f"{pname}: {desc}.", exclusive_subject=True, timestamp=now_iso)

                # 6. Location
                m_live = re.search(r'\b(?:i live in|i am from|i\'m from|i\'m based in|i am based in)\s+([A-Za-z\s]{2,28}?)(?=$|[.!?,]|\s+and\s+|\s+but\s+)', t, re.IGNORECASE)
                if m_live:
                    loc = m_live.group(1).strip()
                    updated |= self._upsert_fact_unlocked(mem, "location", "location", loc, f"User lives in {loc}.", exclusive_subject=True, timestamp=now_iso)

                # 7. Explicit "remember that..."
                m_rem = re.search(r'\b(?:remember that|don\'t forget that|please remember)\s+(.*)', t, re.IGNORECASE)
                if m_rem:
                    raw_f = m_rem.group(1).strip()
                    raw_f = re.sub(r'\bmy\b', "User's", raw_f, flags=re.IGNORECASE)
                    raw_f = re.sub(r'\bi am\b', "User is", raw_f, flags=re.IGNORECASE)
                    raw_f = re.sub(r'\bi\b', "User", raw_f, flags=re.IGNORECASE)
                    cat, subj, val = self._classify_fact_text(raw_f)
                    updated |= self._upsert_fact_unlocked(mem, cat, subj, val, raw_f, exclusive_subject=False, timestamp=now_iso)

            # Archive full conversation turn permanently
            chat_entry = {"time": now_iso, "user": t}
            if assistant_reply:
                chat_entry["assistant"] = assistant_reply

            recent = mem.setdefault("recent_chats", [])
            recent.append(chat_entry)
            if len(recent) > 100:
                overflow = recent[:-100]
                mem["recent_chats"] = recent[-100:]
                try:
                    with open(self.archive_file, "a", encoding="utf-8") as af:
                        for item in overflow:
                            af.write(json.dumps(item, ensure_ascii=False) + "\n")
                except Exception as e:
                    print(f"[AIRA Memory] Archive append notice: {e}")

            self._save_unlocked(mem)
            if updated:
                print(f"[AIRA Memory] Updated context. Name: {mem.get('user_name')}, Active facts: {len(mem.get('facts', []))}")

    def _load_all_chats_unlocked(self, mem: Dict[str, Any]) -> List[Dict[str, Any]]:
        chats = []
        if os.path.exists(self.archive_file):
            try:
                with open(self.archive_file, "r", encoding="utf-8") as af:
                    for line in af:
                        line = line.strip()
                        if line:
                            chats.append(json.loads(line))
            except Exception:
                pass
        chats.extend(mem.get("recent_chats", []))
        return chats

    def retrieve_relevant(self, user_prompt: str) -> Dict[str, Any]:
        """Search active facts (without cap) and full chat history including older turns (e.g. 2 weeks ago)."""
        p = (user_prompt or "").strip()
        p_lower = p.lower()

        with self.lock:
            mem = self._load_unlocked()
            active_sfacts = [sf for sf in mem.get("structured_facts", []) if sf.get("active", True)]
            all_chats = self._load_all_chats_unlocked(mem)

        is_recency_query = any(k in p_lower for k in [
            "last thing we talked about", "what did we talk about last", "what did we discuss last",
            "what was my last question", "what was the last thing i asked", "last conversation",
            "what did i just ask", "what did you say earlier", "what were we talking about",
            "recall our last chat", "previous topic", "previous discussion", "last chat"
        ])

        recent_turn = None
        if all_chats:
            for c in reversed(all_chats):
                if c.get("user", "").strip().lower() != p_lower:
                    recent_turn = c
                    break
            if not recent_turn:
                recent_turn = all_chats[-1]

        recency_answer = None
        if is_recency_query and recent_turn:
            recency_answer = f"Last turn: you asked '{recent_turn.get('user', '')}' and I answered '{recent_turn.get('assistant', '')}'."

        # Detect temporal hint like "two weeks ago" / "last week"
        target_age_days = None
        if "two weeks ago" in p_lower or "2 weeks ago" in p_lower or "couple weeks ago" in p_lower:
            target_age_days = 14
        elif "last week" in p_lower or "week ago" in p_lower:
            target_age_days = 7
        elif "yesterday" in p_lower:
            target_age_days = 1

        words = re.findall(r'[a-zA-Z0-9_\-@\.]+', p_lower)
        keywords = [w for w in words if len(w) > 2 and w not in STOPWORDS]

        matched_facts = []
        now_dt = datetime.now()
        for sf in active_sfacts:
            txt_l = sf.get("text", "").lower()
            subj_l = sf.get("subject", "").lower()
            score = 0
            for kw in keywords:
                if kw in subj_l:
                    score += 3
                elif kw in txt_l:
                    score += 2
            if target_age_days is not None and sf.get("created_at"):
                try:
                    dt = datetime.fromisoformat(sf["created_at"])
                    age = (now_dt - dt).days
                    if abs(age - target_age_days) <= 4:
                        score += 2
                except Exception:
                    pass
            if score > 0:
                matched_facts.append((score, sf))
        matched_facts.sort(key=lambda x: x[0], reverse=True)

        matched_chats = []
        if keywords or target_age_days is not None:
            for c in reversed(all_chats):
                u_text = c.get("user", "").lower()
                a_text = c.get("assistant", "").lower()
                if u_text.strip() == p_lower:
                    continue
                score = 0
                for kw in keywords:
                    if kw in u_text:
                        score += 2
                    if kw in a_text:
                        score += 1
                if target_age_days is not None and c.get("time"):
                    try:
                        dt = datetime.fromisoformat(c["time"])
                        age = (now_dt - dt).days
                        if abs(age - target_age_days) <= 4:
                            score += 2
                    except Exception:
                        pass
                if score > 0:
                    matched_chats.append((score, c))
            matched_chats.sort(key=lambda x: x[0], reverse=True)

        context_lines = []
        if matched_facts:
            context_lines.append("RELEVANT PERSONAL FACTS:")
            for _, sf in matched_facts[:5]:
                context_lines.append(f"- {sf['text']}")
        if recent_turn:
            context_lines.append(f"PREVIOUS TURN: User: '{recent_turn.get('user', '')}' -> AIRA: '{recent_turn.get('assistant', '')}'")
        if matched_chats:
            context_lines.append("RELEVANT PAST CHATS:")
            for _, c in matched_chats[:3]:
                date_tag = c.get("time", "")[:10]
                context_lines.append(f"- [{date_tag}] User: '{c.get('user', '')}' -> AIRA: '{c.get('assistant', '')}'")

        return {
            "is_recency_query": is_recency_query,
            "recency_answer": recency_answer,
            "recent_turn": recent_turn,
            "matched_facts": [sf for _, sf in matched_facts[:6]],
            "matched_chats": [c for _, c in matched_chats[:4]],
            "facts": [sf["text"] for sf in active_sfacts],
            "prompt_context": "\n".join(context_lines)
        }

    def get_prompt_summary(self) -> str:
        with self.lock:
            mem = self._load_unlocked()
            s_facts = [sf for sf in mem.get("structured_facts", []) if sf.get("active", True)]
        parts = []
        if mem.get("user_name"):
            parts.append(f"User's name is {mem['user_name']}.")
        for sf in s_facts[-12:]:
            if sf["text"] not in parts:
                parts.append(sf["text"])
        return " ".join(parts).strip()

    def build_profile_report(self) -> Tuple[str, Dict[str, Any]]:
        """Generate concise grouped summary for 'What do you know about me?'."""
        with self.lock:
            mem = self._load_unlocked()
            s_facts = [sf for sf in mem.get("structured_facts", []) if sf.get("active", True)]

        if not s_facts and not mem.get("user_name"):
            return "Nothing saved yet.", {"type": "memory_recall", "subtype": "profile", "grouped": {}}

        grouped: Dict[str, List[str]] = {
            "identity": [],
            "role": [],
            "location": [],
            "projects": [],
            "preferences": [],
            "people": [],
            "other": []
        }
        for sf in s_facts:
            cat = sf.get("category", "general")
            key = {
                "identity": "identity",
                "role": "role",
                "location": "location",
                "project": "projects",
                "preference": "preferences",
                "person": "people"
            }.get(cat, "other")
            grouped[key].append(sf["text"].rstrip("."))

        clauses = []
        if mem.get("user_name"):
            clauses.append(f"Name: {mem['user_name']}")
        for label, key in [("Role", "role"), ("Location", "location"), ("Projects", "projects"), ("Preferences", "preferences"), ("People", "people"), ("Notes", "other")]:
            if grouped[key]:
                clauses.append(f"{label}: {', '.join(grouped[key][-3:])}")
        speech = ". ".join(clauses) + "."
        return speech, {"type": "memory_recall", "subtype": "profile", "grouped": grouped, "facts": [sf["text"] for sf in s_facts]}
