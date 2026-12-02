"""
AIRA Unified Orchestrator:
- Multi-step work pipelines ("get me ready for the three o'clock")
- Proactive brief & once-only reminder nudges
- Confirmation & draft revision state machine
- Strict personality & anti-pattern enforcement
"""

from __future__ import annotations

import os
import re
import subprocess
import threading
import urllib.parse
from datetime import datetime
from typing import Any, Dict, List, Optional

from aira_memory import PersonalMemoryEngine
from aira_tools import (
    CalendarManager,
    CommunicationManager,
    DeviceSystemManager,
    JsonStore,
    NotesRemindersManager,
    WebInformationEngine,
    call_local_llm_short,
    extract_keywords,
    normalize_typos,
    parse_natural_datetime,
)


FILLER_OPENERS = [
    r"^(?:certainly|sure|of course|absolutely|definitely|great question|good question|no problem)[!.,:\s\-]+",
    r"^(?:i'd be happy to|i would be happy to|happy to|glad to|i can certainly|i can help with that)[!.,:\s\-]*",
    r"^(?:i will now|let me|allow me to)\s+(?:search the web|check that|look that up|find that|open that|draft that)[^.!?\n]*[.!?\s]*",
    r"^(?:as an ai(?: assistant)?|as aira)[,:\s]+",
]


def sanitize_reply(text: str, allow_long: bool = False) -> str:
    """Enforce direct, dry personality: strip filler preambles and trim bloat when brevity is right."""
    r = (text or "").strip()
    if not r:
        return r

    for prefix in ("assistant\n", "assistant:\n", "assistant:", "AIRA:\n", "AIRA:"):
        if r.lower().startswith(prefix.lower()):
            r = r[len(prefix):].strip()

    for pat in FILLER_OPENERS:
        r = re.sub(pat, "", r, flags=re.IGNORECASE).strip()

    # Strip generic chatbot tails when directness applies
    r = re.sub(r'\s*(?:How (?:can|may) I (?:help|assist) you[^.?!]*\??|Let me know if you need anything else[^.?!]*\.?)$', '', r, flags=re.IGNORECASE).strip()

    # Capitalize cleanly if stripping left lowercase start
    if r and r[0].islower() and not r.startswith(("http", "/")):
        r = r[0].upper() + r[1:]

    if not allow_long:
        # Keep to 2 crisp sentences unless it's structured data
        sents = re.split(r'(?<=[.!?])\s+', r)
        if len(sents) > 2:
            r = " ".join(sents[:2]).strip()

    return r


def should_answer_long(prompt: str) -> bool:
    low = (prompt or "").lower()
    return bool(re.search(
        r'\b(explain|in detail|deep dive|walk me through|how does|why does|compare|pros and cons|architecture|step by step|break down)\b',
        low
    ))


class AiraOrchestrator:
    """Routes commands, multi-step tasks, confirmations, and personal context cleanly."""

    def __init__(self, base_dir: str, memory: PersonalMemoryEngine, legacy_engine: Any = None):
        self.base_dir = base_dir
        self.memory = memory
        self.legacy_engine = legacy_engine  # Reuse weather, screenshot, timer, news, security, process, network
        self.web = WebInformationEngine()
        self.comms = CommunicationManager(base_dir)
        self.notes_rem = NotesRemindersManager(base_dir)
        self.calendar = CalendarManager(base_dir)
        self.device = DeviceSystemManager(base_dir)
        self.proactive_state_store = JsonStore(os.path.join(base_dir, "aira_proactive_state.json"), dict)

        self.pending_action: Optional[Dict[str, Any]] = None
        self.active_topic: Optional[str] = None
        self.last_found_files: List[Dict[str, Any]] = []
        self.lock = threading.Lock()

    def process(self, user_prompt: str, user_name: Optional[str] = None) -> Dict[str, Any]:
        p = (user_prompt or "").strip()
        # Strip leading wake phrase if spoken in same breath ("Hey AIRA, what's the weather?")
        p_clean = re.sub(r'^(?:hey|ok|okay|hi)?\s*,?\s*aira\s*[,.:!\-]?\s*', '', p, flags=re.IGNORECASE).strip()
        if not p_clean:
            p_clean = p
        p_clean = normalize_typos(p_clean)
        p_lower = p_clean.lower()

        # 0. Handle Pending Confirmation / Clarification State First
        with self.lock:
            pending = self.pending_action

        if pending:
            resolved = self._handle_pending(pending, p_clean, p_lower)
            if resolved is not None:
                return resolved

        # 1. Handle Active Email Draft Confirmation or Revision (same draft!)
        if self.comms.active_draft:
            conf_res = self.comms.handle_draft_confirmation(p_clean)
            if conf_res:
                return conf_res
            rev_res = self.comms.revise_active_draft(p_clean, user_name)
            if rev_res:
                return rev_res

        # 2. Personal Context: Corrections, Selective Forget, Inspection, Deep Recall
        corr_msg = self.memory.correct_fact(p_clean)
        if corr_msg:
            return {
                "is_task": True,
                "task_type": "memory_update",
                "details": {"type": "memory_update", "message": corr_msg},
                "feedback": corr_msg
            }

        if any(k in p_lower for k in ["forget about", "forget that", "forget my", "delete the fact", "stop remembering", "forget everything", "clear your memory", "reset memory"]):
            f_msg = self.memory.forget_specific(p_clean)
            if f_msg:
                return {
                    "is_task": True,
                    "task_type": "memory_update",
                    "details": {"type": "memory_update", "message": f_msg},
                    "feedback": f_msg
                }

        if any(k in p_lower for k in ["what do you know about me", "what do you remember about me", "what are my facts", "tell me what you know about me"]):
            speech, details = self.memory.build_profile_report()
            return {"is_task": True, "task_type": "memory_recall", "details": details, "feedback": speech}

        # 3. Mid-sentence Note Capture (does not break flow)
        note_m = re.search(
            r'(?:(?:^|\b(?:oh|btw|by the way|also|quick)[,\s]+)(?:take a note|create a note|save a note|add a note|note to self|note)\s*(?:that|:)?\s+|(?:take a note|save a note|note that)\s+)(.+)',
            p_clean, re.IGNORECASE
        )
        if note_m and not any(k in p_lower for k in ["read", "show", "today's notes", "clear", "delete", "open notepad"]):
            content = re.sub(r'^(?:to|that)\s+', '', note_m.group(1).strip(), flags=re.IGNORECASE).strip(" .")
            if content:
                note_entry = self.notes_rem.capture_note(content)
                return {
                    "is_task": True,
                    "task_type": "note",
                    "details": note_entry,
                    "feedback": f"Noted: '{content}'."
                }

        # 4. Read Notes (All or Today's) & Clear Notes (with confirmation!)
        if any(k in p_lower for k in ["today's notes", "todays notes", "notes from today", "notes today", "read my notes", "what are my notes", "show my notes", "check my notes"]):
            today_only = "today" in p_lower
            notes, msg = self.notes_rem.read_notes(today_only=today_only)
            return {"is_task": True, "task_type": "read_notes", "details": {"type": "read_notes", "notes": notes, "today_only": today_only}, "feedback": msg}

        if any(k in p_lower for k in ["clear notes", "clear my notes", "delete my notes", "delete all notes", "erase notes"]):
            notes, _ = self.notes_rem.read_notes()
            if not notes:
                return {"is_task": True, "task_type": "clear_notes", "details": {"type": "clear_notes"}, "feedback": "Notes are already empty."}
            with self.lock:
                self.pending_action = {"type": "confirm_clear_notes", "count": len(notes)}
            return {"is_task": True, "task_type": "clarify", "details": {"type": "clarify"}, "feedback": f"Delete {len(notes)} note{'s' if len(notes) != 1 else ''}?"}

        # 5. Scheduled Reminders
        if re.search(r'\bremind me\b', p_lower):
            rem_res = self.notes_rem.schedule_reminder(p_clean)
            if rem_res.get("task_type") == "clarify":
                with self.lock:
                    self.pending_action = rem_res["details"]
            return rem_res

        if any(k in p_lower for k in ["my reminders", "pending reminders", "what reminders", "show reminders", "check reminders"]):
            rems, msg = self.notes_rem.list_reminders()
            return {"is_task": True, "task_type": "reminders_list", "details": {"type": "reminders_list", "reminders": rems}, "feedback": msg}

        # 6. Multi-Step Work: "Get me ready for the three o'clock" / "Prep for next meeting"
        if re.search(r'\b(get me ready for|prep(?:are)?(?: me)? for)\b', p_lower):
            return self._run_meeting_prep(p_clean)

        # 7. Proactive Morning Brief on demand
        if any(k in p_lower for k in ["morning brief", "daily brief", "brief me", "start my day"]):
            return self.build_morning_brief(mark_sent=True)

        # 8. Scheduling / Calendar
        if any(k in p_lower for k in ["what's next", "whats next", "next meeting", "next event", "how long until"]):
            ev, msg = self.calendar.whats_next()
            return {"is_task": True, "task_type": "calendar_view", "details": {"type": "calendar_view", "events": [ev] if ev else [], "mode": "next"}, "feedback": msg}

        if any(k in p_lower for k in ["today's calendar", "todays calendar", "on my calendar", "my schedule", "read calendar", "check calendar", "what meetings"]):
            evs, msg = self.calendar.read_today_speech()
            return {"is_task": True, "task_type": "calendar_view", "details": {"type": "calendar_view", "events": evs, "mode": "today"}, "feedback": msg}

        if re.search(r'^(?:move|reschedule)\s+', p_lower) and any(w in p_lower for w in ["meeting", "event", "sync", "call", "o'clock", "pm", "am", "tomorrow", "today", "thursday", "monday", "tuesday", "wednesday", "friday"]):
            mv = self.calendar.move_event(p_clean)
            if mv.get("conflict"):
                with self.lock:
                    self.pending_action = {"type": "confirm_calendar_move", "move": mv}
            return {"is_task": True, "task_type": "calendar_action", "details": {"type": "calendar_action", **mv}, "feedback": mv["feedback"]}

        if re.search(r'\b(schedule|book|add to calendar|create event|set up a meeting|am i free)\b', p_lower):
            return self._handle_schedule_request(p_clean, p_lower)

        # 9. Communication (Draft / Reply)
        if any(k in p_lower for k in ["draft email", "draft an email", "compose email", "send email", "send an email", "email to", "mail to", "reply to", "respond to"]):
            return self.comms.start_or_reply_draft(p_clean, user_name)

        # 10. File Finder by description
        if re.search(r'\b(find|locate)\s+(?:the\s+|my\s+)?(?:file|doc|document|spreadsheet|script|pdf|notes?)\b', p_lower) or re.search(r'^find\s+(?!out\b)([a-zA-Z0-9_\-\.\s]+)$', p_lower):
            desc = re.sub(r'^(?:find|locate)\s+(?:the\s+|my\s+)?', '', p_clean, flags=re.IGNORECASE).strip()
            res = self.device.find_files(desc)
            return {"is_task": True, "task_type": "file_search", "details": res, "feedback": res["feedback"]}

        # 10b. Recent Files & Downloads (from Jarvis OS backend)
        m_rec = re.search(r'\b(?:recent|latest)\s+(?:files|downloads|documents)\b', p_lower)
        if m_rec:
            folder = os.path.join(os.path.expanduser("~"), "Documents") if "document" in p_lower else os.path.join(os.path.expanduser("~"), "Downloads")
            res = self.device.get_recent_files(folder=folder)
            return {"is_task": True, "task_type": "file_search", "details": res, "feedback": res["feedback"]}

        # 11. Saved Scripts & Controlled Power Actions
        if re.search(r'\b(cancel shutdown|abort shutdown|cancel restart)\b', p_lower):
            pres = self.device.system_power("cancel", confirmed=True)
            return {"is_task": True, "task_type": "security_action", "details": pres, "feedback": pres["feedback"]}

        if re.search(r'^(?:please |can you )?(?:shut down|shutdown|restart|reboot)\s+(?:the\s+|my\s+)?(?:pc|computer|laptop|system)$', p_lower):
            act = "restart" if any(k in p_lower for k in ("restart", "reboot")) else "shutdown"
            pres = self.device.system_power(act, delay_seconds=15, confirmed=False)
            if pres.get("needs_confirm"):
                with self.lock:
                    self.pending_action = {"type": "confirm_power", "action": act}
            return {"is_task": True, "task_type": pres.get("type", "clarify"), "details": pres, "feedback": pres["feedback"]}

        if any(k in p_lower for k in ["list scripts", "saved scripts", "what scripts"]):
            scripts = self.device.list_scripts()
            names = ", ".join([s["display_name"] for s in scripts]) or "none"
            return {"is_task": True, "task_type": "shell_exec", "details": {"type": "shell_exec", "cmd": "list scripts", "exit_code": 0, "output": names}, "feedback": f"Saved scripts: {names}."}

        m_script = re.search(r'\brun\s+(?:saved\s+)?(?:the\s+|my\s+)?([a-zA-Z0-9_\-\.]+)\s+script\b|\brun\s+script\s+([a-zA-Z0-9_\-\.\s]+)', p_lower)
        if m_script:
            sname = (m_script.group(1) or m_script.group(2)).strip()
            sres = self.device.run_saved_script(sname, confirmed=False)
            if sres.get("needs_confirm"):
                with self.lock:
                    self.pending_action = {"type": "confirm_script", "script_name": sname}
            return {"is_task": True, "task_type": sres.get("type", "shell_exec"), "details": sres, "feedback": sres["feedback"]}

        # 12. Deterministic Windows Volume & Audio Control (set, up, down, mute, unmute, status, presets)
        vol_res = self.device.handle_volume_command(p_clean)
        if vol_res:
            return {"is_task": True, "task_type": "volume_control", "details": vol_res, "feedback": vol_res["feedback"]}

        # 13. Flexible App / Folder / Site Launcher (handles "can you open X please", trailing punctuation)
        m_open = re.search(r'(?:^|\b)(?:can you |please |could you )?(?:open|launch|start)\s+(?:up\s+)?(.+)$', p_lower)
        if m_open and not any(k in p_lower for k in ["open url", "open link"]) and not re.search(r'\byoutube\b.*\b(?:play|search|listen)\b', p_lower):
            target = re.sub(r'\b(please|now|for me)\b', '', m_open.group(1)).strip(" .!?")
            res = self.device.open_target(target)
            return {"is_task": True, "task_type": res.get("type", "open_app"), "details": res, "feedback": res["feedback"]}

        # 14. Summarization (URL or long text)
        if re.search(r'^(?:summarize|summarise|tldr|tl;dr|give me the gist of)\s+(.+)', p_lower, re.DOTALL):
            target = re.sub(r'^(?:summarize|summarise|tldr|tl;dr|give me the gist of)\s+', '', p_clean, flags=re.IGNORECASE).strip()
            sres = self.web.summarize(target)
            return {"is_task": True, "task_type": "summary", "details": sres, "feedback": sres["feedback"]}

        # 15. Live Web Search & Spoken Synthesis (answers in speech, NOT just opening a URL!)
        m_search = re.search(r'^(?:search(?:\s+the)?\s+web\s+for|search\s+for|google(?:\s+for)?|look\s+up|find\s+out(?:\s+about)?)\s+(.+)', p_lower)
        if m_search:
            q = re.sub(r'^(?:search(?:\s+the)?\s+web\s+for|search\s+for|google(?:\s+for)?|look\s+up|find\s+out(?:\s+about)?)\s+', '', p_clean, flags=re.IGNORECASE).strip()
            wres = self.web.search(q)
            return {"is_task": True, "task_type": "web_answer", "details": wres, "feedback": wres["feedback"]}

        # 16. Deep Personal Memory Recall (two weeks ago / topic / last turn)
        mem_ret = self.memory.retrieve_relevant(p_clean)
        if mem_ret.get("is_recency_query") and mem_ret.get("recency_answer"):
            return {
                "is_task": True,
                "task_type": "memory_recall",
                "details": {"type": "memory_recall", "subtype": "recent_chat", "recent_turn": mem_ret.get("recent_turn")},
                "feedback": mem_ret["recency_answer"]
            }

        if any(k in p_lower for k in ["two weeks ago", "2 weeks ago", "last week", "what did i ask", "what did we discuss", "what did i say about", "what do you know about my"]) and (mem_ret.get("matched_facts") or mem_ret.get("matched_chats")):
            parts = []
            if mem_ret.get("matched_facts"):
                parts.append(mem_ret["matched_facts"][0]["text"])
            if mem_ret.get("matched_chats"):
                c = mem_ret["matched_chats"][0]
                parts.append(f"On {c.get('time', '')[:10]} you said '{c.get('user')}' and I replied '{c.get('assistant', '')}'.")
            return {
                "is_task": True,
                "task_type": "memory_recall",
                "details": {"type": "memory_recall", "subtype": "topic_chat", "matched_chat": mem_ret["matched_chats"][0] if mem_ret.get("matched_chats") else None},
                "feedback": "Here's what I know: " + " ".join(parts)
            }

        # 17. Delegate remaining existing hardware/system/media/weather/screenshot/timer/news/security to legacy engine
        if self.legacy_engine:
            leg = self.legacy_engine.analyze_and_execute(p_clean, user_name)
            if leg.get("is_task"):
                # Do NOT auto-launch mailto if email hit legacy path accidentally
                if leg.get("details", {}).get("awaiting") == "weather_city":
                    with self.lock:
                        self.pending_action = {"type": "weather_city"}
                leg["feedback"] = sanitize_reply(leg.get("feedback", ""))
                return leg

        # 18. Fresh / Current Events / Officeholder / Geography / Travel Web Routing (prevents outdated 2024 LLM weights from guessing)
        is_personal_loc = any(k in p_lower for k in ["my file", "my folder", "my phone", "my keys", "my wallet"])
        is_travel_q = bool(re.search(r'\b(how do i go to|how to go to|how to reach|directions to|route to|find trains|trains to|trains from|buses to|flights to)\b', p_lower))
        if re.search(r'\b(right now|currently|today|latest news on|current price|stock price|who won|score of|exchange rate|release date of|president of|prime minister of|chief minister of|ceo of|governor of|who is the current)\b', p_lower) or is_travel_q or (re.search(r'^(?:where is|where are)\s+', p_lower) and not is_personal_loc):
            wres = self.web.search(p_clean)
            if wres.get("status") == "ok":
                return {"is_task": True, "task_type": "web_answer", "details": wres, "feedback": wres["feedback"]}
            if is_travel_q:
                dest_m = re.search(r'\b(?:to|for|reach)\s+([a-zA-Z0-9\s,.\-]+)', p_clean, re.IGNORECASE)
                dest = dest_m.group(1).strip() if dest_m else p_clean
                maps_url = f"https://www.google.com/maps/search/?api=1&query={urllib.parse.quote(dest)}"
                return {
                    "is_task": True,
                    "task_type": "web_search",
                    "details": {"type": "web_search", "query": p_clean, "url": maps_url},
                    "feedback": f"I couldn't pull live transit listings right now, so I prepared a route search link for {dest}."
                }

        # Otherwise let Conversational Brain (Model 1) handle with personal memory + topic resurfacing
        resurface = self.notes_rem.resurface_for_topic(p_clean)
        return {"is_task": False, "resurface_hint": resurface, "clean_prompt": p_clean}

    def _handle_pending(self, pending: Dict[str, Any], p_clean: str, p_lower: str) -> Optional[Dict[str, Any]]:
        low = p_lower.rstrip(".!?")
        yes_words = {"yes", "yeah", "yep", "confirm", "do it", "go ahead", "book anyway", "move anyway", "ok", "okay", "sure"}
        no_words = {"no", "nope", "cancel", "abort", "never mind", "skip", "don't"}

        ptype = pending.get("type")

        if ptype == "weather_city":
            with self.lock:
                self.pending_action = None
            if low in no_words:
                return {"is_task": True, "task_type": "cancelled", "details": {"type": "cancelled"}, "feedback": "Cancelled."}
            # If user switched topic to a new command/question, fall through cleanly
            if len(p_clean.split()) <= 3 and not re.search(r'^(?:open|close|remember|remind|schedule|search|what|who|hi|hello)\b', low) and self.legacy_engine:
                wdata = self.legacy_engine._fetch_weather(p_clean)
                if wdata:
                    return {
                        "is_task": True,
                        "task_type": "weather",
                        "details": wdata,
                        "feedback": f"In {wdata['city']}, it's {wdata['temperature']}°C, {wdata['condition']}, {wdata['humidity']}% humidity."
                    }
                return {"is_task": True, "task_type": "clarify", "details": {"type": "clarify"}, "feedback": f"Couldn't fetch live weather for {p_clean} right now."}
            return None

        if ptype == "reminder_time":
            if low in no_words:
                with self.lock:
                    self.pending_action = None
                return {"is_task": True, "task_type": "clarify", "details": {"type": "clarify"}, "feedback": "Reminder cancelled."}
            combined = f"{pending.get('raw_prompt', '')} {p_clean}"
            if parse_natural_datetime(combined):
                with self.lock:
                    self.pending_action = None
                return self.notes_rem.schedule_reminder(combined)

        if low in no_words:
            with self.lock:
                self.pending_action = None
            return {"is_task": True, "task_type": "cancelled", "details": {"type": "cancelled"}, "feedback": "Cancelled."}

        if low in yes_words:
            with self.lock:
                self.pending_action = None
            if ptype == "confirm_clear_notes":
                self.notes_rem.clear_notes()
                return {"is_task": True, "task_type": "clear_notes", "details": {"type": "clear_notes"}, "feedback": "Cleared all notes."}
            if ptype == "confirm_script":
                sres = self.device.run_saved_script(pending["script_name"], confirmed=True)
                return {"is_task": True, "task_type": sres.get("type", "shell_exec"), "details": sres, "feedback": sres["feedback"]}
            if ptype == "confirm_power":
                pres = self.device.system_power(pending["action"], delay_seconds=15, confirmed=True)
                return {"is_task": True, "task_type": "security_action", "details": pres, "feedback": pres["feedback"]}
            if ptype == "confirm_calendar_create":
                prop = pending["proposed"]
                st = datetime.fromisoformat(prop["start"])
                res = self.calendar.create_event(prop["title"], st, prop.get("duration_mins", 30), prop.get("notes", ""), prop.get("doc_link", ""), force=True)
                return {"is_task": True, "task_type": "calendar_action", "details": {"type": "calendar_action", **res}, "feedback": res["feedback"]}
            if ptype == "confirm_calendar_move":
                mv = pending["move"]
                all_evs = self.calendar.cal_store.load()
                for ev in all_evs:
                    if ev.get("id") == mv["move_target_id"]:
                        ev["start"] = mv["new_start"]
                        ev["end"] = mv["new_end"]
                        break
                self.calendar.cal_store.save(all_evs)
                return {"is_task": True, "task_type": "calendar_action", "details": {"type": "calendar_action", "status": "ok"}, "feedback": "Moved event despite overlap."}

        # User ignored confirmation and moved on to a different command -> clear pending
        with self.lock:
            self.pending_action = None
        return None

    def _handle_schedule_request(self, p_clean: str, p_lower: str) -> Dict[str, Any]:
        parsed = parse_natural_datetime(p_clean)
        if not parsed:
            return {"is_task": True, "task_type": "clarify", "details": {"type": "clarify"}, "feedback": "What day and time?"}
        start_dt, disp = parsed

        # Free/conflict query without creating
        if "am i free" in p_lower or "check conflict" in p_lower:
            from datetime import timedelta
            conflicts = self.calendar.find_conflicts(start_dt, start_dt + timedelta(minutes=30))
            if conflicts:
                c = conflicts[0]
                return {"is_task": True, "task_type": "calendar_view", "details": {"type": "calendar_view", "events": conflicts}, "feedback": f"Busy then: '{c['title']}'."}
            return {"is_task": True, "task_type": "calendar_view", "details": {"type": "calendar_view", "events": []}, "feedback": f"You're free on {disp}."}

        title = re.sub(r'^(?:please\s+)?(?:schedule|book|add to calendar|create event|set up)\s+(?:a\s+|an\s+)?', '', p_clean, flags=re.IGNORECASE)
        title = re.sub(r'\b(?:tomorrow|today|tonight|next\s+\w+|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b', '', title, flags=re.IGNORECASE)
        title = re.sub(r'\b(?:at|for|on)\s+\d{1,2}(?::\d{2})?\s*(?:am|pm|o\'clock)?\b', '', title, flags=re.IGNORECASE).strip(" .,-")
        if not title or len(title) < 2:
            title = "Meeting"

        res = self.calendar.create_event(title, start_dt)
        if res.get("conflict"):
            with self.lock:
                self.pending_action = {"type": "confirm_calendar_create", "proposed": res["proposed"]}
        return {"is_task": True, "task_type": "calendar_action", "details": {"type": "calendar_action", **res}, "feedback": res["feedback"]}

    def _run_meeting_prep(self, p_clean: str) -> Dict[str, Any]:
        """Multi-step workflow: pull calendar event, matching notes, open doc, draft 2-line agenda, report in 1 line."""
        ev = self.calendar.find_event_for_prep(p_clean)
        if not ev:
            return {
                "is_task": True,
                "task_type": "meeting_prep",
                "details": {"type": "meeting_prep", "status": "empty"},
                "feedback": "No matching meeting found on your calendar to prep for."
            }

        title = ev.get("title", "Meeting")
        try:
            t_disp = datetime.fromisoformat(ev["start"]).strftime("%I:%M %p").lstrip("0")
        except Exception:
            t_disp = "upcoming"

        # 1. Pull matching notes & reminders
        ev_kws = set(extract_keywords(title + " " + ev.get("notes", "")))
        notes, _ = self.notes_rem.read_notes()
        pulled_notes = [n for n in notes if ev_kws.intersection(set(n.get("keywords") or extract_keywords(n.get("content", ""))))]
        if not pulled_notes and notes:
            pulled_notes = notes[-2:]

        # 2. Locate or open doc / link
        doc_link = ev.get("doc_link", "")
        opened_doc = None
        if doc_link:
            if doc_link.startswith("http"):
                subprocess.Popen(f'cmd.exe /c start "" "{doc_link}"', shell=True)
                opened_doc = doc_link
            elif os.path.exists(doc_link):
                os.startfile(doc_link)
                opened_doc = os.path.basename(doc_link)

        if not opened_doc:
            fres = self.device.find_files(title)
            files = fres.get("files", [])
            if files:
                opened_doc = files[0]["name"]
                doc_link = files[0]["path"]
                try:
                    os.startfile(doc_link)
                except Exception:
                    pass

        # 3. Draft 2-line agenda
        notes_ctx = "; ".join([n.get("content", "") for n in pulled_notes[:3]]) or "No prior notes"
        agenda = call_local_llm_short(
            f"Meeting: {title}\nEvent notes: {ev.get('notes', '')}\nPulled notes: {notes_ctx}",
            "Write a tight 2-line agenda (two short numbered bullets). No intro text.",
            max_tokens=80,
            timeout=6.0
        )
        if not agenda:
            agenda = f"1. Review status and key blockers for {title}.\n2. Align on owners and next deadlines."

        details = {
            "type": "meeting_prep",
            "event": ev,
            "time_display": t_disp,
            "pulled_notes": pulled_notes[:3],
            "doc_name": opened_doc,
            "doc_link": doc_link,
            "agenda": agenda
        }

        doc_part = f"opened {opened_doc}" if opened_doc else "no doc attached"
        one_line = f"Ready for {t_disp} {title}: pulled {len(pulled_notes[:3])} note(s), {doc_part}, and drafted a 2-line agenda on screen."
        return {
            "is_task": True,
            "task_type": "meeting_prep",
            "details": details,
            "feedback": one_line
        }

    def build_morning_brief(self, mark_sent: bool = True) -> Dict[str, Any]:
        today_str = datetime.now().strftime("%Y-%m-%d")
        evs, cal_msg = self.calendar.read_today_speech()
        mem = self.memory.load()
        loc_fact = next((sf.get("value") for sf in mem.get("structured_facts", []) if sf.get("active", True) and sf.get("category") == "location"), None)
        weather = self.legacy_engine._fetch_weather(loc_fact) if (self.legacy_engine and loc_fact) else None
        if weather:
            w_str = f"{weather['temperature']}°C, {weather['condition']} in {weather['city']}"
        elif not loc_fact:
            w_str = "City not saved yet (tell me your city for local forecast)"
        else:
            w_str = f"Weather unavailable for {loc_fact}"

        rems, _ = self.notes_rem.list_reminders()
        top_decision = rems[0]["text"] + f" ({rems[0]['due_display']})" if rems else (
            f"Confirm prep for {evs[0]['title']}" if evs else "Nothing urgent needing a decision."
        )

        if mark_sent:
            st = self.proactive_state_store.load()
            st["last_brief_date"] = today_str
            self.proactive_state_store.save(st)

        speech = f"{cal_msg} Weather: {w_str}. Decision needed: {top_decision}."
        return {
            "is_task": True,
            "task_type": "morning_brief",
            "details": {
                "type": "morning_brief",
                "calendar": cal_msg,
                "events": evs,
                "weather": w_str,
                "decision": top_decision
            },
            "feedback": speech
        }

    def poll_proactive(self) -> Optional[Dict[str, Any]]:
        """Check for ONE non-nagging proactive item: morning brief (6am-11am once/day) or lapsing reminder."""
        now = datetime.now()
        today_str = now.strftime("%Y-%m-%d")
        st = self.proactive_state_store.load()

        # 1. Lapsing reminder nudge takes top priority (said once, never nags)
        nudge = self.notes_rem.get_lapsing_nudge()
        if nudge:
            return {
                "kind": "reminder_nudge",
                "feedback": f"Reminder coming up ({nudge['due_display']}): {nudge['text']}.",
                "details": nudge
            }

        # 2. Morning brief once per morning if user has calendar items or reminders
        if 6 <= now.hour <= 11 and st.get("last_brief_date") != today_str:
            evs = self.calendar.list_events("today")
            rems, _ = self.notes_rem.list_reminders()
            if evs or rems:
                brief = self.build_morning_brief(mark_sent=True)
                return {"kind": "morning_brief", "feedback": brief["feedback"], "details": brief["details"]}

        return None
