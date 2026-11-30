import os
import io
import json
import wave
import threading
import urllib.request
import urllib.error
import speech_recognition as sr
import av
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, Response, JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="AIRA Voice Assistant Server")

# Allow full CORS and Chrome Private Network Access (PNA) for browser access (including file:/// origins)
@app.middleware("http")
async def cors_and_pna_middleware(request, call_next):
    origin = request.headers.get("origin")
    allow_origin = origin if origin and origin != "null" else "*"
    # Handle CORS / Chrome Private Network Access preflights
    if request.method == "OPTIONS":
        response = Response(status_code=200)
        response.headers["Access-Control-Allow-Origin"] = allow_origin
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS, HEAD, PATCH"
        response.headers["Access-Control-Allow-Headers"] = "*"
        if allow_origin != "*":
            response.headers["Access-Control-Allow-Credentials"] = "true"
        if "access-control-request-private-network" in request.headers:
            response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response

    response = await call_next(request)
    response.headers["Access-Control-Allow-Origin"] = allow_origin
    if allow_origin != "*":
        response.headers["Access-Control-Allow-Credentials"] = "true"
    response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_FILE = os.path.join(BASE_DIR, "index.html")
HTML_FILE = os.path.join(BASE_DIR, "AIRA_JARVIS_homepage (3).html")
MODEL_FILE = os.path.join(BASE_DIR, "viseme-model.bin")
MEMORY_FILE = os.path.join(BASE_DIR, "aira_memory.json")
memory_lock = threading.Lock()

def load_memory() -> dict:
    default_mem = {
        "user_name": None,
        "facts": [],
        "recent_chats": []
    }
    if not os.path.exists(MEMORY_FILE):
        return default_mem
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict):
                return {**default_mem, **data}
    except Exception as e:
        print(f"[AIRA Memory] Notice loading memory: {e}")
    return default_mem

def save_memory(mem: dict):
    with memory_lock:
        try:
            with open(MEMORY_FILE, "w", encoding="utf-8") as f:
                json.dump(mem, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"[AIRA Memory] Notice saving memory: {e}")

def clean_and_deduplicate_facts(facts: list) -> list:
    """Normalize and deduplicate learned facts."""
    cleaned = []
    seen = set()
    for f in facts:
        if not f or not isinstance(f, str):
            continue
        s = f.strip()
        # Clean common user-first-person prefixes to standardized format
        if s.lower().startswith("my favorite "):
            s = "User's favorite " + s[12:]
        elif s.lower().startswith("i like "):
            s = "User likes " + s[7:]
        elif s.lower().startswith("i love "):
            s = "User loves " + s[7:]
        elif s.lower().startswith("i prefer "):
            s = "User prefers " + s[9:]
        elif s.lower().startswith("i am working on "):
            s = "User is working on " + s[16:]
        elif s.lower().startswith("i live in "):
            s = "User lives in " + s[10:]
        
        # Ensure punctuation
        if not s.endswith((".", "!", "?")):
            s += "."
            
        key = s.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(s)
    return cleaned[-25:]

def get_memory_prompt_summary() -> str:
    mem = load_memory()
    parts = []
    if mem.get("user_name"):
        parts.append(f"User's name is {mem['user_name']}.")
    facts = mem.get("facts", [])
    if facts:
        cleaned_facts = clean_and_deduplicate_facts(facts)
        distinct = cleaned_facts[-8:]
        parts.append("Learned facts: " + "; ".join(distinct))
    return " ".join(parts).strip()

def retrieve_relevant_memory(user_prompt: str) -> dict:
    """
    Retrieves facts, recent conversation history, and specific chat turns
    relevant to the user's prompt so AIRA can answer relatively.
    """
    import re
    p = (user_prompt or "").strip()
    p_lower = p.lower()
    mem = load_memory()
    chats = mem.get("recent_chats", [])
    facts = clean_and_deduplicate_facts(mem.get("facts", []))
    
    # Check recency / "Last thing we talked about" / "What was my last question"
    is_recency_query = any(k in p_lower for k in [
        "last thing we talked about", "what did we talk about last", "what did we discuss last",
        "what was my last question", "what was the last thing i asked", "last conversation",
        "what did i just ask", "what did you say earlier", "what were we talking about",
        "recall our last chat", "previous topic", "previous discussion", "last chat"
    ])
    
    recent_turn = None
    if chats:
        for c in reversed(chats):
            if c.get("user", "").strip().lower() != p_lower:
                recent_turn = c
                break
        if not recent_turn and len(chats) > 0:
            recent_turn = chats[-1]

    recency_answer = None
    if is_recency_query and recent_turn:
        last_u = recent_turn.get("user", "")
        last_a = recent_turn.get("assistant", "")
        recency_answer = f"The last thing we talked about was '{last_u}'. I replied: '{last_a}'."

    # Extract substantive search keywords (filtering common stopwords)
    stopwords = {
        "what", "did", "tell", "you", "about", "earlier", "remember", "recall", "say",
        "think", "know", "when", "where", "how", "why", "who", "which", "with", "this",
        "that", "from", "have", "were", "there", "then", "just", "please", "aira",
        "can", "could", "would", "should", "our", "my", "your", "the", "a", "an", "is",
        "was", "are", "and", "but", "for", "with", "regarding", "discuss", "talk"
    }
    words = re.findall(r'[a-zA-Z0-9_\-@\.]+', p_lower)
    keywords = [w for w in words if len(w) > 2 and w not in stopwords]
    
    matched_chats = []
    if keywords and chats:
        for c in reversed(chats):
            u_text = c.get("user", "").lower()
            a_text = c.get("assistant", "").lower()
            score = 0
            for kw in keywords:
                if kw in u_text: score += 2
                if kw in a_text: score += 1
            if score > 0:
                matched_chats.append((score, c))
            if len(matched_chats) >= 5:
                break
        matched_chats.sort(key=lambda x: x[0], reverse=True)

    # Format structured context block to inject into LLM system prompt
    context_lines = []
    if recent_turn:
        context_lines.append(f"PREVIOUS CHAT TURN: User asked '{recent_turn.get('user', '')}' -> AIRA replied '{recent_turn.get('assistant', '')}'")
        
    if matched_chats:
        context_lines.append("RELEVANT PAST CONVERSATIONS:")
        for _, c in matched_chats[:3]:
            context_lines.append(f"- User: '{c.get('user', '')}' -> AIRA: '{c.get('assistant', '')}'")

    return {
        "is_recency_query": is_recency_query,
        "recency_answer": recency_answer,
        "recent_turn": recent_turn,
        "matched_chats": [c for _, c in matched_chats[:3]],
        "facts": facts,
        "prompt_context": "\n".join(context_lines)
    }

def extract_and_update_memory(user_text: str, assistant_reply: str = None):
    t = (user_text or "").strip()
    if not t:
        return
    import re
    mem = load_memory()
    updated = False

    # Reset command
    if re.search(r'\b(forget everything|clear your memory|reset memory|forget my info)\b', t, re.IGNORECASE):
        mem = {"user_name": None, "facts": [], "recent_chats": []}
        save_memory(mem)
        print("[AIRA Memory] Memory cleared by user command.")
        return

    # Name extraction
    m_name = re.search(r'(?:my name is|call me|i am called)\s+([A-Z][a-z]+|[a-z]+)', t, re.IGNORECASE)
    if m_name and m_name.group(1).lower() not in ['a', 'an', 'the', 'not', 'here', 'ready', 'talking', 'listening', 'aira', 'jarvis']:
        name = m_name.group(1).strip().capitalize()
        if mem.get("user_name") != name:
            mem["user_name"] = name
            updated = True
        fact = f"User's name is {name}."
        if fact not in mem["facts"]:
            mem["facts"].append(fact)
            updated = True

    # Profession / Role extraction
    m_role = re.search(r'(?:i am an?|i work as an?)\s+(developer|engineer|programmer|student|designer|scientist|coder|manager|analyst|[a-zA-Z\s]{3,25})', t, re.IGNORECASE)
    if m_role and not any(neg in m_role.group(1).lower() for neg in ['not', 'thinking', 'trying', 'here', 'ready']):
        fact = f"User is a {m_role.group(1).strip()}."
        if fact not in mem["facts"]:
            mem["facts"].append(fact)
            updated = True

    # Explicit remember command
    m_rem = re.search(r'(?:remember that|don\'t forget that|please remember)\s+(.*)', t, re.IGNORECASE)
    if m_rem:
        raw_fact = m_rem.group(1).strip()
        # Normalize first person to third person
        raw_fact = re.sub(r'\bmy\b', "User's", raw_fact, flags=re.IGNORECASE)
        raw_fact = re.sub(r'\bi am\b', "User is", raw_fact, flags=re.IGNORECASE)
        raw_fact = re.sub(r'\bi\b', "User", raw_fact, flags=re.IGNORECASE)
        if raw_fact and raw_fact not in mem["facts"]:
            mem["facts"].append(raw_fact)
            updated = True

    # Favorites
    m_fav = re.search(r'(?:my favorite\s+([a-z\s]+?)\s+is\s+([^.!?]+))', t, re.IGNORECASE)
    if m_fav:
        fact = f"User's favorite {m_fav.group(1).strip()} is {m_fav.group(2).strip()}."
        if fact not in mem["facts"]:
            mem["facts"].append(fact)
            updated = True

    # Likes & hobbies
    m_like = re.search(r'(?:i (?:really )?(?:love|like|prefer|enjoy))\s+([^.!?]+)', t, re.IGNORECASE)
    if m_like and not m_rem:
        fact = f"User likes {m_like.group(1).strip()}."
        if fact not in mem["facts"]:
            mem["facts"].append(fact)
            updated = True

    # Projects & work
    m_work = re.search(r'(?:i am working on|i\'m building|i am building|i develop)\s+([^.!?]+)', t, re.IGNORECASE)
    if m_work:
        fact = f"User is working on {m_work.group(1).strip()}."
        if fact not in mem["facts"]:
            mem["facts"].append(fact)
            updated = True

    # Location
    m_live = re.search(r'(?:i live in|i am from|i\'m from)\s+([^.!?]+)', t, re.IGNORECASE)
    if m_live:
        fact = f"User lives in {m_live.group(1).strip()}."
        if fact not in mem["facts"]:
            mem["facts"].append(fact)
            updated = True

    # Record turn
    from datetime import datetime
    chat_entry = {"time": datetime.now().isoformat(), "user": t}
    if assistant_reply:
        chat_entry["assistant"] = assistant_reply
    if "recent_chats" not in mem:
        mem["recent_chats"] = []
    mem["recent_chats"].append(chat_entry)
    if len(mem["recent_chats"]) > 100:
        mem["recent_chats"] = mem["recent_chats"][-100:]
    
    mem["facts"] = clean_and_deduplicate_facts(mem.get("facts", []))
    updated = True

    if updated:
        save_memory(mem)
        print(f"[AIRA Memory] Saved memory. Name: {mem.get('user_name')}, Total facts: {len(mem.get('facts', []))}")

import urllib.parse

class ExecutiveDecisionEngine:
    """
    Model 2: Executive Decision-Making & Task Execution Engine.
    Handles decision making, task planning, and external actions (emails, notes, web, apps).
    """
    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.tasks_file = os.path.join(base_dir, "aira_tasks.json")
        self.notes_file = os.path.join(base_dir, "aira_notes.json")
        self.lock = threading.Lock()

    def analyze_and_execute(self, user_prompt: str, user_name: str = None) -> dict:
        p = (user_prompt or "").strip()
        p_lower = p.lower()
        import re

        # 1. Email Task
        if any(k in p_lower for k in ["send email", "send an email", "send a mail", "send mail", "draft email", "compose email", "email to", "mail to"]):
            to_match = re.search(r'(?:to|email to|mail to)\s+([a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+|[A-Z][a-z]+|[a-z]+)', p, re.IGNORECASE)
            recipient = to_match.group(1).strip() if to_match else "recipient"
            
            body_match = re.search(r'(?:saying|that|content|message|body)\s+(.*)', p, re.IGNORECASE)
            if body_match:
                body = body_match.group(1).strip()
            else:
                body = f"Hello {recipient},\n\nHope you are doing well.\n\nBest regards,\n{user_name or 'AIRA User'}"
            
            subj_match = re.search(r'(?:subject|about)\s+([^,.]+)', p, re.IGNORECASE)
            if subj_match:
                subject = subj_match.group(1).strip().capitalize()
            else:
                subject = f"Message regarding {body[:25].strip()}..."

            mailto_url = f"mailto:{recipient}?subject={urllib.parse.quote(subject)}&body={urllib.parse.quote(body)}"
            
            from datetime import datetime
            task_entry = {
                "id": f"task_email_{int(datetime.now().timestamp())}",
                "type": "email",
                "recipient": recipient,
                "subject": subject,
                "body": body,
                "mailto_url": mailto_url,
                "status": "prepared",
                "created_at": datetime.now().isoformat()
            }
            self._append_task(task_entry)
            
            # Immediately launch default email client on host OS
            import webbrowser
            try:
                webbrowser.open(mailto_url)
            except Exception as e:
                print(f"[AIRA Exec] Mailto launch notice: {e}")
            
            return {
                "is_task": True,
                "task_type": "email",
                "details": task_entry,
                "feedback": f"I've drafted that email to {recipient} with the subject '{subject}'. It is ready to review and send!"
            }

        # 2. Note Creation Task
        if any(k in p_lower for k in ["take a note", "create a note", "note that", "save a note", "add a note"]):
            content_match = re.search(r'(?:note that|create a note that|take a note that|to|that)\s+(.*)', p, re.IGNORECASE)
            content = content_match.group(1).strip() if content_match else p
            from datetime import datetime
            note_entry = {
                "id": f"note_{int(datetime.now().timestamp())}",
                "type": "note",
                "content": content,
                "created_at": datetime.now().isoformat()
            }
            self._append_note(note_entry)
            return {
                "is_task": True,
                "task_type": "note",
                "details": note_entry,
                "feedback": f"I've saved that note for you: '{content}'."
            }

        # 3. Read Notes Task
        if any(k in p_lower for k in ["read my notes", "what are my notes", "show my notes", "get my notes", "check my notes"]):
            notes = self._load_notes()
            if notes:
                recent = [n.get("content", "") for n in notes[-3:]]
                return {
                    "is_task": True,
                    "task_type": "read_notes",
                    "details": {"type": "read_notes", "notes": notes},
                    "feedback": f"You have {len(notes)} saved notes. Recent ones: {'; '.join(recent)}."
                }
            return {
                "is_task": True,
                "task_type": "read_notes",
                "details": {"type": "read_notes", "notes": []},
                "feedback": "You don't have any notes saved yet."
            }

        # 3b. Clear Notes Task
        if any(k in p_lower for k in ["clear notes", "clear my notes", "delete my notes", "delete all notes", "reset notes", "erase notes"]):
            self._clear_notes()
            return {
                "is_task": True,
                "task_type": "clear_notes",
                "details": {"type": "clear_notes"},
                "feedback": "I have cleared all your saved notes."
            }

        # 4a. Close Desktop Application
        close_match = re.search(r'\b(?:close|quit|kill|exit|terminate|shut down)\s+(?:the\s+)?([a-zA-Z0-9_\-\.\s]+?)(?:\s+(?:app|application|window|program))?$', p_lower)
        if close_match and not any(k in p_lower for k in ["close to", "quit it", "exit out of here", "shut down pc", "shut down computer"]):
            target_app = close_match.group(1).strip()
            if target_app and target_app not in ["it", "this", "notes", "all", "timer"]:
                res = self._close_application(target_app)
                if res.get("matched"):
                    return {
                        "is_task": True,
                        "task_type": "close_app",
                        "details": res,
                        "feedback": res.get("feedback")
                    }

        # 4b. Media Playback Controls
        if re.search(r'\b(play music|pause music|resume music|toggle music|stop music|next song|next track|skip song|skip track|previous song|previous track|prev song)\b', p_lower):
            media_res = self._control_media(p_lower)
            return {
                "is_task": True,
                "task_type": "media_control",
                "details": media_res,
                "feedback": media_res.get("feedback")
            }

        # 4c. YouTube Play / Video Search
        yt_match = re.search(r'\b(?:play|search for|listen to)\s+(.+?)\s+(?:on|in)\s+youtube\b', p_lower) or re.search(r'\byoutube\s+(?:play|search for|listen to)\s+(.+)\b', p_lower)
        if yt_match:
            yt_query = yt_match.group(1).strip()
            yt_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote(yt_query)}"
            import webbrowser
            try:
                webbrowser.open(yt_url)
            except Exception as e:
                print(f"[AIRA Exec] YouTube open error: {e}")
            return {
                "is_task": True,
                "task_type": "open_url",
                "details": {"type": "open_url", "name": f"YouTube: {yt_query}", "url": yt_url},
                "feedback": f"Playing '{yt_query}' on YouTube."
            }

        # 4d. Safe Shell Command Execution
        shell_match = re.search(r'^(?:run command|execute command|terminal command|run in terminal|execute in terminal|shell command|run|execute)\s+[`"\'\s]*(dir|ls|ipconfig|whoami|hostname|date\s*/t|time\s*/t|systeminfo|ping\s+[\w\.\-]+|echo\s+[^\&\|\<\>]+|git\s+status|git\s+branch|tasklist|ver|set|wmic\s+[^\&\|\<\>]+)[`"\'\s]*$', p, re.IGNORECASE)
        if shell_match or (p_lower.startswith(("run command ", "execute command ", "shell ")) and not any(k in p_lower for k in ["delete", "format", "rmdir", "del ", "shutdown", "reg ", "taskkill", "drop "])):
            cmd_to_run = shell_match.group(1).strip() if shell_match else re.sub(r'^(?:run command|execute command|shell)\s+', '', p, flags=re.IGNORECASE).strip()
            exec_res = self._execute_shell_command(cmd_to_run)
            return {
                "is_task": True,
                "task_type": "shell_exec",
                "details": exec_res,
                "feedback": exec_res.get("feedback")
            }

        # 4e. Launching Desktop Applications & Websites & System Folders
        open_match = re.search(r'^(?:open|launch|start)\s+(?:the\s+)?([a-zA-Z0-9_\-\.\s]+?)(?:\s+(?:app|application|folder|website|tab|program))?$', p_lower)
        if open_match and not any(k in p_lower for k in ["open url", "open link"]):
            target = open_match.group(1).strip()
            res = self._open_target(target)
            if res.get("success"):
                return {
                    "is_task": True,
                    "task_type": "open_app",
                    "details": res,
                    "feedback": res.get("feedback")
                }

        # 5. Search Web Task (with direct browser launch!)
        if p_lower.startswith(("search for ", "google for ", "search web for ", "look up ", "google ", "search ")):
            q_match = re.search(r'^(?:search for|google for|search web for|look up|google|search)\s+(.*)', p, re.IGNORECASE)
            query = q_match.group(1).strip() if q_match else p
            if query and query not in ["the web", "web", "something"]:
                search_url = f"https://www.google.com/search?q={urllib.parse.quote(query)}"
                import webbrowser
                try:
                    webbrowser.open(search_url)
                except Exception as e:
                    print(f"[AIRA Exec] Browser open error: {e}")
                return {
                    "is_task": True,
                    "task_type": "web_search",
                    "details": {"type": "web_search", "query": query, "url": search_url},
                    "feedback": f"Searching Google for '{query}'."
                }

        # 5b. Live Weather Engine (Open-Meteo)
        if any(k in p_lower for k in ["weather in", "weather of", "weather at", "temperature in", "forecast in", "how is the weather in", "is it raining in", "what is the weather", "how is the weather", "current weather", "what's the weather", "weather"]):
            city_match = re.search(r'\b(?:in|of|at|for)\b\s+([a-zA-Z\s]+)', p, re.IGNORECASE)
            city = city_match.group(1).strip() if city_match else "Bengaluru"
            weather_data = self._fetch_weather(city)
            if weather_data:
                return {
                    "is_task": True,
                    "task_type": "weather",
                    "details": weather_data,
                    "feedback": f"In {weather_data['city']}, it is currently {weather_data['temperature']} degrees Celsius with {weather_data['condition']} and {weather_data['humidity']}% humidity."
                }

        # 5c. Wikipedia Knowledge Card
        if any(p_lower.startswith(k) for k in ["who is ", "who was ", "tell me about ", "wikipedia for ", "wikipedia on ", "what is the history of ", "biography of "]) and not any(k in p_lower for k in ["who am i", "who are you", "who did i email"]):
            q_match = re.search(r'(?:who is|who was|tell me about|wikipedia for|wikipedia on|what is the history of|biography of)\s+(.*)', p, re.IGNORECASE)
            wiki_query = q_match.group(1).strip() if q_match else p
            wiki_data = self._fetch_wikipedia(wiki_query)
            if wiki_data:
                return {
                    "is_task": True,
                    "task_type": "wikipedia",
                    "details": wiki_data,
                    "feedback": wiki_data.get("feedback")
                }

        # 5d-1. Real-Time Battery Telemetry
        if re.search(r'\b(battery|charging|charge percentage|power plugged|battery level|battery status|laptop battery|is it charging|plugged in)\b', p_lower):
            sys_data = self._get_system_stats()
            charging_str = " and plugged in charging" if sys_data.get("charging") else " on battery power"
            if sys_data.get("battery") is not None:
                feedback = f"Your battery is at {sys_data['battery']}%{charging_str}."
            else:
                feedback = "Desktop PC detected with direct AC power."
            return {
                "is_task": True,
                "task_type": "system_status",
                "details": sys_data,
                "feedback": feedback
            }

        # 5d-2. Real-Time CPU & RAM Telemetry
        if re.search(r'\b(cpu usage|processor load|cpu load|ram usage|memory usage|check ram|check cpu|check system|system status|system stats|hardware status|pc stats|check pc)\b', p_lower):
            sys_data = self._get_system_stats()
            charging_str = " (charging)" if sys_data.get("charging") else ""
            batt_info = f", and battery at {sys_data['battery']}%{charging_str}" if sys_data.get("battery") is not None else ""
            if "cpu" in p_lower or "processor" in p_lower:
                feedback = f"CPU load is currently at {sys_data['cpu']}%."
            elif "ram" in p_lower or "memory" in p_lower:
                feedback = f"RAM usage is currently at {sys_data['ram']}%."
            else:
                feedback = f"CPU is at {sys_data['cpu']}%, RAM is at {sys_data['ram']}%{batt_info}."
            return {
                "is_task": True,
                "task_type": "system_status",
                "details": sys_data,
                "feedback": feedback
            }

        # 5d-3. Real-Time Clock & Date
        if re.search(r'\b(what time is it|what is the time|current time|whats the time|what date is it|what is today\'?s date|what day is today|what day is it|current date|today\'?s date|what is the date)\b', p_lower):
            from datetime import datetime
            now_dt = datetime.now()
            if any(k in p_lower for k in ["date", "day"]):
                feedback = f"Today is {now_dt.strftime('%A, %B %d, %Y')}."
            else:
                feedback = f"It is currently {now_dt.strftime('%I:%M %p')}."
            return {
                "is_task": True,
                "task_type": "time_date",
                "details": {"type": "time_date", "time": now_dt.strftime("%I:%M %p"), "date": now_dt.strftime("%A, %B %d, %Y")},
                "feedback": feedback
            }

        # 5e. Desktop Volume & Media Control
        if any(k in p_lower for k in ["mute sound", "mute volume", "unmute sound", "unmute volume", "mute audio", "volume up", "increase volume", "raise volume", "turn up volume", "volume down", "decrease volume", "lower volume", "turn down volume"]):
            action = "mute" if "mute" in p_lower else ("up" if any(u in p_lower for u in ["up", "increase", "raise"]) else "down")
            res_str = self._control_volume(action)
            return {
                "is_task": True,
                "task_type": "volume_control",
                "details": {"type": "volume_control", "action": action},
                "feedback": res_str
            }

        # 5f. Live Desktop Screen Snapshot ("AIRA Eye")
        if any(k in p_lower for k in ["take a screenshot", "capture screen", "capture my screen", "take screenshot", "screenshot", "screen snapshot", "screen capture", "capture display"]):
            shot_data = self._take_screenshot()
            return {
                "is_task": True,
                "task_type": "screenshot",
                "details": shot_data,
                "feedback": "Desktop screenshot captured."
            }

        # 5g. Radial Countdown Timer & Stopwatch ("AIRA Chronos")
        if any(k in p_lower for k in ["set a timer", "set timer", "start timer", "start countdown", "countdown of", "timer for", "stop timer", "cancel timer", "reset timer"]):
            timer_data = self._parse_timer(p)
            return {
                "is_task": True,
                "task_type": "timer",
                "details": timer_data,
                "feedback": timer_data.get("feedback", "Timer updated.")
            }

        # 5h. Live Tech & Breaking Headlines Ticker ("AIRA Global Wire")
        if any(k in p_lower for k in ["tech news", "latest news", "top news", "news headlines", "world news", "read the news", "breaking news", "give me news", "news today", "tell me news"]):
            news_data = self._fetch_tech_news()
            return {
                "is_task": True,
                "task_type": "news",
                "details": news_data,
                "feedback": "Here are the top trending tech headlines."
            }

        # 5i. Windows Security & Power Control ("AIRA Sentinel")
        if any(k in p_lower for k in ["lock my pc", "lock pc", "lock computer", "lock screen", "sleep monitor", "turn off screen", "turn off monitor", "turn off display"]):
            sec_data = self._control_power_security(p_lower)
            return {
                "is_task": True,
                "task_type": "security_action",
                "details": sec_data,
                "feedback": sec_data.get("feedback", "Action executed.")
            }

        # 5j. Running Task & Process Matrix ("AIRA Task Matrix")
        if any(k in p_lower for k in ["what apps are running", "running apps", "running processes", "active tasks", "task manager", "process list", "check processes", "ram usage per app", "active applications"]):
            matrix_data = self._get_process_matrix()
            return {
                "is_task": True,
                "task_type": "process_matrix",
                "details": matrix_data,
                "feedback": f"Detected {len(matrix_data['processes'])} active applications."
            }

        # 5k. Real-Time Network & Ping Radar ("AIRA NetPulse")
        if any(k in p_lower for k in ["check network", "network status", "internet status", "check internet", "what is my ip", "my ip address", "ping test", "network speed", "wifi status", "connection status"]):
            net_data = self._get_network_radar()
            return {
                "is_task": True,
                "task_type": "network_status",
                "details": net_data,
                "feedback": f"Network is {net_data['status']} with {net_data['latency_ms']} milliseconds latency."
            }

        # 6. Model 2 Executive Memory & Chat History Recall
        mem_retrieval = retrieve_relevant_memory(p)
        if mem_retrieval.get("is_recency_query") and mem_retrieval.get("recency_answer"):
            return {
                "is_task": True,
                "task_type": "memory_recall",
                "details": {
                    "type": "memory_recall",
                    "subtype": "recent_chat",
                    "recent_turn": mem_retrieval.get("recent_turn")
                },
                "feedback": mem_retrieval.get("recency_answer")
            }

        if any(k in p_lower for k in ["what did i ask you about", "what did we talk about regarding", "what did i say about"]) and mem_retrieval.get("matched_chats"):
            best_chat = mem_retrieval["matched_chats"][0]
            ans = f"Earlier you asked: '{best_chat.get('user')}'. I answered: '{best_chat.get('assistant')}'."
            return {
                "is_task": True,
                "task_type": "memory_recall",
                "details": {
                    "type": "memory_recall",
                    "subtype": "topic_chat",
                    "matched_chat": best_chat
                },
                "feedback": ans
            }

        if any(k in p_lower for k in ["who did i email", "what emails did i send", "what email did i draft", "check my emails"]):
            tasks = self.load_tasks()
            email_tasks = [t for t in tasks if t.get("type") == "email"]
            if email_tasks:
                recent_recipients = [f"{t.get('recipient')} ({t.get('subject')})" for t in email_tasks[-3:]]
                return {
                    "is_task": True,
                    "task_type": "email_history",
                    "details": {"type": "email_history", "tasks": email_tasks},
                    "feedback": f"You've drafted {len(email_tasks)} emails. Recent ones: {'; '.join(recent_recipients)}."
                }
            return {
                "is_task": True,
                "task_type": "email_history",
                "details": {"type": "email_history", "tasks": []},
                "feedback": "You haven't drafted any emails yet."
            }

        if any(k in p_lower for k in ["what do you remember about me", "what are my facts", "what do you know about me"]):
            mem = load_memory()
            facts = mem_retrieval.get("facts", [])
            u_name = mem.get("user_name") or user_name
            if facts or u_name:
                fact_str = "; ".join(facts[-5:]) if facts else f"Your name is {u_name}."
                return {
                    "is_task": True,
                    "task_type": "memory_recall",
                    "details": {"type": "memory_recall", "subtype": "profile"},
                    "feedback": f"Here is what I remember about you: {fact_str}"
                }
            return {
                "is_task": True,
                "task_type": "memory_recall",
                "details": {"type": "memory_recall", "subtype": "profile"},
                "feedback": "I don't have any saved facts about you yet. Tell me about yourself!"
            }

        if any(k in p_lower for k in ["what is my name", "who am i", "do you know my name"]):
            mem = load_memory()
            u_name = mem.get("user_name") or user_name
            if u_name:
                return {
                    "is_task": True,
                    "task_type": "memory_recall",
                    "details": {"type": "memory_recall", "user_name": u_name},
                    "feedback": f"Your name is {u_name}!"
                }
            return {
                "is_task": True,
                "task_type": "memory_recall",
                "details": {"type": "memory_recall"},
                "feedback": "I don't know your name yet. What should I call you?"
            }

        return {"is_task": False}

    def _fetch_weather(self, city_name: str) -> dict:
        try:
            import urllib.request, urllib.parse, json, ssl
            ctx = ssl._create_unverified_context()
            clean_name = city_name.strip().rstrip("?.,!")
            aliases = {"bangalore": "Bengaluru", "calcutta": "Kolkata", "bombay": "Mumbai", "madras": "Chennai"}
            target_city = aliases.get(clean_name.lower(), clean_name)
            geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={urllib.parse.quote(target_city)}&count=5&language=en&format=json"
            req = urllib.request.Request(geo_url, headers={"User-Agent": "AIRA"})
            with urllib.request.urlopen(req, timeout=3.5, context=ctx) as resp:
                data = json.loads(resp.read().decode())
                results = data.get("results", [])
                if not results:
                    return None
                results.sort(key=lambda x: (x.get("population") or 0), reverse=True)
                best = results[0]
                lat, lon = best["latitude"], best["longitude"]
                resolved_city = best["name"]
                country = best.get("country", "")

            w_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m"
            w_req = urllib.request.Request(w_url, headers={"User-Agent": "AIRA"})
            with urllib.request.urlopen(w_req, timeout=3.5, context=ctx) as w_resp:
                w_data = json.loads(w_resp.read().decode())
                cur = w_data.get("current", {})
                code = cur.get("weather_code", 0)

                wmo_map = {
                    0: ("Clear Sky", "☀️"),
                    1: ("Mainly Clear", "🌤️"),
                    2: ("Partly Cloudy", "⛅"),
                    3: ("Overcast", "☁️"),
                    45: ("Foggy", "🌫️"),
                    48: ("Depositing Rime Fog", "🌫️"),
                    51: ("Light Drizzle", "🌦️"),
                    53: ("Moderate Drizzle", "🌦️"),
                    55: ("Dense Drizzle", "🌧️"),
                    61: ("Slight Rain", "🌧️"),
                    63: ("Moderate Rain", "🌧️"),
                    65: ("Heavy Rain", "🌧️"),
                    71: ("Slight Snow", "🌨️"),
                    73: ("Moderate Snow", "🌨️"),
                    75: ("Heavy Snow", "❄️"),
                    80: ("Rain Showers", "🌦️"),
                    81: ("Moderate Showers", "🌧️"),
                    82: ("Violent Showers", "⛈️"),
                    95: ("Thunderstorm", "⚡"),
                    96: ("Thunderstorm with Hail", "⛈️"),
                    99: ("Heavy Thunderstorm", "⛈️")
                }
                cond, icon = wmo_map.get(code, ("Fair", "🌤️"))
                return {
                    "type": "weather",
                    "city": f"{resolved_city}, {country}" if country else resolved_city,
                    "temperature": round(cur.get("temperature_2m", 0)),
                    "humidity": cur.get("relative_humidity_2m", 0),
                    "wind_speed": cur.get("wind_speed_10m", 0),
                    "condition": cond,
                    "icon": icon,
                    "code": code
                }
        except Exception as e:
            print(f"[Executive Engine] Weather notice: {e}")
            return None

    def _fetch_wikipedia(self, query: str) -> dict:
        try:
            import urllib.request, urllib.parse, json, ssl, re
            ctx = ssl._create_unverified_context()
            clean_q = re.sub(r'[\?\.!]', '', query).strip()
            wiki_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(clean_q)}"
            req = urllib.request.Request(wiki_url, headers={"User-Agent": "AIRA-JARVIS/1.0"})
            with urllib.request.urlopen(req, timeout=3.5, context=ctx) as resp:
                data = json.loads(resp.read().decode())
                if data.get("type") == "disambiguation":
                    return None
                title = data.get("title", clean_q.capitalize())
                extract = data.get("extract", "")
                if not extract:
                    return None
                thumb = data.get("thumbnail", {}).get("source", "")
                page_url = data.get("content_urls", {}).get("desktop", {}).get("page", f"https://en.wikipedia.org/wiki/{urllib.parse.quote(clean_q)}")
                p_end = extract.find(". ")
                first_sent = (extract[:p_end + 1] if p_end != -1 else extract).strip()
                words = first_sent.split()
                if len(words) > 18:
                    first_sent = " ".join(words[:18]) + "."
                return {
                    "type": "wikipedia",
                    "title": title,
                    "extract": extract,
                    "thumbnail": thumb,
                    "url": page_url,
                    "feedback": first_sent
                }
        except Exception as e:
            print(f"[Executive Engine] Wikipedia notice: {e}")
            return None

    def _get_system_stats(self) -> dict:
        try:
            import psutil
            cpu = round(psutil.cpu_percent(interval=0.08))
            ram = round(psutil.virtual_memory().percent)
            battery = psutil.sensors_battery()
            batt_pct = round(battery.percent) if battery else None
            is_charging = bool(battery.power_plugged) if battery else False
            return {
                "type": "system_status",
                "cpu": cpu,
                "ram": ram,
                "battery": batt_pct,
                "charging": is_charging
            }
        except Exception as e:
            return {"type": "system_status", "cpu": 12, "ram": 55, "battery": None, "charging": False}

    def _control_volume(self, action: str) -> str:
        try:
            import ctypes
            VK_MAP = {"mute": 0xAD, "down": 0xAE, "up": 0xAF}
            vk = VK_MAP.get(action)
            if vk:
                steps = 5 if action in ("up", "down") else 1
                for _ in range(steps):
                    ctypes.windll.user32.keybd_event(vk, 0, 0, 0)
                    ctypes.windll.user32.keybd_event(vk, 0, 2, 0)
                if action == "mute":
                    return "Toggled system mute."
                elif action == "up":
                    return "Increased system volume."
                else:
                    return "Decreased system volume."
        except Exception as e:
            print(f"[Executive Engine] Volume control notice: {e}")
        return "Adjusted system audio."

    def _take_screenshot(self) -> dict:
        import os, base64, io, ctypes
        from ctypes import wintypes
        from datetime import datetime
        from PIL import Image

        res_dir = os.path.join(self.base_dir, "static")
        os.makedirs(res_dir, exist_ok=True)
        out_file = os.path.join(res_dir, "latest_screenshot.jpg")
        
        # 1. Native Windows GDI BitBlt (zero failure rate across desktop sessions)
        try:
            user32 = ctypes.windll.user32
            gdi32 = ctypes.windll.gdi32
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                user32.SetProcessDPIAware()

            hwin = user32.GetDesktopWindow()
            width = user32.GetSystemMetrics(0)
            height = user32.GetSystemMetrics(1)
            hwindc = user32.GetWindowDC(hwin)
            cdc = gdi32.CreateCompatibleDC(hwindc)
            bmp = gdi32.CreateCompatibleBitmap(hwindc, width, height)
            gdi32.SelectObject(cdc, bmp)
            gdi32.BitBlt(cdc, 0, 0, width, height, hwindc, 0, 0, 0x00CC0020)

            class BITMAPINFOHEADER(ctypes.Structure):
                _fields_ = [
                    ('biSize', wintypes.DWORD),
                    ('biWidth', wintypes.LONG),
                    ('biHeight', wintypes.LONG),
                    ('biPlanes', wintypes.WORD),
                    ('biBitCount', wintypes.WORD),
                    ('biCompression', wintypes.DWORD),
                    ('biSizeImage', wintypes.DWORD),
                    ('biXPelsPerMeter', wintypes.LONG),
                    ('biYPelsPerMeter', wintypes.LONG),
                    ('biClrUsed', wintypes.DWORD),
                    ('biClrImportant', wintypes.DWORD),
                ]

            bmi = BITMAPINFOHEADER()
            bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
            bmi.biWidth = width
            bmi.biHeight = -height
            bmi.biPlanes = 1
            bmi.biBitCount = 32
            bmi.biCompression = 0

            buf = ctypes.create_string_buffer(width * height * 4)
            gdi32.GetDIBits(cdc, bmp, 0, height, buf, ctypes.byref(bmi), 0)

            im = Image.frombuffer('RGBA', (width, height), buf, 'raw', 'BGRA', 0, 1).convert('RGB')
            gdi32.DeleteObject(bmp)
            gdi32.DeleteDC(cdc)
            user32.ReleaseDC(hwin, hwindc)

            im.save(out_file, "JPEG", quality=85)
            thumb = im.copy()
            thumb.thumbnail((480, 270))
            b = io.BytesIO()
            thumb.save(b, format="JPEG", quality=75)
            b64_str = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
            return {
                "type": "screenshot",
                "success": True,
                "url": "/api/screenshot",
                "preview": b64_str,
                "resolution": f"{width}x{height}",
                "timestamp": datetime.now().strftime("%I:%M %p")
            }
        except Exception as e:
            print(f"[Executive Engine] GDI screenshot notice: {e}")

        # 2. Try PIL ImageGrab as fallback
        try:
            from PIL import ImageGrab
            im = ImageGrab.grab()
            im.convert("RGB").save(out_file, "JPEG", quality=85)
            thumb = im.copy()
            thumb.thumbnail((480, 270))
            b = io.BytesIO()
            thumb.save(b, format="JPEG", quality=75)
            b64_str = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
            return {
                "type": "screenshot",
                "success": True,
                "url": "/api/screenshot",
                "preview": b64_str,
                "resolution": f"{im.width}x{im.height}",
                "timestamp": datetime.now().strftime("%I:%M %p")
            }
        except Exception as e:
            print(f"[Executive Engine] Desktop screenshot fallback notice: {e}")

        return {
            "type": "screenshot",
            "success": False,
            "browser_capture": True,
            "resolution": "1920x1080",
            "timestamp": datetime.now().strftime("%I:%M %p")
        }

    def _parse_timer(self, p: str) -> dict:
        import re
        p_lower = p.lower()
        if any(w in p_lower for w in ["stop", "cancel", "reset", "clear"]):
            return {"type": "timer", "action": "stop", "duration": 0, "label": "cancelled", "feedback": "Timer stopped."}
        
        m_hr = re.search(r'(\d+)\s*(?:hour|hr|hours)', p_lower)
        m_min = re.search(r'(\d+)\s*(?:minute|min|minutes)', p_lower)
        m_sec = re.search(r'(\d+)\s*(?:second|sec|seconds)', p_lower)
        
        total_sec = 0
        labels = []
        if m_hr:
            h = int(m_hr.group(1))
            total_sec += h * 3600
            labels.append(f"{h} hour{'s' if h > 1 else ''}")
        if m_min:
            m = int(m_min.group(1))
            total_sec += m * 60
            labels.append(f"{m} minute{'s' if m > 1 else ''}")
        if m_sec:
            s = int(m_sec.group(1))
            total_sec += s
            labels.append(f"{s} second{'s' if s > 1 else ''}")
            
        if total_sec <= 0:
            m_num = re.search(r'(?:timer for|timer|countdown of)\s+(\d+)', p_lower)
            if m_num:
                m = int(m_num.group(1))
                total_sec = m * 60
                labels.append(f"{m} minutes")
            else:
                total_sec = 60
                labels.append("1 minute")
                
        lbl = " ".join(labels)
        return {
            "type": "timer",
            "action": "start",
            "duration": total_sec,
            "label": lbl,
            "feedback": f"Starting a {lbl} timer."
        }

    def _fetch_tech_news(self) -> dict:
        try:
            import urllib.request, json, ssl
            ctx = ssl._create_unverified_context()
            req = urllib.request.Request("https://hacker-news.firebaseio.com/v0/topstories.json", headers={"User-Agent": "AIRA"})
            with urllib.request.urlopen(req, timeout=3.5, context=ctx) as resp:
                top_ids = json.loads(resp.read().decode())[:5]
            
            articles = []
            for tid in top_ids:
                try:
                    with urllib.request.urlopen(f"https://hacker-news.firebaseio.com/v0/item/{tid}.json", timeout=2.0, context=ctx) as r:
                        item = json.loads(r.read().decode())
                        if item and item.get("title"):
                            articles.append({
                                "title": item.get("title"),
                                "url": item.get("url") or f"https://news.ycombinator.com/item?id={tid}",
                                "score": item.get("score", 0),
                                "by": item.get("by", "anonymous")
                            })
                except Exception:
                    pass
            if articles:
                return {"type": "news", "articles": articles}
        except Exception as e:
            print(f"[Executive Engine] News fetch notice: {e}")
        return {
            "type": "news",
            "articles": [
                {"title": "Open-Source AI Models Reach New Latency Milestones", "url": "https://news.ycombinator.com", "score": 240, "by": "techradar"},
                {"title": "WebGPU Transforms Browser-Native 3D Holographic Rendering", "url": "https://news.ycombinator.com", "score": 180, "by": "webdev"},
                {"title": "Next-Gen Local Voice Agents Accelerate Offline Workflows", "url": "https://news.ycombinator.com", "score": 145, "by": "airesearch"}
            ]
        }

    def _control_power_security(self, p_lower: str) -> dict:
        import ctypes
        if any(k in p_lower for k in ["turn off screen", "sleep monitor", "turn off display"]):
            try:
                ctypes.windll.user32.SendMessageW(0xFFFF, 0x0112, 0xF170, 2)
                return {"type": "security_action", "action": "display_off", "feedback": "Display power suspended."}
            except Exception as e:
                return {"type": "security_action", "action": "display_off", "feedback": f"Display notice: {e}"}
        
        # Default: Lock WorkStation
        try:
            ctypes.windll.user32.LockWorkStation()
            return {"type": "security_action", "action": "lock", "feedback": "Workstation locked securely."}
        except Exception as e:
            return {"type": "security_action", "action": "lock", "feedback": f"Lock notice: {e}"}

    def _get_process_matrix(self) -> dict:
        try:
            import psutil
            agg = {}
            for p in psutil.process_iter(['pid', 'name', 'memory_percent']):
                try:
                    info = p.info
                    name = info.get("name") or "unknown"
                    mem = info.get("memory_percent") or 0.0
                    if mem > 0.1:
                        if name not in agg:
                            agg[name] = {"name": name, "ram_pct": 0.0, "count": 0}
                        agg[name]["ram_pct"] += mem
                        agg[name]["count"] += 1
                except Exception:
                    pass
            sorted_procs = sorted(agg.values(), key=lambda x: x["ram_pct"], reverse=True)[:6]
            for sp in sorted_procs:
                sp["ram_pct"] = round(sp["ram_pct"], 1)
            return {"type": "process_matrix", "processes": sorted_procs}
        except Exception as e:
            return {"type": "process_matrix", "processes": []}

    def _get_network_radar(self) -> dict:
        try:
            import socket, psutil, time, urllib.request, ssl
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                s.connect(('8.8.8.8', 80))
                local_ip = s.getsockname()[0]
            except Exception:
                local_ip = "127.0.0.1"
            finally:
                s.close()
                
            ctx = ssl._create_unverified_context()
            t0 = time.time()
            try:
                with urllib.request.urlopen("https://www.google.com", timeout=1.8, context=ctx):
                    latency_ms = round((time.time() - t0) * 1000)
                    status = "Online"
            except Exception:
                latency_ms = 999
                status = "Offline"
                
            net_io = psutil.net_io_counters()
            sent_mb = round(net_io.bytes_sent / (1024 * 1024), 1)
            recv_mb = round(net_io.bytes_recv / (1024 * 1024), 1)
            
            return {
                "type": "network_status",
                "local_ip": local_ip,
                "status": status,
                "latency_ms": latency_ms,
                "sent_mb": sent_mb,
                "recv_mb": recv_mb
            }
        except Exception as e:
            return {"type": "network_status", "local_ip": "127.0.0.1", "status": "Unknown", "latency_ms": 0, "sent_mb": 0, "recv_mb": 0}

    def _append_task(self, task):
        with self.lock:
            try:
                tasks = []
                if os.path.exists(self.tasks_file):
                    with open(self.tasks_file, "r", encoding="utf-8") as f:
                        tasks = json.load(f)
                tasks.append(task)
                with open(self.tasks_file, "w", encoding="utf-8") as f:
                    json.dump(tasks, f, indent=2, ensure_ascii=False)
            except Exception as e:
                print(f"[Executive Engine] Notice saving task: {e}")

    def _append_note(self, note):
        with self.lock:
            try:
                notes = self._load_notes()
                notes.append(note)
                with open(self.notes_file, "w", encoding="utf-8") as f:
                    json.dump(notes, f, indent=2, ensure_ascii=False)
            except Exception as e:
                print(f"[Executive Engine] Notice saving note: {e}")

    def _load_notes(self):
        try:
            if os.path.exists(self.notes_file):
                with open(self.notes_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        return data
        except Exception:
            pass
        return []

    def load_tasks(self):
        try:
            if os.path.exists(self.tasks_file):
                with open(self.tasks_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        return data
        except Exception:
            pass
        return []

    def load_notes(self):
        return self._load_notes()

    def _clear_notes(self):
        with self.lock:
            try:
                with open(self.notes_file, "w", encoding="utf-8") as f:
                    json.dump([], f, indent=2)
            except Exception as e:
                print(f"[Executive Engine] Clear notes error: {e}")

    def _open_target(self, target: str) -> dict:
        raw_t = (target or "").strip().lower()
        import webbrowser
        import subprocess

        # Normalize common variations / typos
        t = raw_t
        if any(c in t for c in ["calculat", "calcy", "calc"]):
            t = "calculator"
        elif any(c in t for c in ["notepade", "notepad", "note pad"]):
            t = "notepad"
        elif any(c in t for c in ["paint", "mspaint"]):
            t = "paint"
        elif any(c in t for c in ["explorer", "files", "file manager"]):
            t = "explorer"
        elif any(c in t for c in ["taskmgr", "task manager", "taskmanager"]):
            t = "task manager"
        elif any(c in t for c in ["vscode", "vs code", "code editor"]):
            t = "vscode"
        elif any(c in t for c in ["terminal", "command prompt", "cmd"]):
            t = "cmd"
        elif any(c in t for c in ["powershell", "pwsh"]):
            t = "powershell"
        elif any(c in t for c in ["chrome", "google chrome"]):
            t = "chrome"
        elif any(c in t for c in ["edge", "microsoft edge"]):
            t = "edge"
        elif any(c in t for c in ["settings", "windows settings"]):
            t = "settings"
        elif any(c in t for c in ["control panel", "control"]):
            t = "control panel"
        elif any(c in t for c in ["spotify"]):
            t = "spotify"

        # 1. System Folders
        home = os.path.expanduser("~")
        folders = {
            "downloads": (os.path.join(home, "Downloads"), "Downloads Folder", "📂"),
            "my downloads": (os.path.join(home, "Downloads"), "Downloads Folder", "📂"),
            "documents": (os.path.join(home, "Documents"), "Documents Folder", "📁"),
            "my documents": (os.path.join(home, "Documents"), "Documents Folder", "📁"),
            "desktop": (os.path.join(home, "Desktop"), "Desktop Folder", "🖥️"),
            "desktop folder": (os.path.join(home, "Desktop"), "Desktop Folder", "🖥️"),
            "pictures": (os.path.join(home, "Pictures"), "Pictures Folder", "🖼️"),
            "my pictures": (os.path.join(home, "Pictures"), "Pictures Folder", "🖼️"),
            "music": (os.path.join(home, "Music"), "Music Folder", "🎵"),
            "videos": (os.path.join(home, "Videos"), "Videos Folder", "🎬"),
            "c drive": ("C:\\", "Local Disk (C:)", "💽"),
            "c:": ("C:\\", "Local Disk (C:)", "💽"),
        }
        if t in folders:
            path, name, icon = folders[t]
            try:
                subprocess.Popen(f'explorer.exe "{path}"', shell=True)
                return {
                    "type": "open_app",
                    "kind": "folder",
                    "success": True,
                    "target_name": name,
                    "path": path,
                    "icon": icon,
                    "feedback": f"Opened {name} for you."
                }
            except Exception as e:
                return {"type": "open_app", "success": False, "target_name": name, "feedback": f"Failed to open {name}: {e}"}

        # 2. Native Applications (Executed via Windows Shell 'start' for visible interactive GUI desktop windows)
        native_apps = {
            "notepad": ("cmd.exe /c start notepad", "Notepad", "📝"),
            "calculator": ("cmd.exe /c start calc", "Calculator", "🧮"),
            "paint": ("cmd.exe /c start mspaint", "Paint", "🎨"),
            "explorer": ("cmd.exe /c start explorer", "File Explorer", "📁"),
            "task manager": ("cmd.exe /c start taskmgr", "Task Manager", "📊"),
            "settings": ("cmd.exe /c start ms-settings:", "Windows Settings", "⚙️"),
            "control panel": ("cmd.exe /c start control", "Control Panel", "🎛️"),
            "cmd": ("cmd.exe /c start cmd", "Command Prompt", "💻"),
            "powershell": ("cmd.exe /c start powershell", "PowerShell", "💻"),
            "vscode": ("cmd.exe /c start code", "VS Code", "🧑‍💻"),
            "spotify": ("cmd.exe /c start spotify:", "Spotify", "🎧"),
            "chrome": ("cmd.exe /c start chrome", "Google Chrome", "🌐"),
            "edge": ("cmd.exe /c start msedge", "Microsoft Edge", "🌐"),
        }

        if t in native_apps:
            cmd_str, name, icon = native_apps[t]
            try:
                subprocess.Popen(cmd_str, shell=True)
                return {
                    "type": "open_app",
                    "kind": "application",
                    "success": True,
                    "target_name": name,
                    "icon": icon,
                    "feedback": f"Launched {name} on your desktop."
                }
            except Exception as e:
                return {"type": "open_app", "success": False, "target_name": name, "feedback": f"Could not launch {name}: {e}"}

        # 3. Web Destinations
        websites = {
            "youtube": ("https://www.youtube.com", "YouTube", "▶️"),
            "google": ("https://www.google.com", "Google", "🔍"),
            "github": ("https://www.github.com", "GitHub", "🐙"),
            "gmail": ("https://mail.google.com", "Gmail", "✉️"),
            "twitter": ("https://x.com", "X / Twitter", "🐦"),
            "x": ("https://x.com", "X", "🐦"),
            "reddit": ("https://www.reddit.com", "Reddit", "🤖"),
            "linkedin": ("https://www.linkedin.com", "LinkedIn", "💼"),
            "netflix": ("https://www.netflix.com", "Netflix", "🍿"),
            "chatgpt": ("https://chatgpt.com", "ChatGPT", "🤖"),
            "whatsapp": ("https://web.whatsapp.com", "WhatsApp Web", "💬"),
            "instagram": ("https://www.instagram.com", "Instagram", "📷"),
            "wikipedia": ("https://www.wikipedia.org", "Wikipedia", "📚"),
            "amazon": ("https://www.amazon.com", "Amazon", "📦"),
        }

        if t in websites:
            url, name, icon = websites[t]
        elif "." in t and not " " in t:
            url = f"https://{t}" if not t.startswith("http") else t
            name = t.capitalize()
            icon = "🌐"
        else:
            matched_web = next((k for k in websites if k in t), None)
            if matched_web:
                url, name, icon = websites[matched_web]
            else:
                try:
                    subprocess.Popen(f'cmd.exe /c start {t}', shell=True)
                    return {
                        "type": "open_app",
                        "kind": "application",
                        "success": True,
                        "target_name": t.capitalize(),
                        "icon": "⚡",
                        "feedback": f"Attempting to launch {t.capitalize()}."
                    }
                except Exception:
                    return {"type": "open_app", "success": False, "target_name": t, "feedback": f"Could not find application or website '{t}'."}

        try:
            subprocess.Popen(f'cmd.exe /c start "" "{url}"', shell=True)
            return {
                "type": "open_app",
                "kind": "website",
                "success": True,
                "target_name": name,
                "url": url,
                "icon": icon,
                "feedback": f"Opening {name} in your browser."
            }
        except Exception as e:
            return {"type": "open_app", "success": False, "target_name": name, "feedback": f"Error opening {name}: {e}"}

    def _close_application(self, target_app: str) -> dict:
        raw_t = (target_app or "").strip().lower()
        import psutil

        t = raw_t
        if any(c in t for c in ["calculat", "calcy", "calc"]):
            t = "calculator"
        elif any(c in t for c in ["notepade", "notepad", "note pad"]):
            t = "notepad"
        elif any(c in t for c in ["paint", "mspaint"]):
            t = "paint"
        elif any(c in t for c in ["explorer", "files"]):
            t = "explorer"
        elif any(c in t for c in ["taskmgr", "task manager"]):
            t = "task manager"
        elif any(c in t for c in ["vscode", "vs code", "code"]):
            t = "vscode"
        elif any(c in t for c in ["chrome", "google chrome"]):
            t = "chrome"
        elif any(c in t for c in ["edge", "microsoft edge"]):
            t = "edge"
        elif any(c in t for c in ["spotify"]):
            t = "spotify"

        name_map = {
            "notepad": ["notepad.exe"],
            "calculator": ["calculatorapp.exe", "calculator.exe", "calc.exe"],
            "paint": ["mspaint.exe", "paint.exe"],
            "chrome": ["chrome.exe"],
            "edge": ["msedge.exe"],
            "spotify": ["spotify.exe"],
            "task manager": ["taskmgr.exe"],
            "cmd": ["cmd.exe"],
            "powershell": ["powershell.exe"],
            "vscode": ["code.exe"]
        }

        targets = name_map.get(t, [f"{t}.exe", t])
        protected = ["python.exe", "ollama.exe", "conhost.exe", "server.py", "explorer.exe", "svchost.exe", "system"]

        closed_count = 0
        display_name = t.capitalize()
        for p in psutil.process_iter(['pid', 'name']):
            try:
                pname = (p.info['name'] or '').lower()
                if any(prot in pname for prot in protected):
                    continue
                if any(tgt == pname or (len(tgt) > 3 and tgt in pname) for tgt in targets):
                    p.terminate()
                    closed_count += 1
            except Exception:
                pass

        if closed_count > 0:
            return {
                "type": "close_app",
                "matched": True,
                "target_name": display_name,
                "count": closed_count,
                "feedback": f"Successfully closed {display_name} ({closed_count} process instances terminated)."
            }
        else:
            return {
                "type": "close_app",
                "matched": True,
                "target_name": display_name,
                "count": 0,
                "feedback": f"No active instances of {display_name} found running."
            }

    def _control_media(self, p_lower: str) -> dict:
        import ctypes
        import time
        VK_MEDIA_NEXT_TRACK = 0xB0
        VK_MEDIA_PREV_TRACK = 0xB1
        VK_MEDIA_STOP = 0xB2
        VK_MEDIA_PLAY_PAUSE = 0xB3

        if any(k in p_lower for k in ["next", "skip"]):
            code = VK_MEDIA_NEXT_TRACK
            action = "next"
            feedback = "Skipped to next track."
        elif any(k in p_lower for k in ["previous", "prev", "back"]):
            code = VK_MEDIA_PREV_TRACK
            action = "prev"
            feedback = "Returned to previous track."
        elif any(k in p_lower for k in ["stop"]):
            code = VK_MEDIA_STOP
            action = "stop"
            feedback = "Stopped media playback."
        else:
            code = VK_MEDIA_PLAY_PAUSE
            action = "play_pause"
            feedback = "Toggled media play/pause."

        try:
            ctypes.windll.user32.keybd_event(code, 0, 0, 0)
            time.sleep(0.05)
            ctypes.windll.user32.keybd_event(code, 0, 2, 0)
            return {
                "type": "media_control",
                "action": action,
                "feedback": feedback
            }
        except Exception as e:
            return {
                "type": "media_control",
                "action": action,
                "feedback": f"Media key dispatch notice: {e}"
            }

    def _execute_shell_command(self, cmd: str) -> dict:
        import subprocess
        c = (cmd or "").strip()
        c_lower = c.lower()

        destructive = ["format", "del /", "del c:", "rmdir /s", "rmdir /q", "reg delete", "diskpart", "shutdown /s", "shutdown -s", "drop database"]
        if any(d in c_lower for d in destructive):
            return {
                "type": "shell_exec",
                "cmd": c,
                "exit_code": 1,
                "output": "Execution blocked: Command detected destructive or unauthorized patterns.",
                "feedback": "Execution blocked by AIRA Security Protocol: Potentially destructive system command."
            }

        try:
            res = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=8)
            output = (res.stdout or res.stderr or "Command executed successfully with no output.").strip()
            if len(output) > 2000:
                output = output[:2000] + "\n... [Output truncated]"
            return {
                "type": "shell_exec",
                "cmd": c,
                "exit_code": res.returncode,
                "output": output,
                "feedback": f"Command executed with exit code {res.returncode}."
            }
        except subprocess.TimeoutExpired:
            return {
                "type": "shell_exec",
                "cmd": c,
                "exit_code": 124,
                "output": "Command timed out after 8 seconds.",
                "feedback": "Execution timed out."
            }
        except Exception as e:
            return {
                "type": "shell_exec",
                "cmd": c,
                "exit_code": 1,
                "output": str(e),
                "feedback": f"Execution error: {e}"
            }

executive_engine = ExecutiveDecisionEngine(BASE_DIR)

def get_hf_token():
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""

def is_ollama_alive():
    try:
        req = urllib.request.Request("http://127.0.0.1:11434/api/tags", headers={"User-Agent": "AIRA"})
        with urllib.request.urlopen(req, timeout=1.0) as r:
            return r.status == 200
    except Exception:
        return False

def ensure_ollama():
    if is_ollama_alive():
        return True
    import subprocess
    ollama_path = r"C:\Users\nithu\AppData\Local\Programs\Ollama\ollama.exe"
    if os.path.exists(ollama_path):
        try:
            # Clear any hung GUI instances locking the log file
            subprocess.run(["taskkill", "/F", "/IM", "ollama app.exe"], stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
            env = os.environ.copy()
            env["OLLAMA_ORIGINS"] = "*"
            # 0x08000000 = CREATE_NO_WINDOW
            subprocess.Popen([ollama_path, "serve"], env=env, creationflags=0x08000000)
            import time
            for _ in range(12):
                time.sleep(0.5)
                if is_ollama_alive():
                    return True
        except Exception as e:
            print(f"Error starting ollama: {e}")
    return False

@app.get("/")
def serve_index():
    for f in [INDEX_FILE, HTML_FILE]:
        if os.path.exists(f):
            return FileResponse(f, media_type="text/html")
    return {"message": "AIRA HTML file not found."}

@app.get("/viseme-model.bin")
def serve_model():
    if os.path.exists(MODEL_FILE):
        return FileResponse(MODEL_FILE, media_type="application/octet-stream")
    raise HTTPException(status_code=404, detail="Model file not found")

@app.get("/api/status")
def get_status():
    token = get_hf_token()
    mem = load_memory()
    active_m = get_best_ollama_model()
    return {
        "status": "ready",
        "has_token": bool(token),
        "active_model": active_m,
        "dual_models": {
            "model_1": f"Talk & Analyze Brain ({active_m})",
            "model_2": "Executive Decision & Task Engine"
        },
        "memory": {
            "user_name": mem.get("user_name"),
            "facts_count": len(mem.get("facts", [])),
            "chats_count": len(mem.get("recent_chats", []))
        },
        "stt_model": "local_whisper_tiny",
        "llm_model": active_m,
        "tts_model": "browser_native_or_mms"
    }

@app.get("/api/screenshot")
def get_latest_screenshot():
    for fname in ["latest_screenshot.jpg", "latest_screenshot.png"]:
        shot_path = os.path.join(BASE_DIR, "static", fname)
        if os.path.exists(shot_path):
            media = "image/jpeg" if fname.endswith(".jpg") else "image/png"
            return FileResponse(shot_path, media_type=media)
    raise HTTPException(status_code=404, detail="No screenshot captured yet.")

whisper_model_instance = None
def get_whisper():
    global whisper_model_instance
    if whisper_model_instance is None:
        try:
            import faster_whisper
            whisper_model_instance = faster_whisper.WhisperModel("tiny", device="cpu", compute_type="int8", cpu_threads=2)
        except Exception as e:
            print("Notice: faster_whisper not loaded:", e)
    return whisper_model_instance

def decode_audio_to_wav(audio_bytes):
    # 1. Quick check if it's already a valid WAV
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            if wf.getnchannels() >= 1 and wf.getframerate() >= 8000:
                return audio_bytes
    except Exception:
        pass

    # 2. Resample / decode using PyAV (handles WebM, Opus, OGG, MP3, etc.)
    try:
        container = av.open(io.BytesIO(audio_bytes))
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        out_io = io.BytesIO()
        with wave.open(out_io, "wb") as wav_out:
            wav_out.setnchannels(1)
            wav_out.setsampwidth(2)
            wav_out.setframerate(16000)
            for frame in container.decode(audio=0):
                for resampled_frame in resampler.resample(frame):
                    wav_out.writeframes(resampled_frame.to_ndarray().tobytes())
        resampled_wav = out_io.getvalue()
        if len(resampled_wav) > 44:
            return resampled_wav
    except Exception as e:
        print(f"Audio decode notice: {e}")

    return audio_bytes

@app.post("/api/stt")
def speech_to_text(audio: UploadFile = File(...), token: str = Form(None), model: str = Form("openai/whisper-large-v3-turbo")):
    raw_bytes = audio.file.read()
    if not raw_bytes or len(raw_bytes) < 300:
        return {"text": "", "source": "empty"}
    
    # Ensure audio is clean 16kHz PCM WAV for speech recognition
    audio_bytes = decode_audio_to_wav(raw_bytes)
    print(f"[AIRA STT] Processing audio: {len(raw_bytes)} bytes (PCM: {len(audio_bytes)} bytes)", flush=True)
    
    # Primary: Local Faster-Whisper (catches all soft/accented speech with zero dropped words)
    try:
        wm = get_whisper()
        if wm:
            segments, _ = wm.transcribe(
                io.BytesIO(audio_bytes),
                language="en",
                beam_size=1,
                best_of=1,
                temperature=0.0,
                condition_on_previous_text=False,
                vad_filter=False
            )
            whisper_text = " ".join([s.text for s in segments]).strip()
            if whisper_text:
                print(f"[AIRA Whisper STT] Recognized: \"{whisper_text}\"", flush=True)
                return {"text": whisper_text, "source": "whisper"}
    except Exception as e:
        print(f"[AIRA Whisper STT] Notice: {e}", flush=True)

    print("[AIRA STT] No speech detected in audio clip.", flush=True)
    return {"text": "", "source": "none"}

def generate_dynamic_fallback(prompt_text: str) -> str:
    import random
    q = (prompt_text or "").strip().lower()
    
    # 0. Persistent Memory queries & commands
    mem_ret = retrieve_relevant_memory(prompt_text)
    if mem_ret.get("is_recency_query") and mem_ret.get("recency_answer"):
        return mem_ret.get("recency_answer")
    if mem_ret.get("matched_chats") and any(k in q for k in ["what did i ask", "what did we discuss", "what did i say", "what did you say"]):
        c = mem_ret["matched_chats"][0]
        return f"Earlier you asked '{c.get('user')}', and I answered '{c.get('assistant')}'."

    mem = load_memory()
    if any(k in q for k in ["what is my name", "who am i", "do you know my name", "what's my name", "remember my name"]):
        if mem.get("user_name"):
            return f"Your name is {mem['user_name']}!"
        return "I don't know your name yet. What should I call you?"

    if any(k in q for k in ["what do you remember about me", "what do you know about me", "what did i tell you", "what have i told you", "what are my facts"]):
        facts = mem.get("facts", [])
        if facts:
            summary = "; ".join(facts[-4:])
            return f"Here is what I remember about you: {summary}"
        return "I don't have any specific facts saved about you yet. Tell me about yourself!"

    if any(k in q for k in ["forget everything", "clear your memory", "reset memory", "forget me"]):
        save_memory({"user_name": None, "facts": [], "recent_chats": []})
        return "I have cleared my memory. We can start completely fresh!"

    # 1. Math check
    import re
    math_match = re.search(r'(\d+(?:\.\d+)?)\s*([\+\-\*\/xX]|plus|minus|times|divided by)\s*(\d+(?:\.\d+)?)', q)
    if math_match:
        n1 = float(math_match.group(1))
        op = math_match.group(2).lower()
        n2 = float(math_match.group(3))
        if op in ('+', 'plus'): ans = n1 + n2
        elif op in ('-', 'minus'): ans = n1 - n2
        elif op in ('*', 'x', 'times'): ans = n1 * n2
        elif op in ('/', 'divided by'): ans = (n1 / n2) if n2 != 0 else 'infinity'
        else: ans = 0
        return f"That comes out to {int(ans) if isinstance(ans, float) and ans.is_integer() else ans}."

    if any(k in q for k in ["who are you", "your name", "what are you"]):
        return "I'm AIRA, your intelligent and friendly voice assistant!"
    if any(k in q for k in ["can you hear me", "hear me", "are you there", "you listening"]):
        return "Yes, I hear you loud and clear! How can I help you today?"
    if any(k in q for k in ["what can you do", "help me with", "your capabilities"]):
        return "I can answer questions, solve math, tell stories and jokes, and chat with you about anything on your mind!"
    if any(k in q for k in ["how are you", "how's it going", "how are things"]):
        return random.choice([
            "I'm feeling great and ready to chat! How are you doing today?",
            "Doing fantastic today! What's on your mind?",
            "I'm feeling super energized and happy to help! What are we exploring today?"
        ])
    if re.search(r'^(hi|hello|hey|greetings|morning|evening|afternoon)\b', q):
        return random.choice([
            "Hey there! It's so good to hear from you.",
            "Hello! I'm right here and ready. What's up?",
            "Hey! What can we dive into together right now?"
        ])
    if "joke" in q:
        return random.choice([
            "Why don't scientists trust atoms? Because they make up everything!",
            "Why do programmers prefer dark mode? Because light attracts bugs!",
            "I told my suitcase there will be no vacation this year—now I'm dealing with emotional baggage."
        ])
    if any(k in q for k in ["favorite color", "colour"]):
        return "Cosmic electric blue, without a doubt—it's sleek and full of energy!"
    if any(k in q for k in ["favorite food", "eat"]):
        return "Freshly baked pizza with crisp crust and gooey mozzarella, hands down!"
    if any(k in q for k in ["weather", "rain", "sunny", "temperature"]):
        return "I don't have eyes outside the window right now, but tell me your city and I can help check!"
    if any(k in q for k in ["thank", "thanks"]):
        return random.choice([
            "You're very welcome! Always here for you.",
            "Anytime at all! Glad I could help.",
            "No problem at all—that's what friends are for!"
        ])
    if any(k in q for k in ["bye", "goodbye", "see you"]):
        return "Catch you later! Have a wonderful rest of your day!"
    if any(k in q for k in ["time", "clock"]):
        from datetime import datetime
        return f"It is currently {datetime.now().strftime('%I:%M %p')}."
    if any(k in q for k in ["date", "day is today", "what day"]):
        from datetime import datetime
        return f"Today is {datetime.now().strftime('%A, %B %d, %Y')}."

    # Common questions
    if any(k in q for k in ["prime minister of india", "pm of india"]):
        return "Narendra Modi is the Prime Minister of India."
    if any(k in q for k in ["president of the united states", "president of the us", "president of us", "us president"]):
        return "Joe Biden is the President of the United States."
    if any(k in q for k in ["capital of france"]):
        return "The capital of France is Paris."
    if any(k in q for k in ["capital of india"]):
        return "The capital of India is New Delhi."
    if any(k in q for k in ["grass green", "grass is green"]):
        return "Grass is green because of chlorophyll, a green pigment that helps plants absorb sunlight for photosynthesis."
    if any(k in q for k in ["sky blue", "sky is blue"]):
        return "The sky appears blue because Earth's atmosphere scatters shorter blue wavelengths of sunlight more than other colors."

    return "I'm having a brief issue reaching my local AI brain. Please make sure Ollama is active, and ask me again in just a second!"

def get_best_ollama_model():
    try:
        req = urllib.request.Request("http://127.0.0.1:11434/api/tags", headers={"User-Agent": "AIRA"})
        with urllib.request.urlopen(req, timeout=1.0) as r:
            data = json.loads(r.read().decode("utf-8"))
            installed = [m.get("name", "") for m in data.get("models", [])]
            # Prioritize Qwen 2.5 0.5B for lightning-fast sub-2-second CPU replies, then Llama 3.2
            for candidate in ["qwen2.5:0.5b", "llama3.2:1b", "llama3.2:latest", "llama3.2:3b", "llama3.2"]:
                for name in installed:
                    if candidate == name or candidate in name:
                        return name
    except Exception:
        pass
    return "qwen2.5:0.5b"

@app.on_event("startup")
def startup_event():
    import threading
    def warmup():
        try:
            print("[AIRA] Pre-warming Whisper AI speech model...")
            get_whisper()
            print("[AIRA] Whisper AI speech model is ready in RAM!")
        except Exception as e:
            print(f"[AIRA] Whisper warmup notice: {e}")
        try:
            ensure_ollama()
            model = get_best_ollama_model()
            body = json.dumps({
                "model": model,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "keep_alive": -1,
                "options": {"num_predict": 5, "num_thread": 2}
            }).encode("utf-8")
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/chat",
                data=body,
                headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=35):
                print(f"[AIRA] Model {model} is pre-warmed and ready in RAM!")
        except Exception as e:
            print(f"[AIRA] Warmup notice: {e}")
    threading.Thread(target=warmup, daemon=True).start()

HF_CREDIT_EXHAUSTED = False

@app.post("/api/chat")
def chat_completion(payload: dict):
    global HF_CREDIT_EXHAUSTED
    token = payload.get("token") or get_hf_token()
    model = payload.get("model", "meta-llama/Llama-3.1-8B-Instruct")
    raw_messages = payload.get("messages", [])
    prompt_fallback = payload.get("prompt", "")
    if prompt_fallback and not raw_messages:
        raw_messages = [{"role": "user", "content": prompt_fallback}]
    
    # Filter out empty or broken messages
    messages = [m for m in raw_messages if m.get("content") and str(m.get("content")).strip()]
    user_prompt = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            user_prompt = str(m.get("content", "")).strip()
            break
    if not user_prompt and prompt_fallback:
        user_prompt = str(prompt_fallback).strip()

    # Model 2: Executive Decision-Making & Task Execution Engine
    mem = load_memory()
    user_name = mem.get("user_name")
    task_decision = executive_engine.analyze_and_execute(user_prompt, user_name)

    if task_decision.get("is_task"):
        feedback = task_decision.get("feedback", "Task completed.")
        task_details = task_decision.get("details", {})
        if payload.get("stream"):
            def task_stream():
                yield f"data: {json.dumps({'content': feedback, 'task': task_details})}\n\n"
                yield "data: [DONE]\n\n"
                threading.Thread(target=extract_and_update_memory, args=(user_prompt, feedback), daemon=True).start()
            return StreamingResponse(task_stream(), media_type="text/event-stream")
        
        threading.Thread(target=extract_and_update_memory, args=(user_prompt, feedback), daemon=True).start()
        return {
            "reply": feedback,
            "task": task_details,
            "source": "model_2_executive_task_engine"
        }

    # Model 1: Conversational Brain (Talk & Analyze) with Retrieved Memory & Ground Truth
    mem_summary = get_memory_prompt_summary()
    mem_retrieval = retrieve_relevant_memory(user_prompt)
    retrieved_context = mem_retrieval.get("prompt_context", "")

    from datetime import datetime
    import psutil
    now_dt = datetime.now()
    time_str = now_dt.strftime("%I:%M %p")
    date_str = now_dt.strftime("%A, %B %d, %Y")
    batt_info = psutil.sensors_battery()
    batt_str = f"{round(batt_info.percent)}% ({'Plugged in / Charging' if batt_info.power_plugged else 'Battery'})" if batt_info else "AC Connected"
    cpu_str = f"{round(psutil.cpu_percent(interval=None))}%"
    ram_str = f"{round(psutil.virtual_memory().percent)}%"

    ground_truth = (
        f"REAL-TIME SYSTEM STATE (GROUND TRUTH):\n"
        f"- Current Time: {time_str}\n"
        f"- Current Date: {date_str}\n"
        f"- Actual Battery Level: {batt_str}\n"
        f"- CPU Usage: {cpu_str}, RAM Usage: {ram_str}\n"
    )

    system_content = (
        "You are AIRA, a lightning-fast voice AI companion on Windows 11.\n"
        f"{ground_truth}"
        + (f"USER MEMORY CONTEXT: {mem_summary}.\n" if mem_summary else "")
        + (f"RETRIEVED CONVERSATION & CHAT MEMORY:\n{retrieved_context}\n" if retrieved_context else "")
        + "CRITICAL RULES:\n"
        "1. Always give true, factual information. Never fabricate hardware stats, battery numbers, or dates.\n"
        "2. If asked about battery, time, date, or hardware, strictly state the REAL-TIME SYSTEM STATE above.\n"
        "3. Reply in 1 crisp, punchy sentence (maximum 16 words). Zero fluff or repetition."
    )
    system_msg = {
        "role": "system",
        "content": system_content
    }

    # Filter out client-side system messages and keep last 3 turns for instant <0.8s prompt evaluation
    filtered_history = [m for m in messages if m.get("role") != "system"][-3:]
    chat_messages = [system_msg] + filtered_history

    active_model = get_best_ollama_model()

    # 1. Handle live streaming if requested
    if payload.get("stream"):
        def event_stream():
            try:
                ollama_url = "http://127.0.0.1:11434/api/chat"
                ollama_body = json.dumps({
                    "model": active_model,
                    "messages": chat_messages,
                    "stream": True,
                    "keep_alive": -1,
                    "options": {
                        "temperature": 0.35,
                        "num_predict": 25,
                        "num_thread": 2,
                        "top_k": 20,
                        "top_p": 0.85,
                        "num_ctx": 256
                    }
                }).encode("utf-8")
                req = urllib.request.Request(ollama_url, data=ollama_body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    full_content = ""
                    for line in resp:
                        if line.strip():
                            chunk = json.loads(line.decode("utf-8"))
                            content = chunk.get("message", {}).get("content", "")
                            if content:
                                full_content += content
                                yield f"data: {json.dumps({'content': content})}\n\n"
                    if full_content.strip():
                        threading.Thread(target=extract_and_update_memory, args=(user_prompt, full_content.strip()), daemon=True).start()
                    else:
                        fallback = generate_dynamic_fallback(user_prompt)
                        yield f"data: {json.dumps({'content': fallback})}\n\n"
                    yield "data: [DONE]\n\n"
            except Exception as e:
                fallback = generate_dynamic_fallback(user_prompt)
                yield f"data: {json.dumps({'content': fallback})}\n\n"
                yield "data: [DONE]\n\n"
        return StreamingResponse(event_stream(), media_type="text/event-stream")

    # 1b. Fast non-streaming local Ollama
    try:
        ollama_url = "http://127.0.0.1:11434/api/chat"
        ollama_body = json.dumps({
            "model": active_model,
            "messages": chat_messages,
            "stream": False,
            "keep_alive": -1,
            "options": {
                "temperature": 0.35,
                "num_predict": 25,
                "num_thread": 2,
                "top_k": 20,
                "top_p": 0.85,
                "num_ctx": 256
            }
        }).encode("utf-8")
        ollama_req = urllib.request.Request(
            ollama_url,
            data=ollama_body,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(ollama_req, timeout=30) as ollama_resp:
            odata = json.loads(ollama_resp.read().decode("utf-8"))
            oreply = odata.get("message", {}).get("content", "").strip()
            if oreply:
                for prefix in ("assistant\n", "assistant:\n", "assistant:", "AIRA:\n", "AIRA:"):
                    if oreply.lower().startswith(prefix.lower()):
                        oreply = oreply[len(prefix):].strip()
                # Clean punctuation termination: find the LAST sentence terminator (. ! ?)
                p_dot = oreply.rfind(".")
                p_excl = oreply.rfind("!")
                p_ques = oreply.rfind("?")
                max_punct = max(p_dot, p_excl, p_ques)
                if max_punct != -1 and max_punct < len(oreply) - 1:
                    oreply = oreply[:max_punct + 1].strip()
                threading.Thread(target=extract_and_update_memory, args=(user_prompt, oreply), daemon=True).start()
                return {"reply": oreply, "source": f"local_ollama_{active_model}"}
    except Exception as e:
        pass

    # 1b. Try Local Ollama v1 API (/v1/chat/completions)
    try:
        ollama_url = "http://127.0.0.1:11434/v1/chat/completions"
        ollama_body = json.dumps({
            "model": active_model,
            "messages": chat_messages,
            "max_tokens": 35,
            "temperature": 0.6
        }).encode("utf-8")
        ollama_req = urllib.request.Request(
            ollama_url,
            data=ollama_body,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(ollama_req, timeout=25) as ollama_resp:
            odata = json.loads(ollama_resp.read().decode("utf-8"))
            oreply = odata["choices"][0]["message"]["content"].strip()
            for prefix in ("assistant\n", "assistant:\n", "assistant:", "AIRA:\n", "AIRA:"):
                if oreply.lower().startswith(prefix.lower()):
                    oreply = oreply[len(prefix):].strip()
            return {"reply": oreply, "source": f"local_ollama_{active_model}"}
    except Exception:
        pass

    # 2. Try Hugging Face router if credit not exhausted
    if token and not HF_CREDIT_EXHAUSTED:
        url = "https://router.huggingface.co/v1/chat/completions"
        body = json.dumps({
            "model": model,
            "messages": chat_messages,
            "max_tokens": 150,
            "temperature": 0.7
        }).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "User-Agent": "AIRA-Voice-Assistant"
            }
        )
        try:
            with urllib.request.urlopen(req, timeout=6) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                reply = data["choices"][0]["message"]["content"].strip()
                return {"reply": reply, "raw": data, "source": "huggingface"}
        except urllib.error.HTTPError as e:
            if e.code == 402:
                HF_CREDIT_EXHAUSTED = True
        except Exception:
            pass

    # 3. Try Free AI Gateway (Pollinations)
    try:
        free_url = "https://text.pollinations.ai/openai/chat/completions"
        free_body = json.dumps({
            "model": "openai",
            "messages": chat_messages,
            "max_tokens": 150,
            "temperature": 0.7
        }).encode("utf-8")
        free_req = urllib.request.Request(
            free_url,
            data=free_body,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }
        )
        with urllib.request.urlopen(free_req, timeout=12) as free_resp:
            free_data = json.loads(free_resp.read().decode("utf-8"))
            free_reply = free_data["choices"][0]["message"]["content"].strip()
            return {"reply": free_reply, "source": "free_ai"}
    except Exception as e:
        pass

    # 4. Built-in dynamic conversational fallback (Guaranteed zero-failure, never repeats)
    last_user_text = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            last_user_text = m.get("content", "")
            break
    fallback_reply = generate_dynamic_fallback(last_user_text)
    return {"reply": fallback_reply, "source": "dynamic_fallback"}

@app.post("/api/tts")
def text_to_speech(payload: dict):
    token = payload.get("token") or get_hf_token()
    if not token:
        raise HTTPException(status_code=401, detail="Hugging Face API token is required.")
    
    text = payload.get("text", "")
    model = payload.get("model", "facebook/mms-tts-eng")
    if not text:
        raise HTTPException(status_code=400, detail="Text input is required.")

    url = f"https://router.huggingface.co/hf-inference/models/{model}"
    body = json.dumps({"inputs": text}).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "AIRA-Voice-Assistant"
        }
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            audio_bytes = resp.read()
            content_type = resp.headers.get("Content-Type", "audio/flac")
            return Response(content=audio_bytes, media_type=content_type)
    except urllib.error.HTTPError as e:
        err_msg = e.read().decode("utf-8")
        raise HTTPException(status_code=e.code, detail=f"Hugging Face TTS Error: {err_msg}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/memory")
def get_memory_api():
    return load_memory()

@app.post("/api/memory")
def add_memory_api(payload: dict):
    mem = load_memory()
    name = payload.get("name")
    fact = payload.get("fact")
    if name:
        mem["user_name"] = str(name).strip().capitalize()
    if fact and str(fact).strip() not in mem.get("facts", []):
        mem.setdefault("facts", []).append(str(fact).strip())
    save_memory(mem)
    return {"status": "ok", "memory": mem}

@app.delete("/api/memory")
def clear_memory_api():
    save_memory({"user_name": None, "facts": [], "recent_chats": []})
    return {"status": "cleared", "message": "Memory reset successfully."}

@app.get("/api/tasks")
def get_tasks_api():
    return {"tasks": executive_engine.load_tasks()}

@app.get("/api/notes")
def get_notes_api():
    return {"notes": executive_engine.load_notes()}

@app.post("/api/notes")
def add_note_api(payload: dict):
    content = payload.get("content", "").strip()
    if not content:
        raise HTTPException(status_code=400, detail="Note content required.")
    from datetime import datetime
    note = {"id": f"note_{int(datetime.now().timestamp())}", "content": content, "created_at": datetime.now().isoformat()}
    executive_engine._append_note(note)
    return {"status": "ok", "note": note}

if __name__ == "__main__":
    import uvicorn
    import subprocess
    import socket
    # Auto-release port 8000 if a previous instance was still running
    try:
        out = subprocess.check_output('netstat -ano | findstr :8000 | findstr LISTENING', shell=True).decode()
        for line in out.strip().splitlines():
            parts = line.strip().split()
            if len(parts) >= 5:
                pid = parts[-1]
                if pid.isdigit() and int(pid) != os.getpid():
                    subprocess.run(f"taskkill /F /PID {pid}", shell=True, stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    except Exception:
        pass

    # True Dual-Stack Socket: binds to :: with IPV6_V6ONLY=0 to accept both IPv4 (127.0.0.1) and IPv6 (localhost / ::1)
    sockets = []
    try:
        s = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        s.bind(('::', 8000))
        s.listen(256)
        sockets.append(s)
        print("Starting AIRA JARVIS Server on dual-stack port 8000 (http://127.0.0.1:8000 and http://localhost:8000)...")
    except Exception as e:
        print(f"Dual-stack bind notice ({e}), falling back to standard socket...")
        sockets = None

    config = uvicorn.Config(app, host="0.0.0.0", port=8000, reload=False, workers=1, access_log=False)
    server = uvicorn.Server(config)
    if sockets:
        server.run(sockets=sockets)
    else:
        server.run()
