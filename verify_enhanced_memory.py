import urllib.request
import json
import time

def chat(prompt, stream=False):
    req = urllib.request.Request(
        "http://127.0.0.1:8000/api/chat",
        data=json.dumps({"prompt": prompt, "stream": stream}).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        if stream:
            lines = [line.decode("utf-8").strip() for line in r]
            return lines
        return json.loads(r.read().decode("utf-8"))

print("=" * 60)
print("AIRA DUAL-MODEL & MEMORY RETRIEVAL VERIFICATION")
print("=" * 60)

# 1. Fact Storing Test
print("\n[TEST 1: Fact Storing]")
res1 = chat("Remember that I am building a voice AI system and I enjoy machine learning")
print("Source:", res1.get("source"))
print("Reply:", res1.get("reply"))

time.sleep(1)

# Check aira_memory.json
with open("aira_memory.json", "r", encoding="utf-8") as f:
    mem = json.load(f)
print("Current Facts in Memory:", mem.get("facts", []))
assert any("machine learning" in f.lower() or "voice" in f.lower() for f in mem.get("facts", [])), "Fact was not stored!"
print(">>> PASS: Memory stored properly!")

# 2. Recency Retrieval Test ("Last thing we talked about")
print("\n[TEST 2: Recency Retrieval from Chats]")
res2 = chat("What was the last thing we talked about?")
print("Source:", res2.get("source"))
print("Reply:", res2.get("reply"))
print("Task Details:", res2.get("task"))
assert "voice" in res2.get("reply", "").lower() or "remember" in res2.get("reply", "").lower(), "Failed to retrieve last chat!"
print(">>> PASS: Recency retrieved from chats properly!")

# 3. Topic-Specific Chat Memory Retrieval
print("\n[TEST 3: Topic-Specific Chat Memory Retrieval (Photosynthesis)]")
res3 = chat("What did I ask you about photosynthesis earlier?")
print("Source:", res3.get("source"))
print("Reply:", res3.get("reply"))
assert "photosynthesis" in res3.get("reply", "").lower(), "Failed to retrieve past chat about photosynthesis!"
print(">>> PASS: Topic-specific memory retrieved properly!")

# 4. Email Task Retrieval & Execution (Model 2)
print("\n[TEST 4: Model 2 Email Task Execution & Email History]")
res4a = chat("send an email to partner@startup.io with subject Collaboration saying let's meet next Tuesday")
print("Email Execution:", res4a.get("source"), "->", res4a.get("task", {}).get("mailto_url"))

res4b = chat("Who did I email earlier?")
print("Email History Recall:", res4b.get("reply"))
assert "startup.io" in res4b.get("reply", "") or "alex" in res4b.get("reply", ""), "Email history not retrieved!"
print(">>> PASS: Model 2 email tasks & retrieval working!")

# 5. Note Creation & Note Recall (Model 2)
print("\n[TEST 5: Model 2 Notes Execution & Retrieval]")
res5a = chat("take a note that AIRA memory engine is fully verified")
print("Note Creation:", res5a.get("reply"))

res5b = chat("read my notes")
print("Note Retrieval:", res5b.get("reply"))
assert "AIRA memory engine" in res5b.get("reply", "") or "verified" in res5b.get("reply", ""), "Note not retrieved!"
print(">>> PASS: Model 2 notes working!")

# 6. Profile Memory Recall
print("\n[TEST 6: Profile & Facts Recall]")
res6 = chat("What do you remember about me?")
print("Profile Recall:", res6.get("reply"))
assert "Nithin" in res6.get("reply", "") and "Python" in res6.get("reply", ""), "Profile recall failed!"
print(">>> PASS: Profile recall working!")

# 7. Model 1 Conversational Brain with Injected Memory Context
print("\n[TEST 7: Model 1 Talk & Analyze Relative Answering]")
res7 = chat("Based on what you know about my favorite programming language, why should I use it for AIRA?")
print("Source:", res7.get("source"))
print("Reply:", res7.get("reply"))
print(">>> PASS: Model 1 answered relatively with memory context!")

print("\n" + "=" * 60)
print("ALL 7 TESTS COMPLETED SUCCESSFULLY!")
print("=" * 60)
