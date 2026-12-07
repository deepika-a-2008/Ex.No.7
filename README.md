# Ex.No.7 Prompt-Based Application: Personal Productivity Assistant

### Date: 07-12-2026
### Register no.: 212225040058

## Aim
To build a prompt-based application using ChatGPT that helps organise daily tasks, and to show how the prompt design grows from a simple one-line prompt to a more advanced one (with roles, rules, structured output and memory), along with the output at each stage.

## AI Tools Used
- ChatGPT (chat interface, for designing and testing the prompts)
- OpenAI API (`gpt-4o-mini`) for the command-line prototype
- Python 3 (`requests`, `json`, `datetime`)

## Prompt given
> Design a personal productivity assistant that can help manage daily tasks, schedule reminders, suggest wellness tips, and answer general queries. The assistant should interact using natural language and be adaptable to the user's changing preferences over time.

---

## 1. Core requirements
I wrote down what the assistant has to do before writing any prompt, so I could check each prompt against it later.

| # | Requirement | Example |
|---|---|---|
| 1 | Take tasks in plain English | "Remind me to call mom at 6 PM" |
| 2 | Sort tasks by priority and deadline | Show urgent ones first |
| 3 | Give a daily summary of pending work | "What's left for today?" |
| 4 | Schedule events and warn about clashes | Two things at the same time |
| 5 | Give wellness tips (water, breaks, exercise, sleep) | "I've been on my laptop for 3 hours" |
| 6 | Answer general questions | "Explain what a stack is" |
| 7 | Remember preferences and change with them | "I don't like morning workouts" |

## 2. Features of the assistant (Name: *Pip*)
**Daily Task Manager**
- Accepts tasks in natural language
- Orders them by priority and deadline
- Gives a daily summary and lists pending items

**Smart Scheduler**
- Adds events and reminders from normal sentences
- Warns when two events overlap and points out free slots

**Wellness Tips Generator**
- Suggests hydration, exercise and screen-break tips
- Changes the tips based on what the user liked or disliked earlier

**General Q&A**
- Answers study or everyday questions in short, friendly replies

---

## 3. From simple to advanced prompts

### Level 1: Simple prompt
**Prompt**
> Act as my task assistant. Remind me to call mom at 6 PM.

**Sample output**
> Sure! I'll remind you to call mom at 6 PM. 😊

**What I noticed:** It sounds helpful but it doesn't actually do anything. The model can't store the task or send a reminder, and it has no idea about today's date or my other tasks. Good for a quick reply, useless as an application.

---

### Level 2: Role + rules
**Prompt**
> You are Pip, a friendly personal productivity assistant for a college student. Help with tasks, schedules, wellness tips and general questions. Keep replies under 3 sentences. If I add a task without a deadline, ask me for one. Prioritise tasks as high, medium or low.
>
> User: I have a DBMS assignment and a lab record to submit.

**Sample output**
> Got it! Both look important, so I'd mark them as high priority for now. When is each one due? Once I know, I can tell you which to start first.

**What I noticed:** Giving a role and rules made the tone consistent and made the model ask the right follow-up question. But the output is still plain text, so a program can't easily use it.

---

### Level 3: Structured output (JSON) so the program can act on it
**Prompt**
> You are Pip, a personal productivity assistant for a college student. Today is {today}, time is {now}. Reply ONLY in this JSON format:
> `{"action": "add_task | complete_task | list | set_pref | none", "task": {"title": "", "due": "YYYY-MM-DD HH:MM", "priority": "high|medium|low"}, "task_id": null, "pref": {"key": "", "value": ""}, "reply": "short message to the user"}`

**User:** Remind me to call mom at 6 PM today.

**Sample output**
```json
{
  "action": "add_task",
  "task": {"title": "Call mom", "due": "2026-12-07 18:00", "priority": "medium"},
  "task_id": null,
  "pref": {"key": "", "value": ""},
  "reply": "Done, I've added 'Call mom' for 6 PM today."
}
```

**What I noticed:** This is the point where it became an actual application. The Python code reads `action`, saves the task in a file, and shows `reply` to the user.

---

### Level 4: Context + memory (final version)
Here I also pass the saved preferences and current tasks into the prompt each time, so the model can detect clashes and adapt.

**Prompt (system part)**
> You are Pip, a friendly productivity assistant for a college student.
> Today is {today}, time is {now}.
> Known preferences: {prefs}
> Current tasks: {tasks}
> Rules: keep replies short; warn if a new event overlaps an existing one; when giving wellness tips follow the saved preferences; if the user states a new preference, use action `set_pref`. Reply ONLY in the JSON format.

**Sample conversation**

```
You : Add lab record submission tomorrow 10 AM, high priority
Pip : Added 'Lab record submission' for tomorrow 10:00 AM (high priority).

You : Add project review tomorrow 10 AM
Pip : Added, but heads up, it overlaps with your lab record submission at 10:00 AM. Want to move it?

You : I don't like morning workouts, I prefer evenings
Pip : Noted! I'll suggest workouts in the evening from now on.

You : Give me a wellness tip
Pip : Take a 10 minute walk around 6 PM today, and drink a glass of water before it.

You : What's pending?
Pip : You have 2 tasks: 1) Lab record submission (high, tomorrow 10:00) 2) Project review (medium, tomorrow 10:00).
```

**What I noticed:** The overlap warning and the evening workout tip both came from the prompt carrying context, not from any special code in the program.

---

## 4. Python implementation (command-line interface)

```python
# pip_assistant.py
# A small command-line productivity assistant built on an LLM.
# Needs: pip install requests   and   OPENAI_API_KEY set as an environment variable

import os
import json
import datetime
import requests

MEMORY_FILE = "memory.json"
MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """You are Pip, a friendly personal productivity assistant for a college student.
Today is {today}, time is {now}.
Known preferences: {prefs}
Current tasks: {tasks}

Rules:
- Keep replies short and friendly (max 3 sentences).
- If a new event overlaps an existing task time, warn the user in the reply.
- Follow the saved preferences when giving wellness tips.
- If the user states a new preference, use action "set_pref".
- If a task has no deadline, ask for one and use action "none".

Reply ONLY with JSON in this format:
{{"action": "add_task|complete_task|list|set_pref|none",
  "task": {{"title": "", "due": "YYYY-MM-DD HH:MM or empty", "priority": "high|medium|low"}},
  "task_id": null,
  "pref": {{"key": "", "value": ""}},
  "reply": "text for the user"}}
"""


def load_memory():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE) as f:
            return json.load(f)
    return {"tasks": [], "prefs": {}, "next_id": 1}


def save_memory(mem):
    with open(MEMORY_FILE, "w") as f:
        json.dump(mem, f, indent=2)


def ask_llm(mem, history):
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("Set OPENAI_API_KEY first")

    now = datetime.datetime.now()
    pending = [t for t in mem["tasks"] if not t["done"]]
    system = SYSTEM_PROMPT.format(
        today=now.strftime("%Y-%m-%d"),
        now=now.strftime("%H:%M"),
        prefs=json.dumps(mem["prefs"]) or "none yet",
        tasks=json.dumps(pending) if pending else "none",
    )

    r = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": MODEL,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}] + history[-6:],
        },
        timeout=60,
    )
    r.raise_for_status()
    return json.loads(r.json()["choices"][0]["message"]["content"])


def apply_action(data, mem):
    action = data.get("action", "none")

    if action == "add_task":
        t = data.get("task", {})
        if t.get("title"):
            mem["tasks"].append({
                "id": mem["next_id"],
                "title": t["title"],
                "due": t.get("due", ""),
                "priority": t.get("priority", "medium"),
                "done": False,
            })
            mem["next_id"] += 1

    elif action == "complete_task":
        for t in mem["tasks"]:
            if t["id"] == data.get("task_id"):
                t["done"] = True

    elif action == "set_pref":
        p = data.get("pref", {})
        if p.get("key"):
            mem["prefs"][p["key"]] = p.get("value", "")

    save_memory(mem)


def sorted_pending(mem):
    order = {"high": 0, "medium": 1, "low": 2}
    pending = [t for t in mem["tasks"] if not t["done"]]
    return sorted(pending, key=lambda t: (order.get(t["priority"], 1), t["due"] or "9999"))


def main():
    mem = load_memory()
    history = []
    print("Pip: Hi! Tell me your tasks, ask for a tip, or type 'summary' / 'quit'.")

    while True:
        text = input("You: ").strip()
        if not text:
            continue
        if text.lower() == "quit":
            print("Pip: Bye, all the best!")
            break
        if text.lower() == "summary":
            tasks = sorted_pending(mem)
            if not tasks:
                print("Pip: Nothing pending. Nice!")
            for t in tasks:
                print(f"  [{t['id']}] {t['title']}  ({t['priority']}, due {t['due'] or 'not set'})")
            continue

        history.append({"role": "user", "content": text})
        try:
            data = ask_llm(mem, history)
        except Exception as e:
            print("Pip: Sorry, something went wrong:", e)
            history.pop()
            continue

        apply_action(data, mem)
        reply = data.get("reply", "")
        history.append({"role": "assistant", "content": reply})
        print("Pip:", reply)


if __name__ == "__main__":
    main()
```

**How it works**
1. The user types a normal sentence.
2. The program puts today's date, saved preferences and pending tasks into the system prompt and sends it along with the last few messages.
3. The model replies in JSON.
4. The program performs the action (add task, mark done, save a preference) and updates `memory.json`.
5. The reply is printed. The next prompt now contains the updated memory, which is how the assistant adapts over time.

---

## 5. Collecting feedback and adapting
I tried the assistant with a few classmates and noted what they said:

| Feedback | Change made |
|---|---|
| "Replies are too long sometimes" | Added the "max 3 sentences" rule in the prompt |
| "It forgot my gym preference the next day" | Moved preferences to `memory.json` so they persist between runs |
| "I want to see my tasks without asking in a sentence" | Added the `summary` command, sorted by priority and due date |
| "It said done but nothing was saved" (Level 1) | Switched to JSON output so the program actually stores tasks |

## 6. Comparison of the prompt levels

| Level | Actions really performed? | Consistent tone | Adapts to user | Usable in a program |
|---|:-:|:-:|:-:|:-:|
| 1 Simple | No | No | No | No |
| 2 Role + rules | No | Yes | Slightly | No |
| 3 JSON output | Yes | Yes | No | Yes |
| 4 Context + memory | Yes | Yes | Yes | Yes |

## 7. Observations
- A short prompt gives a friendly reply but nothing real happens, since the model can't set reminders or store data by itself. The program around it has to do that.
- Fixing the output format (JSON) was the biggest jump in usefulness.
- Passing the current tasks and preferences into every prompt is a simple way to give the model "memory", even though it doesn't remember anything between calls.
- The model sometimes guesses a deadline or priority instead of asking, so the rules in the prompt had to be stated clearly.
- Limitation: reminders are not pushed to the user. The assistant only stores the due time, a real notification would need a scheduler or phone integration.

## 8. Result
The lab exercise produced a working prototype of a personal productivity assistant powered by a large language model. Through this I was able to:
- Understand how to shape LLM prompts for a real-life use case
- Design features that fit my own academic day, such as assignments, lab submissions and wellness reminders
- Learn prompt engineering techniques (roles, rules, structured output, context injection) for better results
- See how useful generative AI can be for solving everyday problems

Output link (Drive): *(paste your drive link here)*
