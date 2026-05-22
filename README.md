# Memory, Perception, Decision & Action (MPDA) Agentic Loop

A production-grade, custom-engineered cognitive agent loop designed from scratch in Python to solve multi-step search, retrieval, planning, and database-persisted tasks cleanly and sequentially.

**[Watch the Demo Video on YouTube](https://youtu.be/T-D8rLZqPa0)**

---

## 1. System Overview & Architecture

The system is divided into four highly separated, single-responsibility cognitive modules communicating exclusively via Pydantic v2 boundaries:

* **Perception (`src/perception.py`):** Dynamically decomposes user queries into bounded sequential goals, tracks their completion states honestly via run history, and manages context/artifact mappings.
* **Memory (`src/memory.py`):** Manages long-term durable storage (`src/state/memory.json`) and records tool execution outcomes (episodic outcomes).
* **Decision (`src/decision.py`):** Selects the next single action tool call or formulates the final precise plain-text answer.
* **Action (`src/action.py`):** Low-level client-side tool execution coordinator connected to the local stdio MCP server.

---

## 2. Installation & Setup

### A. Prerequisites
* **LLM Gateway V3 Service** running locally on port `8101`.

### B. Virtual Environment & Dependencies
Create the virtual environment and install all dependencies inside the root folder:

```bash
uv sync
```

---

## 3. Execution Guide (Running the 4 Target Queries)

### Run MPDA Agent Loop

Always execute the module from the project root directory using the Python `-m` flag to ensure absolute imports resolve cleanly:

```bash
uv run python -m src.agent
```

---

### Query A: Research & Extraction (Claude Shannon Biography)
* **Query:**
  `Fetch https://en.wikipedia.org/wiki/Claude_Shannon and tell me his birth date, death date, and three key contributions to information theory.`

#### Actual Machine Terminal Output Logs:
```text
======================================================================
Memeory, Perception, Decision & Action Agent
======================================================================
Enter your query: Fetch https://en.wikipedia.org/wiki/Claude_Shannon and tell me hisbirth date, death date, and three key contributions to informationtheory.

Initializing agent and tools...
[memory.remember]  no long-term durable content extracted (memory write skipped)

─── iter 1 ───
[memory.read]   0 hits
[perception]    [open] Fetch https://en.wikipedia.org/wiki/Claude_Shannon
[perception]    [open] Identify his birth date, death date, and three key contributions to information theory from the fetched content
[decision]      TOOL_CALL: fetch_url({"url": "https://en.wikipedia.org/wiki/Claude_Shannon"})
[action]        → [artifact 1, 60683 bytes] preview: [artifact 1, 60683 bytes] preview: {
  "status": 200,
  "con...
[memory.record_outcome]  outcome recorded for tool fetch_url
                        keywords: ["claude_shannon", "fetch_url", "https", "org", "wiki", "wikipedia"]

─── iter 2 ───
[memory.read]   1 hits
[perception]    [done] Fetch https://en.wikipedia.org/wiki/Claude_Shannon
[perception]    [open] Identify his birth date, death date, and three key contributions to information theory from the fetched content
                  attach=1
[attach]        1 (60683 bytes)
[decision]      ANSWER: Claude Shannon's birth date was April 30, 1916, and his death date was February 24, 2001. Three of his key contributions...

─── iter 3 ───
[memory.read]   1 hits
[perception]    [done] Fetch https://en.wikipedia.org/wiki/Claude_Shannon
[perception]    [done] Identify his birth date, death date, and three key contributions to information theory from the fetched content

[done] all 2 goals satisfied

FINAL: Claude Shannon's birth date was April 30, 1916, and his death date was February 24, 2001. Three of his key contributions to information theory include:

1.  **Founding the field of information theory:** His 1948 paper, "A Mathematical Theory of Communication," established the field and is considered a foundational blueprint for the digital era.
2.  **Introduction of the "bit":** He formally introduced the term "bit" as a fundamental unit of information.
3.  **Development of Information Entropy:** He developed information entropy as a measure of information content in a message, representing the reduction of uncertainty.
======================================================================
```

---

### Query B: Temporal Planning & Selecting (Tokyo Weekend Activities)
* **Query:**
  `Search for 3 family-friendly activities in Tokyo for this weekend, check the weather forecast for Tokyo on Saturday, and determine which of the 3 is most appropriate.`

#### Actual Machine Terminal Output Logs:
```text
======================================================================
Memeory, Perception, Decision & Action Agent
======================================================================
Enter your query: Find 3 family-friendly things to do in Tokyo this weekend.Check Saturday's weather forecast there and tell me which oneis most appropriate.

Initializing agent and tools...
[memory.remember]  no long-term durable content extracted (memory write skipped)

─── iter 1 ───
[memory.read]   0 hits
[perception]    [open] Find 3 family-friendly things to do in Tokyo this weekend
[perception]    [open] Check Saturday's weather forecast for Tokyo
[perception]    [open] Determine which of the 3 activities is most appropriate based on Saturday's weather forecast
[decision]      TOOL_CALL: get_time({"timezone": "Asia/Tokyo"})
[action]        → preview: {
  "iso": "2026-05-23T00:35:08.969610+09:00",
  "human": "Saturday, 23 May 2026 00:35:08 JST",
  "t...
[memory.record_outcome]  outcome recorded for tool get_time
                        keywords: ["asia", "get_time", "tokyo"]

─── iter 2 ───
[memory.read]   1 hits
[perception]    [open] Find 3 family-friendly things to do in Tokyo this weekend
[perception]    [open] Check Saturday's weather forecast for Tokyo
[perception]    [open] Determine which of the 3 activities is most appropriate based on Saturday's weather forecast
[decision]      TOOL_CALL: web_search({"query": "family-friendly things to do in Tokyo weekend May 2026"})
[action]        → preview: {
  "title": "Tokyo with Kids: The Essential Family-Friendly Travel Guide 2026",
  "url": "https://w...
[memory.record_outcome]  outcome recorded for tool web_search
                        keywords: ["2026", "family", "friendly", "may", "things", "tokyo", "web_search", "weekend"]

─── iter 3 ───
[memory.read]   2 hits
[perception]    [open] Find 3 family-friendly things to do in Tokyo this weekend
[perception]    [open] Check Saturday's weather forecast for Tokyo
[perception]    [open] Determine which of the 3 activities is most appropriate based on Saturday's weather forecast
[decision]      ANSWER: Here are three family-friendly activities to enjoy in Tokyo this weekend:

1.  **The Miraikan (The National Museum of Em...

─── iter 4 ───
[memory.read]   2 hits
[perception]    [done] Find 3 family-friendly things to do in Tokyo this weekend
[perception]    [open] Check Saturday's weather forecast for Tokyo
[perception]    [open] Determine which of the 3 activities is most appropriate based on Saturday's weather forecast
[decision]      TOOL_CALL: web_search({"query": "weather forecast Tokyo May 23 2026"})
[action]        → preview: {
  "title": "Tokyo, Tokyo, Japan Monthly Weather | AccuWeather",
  "url": "https://www.accuweather....
[memory.record_outcome]  outcome recorded for tool web_search
                        keywords: ["2026", "forecast", "may", "tokyo", "weather", "web_search"]

─── iter 5 ───
[memory.read]   3 hits
[perception]    [done] Find 3 family-friendly things to do in Tokyo this weekend
[perception]    [done] Check Saturday's weather forecast for Tokyo
[perception]    [open] Determine which of the 3 activities is most appropriate based on Saturday's weather forecast
[decision]      ANSWER: The weather in Tokyo on Saturday, May 23, 2026, is expected to be pleasant and mild, with temperatures typically ranging...

─── iter 6 ───
[memory.read]   3 hits
[perception]    [done] Find 3 family-friendly things to do in Tokyo this weekend
[perception]    [done] Check Saturday's weather forecast for Tokyo
[perception]    [done] Determine which of the 3 activities is most appropriate based on Saturday's weather forecast

[done] all 3 goals satisfied

FINAL: The weather in Tokyo on Saturday, May 23, 2026, is expected to be pleasant and mild, with temperatures typically ranging between 15°C and 23°C (59°F–73°F) and only a risk of occasional, short showers.

Given this forecast, here is the most appropriate activity:

**The most appropriate activity is Ueno Park.**

*   **Why:** Because the weather is expected to be mild and pleasant with only a low chance of brief showers, an outdoor activity like **Ueno Park** is the best choice. It allows you to enjoy the spring weather, walk through the grounds, and visit the Ueno Zoo, which is ideal when it is not raining.
*   **Alternatives:** While **The Miraikan** and **teamLab (Borderless/Planets)** are excellent, they are primarily indoor, climate-controlled environments. They remain fantastic "backup" plans should the weather turn, but Ueno Park offers the best opportunity to enjoy the actual conditions forecast for the day.
```

---

### Query C: Durable Memory Persistence (Mom's Birthday)
*This query requires two consecutive runs to demonstrate durable memory fact-persistence.*

#### Run 1: Fact Recording
* **Query:**
  `My mom's birthday is 15 May 2026. Remember that and give me a calendar reminder for two weeks before and on the day.`

##### Actual Machine Terminal Output Logs (Run 1):
```text
======================================================================
Memeory, Perception, Decision & Action Agent
======================================================================
Enter your query: My mom's birthday is 15 May 2026. Remember that and give me a calendar reminder for two weeks before and on the day.

Initializing agent and tools...
[memory.remember]  classified "Mom's birthday is May 15, 2026." as fact
                   keywords: ["mom", "birthday", "May 15", "2026"]

─── iter 1 ───
[memory.read]   1 hits
[perception]    [open] Create a calendar reminder for 01 May 2026 for Mom's birthday
[perception]    [open] Create a calendar reminder for 15 May 2026 for Mom's birthday
[decision]      TOOL_CALL: create_calendar_reminder({"title": "Mom's Birthday", "date": "2026-05-15"})
[action]        → preview: {
  "ok": true,
  "path": "reminders/2026-05-15_mom_s_birthday.txt",
  "size_bytes": 125,
  "message...
[memory.record_outcome]  outcome recorded for tool create_calendar_reminder
                        keywords: ["2026", "birthday", "create_calendar_reminder", "mom"]

─── iter 2 ───
[memory.read]   2 hits
[perception]    [open] Create a calendar reminder for 01 May 2026 for Mom's birthday
[perception]    [done] Create a calendar reminder for 15 May 2026 for Mom's birthday
[decision]      TOOL_CALL: create_calendar_reminder({"title": "Mom's Birthday", "date": "2026-05-01"})
[action]        → preview: {
  "ok": true,
  "path": "reminders/2026-05-01_mom_s_birthday.txt",
  "size_bytes": 125,
  "message...
[memory.record_outcome]  outcome recorded for tool create_calendar_reminder
                        keywords: ["2026", "birthday", "create_calendar_reminder", "mom"]

─── iter 3 ───
[memory.read]   3 hits
[perception]    [done] Create a calendar reminder for 01 May 2026 for Mom's birthday
[perception]    [done] Create a calendar reminder for 15 May 2026 for Mom's birthday

[done] all 2 goals satisfied

FINAL: All goals completed. Actions performed:
- create_calendar_reminder({'title': "Mom's Birthday", 'date': '2026-05-15'})
- create_calendar_reminder({'title': "Mom's Birthday", 'date': '2026-05-01'})
======================================================================
```

#### Run 2: Fact Retrieval
* **Query:**
  `When is my mom's birthday?`

##### Actual Machine Terminal Output Logs (Run 2):
```text
======================================================================
Memeory, Perception, Decision & Action Agent
======================================================================
Enter your query: When is my mom's birthday?

Initializing agent and tools...
[memory.remember]  no long-term durable content extracted (memory write skipped)

─── iter 1 ───
[memory.read]   3 hits
[perception]    [open] Identify the date of mom's birthday from the available memory
[decision]      ANSWER: Mom's birthday is May 15, 2026.

─── iter 2 ───
[memory.read]   3 hits
[perception]    [done] Identify the date of mom's birthday from the available memory

[done] all 1 goals satisfied

FINAL: Mom's birthday is May 15, 2026.
```

---

### Query D: Cardinal Goal Sequential Harvesting (Asyncio Best Practices)
* **Query:**
  `Search for 'Python asyncio best practices', read the top 3 results, and give me a short numbered list of the advice they agree on.`

#### Actual Machine Terminal Output Logs:
```text
======================================================================
Memeory, Perception, Decision & Action Agent
======================================================================
Enter your query: Search for 'Python asyncio best practices', read the top 3 results, and give me a short numbered list of the advice they agree on.

Initializing agent and tools...
[memory.remember]  no long-term durable content extracted (memory write skipped)

─── iter 1 ───
[memory.read]   0 hits
[perception]    [open] Search for 'Python asyncio best practices'
[perception]    [open] Read the first result
[perception]    [open] Read the second result
[perception]    [open] Read the third result
[perception]    [open] Identify and list the advice agreed upon by the three results
[decision]      TOOL_CALL: web_search({"query": "Python asyncio best practices"})
[action]        → preview: {
  "title": "Asyncio best practices - Async-SIG - Discussions on Python.org",
  "url": "https://dis...
[memory.record_outcome]  outcome recorded for tool web_search
                        keywords: ["asyncio", "best", "practices", "python", "web_search"]

─── iter 2 ───
[memory.read]   1 hits
[perception]    [done] Search for 'Python asyncio best practices'
[perception]    [open] Read the first result
[perception]    [open] Read the second result
[perception]    [open] Read the third result
[perception]    [open] Identify and list the advice agreed upon by the three results
[decision]      TOOL_CALL: fetch_url({"url": "https://discuss.python.org/t/asyncio-best-practices/12576"})
[action]        → preview: {
  "status": 200,
  "content_type": "text/markdown",
  "length_bytes": 1976,
  "text": "So I though...
[memory.record_outcome]  outcome recorded for tool fetch_url
                        keywords: ["12576", "asyncio", "best", "discuss", "fetch_url", "https", "org", "practices", "python"]

─── iter 3 ───
[memory.read]   2 hits
[perception]    [done] Search for 'Python asyncio best practices'
[perception]    [done] Read the first result
[perception]    [open] Read the second result
[perception]    [open] Read the third result
[perception]    [open] Identify and list the advice agreed upon by the three results
[decision]      TOOL_CALL: fetch_url({"url": "https://discuss.python.org/t/asyncio-in-a-nogil-world/30694"})
[action]        → [artifact 1, 18260 bytes] preview: [artifact 1, 18260 bytes] preview: {
  "status": 200,
  "con...
[memory.record_outcome]  outcome recorded for tool fetch_url
                        keywords: ["30694", "asyncio", "discuss", "fetch_url", "https", "nogil", "org", "python", "world"]

─── iter 4 ───
[memory.read]   3 hits
[perception]    [done] Search for 'Python asyncio best practices'
[perception]    [done] Read the first result
[perception]    [done] Read the second result
[perception]    [open] Read the third result
[perception]    [open] Identify and list the advice agreed upon by the three results
[decision]      TOOL_CALL: fetch_url({"url": "https://www.pythonlore.com/best-practices-for-working-with-asyncio/"})
[action]        → [artifact 2, 14008 bytes] preview: [artifact 2, 14008 bytes] preview: {
  "status": 200,
  "con...
[memory.record_outcome]  outcome recorded for tool fetch_url
                        keywords: ["asyncio", "best", "com", "fetch_url", "https", "practices", "pythonlore", "working", "www"]

─── iter 5 ───
[memory.read]   4 hits
[perception]    [done] Search for 'Python asyncio best practices'
[perception]    [done] Read the first result
[perception]    [done] Read the second result
[perception]    [done] Read the third result
[perception]    [open] Identify and list the advice agreed upon by the three results
[decision]      ANSWER: Based on the provided resources, the following core advice is consistently highlighted for working with Python's `asynci...

─── iter 6 ───
[memory.read]   4 hits
[perception]    [done] Search for 'Python asyncio best practices'
[perception]    [done] Read the first result
[perception]    [done] Read the second result
[perception]    [done] Read the third result
[perception]    [done] Identify and list the advice agreed upon by the three results

[done] all 5 goals satisfied

FINAL: Based on the provided resources, the following core advice is consistently highlighted for working with Python's `asyncio`:

*   **Avoid Blocking the Event Loop:** Do not use synchronous, long-running blocking calls (e.g., `time.sleep()`, heavy CPU-bound tasks, or long-running loops) inside `async` functions. Doing so halts the entire event loop and causes performance degradation.
*   **Offload Blocking Work:** If you must perform blocking operations, they should be moved to separate threads or processes (using `run_in_executor`) to prevent blocking the asynchronous event loop.
*   **Proper Use of Concurrency:** Simply declaring a function as `async` does not make it asynchronous. You must actively use `asyncio` primitives—such as `asyncio.gather()`, `asyncio.create_task()`, or `asyncio.Task`—to schedule and run coroutines concurrently. Without these, code will execute sequentially (synchronously) despite the `async` keywords.
*   **Thread Safety:** Be cautious with state and event loop access when working in multi-threaded environments. There is a strong emphasis on the need for better thread safety and decoupling code from specific event loops to improve robustness and compatibility with future Python developments (like the no-GIL world).
```
