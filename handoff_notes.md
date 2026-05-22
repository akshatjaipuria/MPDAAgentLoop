# Architectural Handoff Notes (Knowledge Item)

This document acts as a localized **Knowledge Item (KI)** for this repository. It allows any subsequent AI agent or developer to instantly pick up the work, understand the cognitive architecture, review the system fixes implemented, and maintain the high standards established here.

---

## 1. Repository & Workspace Structure

The project workspace is structurally divided into two sibling directories under the parent `Assignments/` folder:

```text
<root_path>/
├── llm_gatewayV3/                 # Local LLM Gateway Subsystem (FastAPI Server)
│   ├── main.py                    # Gateway server entrypoint (running on port 8101)
│   ├── client.py                  # Client-side LLM connection client
│   ├── .env                       # Isolated upstream LLM API provider keys (Option B)
│   └── .gitignore                 # Version control ignores for sensitive env files
│
└── MPDAAgentLoop/                 # Core MPDA Agent Loop Repository (This Folder)
    ├── README.md                  # User-facing Execution Guide & target queries
    ├── handoff_notes.md           # Localized Knowledge Item (Handoff Notes)
    ├── requirements.txt           # Central Python packages (trafilatura, truststore, ddgs)
    └── src/                       # Core Agent Loop Code
        ├── agent.py               # Main wiring loop coordinator
        ├── memory.py              # Long-term factual memory & outcome recorder
        ├── perception.py          # Goal orchestrator & state tracker
        ├── decision.py            # Action selection & final text answering
        ├── action.py              # Client-side tool dispatcher via stdio transport
        ├── schemas.py             # Central Pydantic v2 boundary contracts
        ├── utils.py               # MCP session managers & gateway check utilities
        ├── logs.py                # Central structured logging & terminal formatter
        ├── .env                   # Local client credentials env file
        ├── sandbox/               # Sandboxed directory for file tools operations
        │   └── reminders/         # Subfolder for physical calendar reminder files
        ├── state/                 # Persistent state directory
        │   ├── memory.json        # Factual/preference long-term database JSON file
        │   └── artifacts/         # Folder for caching large fetch outputs as artifacts
        └── runs/                  # Structured logging run results folder
            └── <query>_<run_id>.json # Complete step-by-step JSON traces of execution
```

---

## 2. Cognitive Loop & Wiring

The loop coordinator [agent.py](file:///<root_path>/MPDAAgentLoop/src/agent.py) wires the modules together in an active feedback loop:

```mermaid
graph TD
    A[User Query] --> B[Memory: Long-term Fact Classification]
    B --> C[Perception: Decomposes Query & Tracks Bounded Goals]
    C --> D[Decision: Selects tool call or answers based on hits/history]
    D --> E[Action: Dispatches MCP Stdio Tool]
    E --> F[Memory: Records tool outcome]
    F --> C
```

---

## 3. The Logging System & High-Fidelity JSON Traces

Our logging system in [logs.py](file:///<root_path>/MPDAAgentLoop/src/logs.py) enforces a pure **Separation of Concerns** using Python's declarative **Decorator Pattern** to completely isolate logging from business logic:

* **Run Traces Initialization:**
  `logs.start_run(run_id, query)` creates a dedicated JSON trace log file inside `src/runs/<query>_<run_id>.json`.
* **Step Event Logging:**
  `logs.log_event(role, payload, terminal_msg)` appends a highly structured timestamped step event directly into the JSON trace timeline, while simultaneously outputting color-coded messages to standard output for terminal visibility.
* **Symmetrical Observability Decorators:**
  Decorators wrap all core cognitive methods to log reads, writes, and observations cleanly and symmetrically:
  * `@log_memory_remember`: Logs clean factual descriptors and keywords committed to durable storage.
  * `@log_memory_record_outcome`: Logs episodic tool outcomes recorded.
  * `@log_memory_read`, `@log_memory_filter`, `@log_memory_relevant`: Symmetrically log memory query results, overlap scores, or LLM-relevance lookups.
  * `@log_perception_observe`: Prints the current goals and their precise completed (`[done]`) or open (`[open]`) states inside Iteration headers.

---

## 4. Cognitive Boundary Contracts (`src/schemas.py`)

Every cognitive interface utilizes strict **Pydantic v2** contracts defined in [schemas.py](file:///<root_path>/MPDAAgentLoop/src/schemas.py). No raw dictionary passing is allowed:

* **`MemoryItem`:** Represents a durable fact, preference, or tool outcome, complete with keywords, descriptor, confidence scores, and a structured value payload.
* **`Goal`:** Imperative statements tracking `text`, `done` state, and optional attached `artifact_index` handles.
* **`Observation`:** A list of current active goals returned by the orchestrator.
* **`DecisionOutput`:** The reasoning endpoint containing either a structured `ToolCall` schema or a final plain-text `answer`.

---

## 5. Key Workarounds & Resilient System Fixes

Preserve and protect these critical corporate MDM and proxy SSL fixes inside `src/mcp_server.py`:

1. **MDM-Safe Scraping (`trafilatura`):** 
   Corporate profiles block launching dynamic Playwright headless browser executables. We migrated the `fetch_url` tool inside `mcp_server.py` to use pure Python **`trafilatura`** supported by `lxml_html_clean` under Python 3.14.5, which runs in under 100ms and bypasses MDM blocks.
2. **SSL Proxy Bypass (`truststore`):** 
   Corporate gateways (Zscaler/Netskope) performing SSL decryption break python network calls, throwing `CERTIFICATE_VERIFY_FAILED`. We injected `truststore.inject_into_ssl()` at the top of [mcp_server.py](file:///<root_path>/MPDAAgentLoop/src/mcp_server.py#L16), which automatically patches the Python SSL layer to use macOS's native **Security Framework** keychain cleanly and securely.
3. **Removing 500-Char Memory Truncation:** 
   Episodic summaries were previously sliced to 500 characters, making Decision blind to large search outputs. Truncation was removed from `record_outcome` value payloads so context integrity is fully preserved.
4. **Premature Done Auditing (Done-satisfaction):** 
   We added the `First-Run Open Rule` and `Prerequisite Artifact Caching Rule` to [perception.py](file:///<root_path>/MPDAAgentLoop/src/perception.py#L105) prompts. This separates memory *inputs* from execution *outcomes*, preventing early loop exits before Decision has a chance to answer.
5. **DRY-Compliant Calendar Reminders:**
   Exposed `create_calendar_reminder` tool inside [mcp_server.py](file:///<root_path>/MPDAAgentLoop/src/mcp_server.py#L221). It formats details and **fully delegates file creation internally to `create_file`**, maintaining DRY principles.
