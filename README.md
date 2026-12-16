# Gas Leak Triage Agent

An AI agent on Databricks that helps a gas distribution utility **triage leak reports**, with **memory in Lakebase**.

> Northfield Gas is a fictional utility. All data and documents are synthetic.

## The use case

A gas utility receives leak reports all day: customers who smell gas, leak survey crews, firefighters, contractors who hit a main.
Each report must be **graded** quickly and correctly, because the grade decides how fast a crew goes and who signs off:

| Grade | Meaning | Response |
|---|---|---|
| **Grade 1** | Hazardous now | Immediate: dispatch, make safe |
| **Grade 2** | Not hazardous now, but must be repaired | Scheduled: within 14 or 90 days |
| **Grade 3** | Not hazardous, expected to stay that way | Re-evaluate within 12 months |

For every report the agent gathers the facts, applies the utility's grading rules, and recommends a **grade, response time and approver**,
with a short memo and its sources. **The agent recommends. People decide.**

**Example: LK-26-0107.** A 6% LEL reading in open ground, 60 ft from a building, looks like a harmless Grade 3. The agent reads the
condition assessment of the gas main and finds corrosion pits up to 70% of the wall and an open Critical recommendation. It upgrades
the leak to **Grade 2, repair within 14 days, Distribution Engineer**. It also recalls a lesson the Riverside crews saved earlier about
that river crossing.

## The solution at a glance

```mermaid
flowchart LR
    U(["Leak specialist"]) --> APP["Leak Response Desk<br/>chat app"]
    APP --> AG["Leak Triage Agent"]
    AG --> DATA["Databricks data and AI"]
    AG <--> MEM[("Lakebase<br/>memory")]
    AG -.-> ML["MLflow<br/>traces and evaluation"]
```

- **Leak Response Desk:** a chat app (Databricks App) where specialists talk to the agent.
- **Leak Triage Agent:** a LangGraph agent that reasons with Claude (Databricks Foundation Model API).
- **Databricks data and AI:** the tables, rules, documents and history the agent uses, all governed by Unity Catalog.
- **Lakebase:** Databricks' managed Postgres, where the agent keeps its memory.
- **MLflow:** records every step of every answer, and measures the agent's quality.

## How the agent is built

### The agent's steps

The agent is a LangGraph graph with two paths. If the message names a leak report (for example *"Triage LK-26-0107"*), it runs a
triage. Otherwise it simply chats, using the same tools.

```mermaid
flowchart TD
    M(["Message"]) --> Q{"Names a<br/>leak report?"}
    Q -- Yes --> I["Intake<br/>load the report, run the rules,<br/>recall memories"]
    I --> R["Research<br/>decide what else to check"]
    R <--> T["Tools"]
    R --> D["Decide<br/>grade, response time,<br/>approver, memo"]
    Q -- No --> C["Chat"]
    C <--> T
    C --> A(["Answer"])
    D --> A
```

### The tools and what they connect to

```mermaid
flowchart LR
    AG(("Agent")) --> T1["Leak reports"] --> S1[("Unity Catalog tables")]
    AG --> T2["Grading rules"] --> S2["Unity Catalog function"]
    AG --> T3["Standards and<br/>condition assessments"] --> S3["AI Search"]
    AG --> T4["Leak and incident history"] --> S4["Genie"]
    AG --> T5["Memories"] --> S5[("Lakebase")]
```

| Tool | What it does | Where the data lives |
|---|---|---|
| `get_leak_report`, `list_open_leaks` | Read a report and its gas main, list the triage queue | Unity Catalog tables |
| `check_leak_grade` | Apply the grading rules, the same way every time | Unity Catalog SQL function `leak_grade_check` |
| `search_gas_standards`, `get_condition_assessment` | Find the right clause of a standard, read a main's condition report | AI Search (Vector Search) index |
| `ask_leak_history_genie` | Ask about past leaks and incidents in plain language | Genie space |
| `recall_memories`, `save_memory` | Recall or save district lessons and user preferences | Lakebase |

### The grading rules

The rules live in **one governed Unity Catalog function**, `leak_grade_check(report_id)`, so the agent, dashboards and SQL users all
get the same answer.

| Rules | When they fire | Effect |
|---|---|---|
| **L-G1A to L-G1D** | Gas in a building, a confined space at 80% LEL or more, ignited or blowing gas, excavation damage, high readings next to a building | **Grade 1** |
| **L-G2A to L-G2D** | Gas in a confined space, high readings under paving, any reading within 15 ft of a building, a high-pressure main | **Grade 2**, repair within 90 days |
| **L-P1 to L-P5** | A school or hospital nearby, an old cast iron or bare steel main, repeated leaks, a large customer outage on isolation, a main in poor condition | Raises the grade (or shortens the repair to 14 days) and the approver |

L-P5 (main in poor condition) needs the condition assessment report, so the function flags it and the agent reads the report.
That's how LK-26-0107 is caught.

## How the memory works

The agent remembers two kinds of things in Lakebase:

```mermaid
flowchart LR
    AG(("Agent")) <--> ST["Short-term memory<br/>the conversation"]
    AG <--> LT["Long-term memory<br/>lessons and preferences"]
    ST --> LB[("Lakebase")]
    LT --> LB
```

| | Short-term memory | Long-term memory |
|---|---|---|
| **What** | Everything in one conversation: messages, tool results, the latest recommendation | Facts that last: district lessons learned, a user's preferences, past triages |
| **Why** | Follow-up questions work, and conversations can be reopened later | The agent gets better with experience, and adapts to each user |
| **Example** | *"If the section is replaced next week, who signs off?"* is answered without re-reading anything | *"Check the cathodic protection survey before grading a leak near the river crossing as Grade 3"* |
| **Built with** | LangGraph `CheckpointSaver` | LangGraph `DatabricksStore`, with semantic search (pgvector) |

Long-term memories are found **by meaning**, not keywords: a triage of "a leak on the steel main near the river" finds the lesson about
"cathodic protection at the Bridge Street river crossing". To teach the agent, just tell it: *"Remember that I want memos as 5 bullet
points"* or *"Remember that in Old Town the Market Street main needs a two-person crew for joint repairs."*

Memory adds context, never overrides the rules: a lesson can add a check or an action, but it can't downgrade a grade.

**Privacy.** Each user sees only their own conversations and preferences. This is enforced by row-level security in Lakebase, not just
by the app. District lessons are shared on purpose, as team knowledge. Email addresses are masked in MLflow traces, and conversations
are deleted after 90 days without activity.

## Try it

In the app:

1. Click **Which leak reports are waiting for triage?**
2. Type **Triage LK-26-0107** and watch the agent upgrade it from Grade 3 to Grade 2.
3. Ask a follow-up: *"If the 140 ft section is replaced next week, who signs off?"*
4. Say *"Remember that I want memos as a one-line bottom line and 5 bullets"*, then **Triage LK-26-0114**: the memo follows your format.
5. Reload the page and reopen the conversation from the sidebar. It comes back from Lakebase.

## What's in the repo

| File | What it is |
|---|---|
| `00_Setup/` | Creates the synthetic data and the Lakebase memory, fills in your workspace values |
| `01_Explore_the_Network_and_Leak_Data` | The leak reports, gas mains, documents and history |
| `02_Governed_Leak_Grading_Rules` | The grading rules as a Unity Catalog function |
| `03_Build_the_Agent_with_Lakebase_Memory` | Run the agent, see its trace and memory, register it in Unity Catalog |
| `04_Evaluate_the_Agent` | Measure quality with MLflow judges |
| `05_Leak_Response_Desk_App/` | The chat app (Databricks App) |
| `leak_triage_agent.py` | The agent itself, shared by the notebooks and the app |

## Set it up

You need a Unity Catalog catalog, a serverless SQL warehouse, and the `databricks-claude-sonnet-5-5` and `databricks-gte-large-en`
model endpoints.

1. **Data:** `python 00_Setup/Create_Demo_Data.py --profile <profile> --warehouse <warehouse-id> --catalog <catalog>`
2. **AI Search:** create a Delta Sync index `gas_document_chunks_index` on `gas_document_chunks` (column `chunk_text`, model `databricks-gte-large-en`).
3. **Genie:** create a space over `districts`, `mains`, `leak_reports`, `leak_history` and `gas_incidents`.
4. **Lakebase:** run the notebook `00_Setup/Create_Lakebase_Memory`. It creates the project `gas-leak-triage-memory` with a small
   compute (**0.5 to 1 CU**, scales to zero after 5 idle minutes) and turns on `pgvector`.
5. **Configure:** `python 00_Setup/Configure.py --catalog <catalog> --warehouse <warehouse-id> --genie-space <space-id> --out <folder>`
   writes a copy of the project with your values in place of `YOUR_CATALOG`, `YOUR_WAREHOUSE_ID` and `YOUR_GENIE_SPACE_ID`.
6. **App:** upload that folder and create a Databricks App from `05_Leak_Response_Desk_App`. Give it the resources `sql-warehouse`,
   `genie-space`, `experiment`, both model endpoints and the Lakebase `postgres` resource, and grant its service principal `USE CATALOG`,
   plus `USE SCHEMA`, `SELECT` and `EXECUTE` on `gas_leak_triage`. On first start the app sets up its memory tables and security.
