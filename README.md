# Gas Leak Triage Agent, with Lakebase memory

**Northfield Gas is a fictional gas distribution utility. All data and documents in this demo are synthetic.**

Every day a gas distribution utility receives leak reports: customers who smell gas, leak survey crews, firefighters, contractors who hit a
main. Each one has to be **graded** fast and correctly. The grade decides whether a crew goes now or the leak is scheduled, and who signs off.
This demo builds an AI agent that prepares that triage. It reads the leak report, applies the utility's leak grading rules, checks the
condition of the gas main and its leak and incident history, and recalls what field crews have learned in that district.
It then recommends **Grade 1 / Grade 2 / Grade 3**, a response time and the approver, and writes a memo.
**The responder and the approver always decide. The agent only recommends.**

The agent **remembers** in **Lakebase**, Databricks' managed Postgres:
- **Conversations:** every triage is saved. Reopen it later and keep asking questions.
- **Lessons learned per district:** for example, "check the cathodic protection survey before grading a leak near the river crossing".
  The agent recalls them by meaning, not keywords.
- **Your preferences:** for example, "I want memos as 5 bullet points". They apply to every future triage you run.

## How the agent works

### The big picture

```mermaid
flowchart LR
    USER(["Leak specialist"]) --> APP["Leak Response Desk<br/>chat app (Databricks App)"]
    APP --> AGENT["Leak Triage Agent<br/>(LangGraph)"]
    AGENT --> DBX["Databricks data and AI<br/>Unity Catalog, AI Search,<br/>Genie, Claude"]
    AGENT <--> LB[("Lakebase<br/>memory")]
    AGENT -.-> MLF["MLflow<br/>traces and evaluation"]
```

### How a message is handled

```mermaid
flowchart LR
    MSG(["Your message"]) --> Q{"Does it name<br/>a leak report?"}
    Q -- "Yes" --> TRIAGE["Triage the leak<br/>gather facts, apply rules"]
    TRIAGE --> DEC(["Grade 1 / 2 / 3<br/>response time, approver, memo"])
    Q -- "No" --> CHAT["Chat<br/>answer using tools"]
    CHAT --> ANS(["Answer"])
```

Before answering, the agent loads the conversation from Lakebase, so follow-up questions know everything said earlier.

### The agent and its connectors

```mermaid
flowchart LR
    AGENT(("Leak Triage<br/>Agent"))
    AGENT -.->|"reasons with"| LLM["Claude Sonnet<br/>Foundation Model API"]

    AGENT --> T1["get_leak_report<br/>list_open_leaks"]
    T1 --> C1[("Unity Catalog tables<br/>leak reports, mains")]

    AGENT --> T2["check_leak_grade"]
    T2 --> C2["Unity Catalog function<br/>leak_grade_check"]

    AGENT --> T3["search_gas_standards<br/>get_condition_assessment"]
    T3 --> C3["AI Search<br/>standards and condition assessments"]

    AGENT --> T4["ask_leak_history_genie"]
    T4 --> C4["Genie Agent<br/>leak and incident history"]

    AGENT --> T5["recall_memories<br/>save_memory"]
    T5 --> C5[("Lakebase<br/>district lessons and preferences")]

    classDef tool fill:#FFF1EE,stroke:#FF3621,color:#1B3139
    class T1,T2,T3,T4,T5 tool
```

The red boxes are the agent's tools. Each one reaches a single governed Databricks service, so access is controlled by Unity Catalog and
Lakebase permissions.

### The grading rules

The rules come from the (fictional) *Leak Classification and Response Standard v5.0* and live in one governed Unity Catalog function,
`leak_grade_check(report_id)`, so they give the same answer every time:

| Rules | Meaning | Effect |
|---|---|---|
| **L-G1A to L-G1D** | Gas inside a building or its foundation; at or above 80% LEL in a manhole or vault; ignited, blowing or audible gas, or excavation damage; at or above 80% LEL within 5 ft of a building | **Grade 1**: dispatch now, make safe, continuous action |
| **L-G2A to L-G2D** | 20-80% LEL in a confined space; at or above 40% LEL under paving; any reading within 15 ft of a building; any leak on a main above 60 psig | **Grade 2**: scheduled repair |
| **L-P1 to L-P5** (priority factors) | School, hospital or care home within 300 ft; cast iron or bare steel main; 3+ leaks on the main in 5 years; isolation would cut more than 500 customers; the main's condition assessment shows grade D/E or an open Critical recommendation | Upgrades a Grade 3 to Grade 2, shortens a Grade 2 repair from 90 to 14 days, and raises the approver |

L-P5 needs the main's condition assessment report, so the function flags it as a manual check and the agent reads the report.
**LK-26-0107** shows why: 6% LEL in open ground, 60 ft from a building, looks like a Grade 3. The condition assessment of its main shows
corrosion pits up to 70% of the wall and an open Critical recommendation, so the leak must be Grade 2, repaired within 14 days.

## Follow the demo in this order

| Step | File | What you will see |
|---|---|---|
| 0 | `00_Setup/` | One-time setup: create the synthetic data, fill in your workspace values, seed the memory (see **Set it up in your workspace** below) |
| 1 | `01_Explore_the_Network_and_Leak_Data` | The 14 open leak reports, the gas mains, the documents behind AI Search, the history behind Genie |
| 2 | `02_Governed_Leak_Grading_Rules` | The grading rules as one governed Unity Catalog function, `leak_grade_check` |
| 3 | `03_Build_the_Agent_with_Lakebase_Memory` | Run the LangGraph agent, see the MLflow trace, continue the conversation, teach it a preference, look inside Lakebase, register the agent |
| 4 | `04_Evaluate_the_Agent` | Measure quality with code checks and custom LLM judges written in plain language |
| 5 | `05_Leak_Response_Desk_App/` | The Databricks App leak specialists use (see the script below) |
| - | `leak_triage_agent.py` | The agent itself (one Python file, shared by the notebooks and the app) |

## Try it in the app: a 5-minute script
1. Click **Which leak reports are waiting for triage?** to see the queue, then type **Triage LK-26-0107** (or click it in the sidebar).
   By the numbers it is a Grade 3, but the agent reads the main's condition assessment and finds an open Critical corrosion finding.
   It recommends **Grade 2, repair within 14 days, Distribution Engineer**, and adds the Riverside crews' lesson about the river crossing.
2. Ask a follow-up: *"If the 140 ft section is replaced next week, what happens to this leak and who signs off?"*
3. Then say: *"Remember that I want memos as a one-line bottom line, then at most 5 bullet points."*
4. In the same chat, type **Triage LK-26-0114** (gas odor inside a 300-unit building). It's a Grade 1 with an Operations Manager sign-off,
   because isolating the main would cut 650 customers. The memo now uses your format.
5. Teach it a district fact: *"Remember that in Old Town the Market Street cast iron main needs a two-person crew for any joint repair."*
6. Reload the page and pick the conversation under **Your conversations**. It is restored from Lakebase, so you can keep going.
7. Give the answer a thumbs up or down. It is saved on the MLflow trace for evaluation.

## How the memory works

The agent has two kinds of memory, both stored in **Lakebase** (managed Postgres): project `gas-leak-triage-memory`, branch
`production`, database `databricks_postgres`, schema `agent_memory`.

| | Short-term memory | Long-term memory |
|---|---|---|
| **What it remembers** | Everything in one conversation: messages, tool results, the leak under triage, the latest recommendation | Facts that outlive a conversation: district lessons learned, your preferences, past triages |
| **Scope** | One conversation (`thread_id`) | Shared across conversations, organised in namespaces |
| **Built with** | LangGraph `CheckpointSaver` (`databricks-langchain`) | LangGraph `DatabricksStore` (`databricks-langchain`), with pgvector and the `databricks-gte-large-en` embedding model |
| **Lakebase tables** | `checkpoints`, `checkpoint_writes`, `checkpoint_blobs`, plus `conversation_owners` (who owns each conversation) | `store` (JSON values), `store_vectors` (embeddings for semantic search) |

```mermaid
flowchart LR
    MSG(["New message"]) --> LOAD["Load the conversation<br/>(short-term memory)"]
    LOAD --> RECALL["Recall district lessons,<br/>preferences, past triages<br/>(long-term memory)"]
    RECALL --> WORK["Triage or chat"]
    WORK --> SAVE["Save the new state,<br/>the triage log entry<br/>and anything to remember"]
    SAVE --> LB[("Lakebase")]
    LB -.-> LOAD
```

### Short-term memory: conversations

Every conversation has a `thread_id`, for example `chat-2dc0799711c5`. After every step of the graph, LangGraph saves a checkpoint of the
conversation to Lakebase. When the next message arrives, the agent loads the latest checkpoint, so it knows everything said and
found so far, even after the app restarts or when the conversation is reopened days later from the sidebar.

Example, in one conversation:

> **You:** Triage LK-26-0107
> **Agent:** *LK-26-0107: Grade 2, repair within 14 days.* The deterministic rules gave a preliminary Grade 3, but the L-P5 check upgrades
> it: condition assessment MCA-2026-044 grades main ST-1405 **D**, with corrosion pits up to 70% of the wall at dig 2 on this grass bank,
> and Critical recommendation R1 is still open. Approver: **Distribution Engineer**...
>
> **You:** If the 140 ft section is replaced next week, what happens to this leak and who signs off?
> **Agent:** Replacing the 140 ft section next week would repair the leak, inside the 14-day window. The grade stays at Grade 2 until the
> repair is done and verified. Confirm the leak location (the grass bank west of the bridge, dig 2) falls inside the replaced section...

The second answer doesn't fetch the leak report or the condition assessment again. They are already in the conversation's saved state.

### Long-term memory: what the agent knows across conversations

Long-term memories are JSON items in namespaces. Each item has a `note` (one sentence). That note is embedded, so the agent finds
memories **by meaning**: a search for "leak on the steel main near the river" finds the note about "cathodic protection at the Bridge
Street river crossing".

| Namespace | What is in it | Written by | Read by |
|---|---|---|---|
| `("district", "<id>")`, e.g. `("district", "D1")` | Lessons learned by field crews in a district | The app on first start (6 seeded lessons); the agent's `save_memory` tool when you ask it to remember a district fact | Every triage of a leak in that district (top 5 matches for the report's source, reading location, pipe material and address); the `recall_memories` tool |
| `("user", "<your user key>")` | Your preferences (private: only you can read or write them) | The agent's `save_memory` tool when you state a preference | Every triage you run (top 5); the `recall_memories` tool |
| `("triage", "<report>")`, e.g. `("triage", "LK-26-0107")` | One entry per triage: grade, response time, approver, rules, who and when | The agent, after each triage | The next triage of the same report (last 3) |

Your user key is a hash of your email, for example `u_3f9c2a71d04e8b65c1a7e9d2f0b48c16`, so the email itself isn't stored in
namespaces. Your conversation list is the `conversation_owners` table (see **Privacy** below).

**Example: a district lesson changes a triage.** A seeded lesson for Riverside (D1), as stored in `agent_memory.store`:

```json
{
  "prefix": "district.D1",
  "key": "seed-d1-cp-check",
  "value": {
    "note": "Riverside steel mains near the Bridge Street river crossing lost cathodic protection after the 2025 rectifier outage; check the latest CP survey and condition assessment before grading any leak on that section as Grade 3.",
    "author": "M. Alvarez (Corrosion Technician, D1)",
    "created_at": "2026-11-20 09:00 UTC",
    "source": "seeded lesson learned"
  }
}
```

When you triage LK-26-0107 (a leak on that section), the agent recalls the lesson at the start of the triage. It lists it under
**Remembered from Lakebase**: *"Check the latest CP survey and condition assessment before grading any leak on that section as Grade 3.
This is why the condition assessment was read and the preliminary Grade 3 was upgraded."*

**Example: teaching the agent a district fact.**

> **You:** Remember that in Old Town the Market Street cast iron main needs a two-person crew for any joint repair.
> **Agent:** **Bottom line: Saved to Old Town (D2) district memory.** Saved note: "In Old Town (D2), the Market Street cast iron main needs
> a two-person crew for any joint repair." It will be recalled in future D2 triages, such as LK-26-0101 and LK-26-0111 (Market St, CI-2215).

The agent called `save_memory(scope="district", district_id="D2", ...)`.

**Example: teaching the agent a preference.**

> **You:** Remember that I want memos as a one-line bottom line, then at most 5 bullet points.
> **Agent:** I saved your preference. From now on, memos will start with a one-line bottom line and have at most 5 bullet points.

The next triage in any of your conversations follows it. For LK-26-0114 (gas odor inside a 300-unit building) the memo starts:

> **Bottom line: Grade 1, Immediate. Gas inside a building (L-G1A, 3.0% LEL). The Operations Manager must approve because isolation
> would cut 650 customers (L-P4).**

Other users are not affected, because the preference is stored under your own namespace.

### What memory can and cannot do

- Memory adds **context and actions**. It never overrides the governed rules in `leak_grade_check`. A remembered lesson can add a
  check or a notification, but it can't downgrade a Grade 2 to a Grade 3.
- The agent saves a memory **only when you ask** it to remember something, or when you state a lasting preference or district fact.
  It tells you what it saved.
- The agent lists the memories it used in each recommendation (**Remembered from Lakebase**), so specialists can see why it added an action.
- Evaluation runs (`04_Evaluate_the_Agent`) don't write to the triage log (`save_review=False`), so test runs don't show up as past triages.

### Look inside or reset the memory

Query the tables from the Lakebase SQL editor (or `psql`):

```sql
-- all long-term memories, newest first
SELECT prefix AS namespace, key, value->>'note' AS note, value->>'author' AS author, updated_at
FROM agent_memory.store ORDER BY updated_at DESC;

-- lessons learned for one district
SELECT value->>'note' AS lesson FROM agent_memory.store WHERE prefix = 'district.D1';

-- every conversation, its owner (hashed) and last activity
SELECT thread_id, owner_key, title, updated_at FROM agent_memory.conversation_owners ORDER BY updated_at DESC;
```

Or use the agent module from a notebook:

```python
import leak_triage_agent as A

ME = "you@company.com"
A.recall(("district", "D1"), "leak on the steel main near the river")   # semantic search in one namespace
A.remember(("district", "D2"), "Market Street cast iron needs a two-person crew for joint repairs", ME)
with A.as_user(ME):                                                       # private memories need your identity
    A.recall(A.user_ns(ME), "memo format")
A.memory_store().delete(("district", "D2"), "<key>")                    # forget one memory
A.list_conversations(ME)                                                  # your conversations
A.delete_conversation("chat-2dc0799711c5", ME)                          # delete one of them (owner only)
```

## Privacy: who can see which conversation

Users can't see each other's conversations or private preferences, and conversations can't get mixed up. Five controls make sure of it.

| Control | How it works |
|---|---|
| **1. Every conversation has an owner** | The first message claims a conversation for the signed-in user (table `agent_memory.conversation_owners`). Every later load, message or delete checks that owner first and fails with `ConversationAccessError` otherwise. The Model Serving wrapper goes through the same checks. |
| **2. A stable, private identity** | The app takes the user from the identity the Databricks Apps proxy adds after workspace sign-in. Without one it refuses the request; there is no shared fallback user. Users are keyed by a SHA-256 hash of their normalised email (`u_3f9c2a71…`). The hash is stable, case-insensitive, never collides like `a.b@…` and `a_b@…` would, and doesn't reveal the email. |
| **3. Row-level security in Lakebase** | Every memory table has forced Postgres row-level security. Each database connection carries the acting user's key, and the policies only return that user's conversations and private memories. The rules hold even for the app's own database identity, so a bug in the app can't return someone else's rows. |
| **4. Trace hygiene** | MLflow traces mask every email address (`GAS_TRACE_REDACTION=emails`, the default). With `content`, all message text is hidden too, keeping only structure, timings and tool names. Trace tags carry the hashed key, not the email. Only the experiment's owner, workspace admins and the app can read traces. |
| **5. Retention** | Users can delete a conversation from the sidebar. Conversations with no activity for `GAS_CONVERSATION_TTL_DAYS` days (default 90) are deleted automatically when the app starts. |

**What is shared on purpose:** district lessons learned (team knowledge, with the author recorded) and the triage log (who graded what,
for audit). These stay visible to every user.

**Who else can see the data:** Lakebase project owners and workspace admins (`databricks_superuser`) bypass row-level security, as
break-glass access. Limit who gets that role on the Lakebase project.

**Proven at every start:** the app runs an isolation self-test as its own database identity, with two throwaway users. The result
appears in the app logs:

```
[warmup] row-level security enabled on conversations and private memories
[warmup] retention: deleted 0 conversations inactive for 90+ days
[warmup] isolation self-test: PASSED {'owner_sees_own_conversation': True, 'other_user_cannot_read_conversation': True,
  'other_user_cannot_list_it': True, 'other_user_cannot_see_owner_row': True, 'other_user_cannot_take_over': True,
  'other_user_cannot_read_private_memory': True, 'other_user_cannot_write_private_memory': True, 'passed': True}
[warmup] seeded 6 district lessons learned
```

## Set it up in your workspace

You need a Unity Catalog catalog you can create schemas in, a serverless SQL warehouse, and access to the
`databricks-claude-sonnet-5-5` and `databricks-gte-large-en` Foundation Model endpoints.

| Step | What to do | Creates |
|---|---|---|
| 1 | `python 00_Setup/Create_Demo_Data.py --profile <profile> --warehouse <warehouse-id> --catalog <catalog>` | Schema `gas_leak_triage`: tables, the `leak_grade_check` function, the evaluation set |
| 2 | Create an AI Search (Vector Search) endpoint and a Delta Sync index `gas_document_chunks_index` on `gas_document_chunks` (embedding column `chunk_text`, model `databricks-gte-large-en`) | Document search for the agent |
| 3 | Create a Genie space over `districts`, `mains`, `leak_reports`, `leak_history`, `gas_incidents` | The Leak & Asset History Genie Agent |
| 4 | Create a Lakebase project `gas-leak-triage-memory`, then run `CREATE EXTENSION IF NOT EXISTS vector;` in its `databricks_postgres` database | The agent's memory |
| 5 | `python 00_Setup/Configure.py --catalog <catalog> --warehouse <warehouse-id> --genie-space <genie-space-id> --out <folder>` | A copy of the project with your values filled in |
| 6 | Upload that folder to your workspace and create a Databricks App from its `05_Leak_Response_Desk_App` subfolder | The Leak Response Desk chat app |

The app needs these resources: `sql-warehouse` (Can use), `genie-space` (Can run), `experiment` (Can edit), both serving endpoints
(Can query), and the Lakebase `postgres` resource on branch `production` (Can connect and create). Also grant the app's
service principal `USE CATALOG` on your catalog and `USE SCHEMA, SELECT, EXECUTE` on `gas_leak_triage`. On first start the app creates
its `agent_memory` schema in Lakebase, turns on row-level security and seeds the district lessons learned.

Placeholders used in the code: `YOUR_CATALOG`, `YOUR_WAREHOUSE_ID`, `YOUR_GENIE_SPACE_ID` (step 5 replaces them).
Every other setting (schema, index, Lakebase project, models) has a default in `leak_triage_agent.py` and can be changed with the `GAS_*`
environment variables.
