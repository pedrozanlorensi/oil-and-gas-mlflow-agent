# Oil & Gas Permit Risk Agent, with Lakebase memory

**Meridian Basin Energy is a fictional company. All data and documents in this demo are synthetic.**

Before maintenance work starts on a gas plant, pipeline or offshore platform, an HSE reviewer has to approve a **permit to work**.
This demo builds an AI agent that prepares that review. It reads the permit request, applies the company's Permit-to-Work rules,
checks the equipment's latest inspection report and the site's incident history, and recalls lessons learned at the site.
It then recommends **Approve / Escalate / Reject**, names the person who must approve, and writes a memo.
**The permit authority always decides. The agent only recommends.**

The agent **remembers** in **Lakebase**, Databricks' managed Postgres:
- **Conversations:** every review is saved. Reopen it later and keep asking questions.
- **Lessons learned per site:** for example, "after flange work on launcher LR-301, do a pressure-hold leak test". The agent recalls them by meaning, not keywords.
- **Reviewer preferences:** for example, "I want memos as 5 bullet points". They apply to every future review.

## How the agent works

### The big picture

```mermaid
flowchart LR
    USER(["HSE reviewer"]) --> APP["Permit Risk Desk<br/>chat app (Databricks App)"]
    APP --> AGENT["Permit Risk Agent<br/>(LangGraph)"]
    AGENT --> DBX["Databricks data and AI<br/>Unity Catalog, AI Search,<br/>Genie, Claude"]
    AGENT <--> LB[("Lakebase<br/>memory")]
    AGENT -.-> MLF["MLflow<br/>traces and evaluation"]
```

### How a message is handled

```mermaid
flowchart LR
    MSG(["Your message"]) --> Q{"Does it name<br/>a permit?"}
    Q -- "Yes" --> REVIEW["Review the permit<br/>gather facts, apply rules"]
    REVIEW --> DEC(["Approve / Escalate / Reject<br/>+ memo"])
    Q -- "No" --> CHAT["Chat<br/>answer using tools"]
    CHAT --> ANS(["Answer"])
```

Before answering, the agent loads the conversation from Lakebase, so follow-up questions know everything said earlier.

### The agent and its connectors

```mermaid
flowchart LR
    AGENT(("Permit Risk<br/>Agent"))
    AGENT -.->|"reasons with"| LLM["Claude Sonnet<br/>Foundation Model API"]

    AGENT --> T1["get_permit<br/>list_open_permits"]
    T1 --> C1[("Unity Catalog tables<br/>permits, equipment")]

    AGENT --> T2["check_permit_rules"]
    T2 --> C2["Unity Catalog function<br/>ptw_check"]

    AGENT --> T3["search_hse_documents<br/>get_inspection_report"]
    T3 --> C3["AI Search<br/>standards and inspection reports"]

    AGENT --> T4["ask_operations_genie"]
    T4 --> C4["Genie Agent<br/>permit and incident history"]

    AGENT --> T5["recall_memories<br/>save_memory"]
    T5 --> C5[("Lakebase<br/>site lessons and preferences")]

    classDef tool fill:#FFF1EE,stroke:#FF3621,color:#1B3139
    class T1,T2,T3,T4,T5 tool
```

The red boxes are the agent's tools. Each one reaches a single governed Databricks service, so access is controlled by Unity Catalog and Lakebase permissions.

## Follow the demo in this order

| Step | File | What you will see |
|---|---|---|
| 0 | `00_Setup/` | One-time setup: create the synthetic data, fill in your workspace values, seed the memory (see **Set it up in your workspace** below) |
| 1 | `01_Explore_the_Operations_Data` | The 14 permit requests, the equipment register, the documents behind AI Search, the history behind Genie |
| 2 | `02_Governed_Permit_Rules` | The Permit-to-Work rules as one governed Unity Catalog function, `ptw_check`, with the same answer every time |
| 3 | `03_Build_the_Agent_with_Lakebase_Memory` | Run the LangGraph agent, see the MLflow trace, continue the conversation, teach it a preference, look inside Lakebase, register the agent |
| 4 | `04_Evaluate_the_Agent` | Measure quality with code checks and custom LLM judges written in plain language |
| 5 | `05_Permit_Risk_Desk_App/` | The Databricks App reviewers use (see the script below) |
| - | `permit_risk_agent.py` | The agent itself (one Python file, shared by the notebooks and the app) |

## Try it in the app: a 5-minute script
1. Click **Which permits are waiting for review?** to see the queue, then type **Review PTW-26-0107** (or click it in the sidebar).
   The permit passes every numeric rule, but the agent reads the inspection report: the pipe wall is below its minimum thickness and a
   Critical repair is still open. It recommends **Escalate to the Site Manager** and adds the site's pressure-test lesson from memory.
2. Ask a follow-up: *"If Integrity approves the fitness-for-service assessment tomorrow, what changes?"*
3. Then say: *"Remember that I want memos as a one-line bottom line, then at most 5 bullet points."*
4. In the same chat, type **Review PTW-26-0106** (a night well intervention). The memo now uses your format, and the well pad's
   "no night crane lifts" lesson appears.
5. Teach it a site fact: *"Remember that at CS07 the K-201 area needs a second gas tester during winter."* It is saved as a lesson for that site.
6. Reload the page and pick the conversation under **Your conversations**. It is restored from Lakebase, so you can keep going.
7. Give the answer a thumbs up or down. It is saved on the MLflow trace for evaluation.

## How the memory works

The agent has two kinds of memory, both stored in **Lakebase** (managed Postgres): project `og-permit-desk-memory`, branch
`production`, database `databricks_postgres`, schema `agent_memory`.

| | Short-term memory | Long-term memory |
|---|---|---|
| **What it remembers** | Everything in one conversation: messages, tool results, the permit under review, the latest recommendation | Facts that outlive a conversation: site lessons learned, reviewer preferences, past reviews |
| **Scope** | One conversation (`thread_id`) | Shared across conversations, organised in namespaces |
| **Built with** | LangGraph `CheckpointSaver` (`databricks-langchain`) | LangGraph `DatabricksStore` (`databricks-langchain`), with pgvector and the `databricks-gte-large-en` embedding model |
| **Lakebase tables** | `checkpoints`, `checkpoint_writes`, `checkpoint_blobs`, plus `conversation_owners` (who owns each conversation) | `store` (JSON values), `store_vectors` (embeddings for semantic search) |

```mermaid
flowchart LR
    MSG(["New message"]) --> LOAD["Load the conversation<br/>(short-term memory)"]
    LOAD --> RECALL["Recall site lessons,<br/>preferences, past reviews<br/>(long-term memory)"]
    RECALL --> WORK["Review or chat"]
    WORK --> SAVE["Save the new state,<br/>the review log entry<br/>and anything to remember"]
    SAVE --> LB[("Lakebase")]
    LB -.-> LOAD
```

### Short-term memory: conversations

Every conversation has a `thread_id`, for example `chat-2dc0799711c5`. After every step of the graph, LangGraph saves a checkpoint of the
conversation to Lakebase. When the next message arrives, the agent loads the latest checkpoint, so it knows everything said and
found so far, even after the app restarts or when the conversation is reopened days later from the sidebar.

Example, in one conversation:

> **You:** Review PTW-26-0107
> **Agent:** *Escalate to the Site Manager.* W-R6 is triggered: inspection report AIR-2026-117 grades the launcher **D** and Critical recommendation R1 (no flange bolting until the fitness-for-service assessment is approved) is still open...
>
> **You:** If Integrity approves the fitness-for-service assessment tomorrow, what changes?
> **Agent:** The recommendation stays **Escalate to the Site Manager**. Approving the FFS resolves R1, the main blocker, but W-R6 still triggers on the grade D...

The second answer doesn't fetch the permit or the report again. They are already in the conversation's saved state.

### Long-term memory: what the agent knows across conversations

Long-term memories are JSON items in namespaces. Each item has a `note` (one sentence). That note is embedded, so the agent finds
memories **by meaning**: a search for "flange work on the launcher" finds the note about "pressure-hold leak test after flange work".

| Namespace | What is in it | Written by | Read by |
|---|---|---|---|
| `("facility", "<site>")`, e.g. `("facility", "PL3")` | Lessons learned at a site | The app on first start (6 seeded lessons); the agent's `save_memory` tool when you ask it to remember a site fact | Every review of a permit at that site (top 5 matches for the permit's work type, title and equipment); the `recall_memories` tool |
| `("user", "<your user key>")` | Your preferences (private: only you can read or write them) | The agent's `save_memory` tool when you state a preference | Every review you run (top 5); the `recall_memories` tool |
| `("reviews", "<permit>")`, e.g. `("reviews", "PTW-26-0107")` | One entry per review: decision, approver, rules, who and when | The agent, after each review | The next review of the same permit (last 3) |

Your user key is a hash of your email, for example `u_3f9c2a71d04e8b65c1a7e9d2f0b48c16`, so the email itself isn't stored in
namespaces. Your conversation list is the `conversation_owners` table (see **Privacy** below).

**Example: a site lesson changes a review.** A seeded lesson for the PL3 pipeline, as stored in `agent_memory.store`:

```json
{
  "prefix": "facility.PL3",
  "key": "seed-pl3-pressure-test",
  "value": {
    "note": "After any flange or door work on pig launcher LR-301, operations require a pressure-hold leak test before the launcher is returned to service (lesson from the 2025 door seal leak, INC-25-0902).",
    "author": "D. Fournier (Pipeline Supervisor)",
    "created_at": "2026-11-20 09:00 UTC",
    "source": "seeded lesson learned"
  }
}
```

When you review PTW-26-0107 (flange work on LR-301), the agent recalls it at the start of the review. It lists the lesson under
**Remembered from Lakebase** and adds *"carry out a pressure-hold leak test after the flange work"* to the conditions before work starts.

**Example: teaching the agent a site fact.**

> **You:** Remember that at CS07 the K-201 area needs a second gas tester during winter.
> **Agent:** I saved this as a facility memory for **CS07**: "At CS07, the K-201 area requires a second gas tester during winter." Future reviews at CS07 will recall it.

The agent called `save_memory(scope="facility", facility_id="CS07", ...)`. The next review of any CS07 permit near K-201 (for
example PTW-26-0114, weld repair on the K-201 discharge piping) will bring it up.

**Example: teaching the agent a preference.**

> **You:** Remember that I want memos as a one-line bottom line, then at most 5 bullet points.
> **Agent:** I saved this preference to your personal memory. I'll use that format in future reviews.

From then on, every review you run, in any conversation, starts with a line like
*"**Bottom line:** Escalate to the Site Manager..."* followed by at most five bullets. Other reviewers are not affected, because the
preference is stored under your own namespace.

### What memory can and cannot do

- Memory adds **context and conditions**. It never overrides the governed rules in `ptw_check`. A remembered lesson can add a
  control before work starts, but it can't turn an Escalate into an Approve.
- The agent saves a memory **only when you ask** it to remember something, or when you state a lasting preference or site fact.
  It tells you what it saved.
- The agent lists the memories it used in each recommendation (**Remembered from Lakebase**), so reviewers can see why it added a condition.
- Evaluation runs (`04_Evaluate_the_Agent`) don't write to the review log (`save_review=False`), so test runs don't show up as past reviews.

### Look inside or reset the memory

Query the tables from the Lakebase SQL editor (or `psql`):

```sql
-- all long-term memories, newest first
SELECT prefix AS namespace, key, value->>'note' AS note, value->>'author' AS author, updated_at
FROM agent_memory.store ORDER BY updated_at DESC;

-- lessons learned for one site
SELECT value->>'note' AS lesson FROM agent_memory.store WHERE prefix = 'facility.PL3';

-- every conversation, its owner (hashed) and last activity
SELECT thread_id, owner_key, title, updated_at FROM agent_memory.conversation_owners ORDER BY updated_at DESC;
```

Or use the agent module from a notebook:

```python
import permit_risk_agent as A

ME = "you@company.com"
A.recall(("facility", "PL3"), "flange work on the launcher")            # semantic search in one namespace
A.remember(("facility", "CS07"), "K-201 needs a second gas tester in winter", ME)
with A.as_user(ME):                                                       # private memories need your identity
    A.recall(A.user_ns(ME), "memo format")
A.memory_store().delete(("facility", "CS07"), "<key>")                  # forget one memory
A.list_conversations(ME)                                                  # your conversations
A.delete_conversation("chat-2dc0799711c5", ME)                          # delete one of them (owner only)
```

## Privacy: who can see which conversation

Reviewers can't see each other's conversations or private preferences, and conversations can't get mixed up. Five controls make sure of it.

| Control | How it works |
|---|---|
| **1. Every conversation has an owner** | The first message claims a conversation for the signed-in reviewer (table `agent_memory.conversation_owners`). Every later load, message or delete checks that owner first and fails with `ConversationAccessError` otherwise. The Model Serving wrapper goes through the same checks. |
| **2. A stable, private identity** | The app takes the reviewer from the identity the Databricks Apps proxy adds after workspace sign-in. Without one it refuses the request; there is no shared fallback user. Reviewers are keyed by a SHA-256 hash of their normalised email (`u_3f9c2a71…`). The hash is stable, case-insensitive, never collides like `a.b@…` and `a_b@…` would, and doesn't reveal the email. |
| **3. Row-level security in Lakebase** | Every memory table has forced Postgres row-level security. Each database connection carries the acting reviewer's key, and the policies only return that reviewer's conversations and private memories. The rules hold even for the app's own database identity, so a bug in the app can't return someone else's rows. |
| **4. Trace hygiene** | MLflow traces mask every email address (`OG_TRACE_REDACTION=emails`, the default). With `content`, all message text is hidden too, keeping only structure, timings and tool names. Trace tags carry the hashed key, not the email. Only the experiment's owner, workspace admins and the app can read traces. |
| **5. Retention** | Reviewers can delete a conversation from the sidebar. Conversations with no activity for `OG_CONVERSATION_TTL_DAYS` days (default 90) are deleted automatically when the app starts. |

**What is shared on purpose:** facility lessons learned (team knowledge, with the author recorded) and the review log (who decided what on
which permit, for audit). These stay visible to every reviewer.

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
```

## Set it up in your workspace

You need a Unity Catalog catalog you can create schemas in, a serverless SQL warehouse, and access to the
`databricks-claude-sonnet-5-5` and `databricks-gte-large-en` Foundation Model endpoints.

| Step | What to do | Creates |
|---|---|---|
| 1 | `python 00_Setup/Create_Demo_Data.py --profile <profile> --warehouse <warehouse-id> --catalog <catalog>` | Schema `og_permit_desk`: tables, the `ptw_check` function, the evaluation set |
| 2 | Create an AI Search (Vector Search) endpoint and a Delta Sync index `og_document_chunks_index` on `og_document_chunks` (embedding column `chunk_text`, model `databricks-gte-large-en`) | Document search for the agent |
| 3 | Create a Genie space over `facilities`, `equipment`, `work_permits`, `permit_history`, `hse_incidents` | The Operations & HSE Genie Agent |
| 4 | Create a Lakebase project `og-permit-desk-memory`, then run `CREATE EXTENSION IF NOT EXISTS vector;` in its `databricks_postgres` database | The agent's memory |
| 5 | `python 00_Setup/Configure.py --catalog <catalog> --warehouse <warehouse-id> --genie-space <genie-space-id> --out <folder>` | A copy of the project with your values filled in |
| 6 | Upload that folder to your workspace and create a Databricks App from its `05_Permit_Risk_Desk_App` subfolder | The Permit Risk Desk chat app |

The app needs these resources: `sql-warehouse` (Can use), `genie-space` (Can run), `experiment` (Can edit), both serving endpoints
(Can query), and the Lakebase `postgres` resource on branch `production` (Can connect and create). Also grant the app's
service principal `USE CATALOG` on your catalog and `USE SCHEMA, SELECT, EXECUTE` on `og_permit_desk`. On first start the app creates
its `agent_memory` schema in Lakebase and seeds the site lessons learned.

Placeholders used in the code: `YOUR_CATALOG`, `YOUR_WAREHOUSE_ID`, `YOUR_GENIE_SPACE_ID` (step 5 replaces them).
Every other setting (schema, index, Lakebase project, models) has a default in `permit_risk_agent.py` and can be changed with the `OG_*`
environment variables.
