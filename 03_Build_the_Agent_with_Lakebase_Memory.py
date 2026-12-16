# Databricks notebook source
# MAGIC %md
# MAGIC # 3. Gas Leak Triage Agent: LangGraph on Databricks, with Lakebase memory
# MAGIC **Standard LangGraph code, governed by Databricks, with memory that persists in Lakebase.**
# MAGIC
# MAGIC | Need | On Databricks |
# MAGIC |---|---|
# MAGIC | Model access | Foundation Model API `databricks-claude-sonnet-5-5` (or a Unity Gateway model service: set `GAS_LLM_MODEL_SERVICE`) |
# MAGIC | Knowledge retrieval | **AI Search** index over the gas standards and the main condition assessment reports |
# MAGIC | Structured data and rules | the **Genie Agent** as a tool, plus the governed UC function `leak_grade_check` |
# MAGIC | **Short-term memory** | **Lakebase** `CheckpointSaver`: every conversation is persisted and can be resumed anywhere |
# MAGIC | **Long-term memory** | **Lakebase** `DatabricksStore` (pgvector + GTE embeddings): district lessons learned, user preferences, triage log |
# MAGIC | Observability and lifecycle | **MLflow tracing**; the agent is **logged and registered** in Unity Catalog |
# MAGIC
# MAGIC Graph: a message naming a leak report runs `intake` (report + grading rules + memory recall) -> `research` (ReAct over tools) -> `decide`
# MAGIC (grade, response time, approver + memo). Any other message goes to `chat`, on the conversation restored from Lakebase by `thread_id`.

# COMMAND ----------

# MAGIC %pip install -q mlflow[databricks]==3.18.1 langgraph==1.3.1 langgraph-checkpoint-postgres==3.2.1 langchain-core==1.9.3 databricks-langchain[memory]==0.23.0 databricks-ai-bridge==0.22.0 databricks-sdk==0.176.0 "psycopg[binary,pool]==3.3.10" markdown
# MAGIC %restart_python

# COMMAND ----------

import os

# The Lakebase memory this notebook uses: the project created by 00_Setup/Create_Lakebase_Memory (0.5-1 CU, scales to zero),
# the same one the app uses. Set before importing the agent, which reads these on import.
LAKEBASE_PROJECT = "gas-leak-triage-memory"
LAKEBASE_BRANCH = "production"
MEMORY_SCHEMA = "agent_memory"                   # Postgres schema with the memory tables (created by the app on first start)
os.environ.update(GAS_LAKEBASE_PROJECT=LAKEBASE_PROJECT, GAS_LAKEBASE_BRANCH=LAKEBASE_BRANCH, GAS_MEMORY_SCHEMA=MEMORY_SCHEMA)

import mlflow

NOTEBOOK_DIR = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get().rsplit("/", 1)[0]
mlflow.set_experiment(f"{NOTEBOOK_DIR}/Leak Triage Agent")   # MLflow experiment next to this notebook (created on first run)
import leak_triage_agent as A                    # the agent module: leak_triage_agent.py, next to this notebook

USER = spark.sql("SELECT current_user()").first()[0]
graph = A.graph()                                # compiled with the Lakebase checkpointer + store
print(graph.get_graph().draw_mermaid())

# COMMAND ----------

# MAGIC %md
# MAGIC ### The Lakebase instance behind the memory

# COMMAND ----------

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
branch = f"projects/{LAKEBASE_PROJECT}/branches/{LAKEBASE_BRANCH}"
for ep in w.postgres.list_endpoints(branch):
    s = ep.as_dict()["status"]
    print(f"Compute {ep.name}\n  {s['autoscaling_limit_min_cu']}-{s['autoscaling_limit_max_cu']} CU, "
          f"scale to zero after {s.get('suspend_timeout_duration')}, state {s['current_state']}\n  host {s['hosts']['host']}")

with A._db() as conn:                            # a connection as you, through the agent's Lakebase client
    for r in conn.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = %s ORDER BY 1", (MEMORY_SCHEMA,)).fetchall():
        print(f"  {MEMORY_SCHEMA}.{r['table_name']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Long-term memory in Lakebase: district lessons learned (semantic search with pgvector)

# COMMAND ----------

for m in A.recall(("district", "D1"), "leak on the steel main near the river crossing"):
    print(f"[{m['score']:.2f}] {m['note']}  -- {m['author']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Triage a leak. The MLflow trace renders below the cell: every node, tool call, retrieval and memory lookup.
# MAGIC LK-26-0107 (6% LEL in open ground, 60 ft from a building) looks like a Grade 3 by the numbers. Only the **main's condition assessment**
# MAGIC shows the problem (corrosion pits up to 70% of the wall, a Critical recommendation still open), and the **district memory** adds the
# MAGIC crews' lesson about the river crossing.

# COMMAND ----------

thread_id = "notebook-demo-LK-26-0107"
triage = A.triage_leak("Triage leak report LK-26-0107 and recommend a grade.", user_id=USER, thread_id=thread_id)
print({k: triage[k] for k in ("grade", "response_time", "triggered_rules", "required_approver", "confidence", "memory_used")})
displayHTML("<div style='font-family:sans-serif;max-width:900px'>" + __import__("markdown").markdown(triage["memo"], extensions=["tables"]) + "</div>")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Short-term memory: continue the same conversation. The state (report, rules, assessment, triage) is loaded from Lakebase.

# COMMAND ----------

print(A.chat(thread_id, "If the 140 ft section is replaced next week, what happens to this leak and who signs off?", user_id=USER))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Teach it a preference: the agent calls `save_memory`, and every future triage by this user follows it

# COMMAND ----------

print(A.chat(thread_id, "Remember that I always want the memo to start with a one-line bottom line, then at most 5 bullet points.", user_id=USER))
with A.as_user(USER):                            # private memories: row-level security needs your identity
    print(A.recall(A.user_ns(USER), "memo format"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### What is stored in Lakebase? (conversations and their owners, store items and vectors in schema `agent_memory`)
# MAGIC As the project owner you bypass row-level security (break-glass access); the app only ever sees one user's rows at a time.

# COMMAND ----------

from databricks_ai_bridge.lakebase import LakebasePool

pool = LakebasePool(project=A.LAKEBASE_PROJECT, branch=A.LAKEBASE_BRANCH, workspace_client=A.ws())
with pool.connection() as c:
    for t in ["conversation_owners", "checkpoints", "checkpoint_writes", "store", "store_vectors"]:
        print(t, c.execute(f"SELECT count(*) AS n FROM {A.MEMORY_SCHEMA}.{t}").fetchone()["n"])
    display(spark.createDataFrame(c.execute(f"SELECT prefix AS namespace, key, value::text AS value, updated_at FROM {A.MEMORY_SCHEMA}.store "
                                            "ORDER BY updated_at DESC LIMIT 20").fetchall()))
pool.close()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Log and register the agent in Unity Catalog (models-from-code, `ResponsesAgent` interface)
# MAGIC Pass `custom_inputs={"thread_id": ...}` to continue a conversation. The user comes from the request context.

# COMMAND ----------

# Lakebase autoscaling access for a serving endpoint is granted to its service principal separately (Lakebase role), not as a resource here.
from mlflow.models.resources import (DatabricksFunction, DatabricksGenieSpace, DatabricksServingEndpoint,
                                     DatabricksSQLWarehouse, DatabricksVectorSearchIndex)

with mlflow.start_run(run_name="log-gas-leak-triage-agent"):
    info = mlflow.pyfunc.log_model(
        name="gas_leak_triage_agent",
        python_model="leak_triage_agent.py",
        resources=[DatabricksSQLWarehouse(warehouse_id=A.WAREHOUSE_ID), DatabricksGenieSpace(genie_space_id=A.GENIE_SPACE_ID),
                   DatabricksVectorSearchIndex(index_name=A.VS_INDEX), DatabricksFunction(function_name=f"{A.FQ}.leak_grade_check"),
                   DatabricksServingEndpoint(endpoint_name=A.LLM_ENDPOINT), DatabricksServingEndpoint(endpoint_name=A.EMBEDDING_ENDPOINT)],
        pip_requirements=["mlflow[databricks]==3.18.1", "langgraph==1.3.1", "langgraph-checkpoint-postgres==3.2.1", "langchain-core==1.9.3",
                          "databricks-langchain[memory]==0.23.0", "databricks-ai-bridge==0.22.0", "databricks-sdk==0.176.0",
                          "psycopg[binary,pool]==3.3.10"],
        registered_model_name=f"{A.FQ}.gas_leak_triage_agent",
    )
print(info.model_uri, info.registered_model_version)

# COMMAND ----------

# MAGIC %md
# MAGIC ### From prototype to production
# MAGIC - **Interface:** the Streamlit **Databricks App** "Leak Response Desk" runs this same module, streams the steps, lets leak specialists reopen
# MAGIC   their own conversations from Lakebase, and turns what they ask it to remember into district lessons learned.
# MAGIC - **Memory governance:** memories live in a Lakebase project with its own branches (test memory changes on a branch), row-level security
# MAGIC   per user, and can be synced to Unity Catalog for analytics.
