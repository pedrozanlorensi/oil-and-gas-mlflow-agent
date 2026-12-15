# Databricks notebook source
# MAGIC %md
# MAGIC # 3. Permit-to-Work Risk Agent: LangGraph on Databricks, with Lakebase memory
# MAGIC **Standard LangGraph code, governed by Databricks, with memory that persists in Lakebase.**
# MAGIC
# MAGIC | Need | On Databricks |
# MAGIC |---|---|
# MAGIC | Model access | Foundation Model API `databricks-claude-sonnet-5-5` (or a Unity Gateway model service: set `OG_LLM_MODEL_SERVICE`) |
# MAGIC | Knowledge retrieval | **AI Search** index over the HSE standards and asset integrity inspection reports |
# MAGIC | Structured data and rules | the **Genie Agent** as a tool, plus the governed UC function `ptw_check` |
# MAGIC | **Short-term memory** | **Lakebase** `CheckpointSaver`: every review thread (and its follow-up chat) is persisted and can be resumed anywhere |
# MAGIC | **Long-term memory** | **Lakebase** `DatabricksStore` (pgvector + GTE embeddings): facility lessons learned, reviewer preferences, review log |
# MAGIC | Observability and lifecycle | **MLflow tracing**; the agent is **logged and registered** in Unity Catalog |
# MAGIC
# MAGIC Graph: a message naming a permit runs `intake` (permit + rule check + memory recall) -> `research` (ReAct over tools) -> `decide`
# MAGIC (structured recommendation + memo). Any other message goes to `chat`, on the conversation restored from Lakebase by `thread_id`.

# COMMAND ----------

# MAGIC %pip install -q mlflow[databricks]==3.18.1 langgraph==1.3.1 langgraph-checkpoint-postgres==3.2.1 langchain-core==1.9.3 databricks-langchain[memory]==0.23.0 databricks-ai-bridge==0.22.0 databricks-sdk==0.176.0 "psycopg[binary,pool]==3.3.10" markdown
# MAGIC %restart_python

# COMMAND ----------

import mlflow

NOTEBOOK_DIR = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get().rsplit("/", 1)[0]
mlflow.set_experiment(f"{NOTEBOOK_DIR}/Permit Risk Agent")   # MLflow experiment next to this notebook (created on first run)
import permit_risk_agent as A                      # the agent module: permit_risk_agent.py, next to this notebook

USER = spark.sql("SELECT current_user()").first()[0]
graph = A.graph()                                # compiled with the Lakebase checkpointer + store
print(graph.get_graph().draw_mermaid())

# COMMAND ----------

# MAGIC %md
# MAGIC ### Long-term memory in Lakebase: facility lessons learned (semantic search with pgvector)

# COMMAND ----------

for m in A.recall(("facility", "PL3"), "flange work on the pig launcher"):
    print(f"[{m['score']:.2f}] {m['note']}  -- {m['author']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Run a review. The MLflow trace renders below the cell: every node, tool call, retrieval and memory lookup.
# MAGIC PTW-26-0107 (flange gasket on pig launcher LR-301) passes every numeric rule. Only the **asset integrity report** shows the problem
# MAGIC (wall thickness below t-min, a Critical recommendation still open), and the **facility memory** adds the pressure-hold test lesson.

# COMMAND ----------

thread_id = "notebook-demo-PTW-26-0107"
decision = A.review_permit("Review permit PTW-26-0107 and recommend a decision.", user_id=USER, thread_id=thread_id)
print({k: decision[k] for k in ("decision", "triggered_rules", "required_approver", "confidence", "memory_used")})
displayHTML("<div style='font-family:sans-serif;max-width:900px'>" + __import__("markdown").markdown(decision["memo"], extensions=["tables"]) + "</div>")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Short-term memory: continue the same thread. The state (permit, rule check, report, decision) is loaded from Lakebase.

# COMMAND ----------

print(A.chat(thread_id, "If Integrity approves the fitness-for-service assessment tomorrow, what changes and who still has to sign?", user_id=USER))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Teach it a preference: the agent calls `save_memory`, and every future review by this user follows it

# COMMAND ----------

print(A.chat(thread_id, "Remember that I always want the memo to start with a one-line bottom line, then at most 5 bullet points.", user_id=USER))
with A.as_user(USER):                            # private memories: row-level security needs your identity
    print(A.recall(A.user_ns(USER), "memo format"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### What is stored in Lakebase? (conversations and their owners, store items and vectors in schema `agent_memory`)
# MAGIC As the project owner you bypass row-level security (break-glass access); the app only ever sees one reviewer's rows at a time.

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
# MAGIC Pass `custom_inputs={"thread_id": ..., "user_id": ...}` to continue a thread and use the user's memory.

# COMMAND ----------

# Lakebase autoscaling access for a serving endpoint is granted to its service principal separately (Lakebase role), not as a resource here.
from mlflow.models.resources import (DatabricksFunction, DatabricksGenieSpace, DatabricksServingEndpoint,
                                     DatabricksSQLWarehouse, DatabricksVectorSearchIndex)

with mlflow.start_run(run_name="log-og-permit-risk-agent"):
    info = mlflow.pyfunc.log_model(
        name="og_permit_risk_agent",
        python_model="permit_risk_agent.py",
        resources=[DatabricksSQLWarehouse(warehouse_id=A.WAREHOUSE_ID), DatabricksGenieSpace(genie_space_id=A.GENIE_SPACE_ID),
                   DatabricksVectorSearchIndex(index_name=A.VS_INDEX), DatabricksFunction(function_name=f"{A.FQ}.ptw_check"),
                   DatabricksServingEndpoint(endpoint_name=A.LLM_ENDPOINT), DatabricksServingEndpoint(endpoint_name=A.EMBEDDING_ENDPOINT)],
        pip_requirements=["mlflow[databricks]==3.18.1", "langgraph==1.3.1", "langgraph-checkpoint-postgres==3.2.1", "langchain-core==1.9.3",
                          "databricks-langchain[memory]==0.23.0", "databricks-ai-bridge==0.22.0", "databricks-sdk==0.176.0",
                          "psycopg[binary,pool]==3.3.10"],
        registered_model_name=f"{A.FQ}.og_permit_risk_agent",
    )
print(info.model_uri, info.registered_model_version)

# COMMAND ----------

# MAGIC %md
# MAGIC ### From prototype to production
# MAGIC - **Interface:** the Streamlit **Databricks App** "Permit Risk Desk" runs this same module, streams the steps, lets reviewers reopen past
# MAGIC   conversations from Lakebase (only their own), and turns what they ask it to remember into facility lessons learned.
# MAGIC - **Memory governance:** memories live in a Lakebase project with its own branches (test memory changes on a branch), OAuth roles per app
# MAGIC   service principal, and can be synced to Unity Catalog for analytics.
