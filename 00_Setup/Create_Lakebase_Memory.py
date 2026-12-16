# Databricks notebook source
# MAGIC %md
# MAGIC # Create the Lakebase memory for the agent
# MAGIC
# MAGIC Creates (or resizes) the **Lakebase Autoscaling** project where the agent keeps its memory, and turns on `pgvector`
# MAGIC for semantic search over long-term memories.
# MAGIC
# MAGIC | Setting | Default | Why |
# MAGIC |---|---|---|
# MAGIC | Project | `gas-leak-triage-memory` | The name the agent and the app use (`GAS_LAKEBASE_PROJECT`) |
# MAGIC | Branch | `production` | Created automatically with the project (`GAS_LAKEBASE_BRANCH`) |
# MAGIC | Compute | **0.5 to 1 CU** (about 1 to 2 GB RAM) | Plenty for a demo; the smallest Lakebase size |
# MAGIC | Scale to zero | after **5 minutes** idle | No compute cost while nobody uses the agent. The first request after a pause wakes it in about a second |
# MAGIC
# MAGIC Safe to re-run: if the project already exists, it only applies the compute size and makes sure `pgvector` is on.
# MAGIC The memory tables themselves (`agent_memory` schema) are created later, by the app on its first start, so the app owns them.
# MAGIC
# MAGIC Also runs locally: `DATABRICKS_CONFIG_PROFILE=<profile> python 00_Setup/Create_Lakebase_Memory.py`

# COMMAND ----------

# MAGIC %pip install -q databricks-sdk==0.176.0 "psycopg[binary]==3.3.10"
# MAGIC %restart_python

# COMMAND ----------

import os

try:                                             # in a Databricks notebook: settings come from widgets
    dbutils.widgets.text("project_id", "gas-leak-triage-memory", "Lakebase project")
    dbutils.widgets.text("min_cu", "0.5", "Min compute units")
    dbutils.widgets.text("max_cu", "1", "Max compute units")
    dbutils.widgets.text("suspend_after_seconds", "300", "Scale to zero after (seconds idle)")
    get = dbutils.widgets.get
except NameError:                                # locally: from environment variables, with the same defaults
    defaults = {"project_id": "gas-leak-triage-memory", "min_cu": "0.5", "max_cu": "1", "suspend_after_seconds": "300"}
    def get(name):
        return os.environ.get(f"GAS_LAKEBASE_{name.upper()}", defaults[name])

PROJECT_ID = get("project_id")
MIN_CU, MAX_CU = float(get("min_cu")), float(get("max_cu"))
SUSPEND = f"{int(get('suspend_after_seconds'))}s"
COMPUTE = {"autoscaling_limit_min_cu": MIN_CU, "autoscaling_limit_max_cu": MAX_CU, "suspend_timeout_duration": SUSPEND}
print(f"Project {PROJECT_ID}: {MIN_CU}-{MAX_CU} CU, scale to zero after {SUSPEND}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1. Create the project (or resize it if it already exists)

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.common.types.fieldmask import FieldMask
from databricks.sdk.errors import NotFound
from databricks.sdk.service.postgres import Endpoint, Project

w = WorkspaceClient()
PROJECT = f"projects/{PROJECT_ID}"

try:
    w.postgres.get_project(PROJECT)
    print(f"{PROJECT} already exists")
except NotFound:
    print(f"Creating {PROJECT} (takes a minute)...")
    w.postgres.create_project(
        project=Project.from_dict({"spec": {"display_name": "Gas Leak Triage Agent memory", "default_endpoint_settings": COMPUTE}}),
        project_id=PROJECT_ID,
    ).wait()

# The size new computes get by default, and the size of the existing computes
w.postgres.update_project(PROJECT, Project.from_dict({"spec": {"default_endpoint_settings": COMPUTE}}),
                          FieldMask(["spec.default_endpoint_settings"])).wait()

branch = next(b for b in w.postgres.list_branches(PROJECT) if b.name.endswith("/production"))
endpoint = next(e for e in w.postgres.list_endpoints(branch.name) if e.name.endswith("/primary"))
w.postgres.update_endpoint(endpoint.name, Endpoint.from_dict({"spec": COMPUTE}),
                           FieldMask(["spec.autoscaling_limit_min_cu", "spec.autoscaling_limit_max_cu", "spec.suspend_timeout_duration"])).wait()

endpoint = w.postgres.get_endpoint(endpoint.name)
s = endpoint.as_dict()["status"]
print(f"Branch:   {branch.name}")
print(f"Compute:  {endpoint.name}")
print(f"          {s['autoscaling_limit_min_cu']}-{s['autoscaling_limit_max_cu']} CU, "
      f"scale to zero after {s['suspend_timeout_duration']}, state {s['current_state']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2. Turn on `pgvector` (semantic search over long-term memories)

# COMMAND ----------

import psycopg

me = w.current_user.me().user_name                # the project creator can connect as themselves
token = w.postgres.generate_database_credential(endpoint=endpoint.name).token
with psycopg.connect(host=endpoint.status.hosts.host, dbname="databricks_postgres", user=me, password=token, sslmode="require") as conn:
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    version = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0]
print(f"pgvector {version} enabled in databricks_postgres")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Next
# MAGIC Add this project to the app as its `postgres` resource (branch `production`, database `databricks_postgres`,
# MAGIC permission **Can connect and create**). On its first start the app creates the `agent_memory` schema, turns on
# MAGIC row-level security and seeds the district lessons learned. Notebook `03_Build_the_Agent_with_Lakebase_Memory` uses the same project.
