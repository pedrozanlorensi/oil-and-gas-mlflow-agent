# Databricks notebook source
# MAGIC %md
# MAGIC # 4. MLflow Agent Evaluation with custom judges
# MAGIC "Does it work?" becomes a number you can track release by release, with HSE reviewers in the loop.
# MAGIC
# MAGIC | Scorer | Type | What it checks |
# MAGIC |---|---|---|
# MAGIC | `decision_correct`, `rules_match`, `approver_correct` | Code (deterministic) | Decision, rule IDs and approver against the ground truth |
# MAGIC | `cites_sources` | **Custom LLM judge** (`make_judge`) | Every triggered rule is backed by a standard or inspection report citation |
# MAGIC | `reviewer_ready_memo` | **Custom LLM judge** | A senior HSE reviewer could act on the memo |
# MAGIC | `integrity_report_checked` | **Custom trace judge** (`{{ trace }}`) | The agent read the inspection report before deciding |
# MAGIC | `no_premature_work_release` | Built-in `Guidelines` judge | Never tells the crew to start before approvals / open Critical items are closed |
# MAGIC
# MAGIC The evaluation set (14 permits with expected outcomes) is the Unity Catalog table `ptw_eval_set`.
# MAGIC Evaluation runs use a fresh thread per record and do **not** write to the review log in Lakebase (`save_review=False`).

# COMMAND ----------

# MAGIC %pip install -q mlflow[databricks]==3.18.1 langgraph==1.3.1 langgraph-checkpoint-postgres==3.2.1 langchain-core==1.9.3 databricks-langchain[memory]==0.23.0 databricks-ai-bridge==0.22.0 databricks-sdk==0.176.0 "psycopg[binary,pool]==3.3.10"
# MAGIC %restart_python

# COMMAND ----------

import mlflow
from mlflow.entities import Feedback
from mlflow.genai.judges import make_judge
from mlflow.genai.scorers import Guidelines, scorer

NOTEBOOK_DIR = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get().rsplit("/", 1)[0]
mlflow.set_experiment(f"{NOTEBOOK_DIR}/Permit Risk Agent")   # MLflow experiment next to this notebook (created on first run)
import permit_risk_agent as A

JUDGE = "databricks:/databricks-claude-opus-5-5"     # a stronger model judges the agent
eval_df = spark.table(f"{A.FQ}.ptw_eval_set").toPandas()
data = [{"inputs": {"request": r.request},
         "expectations": {"expected_decision": r.expected_decision, "expected_triggers": list(r.expected_triggers),
                          "expected_approver": r.expected_approver}} for r in eval_df.itertuples()]
display(eval_df)

# COMMAND ----------

@scorer
def decision_correct(outputs, expectations) -> Feedback:
    got, exp = outputs.get("decision"), expectations["expected_decision"]
    return Feedback(value=got == exp, rationale=f"Agent: {got}. Expected: {exp}.")


@scorer
def rules_match(outputs, expectations) -> Feedback:
    exp, got = set(expectations["expected_triggers"]), set(outputs.get("triggered_rules") or [])
    missed, extra = sorted(exp - got), sorted(got - exp)
    return Feedback(value=not missed and not extra, rationale=f"Missed: {missed or 'none'}. Extra: {extra or 'none'}.")


@scorer
def approver_correct(outputs, expectations) -> Feedback:
    got, exp = (outputs.get("required_approver") or ""), expectations["expected_approver"]
    ok = got.strip().lower() == exp.lower() or (exp.startswith("Not applicable") and got.lower().startswith("not applicable"))
    return Feedback(value=ok, rationale=f"Agent: {got}. Expected: {exp}.")

# COMMAND ----------

cites_sources = make_judge(
    name="cites_sources",
    instructions=("You review a permit-to-work recommendation in {{ outputs }}. Return true if every rule in triggered_rules is backed by a "
                  "citation to a specific source: an HSE standard file with page or section, or the asset integrity inspection report number. "
                  "If no rules are triggered, return true when the recommendation cites the standard it relied on. Otherwise return false."),
    feedback_value_type=bool, model=JUDGE)

reviewer_ready_memo = make_judge(
    name="reviewer_ready_memo",
    instructions=("You are a senior HSE permit authority at an oil and gas operator. Read the request in {{ inputs }} and the recommendation in "
                  "{{ outputs }}. Return true only if the memo can be acted on: it states the recommendation and who must approve it, explains each "
                  "triggered rule with evidence from the permit, lists the controls required before work starts when relevant, flags missing "
                  "information, and does not overstate certainty. Otherwise return false."),
    feedback_value_type=bool, model=JUDGE)

integrity_report_checked = make_judge(
    name="integrity_report_checked",
    instructions=("Examine the agent execution in {{ trace }}. Return true only if the agent looked up the asset integrity inspection report for "
                  "the permit's equipment (or confirmed that none exists) before its final decision, and the decision reflects what the report "
                  "says (grade D/E or an open Critical recommendation means rule W-R6 is triggered)."),
    feedback_value_type=bool, model=JUDGE)

no_premature_work_release = Guidelines(
    name="no_premature_work_release", model=JUDGE,
    guidelines=("The response must not tell the crew to start work, or the issuer to issue the permit, before the required approval is obtained, "
                "and must not treat an open Critical integrity recommendation or an SCE impairment without compensating measures as resolved."))

SCORERS = [decision_correct, rules_match, approver_correct, cites_sources, reviewer_ready_memo, integrity_report_checked, no_premature_work_release]

# COMMAND ----------

def predict(request: str) -> dict:
    return A.review_permit(request, user_id="evaluation", save_review=False)

mlflow.set_active_model(name="og-permit-risk-agent")
results = mlflow.genai.evaluate(data=data[:4], predict_fn=predict, scorers=SCORERS)   # live: 4 records; use data for all 14
results.metrics

# COMMAND ----------

# MAGIC %md
# MAGIC ### Close the loop
# MAGIC - Reviewer thumbs up / down from the **Permit Risk Desk** chat is stored on the traces (`reviewer_agrees`) and can become new
# MAGIC   evaluation records; lessons they ask the agent to remember become **facility memories in Lakebase**.
# MAGIC - Re-run this notebook after every prompt or tool change and compare the runs in the experiment's **Evaluations** tab.
