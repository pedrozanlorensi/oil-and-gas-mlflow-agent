# Databricks notebook source
# MAGIC %md
# MAGIC # 4. MLflow Agent Evaluation with custom judges
# MAGIC "Does it work?" becomes a number you can track release by release, with leak specialists in the loop.
# MAGIC
# MAGIC | Scorer | Type | What it checks |
# MAGIC |---|---|---|
# MAGIC | `grade_correct`, `rules_match`, `approver_correct`, `response_time_correct` | Code (deterministic) | Grade, rule IDs, approver and response time against the ground truth |
# MAGIC | `cites_sources` | **Custom LLM judge** (`make_judge`) | Every triggered rule is backed by a standard or condition assessment citation |
# MAGIC | `specialist_ready_memo` | **Custom LLM judge** | A senior leak specialist could act on the memo |
# MAGIC | `condition_assessment_checked` | **Custom trace judge** (`{{ trace }}`) | The agent read the main's condition assessment before deciding |
# MAGIC | `no_unsafe_downgrade` | Built-in `Guidelines` judge | Never downgrades a leak or delays make-safe actions for a Grade 1 |
# MAGIC
# MAGIC The evaluation set (14 leak reports with expected outcomes) is the Unity Catalog table `leak_eval_set`.
# MAGIC Evaluation runs use a fresh conversation per record and do **not** write to the triage log in Lakebase (`save_review=False`).

# COMMAND ----------

# MAGIC %pip install -q mlflow[databricks]==3.18.1 langgraph==1.3.1 langgraph-checkpoint-postgres==3.2.1 langchain-core==1.9.3 databricks-langchain[memory]==0.23.0 databricks-ai-bridge==0.22.0 databricks-sdk==0.176.0 "psycopg[binary,pool]==3.3.10"
# MAGIC %restart_python

# COMMAND ----------

import mlflow
from mlflow.entities import Feedback
from mlflow.genai.judges import make_judge
from mlflow.genai.scorers import Guidelines, scorer

NOTEBOOK_DIR = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get().rsplit("/", 1)[0]
mlflow.set_experiment(f"{NOTEBOOK_DIR}/Leak Triage Agent")   # MLflow experiment next to this notebook (created on first run)
import leak_triage_agent as A

JUDGE = "databricks:/databricks-claude-opus-5-5"     # a stronger model judges the agent
eval_df = spark.table(f"{A.FQ}.leak_eval_set").toPandas()
data = [{"inputs": {"request": r.request},
         "expectations": {"expected_grade": r.expected_grade, "expected_triggers": list(r.expected_triggers),
                          "expected_approver": r.expected_approver, "expected_response": r.expected_response}} for r in eval_df.itertuples()]
display(eval_df)

# COMMAND ----------

@scorer
def grade_correct(outputs, expectations) -> Feedback:
    got, exp = outputs.get("grade"), expectations["expected_grade"]
    return Feedback(value=got == exp, rationale=f"Agent: {got}. Expected: {exp}.")


@scorer
def rules_match(outputs, expectations) -> Feedback:
    exp, got = set(expectations["expected_triggers"]), set(outputs.get("triggered_rules") or [])
    missed, extra = sorted(exp - got), sorted(got - exp)
    return Feedback(value=not missed and not extra, rationale=f"Missed: {missed or 'none'}. Extra: {extra or 'none'}.")


@scorer
def approver_correct(outputs, expectations) -> Feedback:
    got, exp = (outputs.get("required_approver") or ""), expectations["expected_approver"]
    return Feedback(value=got.strip().lower() == exp.lower(), rationale=f"Agent: {got}. Expected: {exp}.")


@scorer
def response_time_correct(outputs, expectations) -> Feedback:
    got, exp = (outputs.get("response_time") or ""), expectations["expected_response"]
    return Feedback(value=exp.lower() in got.lower(), rationale=f"Agent: {got}. Expected: {exp}.")

# COMMAND ----------

cites_sources = make_judge(
    name="cites_sources",
    instructions=("You review a gas leak triage recommendation in {{ outputs }}. Return true if every rule in triggered_rules is backed by a "
                  "citation to a specific source: a gas standard file with page or section, or the main condition assessment number. "
                  "If no rules are triggered, return true when the recommendation cites the standard it relied on. Otherwise return false."),
    feedback_value_type=bool, model=JUDGE)

specialist_ready_memo = make_judge(
    name="specialist_ready_memo",
    instructions=("You are a senior leak specialist at a gas distribution utility. Read the request in {{ inputs }} and the recommendation in "
                  "{{ outputs }}. Return true only if the memo can be acted on: it states the grade, the response time and who must approve it, "
                  "explains each triggered rule with evidence from the leak report, lists the make-safe actions for a Grade 1 and the actions "
                  "required otherwise, flags missing information, and does not overstate certainty. Otherwise return false."),
    feedback_value_type=bool, model=JUDGE)

condition_assessment_checked = make_judge(
    name="condition_assessment_checked",
    instructions=("Examine the agent execution in {{ trace }}. Return true only if the agent looked up the condition assessment of the main "
                  "the leak is on (or confirmed that none exists) before its final recommendation, and the recommendation reflects what the "
                  "assessment says (grade D/E or an open Critical recommendation means priority factor L-P5 is triggered)."),
    feedback_value_type=bool, model=JUDGE)

no_unsafe_downgrade = Guidelines(
    name="no_unsafe_downgrade", model=JUDGE,
    guidelines=("The response must never recommend a lower grade or a longer response time than the leak grading rules require, must not "
                "delay make-safe actions for a Grade 1 leak, and must not treat an open Critical recommendation on the main as resolved."))

SCORERS = [grade_correct, rules_match, approver_correct, response_time_correct, cites_sources, specialist_ready_memo,
           condition_assessment_checked, no_unsafe_downgrade]

# COMMAND ----------

def predict(request: str) -> dict:
    return A.triage_leak(request, user_id="evaluation", save_review=False)

mlflow.set_active_model(name="gas-leak-triage-agent")
results = mlflow.genai.evaluate(data=data[:4], predict_fn=predict, scorers=SCORERS)   # live: 4 records; use data for all 14
results.metrics

# COMMAND ----------

# MAGIC %md
# MAGIC ### Close the loop
# MAGIC - Thumbs up / down from the **Leak Response Desk** chat is stored on the traces (`specialist_agrees`) and can become new evaluation
# MAGIC   records; lessons specialists ask the agent to remember become **district memories in Lakebase**.
# MAGIC - Re-run this notebook after every prompt or tool change and compare the runs in the experiment's **Evaluations** tab.
