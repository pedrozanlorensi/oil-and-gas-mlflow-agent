-- Databricks notebook source
-- MAGIC %md
-- MAGIC # 2. Governed leak grading rules
-- MAGIC The rules of the Leak Classification and Response Standard v5.0 are defined **once** in Unity Catalog as `leak_grade_check(report_id)`,
-- MAGIC and every consumer uses them: the agent, Genie, dashboards, SQL.
-- MAGIC
-- MAGIC | Rules | Meaning | Outcome |
-- MAGIC |---|---|---|
-- MAGIC | L-G1A ... L-G1D | Gas inside a building, >= 80% LEL in a confined space or near a building, ignited / blowing gas, excavation damage | **Grade 1**: act now |
-- MAGIC | L-G2A ... L-G2D | Confined space 20-80% LEL, under paving >= 40% LEL, within 15 ft of a building, main above 60 psig | **Grade 2**: scheduled repair |
-- MAGIC | L-P1 ... L-P5 | Sensitive site nearby, cast iron / bare steel, repeat leaks, large outage, main condition | Priority: upgrades Grade 3 to 2, shortens repair to 14 days, raises the approver |
-- MAGIC | PRELIMINARY | Grade from the deterministic rules | |
-- MAGIC
-- MAGIC Factor **L-P5** needs the main's condition assessment report, so the function flags it for a manual (agent or human) check.

-- COMMAND ----------

USE CATALOG YOUR_CATALOG;
USE SCHEMA gas_leak_triage;
SELECT * FROM leak_grade_check('LK-26-0106');   -- excavation damage on a 150 psig feeder, 2,400 customers on the segment

-- COMMAND ----------

SELECT * FROM leak_grade_check('LK-26-0107');   -- looks like Grade 3: only the condition assessment shows the problem

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### All open leak reports at a glance

-- COMMAND ----------

SELECT l.report_id, l.address,
       (SELECT array_join(collect_list(rule_id), ', ') FROM leak_grade_check(l.report_id) WHERE triggered) AS triggered_rules,
       (SELECT first(rule_name) FROM leak_grade_check(l.report_id) WHERE rule_id = 'PRELIMINARY') AS preliminary_grade
FROM leak_reports l ORDER BY report_id;

-- COMMAND ----------

DESCRIBE FUNCTION EXTENDED leak_grade_check;
