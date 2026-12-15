-- Databricks notebook source
-- MAGIC %md
-- MAGIC # 2. Governed Permit-to-Work rules
-- MAGIC The PTW Standard v4.1 rules are defined **once** in Unity Catalog as `ptw_check(permit_id)`, and every consumer uses them: the agent, Genie, dashboards, SQL.
-- MAGIC
-- MAGIC | Rule | Meaning | Outcome |
-- MAGIC |---|---|---|
-- MAGIC | W-D1 / W-D2 | Hot work in Zone 0 or gas test > 10% LEL / single-valve isolation on live HC > 10 barg | **Reject** |
-- MAGIC | W-R1 ... W-R7 | Hot work in Zone 1/2, confined space, SIMOPS, SCE impairment, sour service competency, asset integrity, night/long shift | **Escalate** |
-- MAGIC | AUTHORITY | Permit Issuer < Area Authority < Site Manager < Operations Manager | approval level |
-- MAGIC
-- MAGIC Rule **W-R6** needs the asset integrity inspection report, so the function flags it for a manual (agent or human) check.

-- COMMAND ----------

USE CATALOG YOUR_CATALOG;
USE SCHEMA og_permit_desk;
SELECT * FROM ptw_check('PTW-26-0106');   -- night well intervention overlapping a crane lift (SIMOPS)

-- COMMAND ----------

SELECT * FROM ptw_check('PTW-26-0107');   -- passes every numeric rule: only the inspection report shows the problem

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### All open permits at a glance

-- COMMAND ----------

SELECT p.permit_id, p.title,
       (SELECT array_join(collect_list(rule_id), ', ') FROM ptw_check(p.permit_id) WHERE triggered) AS triggered_rules,
       (SELECT first(rule_name) FROM ptw_check(p.permit_id) WHERE rule_id = 'AUTHORITY') AS authority
FROM work_permits p ORDER BY permit_id;

-- COMMAND ----------

DESCRIBE FUNCTION EXTENDED ptw_check;
