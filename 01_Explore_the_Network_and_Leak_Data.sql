-- Databricks notebook source
-- MAGIC %md
-- MAGIC # 1. The gas network and leak data as governed tables
-- MAGIC **Gas Leak Triage Agent demo** (Northfield Gas is a fictional gas distribution utility, all data is synthetic, created by `00_Setup/Create_Demo_Data.py`)
-- MAGIC
-- MAGIC | Table | What it is | Used by |
-- MAGIC |---|---|---|
-- MAGIC | `leak_reports` | 14 open leak reports: customer odor calls, leak surveys, first responders, excavation damage | Agent intake, grading function |
-- MAGIC | `districts`, `mains` | Service districts and the gas mains (material, age, pressure, leak count, condition grade) | Agent, Genie |
-- MAGIC | `leak_history`, `gas_incidents` | 3 years of repaired leaks and gas incidents | **Genie Agent** "Northfield Gas Leak & Asset History" |
-- MAGIC | `gas_document_chunks` | Gas standards + main condition assessment reports | **AI Search** index `gas_document_chunks_index` |
-- MAGIC
-- MAGIC > In production the standards and condition assessments would come in as PDFs and go through `ai_parse_document` / `ai_extract`.

-- COMMAND ----------

USE CATALOG YOUR_CATALOG;
USE SCHEMA gas_leak_triage;
SELECT report_id, source, district_id, main_id, address, reading_location, max_reading_pct_lel, distance_to_building_ft,
       blowing_gas, excavation_damage, sensitive_site, sensitive_site_distance_ft, reported_at
FROM leak_reports ORDER BY report_id;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### The mains: ST-1405 has condition grade **D**, yet its leak (LK-26-0107) looks like a harmless Grade 3 by the numbers

-- COMMAND ----------

SELECT m.*, d.district_name FROM mains m JOIN districts d USING (district_id) ORDER BY condition_grade DESC, leaks_5y DESC;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### Documents -> retrieval chunks (AI Search index `gas_document_chunks_index`)

-- COMMAND ----------

SELECT doc_type, file_name, main_id, page_number, substr(chunk_text, 1, 220) AS chunk_preview
FROM gas_document_chunks ORDER BY doc_type, file_name, chunk_position;

-- COMMAND ----------

SELECT * FROM vector_search(index => 'YOUR_CATALOG.gas_leak_triage.gas_document_chunks_index',
                            query_text => 'open Critical recommendation corrosion cathodic protection', num_results => 3);

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### History for the Genie Agent

-- COMMAND ----------

SELECT material, count(*) AS leaks, count(DISTINCT main_id) AS mains, round(avg(days_to_repair), 1) AS avg_days_to_repair
FROM leak_history GROUP BY material ORDER BY leaks DESC;
