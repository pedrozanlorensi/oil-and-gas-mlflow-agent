-- Databricks notebook source
-- MAGIC %md
-- MAGIC # 1. Operational data: permit requests, assets and documents as governed tables
-- MAGIC **Oil & Gas Permit Risk Agent demo** (Meridian Basin Energy is fictional, all data is synthetic, created by `00_Setup/Create_Demo_Data.py`)
-- MAGIC
-- MAGIC | Table | What it is | Used by |
-- MAGIC |---|---|---|
-- MAGIC | `work_permits` | 14 permit-to-work requests awaiting review (from the ePTW system) | Agent intake, rule function |
-- MAGIC | `facilities`, `equipment` | Facilities and equipment register with integrity grade | Agent, Genie |
-- MAGIC | `permit_history`, `hse_incidents` | 3 years of closed permits and HSE incidents | **Genie Agent** "Meridian Basin Operations & HSE" |
-- MAGIC | `og_document_chunks` | HSE standards + asset integrity inspection reports | **AI Search** index `og_document_chunks_index` |
-- MAGIC
-- MAGIC > In production the standards and inspection reports would come in as PDFs and go through `ai_parse_document` / `ai_extract`.

-- COMMAND ----------

USE CATALOG YOUR_CATALOG;
USE SCHEMA og_permit_desk;
SELECT permit_id, facility_id, equipment_tag, work_type, title, hazardous_area_zone, isolation_method, sce_impairment, planned_start, duration_hours,
       night_work, crew_h2s_certified_pct, pre_job_gas_test_lel_pct
FROM work_permits ORDER BY permit_id;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### Equipment register: PL3-LR-301 has integrity grade **D**, yet its permit (PTW-26-0107) passes every numeric rule

-- COMMAND ----------

SELECT e.*, f.facility_name FROM equipment e JOIN facilities f USING (facility_id) ORDER BY integrity_grade DESC, equipment_tag;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### Documents -> retrieval chunks (AI Search index `og_document_chunks_index`)

-- COMMAND ----------

SELECT doc_type, file_name, equipment_tag, page_number, substr(chunk_text, 1, 220) AS chunk_preview
FROM og_document_chunks ORDER BY doc_type, file_name, chunk_position;

-- COMMAND ----------

SELECT * FROM vector_search(index => 'YOUR_CATALOG.og_permit_desk.og_document_chunks_index',
                            query_text => 'open Critical recommendation pig launcher wall thickness', num_results => 3);

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### History for the Genie Agent

-- COMMAND ----------

SELECT facility_id, work_type, count(*) AS permits, round(100 * avg(CAST(had_incident AS INT)), 2) AS incident_rate_pct
FROM permit_history GROUP BY ALL ORDER BY incident_rate_pct DESC LIMIT 15;
