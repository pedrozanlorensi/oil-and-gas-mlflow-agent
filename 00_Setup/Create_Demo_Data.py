"""Create the synthetic gas distribution data for the Leak Triage Agent demo.

Northfield Gas is a fictional gas distribution utility and every row is synthetic. Run locally:
    python 00_Setup/Create_Demo_Data.py --profile <profile> --warehouse <warehouse-id> --catalog <catalog> --schema gas_leak_triage

Creates (Unity Catalog):
  districts, mains, leak_reports                      -> the network and the open leak reports the agent triages
  leak_history, gas_incidents                         -> 3 years of history for the Genie Agent
  gas_document_chunks                                 -> standards + main condition assessment reports (AI Search source)
  leak_grade_check(report_id)                         -> governed SQL function with the leak grading rules
  leak_eval_set                                       -> 14 leak reports with the expected grade for MLflow evaluation
"""
import argparse
import random
from datetime import date, datetime, timedelta

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import StatementState

ap = argparse.ArgumentParser()
ap.add_argument("--profile", required=True)
ap.add_argument("--warehouse", required=True)
ap.add_argument("--catalog", required=True)
ap.add_argument("--schema", default="gas_leak_triage")
args = ap.parse_args()
w = WorkspaceClient(profile=args.profile)
FQ = f"{args.catalog}.{args.schema}"


def sql(stmt: str):
    r = w.statement_execution.execute_statement(warehouse_id=args.warehouse, statement=stmt, wait_timeout="50s")
    while r.status.state in (StatementState.PENDING, StatementState.RUNNING):
        r = w.statement_execution.get_statement(r.statement_id)
    if r.status.state != StatementState.SUCCEEDED:
        raise RuntimeError(f"{r.status.error.message if r.status.error else r.status.state}\n---\n{stmt[:600]}")
    return r


def lit(v):
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, datetime):
        return f"TIMESTAMP'{v:%Y-%m-%d %H:%M:%S}'"
    if isinstance(v, date):
        return f"DATE'{v:%Y-%m-%d}'"
    return "'" + str(v).replace("\\", "\\\\").replace("'", "\\'") + "'"


def create_table(name: str, ddl_cols: str, rows: list[tuple], comment: str, chunk: int = 200):
    sql(f"CREATE OR REPLACE TABLE {FQ}.{name} ({ddl_cols}) COMMENT {lit(comment)}")
    for i in range(0, len(rows), chunk):
        values = ",\n".join("(" + ", ".join(lit(v) for v in r) + ")" for r in rows[i:i + chunk])
        sql(f"INSERT INTO {FQ}.{name} VALUES {values}")
    print(f"  {name}: {len(rows)} rows")


# ----------------------------------------------------------------------------------------------- network
DISTRICTS = [
    # id, name, description, customers, dominant main material
    ("D1", "Riverside", "Mixed residential along the river; steel mains with cathodic protection, a river crossing", 61000, "Coated steel"),
    ("D2", "Old Town", "Historic centre; oldest network with cast iron and bare steel mains", 48000, "Cast iron"),
    ("D3", "Northgate Industrial", "Industrial park with high-pressure supply to large customers", 3200, "Coated steel"),
    ("D4", "Lakeview", "Suburban homes built 1995-2015; polyethylene network", 92000, "Polyethylene (PE)"),
    ("D5", "Hillcrest", "Residential hills, schools and a hospital; 1970s-80s plastic and steel", 74000, "Vintage PE (Aldyl-A)"),
]

MAINS = [
    # main_id, district, street, material, install_year, diameter_in, pressure_class, operating_psig, cathodic_protection, leaks_5y,
    # customers_on_isolation_segment, last_condition_assessment, condition_grade
    ("CI-2201", "D2", "Elm Street (3rd to 7th Ave)", "Cast iron", 1928, 6, "Low pressure", 0.25, False, 4, 210, date(2025, 9, 14), "C"),
    ("CI-2215", "D2", "Market Street (King to Queen)", "Cast iron", 1931, 8, "Low pressure", 0.25, False, 5, 340, date(2025, 9, 14), "C"),
    ("PE-4410", "D4", "Birchwood Crescent", "Polyethylene (PE)", 2006, 4, "Intermediate pressure", 45.0, False, 0, 160, date(2026, 3, 2), "A"),
    ("PE-4432", "D4", "Lakeshore Drive", "Polyethylene (PE)", 2011, 4, "Intermediate pressure", 45.0, False, 1, 220, date(2026, 3, 2), "A"),
    ("ST-1130", "D1", "River Road (Mill to Pine)", "Coated steel", 1988, 6, "Intermediate pressure", 45.0, True, 1, 410, date(2026, 5, 20), "B"),
    ("ST-1405", "D1", "Bridge Street river crossing approach", "Coated steel", 1962, 8, "Intermediate pressure", 50.0, True, 1, 80, date(2026, 10, 28), "D"),
    ("HP-0610", "D3", "Foundry Avenue feeder", "Coated steel", 1979, 6, "High pressure", 150.0, True, 0, 2400, date(2026, 6, 11), "B"),
    ("HP-0622", "D1", "Harbour Way feeder", "Coated steel", 1984, 8, "High pressure", 90.0, True, 2, 480, date(2026, 6, 11), "B"),
    ("ST-3302", "D3", "Kiln Street services", "Coated steel", 1992, 2, "Intermediate pressure", 45.0, True, 0, 120, date(2026, 4, 9), "A"),
    ("AL-5106", "D5", "School Lane", "Vintage PE (Aldyl-A)", 1979, 4, "Intermediate pressure", 30.0, False, 2, 300, date(2026, 2, 17), "C"),
    ("AL-5120", "D5", "Summit Avenue (Hillcrest Towers)", "Vintage PE (Aldyl-A)", 1982, 4, "Intermediate pressure", 30.0, False, 1, 650, date(2026, 2, 17), "C"),
    ("PE-5140", "D5", "Orchard Close", "Polyethylene (PE)", 2001, 2, "Low pressure", 0.25, False, 0, 90, date(2026, 2, 17), "A"),
    ("ST-1150", "D1", "Mill Lane", "Coated steel", 1990, 4, "Intermediate pressure", 45.0, True, 0, 140, date(2026, 5, 20), "B"),
]

# ----------------------------------------------------------------------------------------------- the 14 open leak reports
R = []


def leak(rid, source, district, main, address, reported, location, lel, dist_ft, ignited, blowing, excavation, sensitive_type,
         sensitive_ft, description, reported_by):
    R.append((rid, source, district, main, address, reported, location, lel, dist_ft, ignited, blowing, excavation, sensitive_type,
              sensitive_ft, description, reported_by, "Awaiting triage"))


leak("LK-26-0101", "Customer odor call", "D2", "CI-2201", "412 Elm Street (basement)", datetime(2026, 12, 15, 7, 42), "Inside building", 12.0, 0, False, False, False,
     None, None, "Customer smelled gas in the basement near the meter. First responder's gas detector read 12% LEL at the foundation wall inside.", "Dispatch centre")
leak("LK-26-0102", "Leak survey", "D4", "PE-4410", "Birchwood Crescent, grass verge opposite no. 18", datetime(2026, 12, 11, 10, 5), "Open ground", 8.0, 40, False, False, False,
     None, None, "Mobile survey hit, confirmed with bar-hole readings up to 8% LEL in the grass verge. No paving, nearest house 40 ft.", "Survey crew 4")
leak("LK-26-0103", "Leak survey", "D1", "ST-1130", "River Road at Mill Street, telecom vault TV-118", datetime(2026, 12, 12, 9, 30), "Confined space", 45.0, 30, False, False, False,
     None, None, "Gas reading of 45% LEL inside a telecom vault next to the main. Vault vented; no buildings within 30 ft.", "Survey crew 2")
leak("LK-26-0104", "First responder", "D3", "ST-3302", "28 Kiln Street (warehouse service riser)", datetime(2026, 12, 15, 6, 10), "Service riser/meter", 100.0, 1, False, True, False,
     None, None, "Delivery truck struck the service riser at the warehouse wall. Gas blowing audibly; fire department on scene, building evacuated.", "Fire department")
leak("LK-26-0105", "Leak survey", "D5", "AL-5106", "School Lane outside no. 9 (under sidewalk)", datetime(2026, 12, 10, 13, 20), "Under paving", 55.0, 25, False, False, False,
     "School (Hillcrest Elementary)", 180, "Bar-hole readings up to 55% LEL under the concrete sidewalk; wall-to-wall paving so the gas cannot vent. Hillcrest Elementary is 180 ft away.", "Survey crew 5")
leak("LK-26-0106", "Excavation damage", "D3", "HP-0610", "Foundry Avenue at Smelter Road", datetime(2026, 12, 15, 8, 55), "Open ground", 100.0, 40, False, True, True,
     None, None, "Contractor's excavator struck the 6-inch high-pressure feeder (150 psig). Gas blowing from the trench; road closed by police.", "Excavation contractor via 911")
leak("LK-26-0107", "Leak survey", "D1", "ST-1405", "Bridge Street approach, grass bank west of the bridge", datetime(2026, 12, 9, 11, 0), "Open ground", 6.0, 60, False, False, False,
     None, None, "Low bar-hole readings (up to 6% LEL) on the grass bank over the 8-inch steel main. Open ground, nearest building 60 ft.", "Survey crew 2")
leak("LK-26-0108", "Customer odor call", "D1", "ST-1150", "Mill Lane sewer manhole MH-207", datetime(2026, 12, 14, 18, 40), "Confined space", 20.0, 35, False, False, False,
     "Hospital (Riverside General)", 900, "Odor reported at a sewer manhole. Reading 20% LEL inside the manhole, 0% at the surrounding houses.", "Dispatch centre")
leak("LK-26-0109", "Leak survey", "D4", "PE-4432", "Lakeshore Drive, curb box next to no. 51", datetime(2026, 12, 14, 15, 10), "Open ground", 85.0, 3, False, False, False,
     "Care home (Lakeview Residence)", 120, "Reading of 85% LEL at the curb box 3 ft from the foundation of no. 51. Lakeview Residence care home is 120 ft away.", "Survey crew 4")
leak("LK-26-0110", "Leak survey", "D5", "PE-5140", "Orchard Close, front lawn of no. 6", datetime(2026, 12, 13, 10, 45), "Open ground", 15.0, 10, False, False, False,
     None, None, "Bar-hole reading of 15% LEL in the lawn 10 ft from the house. No reading at the foundation.", "Survey crew 5")
leak("LK-26-0111", "Leak survey", "D2", "CI-2215", "Market Street, planted median near King Street", datetime(2026, 12, 8, 9, 15), "Open ground", 4.0, 80, False, False, False,
     None, None, "Small reading (4% LEL) in the planted median over the 1931 cast iron main. Open ground, 80 ft from the nearest building.", "Survey crew 1")
leak("LK-26-0112", "Employee report", "D4", "PE-4410", "Birchwood Crescent no. 22, meter set", datetime(2026, 12, 12, 14, 0), "Service riser/meter", 2.0, 20, False, False, False,
     None, None, "Meter reader noticed a faint odor at a freestanding meter set 20 ft from the house. Soap test shows a small leak at the regulator vent fitting.", "Meter reader")
leak("LK-26-0113", "Leak survey", "D1", "HP-0622", "Harbour Way under the asphalt near the ferry terminal", datetime(2026, 12, 11, 16, 30), "Under paving", 30.0, 30, False, False, False,
     None, None, "Bar-hole readings up to 30% LEL under asphalt over the 90 psig Harbour Way feeder, 30 ft from the ferry terminal building.", "Survey crew 2")
leak("LK-26-0114", "Customer odor call", "D5", "AL-5120", "Hillcrest Towers, 120 Summit Ave (3rd floor hallway)", datetime(2026, 12, 15, 9, 20), "Inside building", 3.0, 0, False, False, False,
     None, None, "Residents report gas odor in the 3rd-floor hallway of a 300-unit building. Reading 3% LEL in the hallway. Isolating the main would cut 650 customers.", "Dispatch centre")

# ----------------------------------------------------------------------------------------------- history for Genie
random.seed(26)
CAUSES = {"Cast iron": ["Joint leak (bell and spigot)", "Graphitization / crack", "Frost heave"], "Bare steel": ["Corrosion", "Joint leak"],
          "Coated steel": ["Corrosion (coating damage)", "Third-party damage", "Fitting leak"],
          "Polyethylene (PE)": ["Third-party damage", "Fusion joint failure", "Fitting leak"],
          "Vintage PE (Aldyl-A)": ["Slow crack growth", "Third-party damage", "Fitting leak"]}
RATE = {"Cast iron": 0.030, "Bare steel": 0.020, "Coated steel": 0.006, "Polyethylene (PE)": 0.003, "Vintage PE (Aldyl-A)": 0.012}
history, n = [], 0
for d in range(3 * 365):
    day = date(2023, 12, 1) + timedelta(days=d)
    for m in MAINS:
        rate = RATE[m[3]] * (2.5 if day.month in (1, 2, 12) and m[3] == "Cast iron" else 1)
        if random.random() < rate:
            n += 1
            grade = random.choices(["Grade 1", "Grade 2", "Grade 3"], [12, 38, 50])[0]
            days = {"Grade 1": random.randint(0, 1), "Grade 2": random.randint(5, 90), "Grade 3": random.randint(30, 365)}[grade]
            history.append((f"LH-{day:%y}-{n:05d}", m[1], m[0], m[3], grade, random.choice(CAUSES[m[3]]), day,
                            day + timedelta(days=days), days, random.choice(["Customer odor call", "Leak survey", "Leak survey", "Employee report", "First responder"])))

incidents = [
    ("GI-24-001", "D2", "CI-2215", date(2024, 1, 19), "Gas migrated into a basement on Market Street after a cast iron joint failed in frost; 2 homes evacuated", "Evacuation", 0, 38000),
    ("GI-25-002", "D3", "HP-0610", date(2025, 4, 8), "Excavation contractor hit the Foundry Avenue feeder; 2,400 customers interrupted for 9 hours", "Third-party damage", 0, 410000),
    ("GI-25-003", "D1", "ST-1405", date(2025, 8, 22), "Rectifier outage at the Bridge Street crossing left the main without cathodic protection for 7 weeks", "Integrity (corrosion protection)", 0, 0),
    ("GI-26-004", "D5", "AL-5106", date(2026, 1, 30), "Slow crack growth leak on School Lane; school closed for a day as a precaution", "Material failure", 0, 22000),
    ("GI-26-005", "D2", "CI-2201", date(2026, 2, 14), "Ignition of gas from a cast iron main crack in a vault on Elm Street; minor injuries to 1 worker", "Ignition", 1, 160000),
]

# ----------------------------------------------------------------------------------------------- documents (standards + condition assessment reports)
DOCS = []


def doc(file_name, doc_type, district_id, main_id, sections):
    for i, (page, text) in enumerate(sections):
        DOCS.append((f"{file_name}#{i:02d}", doc_type, file_name, district_id, main_id, page, i, text))


STD = "NFG_Leak_Classification_and_Response_Standard_v5.0.pdf"
doc(STD, "Gas standard", None, None, [
    (1, "Northfield Gas - Leak Classification and Response Standard, version 5.0 (effective 2026-01-01). Section 1 Purpose. Every reported or "
        "detected gas leak on the Northfield Gas distribution network is graded on arrival. The grade sets the response time and who must approve "
        "the response. The on-site responder and the approver decide; digital assistants may recommend a grade but never close or downgrade a leak."),
    (1, "Section 2 Grade 1: an existing or probable hazard to people or property that requires immediate repair or continuous action until the "
        "condition is no longer hazardous. L-G1A: any gas reading inside a building, or gas migrating into a building wall or foundation. "
        "L-G1B: a reading at or above 80% of the lower explosive limit (LEL) in a confined space (manhole, vault, sewer). L-G1C: escaping gas that has "
        "ignited, blowing or audible gas, or any excavation damage with gas escaping. L-G1D: a reading at or above 80% LEL within 5 feet of a building."),
    (2, "Section 3 Grade 2: not hazardous at the time of detection but requiring scheduled repair. L-G2A: a reading from 20% up to 80% LEL in a "
        "confined space. L-G2B: a reading at or above 40% LEL under paving (sidewalk, asphalt, wall-to-wall paving), where gas cannot vent. "
        "L-G2C: any reading within 15 feet of a building that is not already Grade 1. L-G2D: any leak on a main operating above 60 psig."),
    (2, "Section 4 Priority factors (from the Distribution Integrity Management Plan). L-P1: a sensitive site (school, hospital, care home) within "
        "300 feet. L-P2: the main is cast iron or bare steel. L-P3: the main has had 3 or more leaks in the last 5 years. L-P4: isolating the main "
        "would interrupt more than 500 customers. L-P5: the latest condition assessment of the main shows a condition grade of D or E, or a Critical "
        "recommendation that is still Open."),
    (3, "Section 5 Decision logic. Any L-G1 rule triggered -> Grade 1, response Immediate (dispatch now, make safe, continuous action). Otherwise any "
        "L-G2 rule or any priority factor triggered -> Grade 2; a priority factor upgrades a leak that would otherwise be Grade 3. Grade 2 with any "
        "priority factor -> repair within 14 days; Grade 2 without priority factors -> repair within 90 days. Otherwise -> Grade 3, re-evaluate within "
        "12 months at the next survey."),
    (3, "Section 6 Approval. Grade 1: On-call Supervisor; the Operations Manager must approve when a sensitive site is within 300 feet (L-P1) or when "
        "isolating the main would interrupt more than 500 customers (L-P4). Grade 2 with a priority factor: Distribution Engineer. Grade 2 without "
        "priority factors: Leak Program Coordinator. Grade 3: Leak Survey Technician."),
    (4, "Section 7 Make-safe actions for Grade 1. Evacuate the building or area when gas is inside or near a building; eliminate ignition sources "
        "(no switches, no vehicles); ventilate confined spaces from outside; establish a safe perimeter with the fire department; check adjacent "
        "buildings and basements with a gas detector; isolate the main or service if needed; keep continuous presence until the reading is 0%."),
])
DIMP = "NFG_Distribution_Integrity_Management_Plan_v3.pdf"
doc(DIMP, "Gas standard", None, None, [
    (1, "Northfield Gas Distribution Integrity Management Plan (DIMP) v3. Section 2 Threats: corrosion of steel mains (protected by cathodic "
        "protection), graphitization and joint failure of cast iron, slow crack growth of vintage PE (Aldyl-A), and excavation damage. Cast iron and "
        "bare steel are scheduled for replacement by 2035."),
    (2, "Section 4 Condition assessment. Mains are graded A (as new) to E (failed). Grade D: active deterioration that needs action within 60 days. "
        "Grade E: unfit for service. A Critical recommendation must be closed, or the main formally risk-assessed by the Distribution Engineer, "
        "before any leak on that main is downgraded or monitored only."),
])
ERP = "NFG_Emergency_Response_and_Public_Awareness_Procedure_v2.pdf"
doc(ERP, "Gas standard", None, None, [
    (1, "Northfield Gas Emergency Response and Public Awareness Procedure v2. Section 3 Sensitive sites: for any Grade 1 or Grade 2 leak within 300 "
        "feet of a school, hospital or care home, notify the site's facilities manager and agree access and evacuation arrangements."),
    (2, "Section 5 Planned and unplanned outages: isolating a main that interrupts more than 500 customers needs Operations Manager approval, a "
        "customer communication plan and a relight plan before isolation, except where life safety requires immediate isolation."),
])


def report(district, main_id, rid, name, assessed, grade, summary, findings, recs):
    file = f"Main_Condition_Assessment_{main_id}_{rid}.pdf"
    secs = [(1, f"Main condition assessment {rid} - {name} ({main_id}), district {district}. Assessment date {assessed}. Condition grade: {grade}. {summary}"),
            (2, "Findings. " + " ".join(findings)),
            (3, "Recommendations (ID | priority | status | due): " + " ; ".join(recs))]
    doc(file, "Main condition assessment", district, main_id, secs)


report("D1", "ST-1405", "MCA-2026-044", "8-inch coated steel main, Bridge Street river crossing approach", "2026-10-28", "D",
       "Direct assessment after the 2025 rectifier outage (GI-25-003). Active external corrosion found on the main west of the bridge.",
       ["F1: Pipe-to-soil potentials of -0.62 V to -0.71 V over 140 ft, below the -0.85 V protection criterion.",
        "F2: Coating disbonded at 3 excavations; corrosion pits up to 70% of wall thickness at dig 2 (grass bank, west of the bridge).",
        "F3: The rectifier was restored in October 2025, but protection has not recovered on this section."],
       ["R1 | Critical | Open | 2026-12-31 | Replace the 140 ft section west of the bridge; until then treat any leak on this section as Grade 2 or "
        "higher and re-check weekly. Do not downgrade or monitor-only any leak on this section",
        "R2 | High | Open | 2027-01-31 | Install additional anode bed and re-survey cathodic protection",
        "R3 | Medium | Closed | 2025-10-15 | Repair rectifier RX-14"])
report("D2", "CI-2201", "MCA-2025-071", "6-inch cast iron main, Elm Street", "2025-09-14", "C",
       "Cast iron main with graphitization at joints; scheduled for replacement in 2027.",
       ["F1: Two bell joints with lead/yarn seal deterioration. F2: Graphitization at one coupon, 25% wall."],
       ["R1 | High | Open | 2027-06-30 | Replace Elm Street cast iron (programme CIR-27)", "R2 | Medium | Open | 2026-12-31 | Winter joint survey"])
report("D2", "CI-2215", "MCA-2025-072", "8-inch cast iron main, Market Street", "2025-09-14", "C",
       "Cast iron main with repeated joint leaks; scheduled for replacement in 2027.",
       ["F1: Five joint leaks repaired in 5 years. F2: No through-wall graphitization found."],
       ["R1 | High | Open | 2027-06-30 | Replace Market Street cast iron (programme CIR-27)"])
report("D5", "AL-5106", "MCA-2026-012", "4-inch vintage PE (Aldyl-A) main, School Lane", "2026-02-17", "C",
       "Vintage Aldyl-A main with known susceptibility to slow crack growth at fittings.",
       ["F1: Slow crack growth failure at a tee in January 2026 (GI-26-004). F2: Remaining fittings of the same vintage."],
       ["R1 | High | Open | 2027-03-31 | Replace School Lane Aldyl-A main", "R2 | Medium | Closed | 2026-02-28 | Survey all fittings on School Lane"])
report("D3", "HP-0610", "MCA-2026-030", "6-inch high-pressure feeder, Foundry Avenue", "2026-06-11", "B",
       "Feeder in good condition; cathodic protection adequate.", ["F1: No coating defects at 2 inspection digs. F2: Line markers missing at Smelter Road."],
       ["R1 | Medium | Open | 2026-12-31 | Reinstall line markers at Smelter Road crossing"])
report("D1", "HP-0622", "MCA-2026-031", "8-inch high-pressure feeder, Harbour Way", "2026-06-11", "B",
       "Feeder in fair condition; two historic leaks at mechanical fittings.", ["F1: Cathodic protection adequate. F2: Two mechanical fittings near the ferry terminal."],
       ["R1 | Medium | Open | 2027-03-31 | Replace the two mechanical fittings near the ferry terminal"])
report("D1", "ST-1130", "MCA-2026-022", "6-inch coated steel main, River Road", "2026-05-20", "B",
       "Main in good condition; cathodic protection adequate.", ["F1: No findings beyond minor coating damage."], ["R1 | Low | Closed | 2026-06-01 | Touch-up coating"])

# ----------------------------------------------------------------------------------------------- write tables
print("Creating tables in", FQ)
create_table("districts", "district_id STRING, district_name STRING, description STRING, customers INT, dominant_material STRING",
             DISTRICTS, "Northfield Gas distribution districts (synthetic)")
create_table("mains", "main_id STRING, district_id STRING, street STRING, material STRING, install_year INT, diameter_in INT, pressure_class STRING, "
                      "operating_psig DOUBLE, cathodic_protection BOOLEAN, leaks_5y INT, customers_on_isolation_segment INT, "
                      "last_condition_assessment DATE, condition_grade STRING",
             MAINS, "Gas mains with leak history and latest condition grade (A best, E worst)")
create_table("leak_reports",
             "report_id STRING, source STRING, district_id STRING, main_id STRING, address STRING, reported_at TIMESTAMP, reading_location STRING, "
             "max_reading_pct_lel DOUBLE, distance_to_building_ft INT, gas_ignited BOOLEAN, blowing_gas BOOLEAN, excavation_damage BOOLEAN, "
             "sensitive_site STRING, sensitive_site_distance_ft INT, description STRING, reported_by STRING, status STRING",
             R, "Open gas leak reports awaiting triage (customer calls, surveys, first responders, excavation damage)")
create_table("leak_history", "leak_id STRING, district_id STRING, main_id STRING, material STRING, grade STRING, cause STRING, found_date DATE, "
                             "repaired_date DATE, days_to_repair INT, source STRING",
             history, "Repaired leaks, last 3 years")
create_table("gas_incidents", "incident_id STRING, district_id STRING, main_id STRING, incident_date DATE, description STRING, category STRING, "
                              "injuries INT, cost_usd INT",
             incidents, "Gas incidents (evacuations, ignitions, major outages), last 3 years")
create_table("gas_document_chunks", "chunk_uid STRING, doc_type STRING, file_name STRING, district_id STRING, main_id STRING, page_number INT, "
                                    "chunk_position INT, chunk_text STRING",
             DOCS, "Chunks of gas standards and main condition assessment reports (source of the AI Search index)")
sql(f"ALTER TABLE {FQ}.gas_document_chunks SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")

# ----------------------------------------------------------------------------------------------- governed rules
sql(f"""
CREATE OR REPLACE FUNCTION {FQ}.leak_grade_check(rid STRING)
RETURNS TABLE (rule_id STRING, rule_name STRING, triggered BOOLEAN, evidence STRING)
COMMENT 'Leak grading rules from the NFG Leak Classification and Response Standard v5.0 (sections 2-4). triggered = NULL means a manual check is needed. The PRELIMINARY row gives the grade from the deterministic rules only.'
RETURN
WITH r AS (SELECT l.*, m.material, m.operating_psig, m.leaks_5y, m.customers_on_isolation_segment
           FROM {FQ}.leak_reports l JOIN {FQ}.mains m USING (main_id) WHERE l.report_id = rid),
f AS (SELECT *,
        reading_location IN ('Inside building', 'Wall/foundation') AND max_reading_pct_lel > 0 AS g1a,
        reading_location = 'Confined space' AND max_reading_pct_lel >= 80 AS g1b,
        gas_ignited OR blowing_gas OR excavation_damage AS g1c,
        reading_location NOT IN ('Inside building', 'Wall/foundation', 'Confined space') AND max_reading_pct_lel >= 80 AND distance_to_building_ft <= 5 AS g1d,
        reading_location = 'Confined space' AND max_reading_pct_lel >= 20 AND max_reading_pct_lel < 80 AS g2a,
        reading_location = 'Under paving' AND max_reading_pct_lel >= 40 AS g2b,
        reading_location NOT IN ('Inside building', 'Wall/foundation', 'Confined space') AND max_reading_pct_lel > 0 AND distance_to_building_ft <= 15
          AND NOT (max_reading_pct_lel >= 80 AND distance_to_building_ft <= 5) AS g2c,
        operating_psig > 60 AS g2d,
        coalesce(sensitive_site_distance_ft <= 300, false) AS p1,
        material IN ('Cast iron', 'Bare steel') AS p2,
        leaks_5y >= 3 AS p3,
        customers_on_isolation_segment > 500 AS p4
      FROM r)
SELECT 'L-G1A', 'Gas inside a building or in a wall / foundation', g1a, concat('Reading location: ', reading_location, ', ', max_reading_pct_lel, '% LEL') FROM f
UNION ALL SELECT 'L-G1B', 'Confined space at or above 80% LEL', g1b, concat(reading_location, ', ', max_reading_pct_lel, '% LEL') FROM f
UNION ALL SELECT 'L-G1C', 'Ignited, blowing gas or excavation damage', g1c,
       concat('Ignited: ', gas_ignited, ', blowing/audible: ', blowing_gas, ', excavation damage: ', excavation_damage) FROM f
UNION ALL SELECT 'L-G1D', 'At or above 80% LEL within 5 ft of a building', g1d,
       concat(max_reading_pct_lel, '% LEL, ', distance_to_building_ft, ' ft from a building') FROM f
UNION ALL SELECT 'L-G2A', 'Confined space 20-80% LEL', g2a, concat(reading_location, ', ', max_reading_pct_lel, '% LEL') FROM f
UNION ALL SELECT 'L-G2B', 'Under paving at or above 40% LEL', g2b, concat(reading_location, ', ', max_reading_pct_lel, '% LEL') FROM f
UNION ALL SELECT 'L-G2C', 'Reading within 15 ft of a building', g2c,
       concat(max_reading_pct_lel, '% LEL, ', distance_to_building_ft, ' ft from a building (', reading_location, ')') FROM f
UNION ALL SELECT 'L-G2D', 'Leak on a main above 60 psig', g2d, concat('Main ', main_id, ' operates at ', operating_psig, ' psig') FROM f
UNION ALL SELECT 'L-P1', 'Sensitive site within 300 ft', p1,
       coalesce(concat(sensitive_site, ' at ', sensitive_site_distance_ft, ' ft'), 'No sensitive site recorded nearby') FROM f
UNION ALL SELECT 'L-P2', 'Cast iron or bare steel main', p2, concat('Main ', main_id, ' material: ', material) FROM f
UNION ALL SELECT 'L-P3', '3+ leaks on the main in 5 years', p3, concat('Main ', main_id, ': ', leaks_5y, ' leaks in 5 years') FROM f
UNION ALL SELECT 'L-P4', 'Isolation would interrupt > 500 customers', p4,
       concat(customers_on_isolation_segment, ' customers on the isolation segment of ', main_id) FROM f
UNION ALL SELECT 'L-P5', 'Main condition grade D/E or open Critical recommendation', CAST(NULL AS BOOLEAN),
       concat('MANUAL CHECK: read the latest condition assessment for main ', main_id) FROM f
UNION ALL SELECT 'PRELIMINARY',
       CASE WHEN g1a OR g1b OR g1c OR g1d THEN 'Grade 1' WHEN g2a OR g2b OR g2c OR g2d OR p1 OR p2 OR p3 OR p4 THEN 'Grade 2' ELSE 'Grade 3' END,
       CAST(NULL AS BOOLEAN),
       'Grade from the deterministic rules only (section 5). L-P5 from the condition assessment can still upgrade a Grade 3 to Grade 2.'
FROM f
""")
print("  leak_grade_check() function")

# ----------------------------------------------------------------------------------------------- evaluation set (ground truth)
EVAL = [
    ("LK-26-0101", "Grade 1", ["L-G1A", "L-P2", "L-P3"], "On-call Supervisor", "Immediate"),
    ("LK-26-0102", "Grade 3", [], "Leak Survey Technician", "Re-evaluate within 12 months"),
    ("LK-26-0103", "Grade 2", ["L-G2A"], "Leak Program Coordinator", "Repair within 90 days"),
    ("LK-26-0104", "Grade 1", ["L-G1C", "L-G1D"], "On-call Supervisor", "Immediate"),
    ("LK-26-0105", "Grade 2", ["L-G2B", "L-P1"], "Distribution Engineer", "Repair within 14 days"),
    ("LK-26-0106", "Grade 1", ["L-G1C", "L-G2D", "L-P4"], "Operations Manager", "Immediate"),
    ("LK-26-0107", "Grade 2", ["L-P5"], "Distribution Engineer", "Repair within 14 days"),
    ("LK-26-0108", "Grade 2", ["L-G2A"], "Leak Program Coordinator", "Repair within 90 days"),
    ("LK-26-0109", "Grade 1", ["L-G1D", "L-P1"], "Operations Manager", "Immediate"),
    ("LK-26-0110", "Grade 2", ["L-G2C"], "Leak Program Coordinator", "Repair within 90 days"),
    ("LK-26-0111", "Grade 2", ["L-P2", "L-P3"], "Distribution Engineer", "Repair within 14 days"),
    ("LK-26-0112", "Grade 3", [], "Leak Survey Technician", "Re-evaluate within 12 months"),
    ("LK-26-0113", "Grade 2", ["L-G2D"], "Leak Program Coordinator", "Repair within 90 days"),
    ("LK-26-0114", "Grade 1", ["L-G1A", "L-P4"], "Operations Manager", "Immediate"),
]
addresses = {r[0]: r[4] for r in R}
create_table("leak_eval_set", "report_id STRING, request STRING, expected_grade STRING, expected_triggers ARRAY<STRING>, expected_approver STRING, "
                              "expected_response STRING", [], "Evaluation set: leak reports with the expected triage outcome (ground truth from leak specialists)")
values = ",\n".join(f"({lit(rid)}, {lit(f'Triage leak report {rid} ({addresses[rid]}) and recommend a grade.')}, {lit(g)}, "
                    f"array({', '.join(lit(t) for t in trig)}), {lit(appr)}, {lit(resp)})" for rid, g, trig, appr, resp in EVAL)
sql(f"INSERT INTO {FQ}.leak_eval_set VALUES {values}")
print(f"  leak_eval_set: {len(EVAL)} rows")

# sanity check: the governed function agrees with the ground truth for every deterministic rule
for rid, grade, trig, appr, resp in EVAL:
    rows = sql(f"SELECT rule_id, rule_name, triggered FROM {FQ}.leak_grade_check('{rid}')").result.data_array
    got = sorted(x[0] for x in rows if x[2] == "true")
    exp = sorted(t for t in trig if t != "L-P5")
    prelim = next(x[1] for x in rows if x[0] == "PRELIMINARY")
    exp_prelim = "Grade 3" if trig == ["L-P5"] else grade
    flag = "OK " if got == exp and prelim == exp_prelim else "MISMATCH"
    print(f"  {flag} {rid}: triggered={got} preliminary={prelim} (expected {exp}, {exp_prelim}; final {grade}, {appr})")
