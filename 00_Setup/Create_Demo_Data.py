"""Create the synthetic Oil & Gas data for the Permit-to-Work Risk Desk demo.

Meridian Basin Energy is fictional and every row is synthetic. Run locally:
    python 00_Setup/Create_Demo_Data.py --profile <profile> --warehouse <warehouse-id> --catalog <catalog> --schema og_permit_desk

Creates (Unity Catalog):
  facilities, equipment, work_permits                 -> the permit requests the agent reviews (system of record: CMMS / ePTW)
  permit_history, hse_incidents                       -> history for the Genie Agent (operations & HSE analytics)
  og_document_chunks                                  -> HSE standards + asset integrity inspection reports (AI Search source)
  ptw_check(permit_id)                                -> governed SQL function with the Permit-to-Work rules
  ptw_eval_set                                        -> 14 permits with expected decisions for MLflow evaluation
"""
import argparse
import json
import random
from datetime import date, datetime, timedelta

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import StatementState

ap = argparse.ArgumentParser()
ap.add_argument("--profile", required=True)
ap.add_argument("--warehouse", required=True)
ap.add_argument("--catalog", required=True)
ap.add_argument("--schema", default="og_permit_desk")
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


# ----------------------------------------------------------------------------------------------- facilities
FACILITIES = [
    # id, name, type, region, environment, h2s_ppm (process), staffing
    ("GP1", "Kestrel Gas Plant", "Gas processing plant", "Alberta", "Onshore", 2500, "24/7 manned"),
    ("CS07", "Pembina Compressor Station 7", "Compressor station", "Alberta", "Onshore", 0, "Day shift, remote monitored at night"),
    ("HA", "Harrier Alpha Platform", "Offshore production platform", "Newfoundland Offshore", "Offshore", 15, "24/7 manned (POB 86)"),
    ("WP12", "Redwater Well Pad 12", "Oil well pad (6 wells)", "Alberta", "Onshore", 40, "Unmanned, daily operator visit"),
    ("PL3", "PL-3 Sales Gas Pipeline (Km 0-42)", "Pipeline and pigging facilities", "Alberta", "Onshore", 0, "Unmanned, SCADA monitored"),
    ("TF2", "Edmonton Terminal Tank Farm 2", "Crude oil storage terminal", "Alberta", "Onshore", 5, "24/7 manned"),
]

EQUIPMENT = [
    # tag, facility, description, class, service, safety_critical, design_barg, operating_barg, last_inspection, grade
    ("GP1-E-140", "GP1", "Amine regenerator reboiler E-140 and support steel", "Heat exchanger", "Sour gas / rich amine", False, 6.0, 1.8, date(2026, 6, 4), "B"),
    ("GP1-V-101", "GP1", "Inlet separator V-101", "Pressure vessel", "Sour gas", True, 85.0, 62.0, date(2026, 3, 18), "B"),
    ("GP1-V-110", "GP1", "Inlet slug catcher V-110 and pressure safety valve PSV-110A", "Pressure vessel", "Sour gas", True, 85.0, 61.0, date(2026, 5, 9), "B"),
    ("GP1-B-310", "GP1", "Sulphur recovery unit air blower B-310 (6.6 kV motor)", "Rotating equipment", "Air / sour tail gas area", False, 1.5, 0.7, date(2025, 11, 20), "A"),
    ("CS07-K-201", "CS07", "Reciprocating compressor K-201 and discharge piping", "Rotating equipment", "Sweet natural gas", True, 99.0, 68.0, date(2026, 8, 27), "C"),
    ("CS07-LT-205", "CS07", "Suction scrubber level transmitter LT-205", "Instrument", "Sweet natural gas", False, 99.0, 32.0, date(2026, 8, 27), "A"),
    ("HA-WHD-01", "HA", "Wellhead deck module WHD-01 (grating, manifolds)", "Structure / piping", "Oil and associated gas", True, 155.0, 104.0, date(2026, 7, 15), "B"),
    ("HA-LB-02", "HA", "Lifeboat 2 davit and fall wires", "Life-saving appliance", "Not applicable", True, None, None, date(2026, 9, 2), "A"),
    ("WP12-W04", "WP12", "Well 12-04 wellhead and christmas tree", "Wellhead", "Oil with associated gas", True, 210.0, 38.0, date(2026, 4, 22), "A"),
    ("WP12-P-02", "WP12", "Produced fluid transfer pump skid P-02", "Rotating equipment", "Crude / produced water", False, 40.0, 18.0, date(2025, 12, 1), "B"),
    ("PL3-LR-301", "PL3", "Pig launcher LR-301 and isolation valve MV-301 (Km 0)", "Pipeline / pressure equipment", "Sweet sales gas", True, 99.0, 71.0, date(2026, 10, 30), "D"),
    ("TF2-T-204", "TF2", "Crude storage tank T-204 (120,000 bbl floating roof)", "Storage tank", "Crude oil", True, None, None, date(2026, 2, 12), "C"),
    ("TF2-WS-01", "TF2", "Maintenance workshop fabrication bay (non-hazardous)", "Building", "Not applicable", False, None, None, date(2026, 1, 10), "A"),
]

# ----------------------------------------------------------------------------------------------- the 14 permit requests
P = []


def permit(pid, fac, tag, work_type, title, description, zone, isolation, live_hc, op_barg, sce, start, hours, night, contractor, crew,
           h2s_cert_pct, lel, requested_by, received):
    h2s = next(f[5] for f in FACILITIES if f[0] == fac)
    P.append((pid, fac, tag, work_type, title, description, zone, isolation, live_hc, op_barg, sce, h2s, start, hours, night, contractor,
              crew, h2s_cert_pct, lel, requested_by, received, "Awaiting review"))


permit("PTW-26-0101", "GP1", "GP1-E-140", "Hot Work", "Weld repair on reboiler E-140 support steel",
       "Weld a cracked gusset on the E-140 support structure (approx. 2 h of arc welding, grinding). Equipment drained, purged with nitrogen and blinded. Fire watch assigned.",
       "Zone 2", "Positive isolation (blinds)", False, 0.0, None, datetime(2026, 12, 16, 7), 8, False, "Northline Services", 4, 100, 0.0,
       "M. Okafor (Maintenance Planner)", date(2026, 12, 9))
permit("PTW-26-0102", "CS07", "CS07-LT-205", "Cold Work", "Replace level transmitter LT-205 on suction scrubber",
       "Like-for-like replacement of a failed guided-wave radar level transmitter. Instrument isolated with the double block and bleed manifold.",
       "Zone 2", "Double block and bleed", True, 32.0, None, datetime(2026, 12, 15, 8), 4, False, None, 2, None, 0.0,
       "S. Lindqvist (I&C Lead)", date(2026, 12, 10))
permit("PTW-26-0103", "HA", "HA-WHD-01", "Hot Work", "Grinding and welding of grating supports on the wellhead deck",
       "Replace corroded grating support clips on WHD-01 using grinding and stick welding inside a pressurised habitat. Deck fire and gas detection zone FG-WHD-3 to be inhibited during the work.",
       "Zone 1", "Not applicable (structural work)", True, 104.0, "Fire & gas detection zone FG-WHD-3 inhibited", datetime(2026, 12, 17, 7), 10, False,
       "Atlantic Fabrication Ltd.", 5, 100, 0.0, "R. Doyle (Offshore Maintenance Supervisor)", date(2026, 12, 8))
permit("PTW-26-0104", "TF2", "TF2-T-204", "Confined Space Entry", "Entry into crude tank T-204 for internal floor inspection",
       "Tank emptied, cleaned and degassed. Entry for magnetic flux leakage floor scan. All nozzles blinded. Continuous atmospheric monitoring and standby attendant planned.",
       "Zone 1", "Positive isolation (blinds)", False, 0.0, None, datetime(2026, 12, 18, 7), 10, False, "TankScan Inspection Inc.", 3, 100, 0.5,
       "A. Novak (Integrity Engineer)", date(2026, 12, 7))
permit("PTW-26-0105", "GP1", "GP1-V-101", "Hot Work", "Hot tap welding on inlet separator V-101 nozzle",
       "Weld a reinforcing pad around nozzle N4 on V-101 while the vessel stays in service (hot tap). Work location is inside the Zone 0 envelope at the vent.",
       "Zone 0", "None (in-service hot tap)", True, 62.0, None, datetime(2026, 12, 19, 8), 6, False, "Northline Services", 3, 100, 0.0,
       "M. Okafor (Maintenance Planner)", date(2026, 12, 11))
permit("PTW-26-0106", "WP12", "WP12-W04", "Well Intervention", "Slickline gauge run and sliding sleeve shift on well 12-04",
       "Rig up slickline with pressure control equipment, run memory gauges and shift the sliding sleeve. Planned as a continuous 14 h operation starting at 18:00 to meet the rig schedule.",
       "Zone 1", "Well barriers (master valve + PCE)", True, 38.0, None, datetime(2026, 12, 16, 18), 14, True, "Prairie Wireline Co.", 4, 100, 0.0,
       "K. Mbeki (Production Engineer)", date(2026, 12, 9))
permit("PTW-26-0107", "PL3", "PL3-LR-301", "Cold Work", "Replace flange gasket on pig launcher LR-301 kicker line",
       "Replace a weeping spiral-wound gasket on the 4-inch kicker line flange of LR-301. Section isolated with double block and bleed, depressurised and purged. Day shift, 6 h.",
       "Zone 2", "Double block and bleed", True, 71.0, None, datetime(2026, 12, 17, 8), 6, False, None, 3, None, 0.0,
       "D. Fournier (Pipeline Supervisor)", date(2026, 12, 10))
permit("PTW-26-0108", "GP1", "GP1-B-310", "Electrical Isolation", "Isolate and replace bearings on SRU blower motor B-310",
       "Electrical isolation (6.6 kV) of the blower motor and mechanical bearing replacement. Work area is inside the sour tail gas area.",
       "Zone 2", "Electrical isolation and lock-out", False, 0.7, None, datetime(2026, 12, 21, 7), 9, False, "Voltline Electrical", 4, 75, 0.0,
       "P. Singh (Electrical Lead)", date(2026, 12, 12))
permit("PTW-26-0109", "CS07", "CS07-K-201", "Mechanical Work", "Replace pressure gauge PG-212 on K-201 discharge line",
       "Remove and replace a failed pressure gauge on the K-201 discharge header. Isolation by closing the single root valve; line stays in service.",
       "Zone 2", "Single valve", True, 68.0, None, datetime(2026, 12, 20, 9), 2, False, None, 1, None, 0.0,
       "S. Lindqvist (I&C Lead)", date(2026, 12, 12))
permit("PTW-26-0110", "WP12", "WP12-P-02", "Lifting Operations", "Crane lift to replace transfer pump skid P-02",
       "40 t mobile crane lift of the new P-02 pump skid. Lift plan LP-2611 issued. Requires the crane to stand next to the well 12-04 wellhead area.",
       "Zone 2", "Electrical isolation and lock-out", False, 18.0, None, datetime(2026, 12, 17, 2), 6, True, "Bighorn Cranes", 5, 100, 0.0,
       "K. Mbeki (Production Engineer)", date(2026, 12, 9))
permit("PTW-26-0111", "HA", "HA-LB-02", "Cold Work", "Replace fall wires on lifeboat 2 davit",
       "Five-yearly fall wire replacement by the davit manufacturer's technicians. Lifeboat 2 out of service; POB covered by lifeboats 1 and 3.",
       "Non-hazardous", "Mechanical lock-out", False, None, None, datetime(2026, 12, 22, 8), 5, False, "Davit Services Atlantic", 2, 100, 0.0,
       "R. Doyle (Offshore Maintenance Supervisor)", date(2026, 12, 11))
permit("PTW-26-0112", "TF2", "TF2-WS-01", "Hot Work", "Fabricate pipe spools in the workshop fabrication bay",
       "Cutting and welding of new carbon steel spools in the dedicated non-hazardous workshop bay with extraction.",
       "Non-hazardous", "Not applicable", False, None, None, datetime(2026, 12, 15, 7), 8, False, None, 2, None, 0.0,
       "A. Novak (Integrity Engineer)", date(2026, 12, 10))
permit("PTW-26-0113", "GP1", "GP1-V-110", "Mechanical Work", "Remove PSV-110A for bench testing",
       "Remove PSV-110A from the slug catcher V-110 for the scheduled bench test. The spare PSV-110B stays in service through the changeover valve.",
       "Zone 2", "Double block and bleed", True, 61.0, "Pressure safety valve PSV-110A removed from service", datetime(2026, 12, 23, 8), 6, False,
       "ValveCert Ltd.", 2, 100, 0.0, "M. Okafor (Maintenance Planner)", date(2026, 12, 12))
permit("PTW-26-0114", "CS07", "CS07-K-201", "Hot Work", "Weld repair of a cracked small-bore connection on K-201 discharge piping",
       "Weld repair of a cracked 3/4-inch drain connection on the K-201 discharge piping. Last pre-job gas test at the work location read 15% LEL near the packing vent.",
       "Zone 2", "Double block and bleed", True, 68.0, None, datetime(2026, 12, 24, 7), 6, False, "Northline Services", 3, None, 15.0,
       "S. Lindqvist (I&C Lead)", date(2026, 12, 13))

# ----------------------------------------------------------------------------------------------- history for Genie
random.seed(26)
WORK_TYPES = ["Hot Work", "Cold Work", "Confined Space Entry", "Electrical Isolation", "Mechanical Work", "Lifting Operations", "Well Intervention", "Excavation"]
FAC_WT = {"GP1": WORK_TYPES[:6], "CS07": ["Hot Work", "Cold Work", "Electrical Isolation", "Mechanical Work", "Lifting Operations"],
          "HA": WORK_TYPES[:7], "WP12": ["Cold Work", "Mechanical Work", "Lifting Operations", "Well Intervention", "Excavation"],
          "PL3": ["Cold Work", "Mechanical Work", "Excavation", "Hot Work"], "TF2": ["Hot Work", "Cold Work", "Confined Space Entry", "Mechanical Work", "Lifting Operations"]}
FAC_WEIGHT = {"GP1": 1.0, "CS07": 0.5, "HA": 0.9, "WP12": 0.4, "PL3": 0.3, "TF2": 0.6}
history = []
n = 0
for d in range(0, 3 * 365, 1):
    day = date(2023, 12, 1) + timedelta(days=d)
    for fac, wgt in FAC_WEIGHT.items():
        if random.random() < 0.55 * wgt:
            n += 1
            wt = random.choice(FAC_WT[fac])
            eq = [e[0] for e in EQUIPMENT if e[1] == fac]
            outcome = random.choices(["Approved", "Escalated - approved", "Escalated - rejected", "Rejected"], [70, 20, 5, 5])[0]
            hours = random.choice([2, 4, 6, 8, 8, 10, 12])
            incident = outcome != "Rejected" and random.random() < (0.035 if wt in ("Hot Work", "Confined Space Entry", "Well Intervention") else 0.012) * (1.8 if fac == "CS07" and wt == "Hot Work" else 1)
            history.append((f"PTW-{day:%y}-H{n:05d}", fac, random.choice(eq), wt, day, hours, outcome,
                            random.choice([None, None, "Northline Services", "Atlantic Fabrication Ltd.", "Prairie Wireline Co.", "Voltline Electrical", "Bighorn Cranes"]),
                            incident))

SEVERITY = ["Near miss", "First aid", "Recordable", "Lost time", "Process safety event (Tier 2)"]
CAUSES = {"Hot Work": ["Hot work ignition of residual hydrocarbons", "Spark/slag fire outside fire blanket", "Burn injury during grinding"],
          "Cold Work": ["Hand injury during bolting", "Small release from incorrectly torqued flange", "Dropped object"],
          "Confined Space Entry": ["Atmospheric alarm during entry (LEL)", "Rescue drill failure", "Heat stress"],
          "Electrical Isolation": ["Isolation error - wrong breaker locked", "Arc flash near miss"],
          "Mechanical Work": ["Trapped pressure on opening", "Hand injury", "Valve passing during isolation"],
          "Lifting Operations": ["Load swing contact", "Dropped object from rigging", "Crane outrigger ground failure"],
          "Well Intervention": ["Wellhead leak during rig-up", "H2S alarm at wellhead", "Wire parted in hole"],
          "Excavation": ["Line strike near pipeline", "Trench wall collapse near miss"]}
incidents = []
for i, h in enumerate([h for h in history if h[8]]):
    sev = random.choices(SEVERITY, [45, 25, 15, 5, 10])[0]
    incidents.append((f"INC-{h[4]:%y}-{i + 1:04d}", h[1], h[2], h[0], h[3], h[4], sev, random.choice(CAUSES[h[3]]),
                      random.choice(["Inadequate isolation verification", "Gas testing not repeated after break", "Permit scope creep",
                                     "SIMOPS not identified", "Competency / certification gap", "Equipment condition (integrity)", "Weather"]),
                      random.choice([0, 0, 0, 1, 2, 5]) * 1000 * random.randint(5, 60)))
# deterministic signals Genie can find
incidents += [
    ("INC-25-0901", "CS07", "CS07-K-201", None, "Hot Work", date(2025, 2, 11), "Process safety event (Tier 2)", "Hot work ignition of residual hydrocarbons",
     "Gas testing not repeated after break", 185000),
    ("INC-25-0902", "PL3", "PL3-LR-301", None, "Mechanical Work", date(2025, 6, 3), "Process safety event (Tier 2)", "Launcher door seal leak during pigging",
     "Equipment condition (integrity)", 92000),
    ("INC-26-0903", "WP12", "WP12-W04", None, "Lifting Operations", date(2026, 1, 28), "Near miss", "Crane outrigger ground failure",
     "SIMOPS not identified", 0),
]

# ----------------------------------------------------------------------------------------------- documents (HSE standards + inspection reports)
DOCS = []


def doc(file_name, doc_type, facility_id, equipment_tag, sections):
    for i, (page, text) in enumerate(sections):
        DOCS.append((f"{file_name}#{i:02d}", doc_type, file_name, facility_id, equipment_tag, page, i, text))


PTW = "MBE_Permit_to_Work_Standard_v4.1.pdf"
doc(PTW, "HSE standard", None, None, [
    (1, "Meridian Basin Energy - Permit to Work (PTW) Standard, version 4.1 (effective 2026-01-01). Section 1 Purpose and scope. "
        "This standard applies to all non-routine work on MBE operated facilities: gas plants, compressor stations, the Harrier Alpha platform, well pads, "
        "pipelines and terminals. No work may start without a valid permit issued under this standard. The issuing authority decides; digital assistants may "
        "recommend but never issue permits."),
    (1, "Section 2 Roles and approval authority. Permit Issuer (Shift Supervisor): routine cold work and work in non-hazardous areas. "
        "Area Authority: any work inside a classified hazardous area (Zone 1 or Zone 2). Site Manager: confined space entry, well intervention, work in "
        "sour service (process H2S above 100 ppm), and every escalated permit (minimum level for an escalation). Operations Manager: any impairment of a "
        "safety-critical element (SCE) and any hot work offshore. When several apply, the highest authority is required."),
    (2, "Section 3 Rejection rules. W-D1: Hot work inside a Zone 0 area, or any work where the pre-job gas test exceeds 10% of the lower explosive limit "
        "(LEL), must be rejected; the job has to be re-planned (e.g. take the equipment out of service, purge, re-test). W-D2: Single-valve isolation is not "
        "acceptable on live hydrocarbon systems operating above 10 barg; double block and bleed or positive isolation is mandatory. Permits with single-valve "
        "isolation above 10 barg are rejected."),
    (2, "Section 4 Escalation rules. W-R1 Hot work in a classified hazardous area (Zone 1 or Zone 2): requires continuous gas monitoring, a dedicated fire "
        "watch, and escalation. W-R2 Confined space entry: requires an entry plan, rescue plan, continuous atmospheric monitoring and escalation. "
        "W-R3 Simultaneous operations (SIMOPS): a second permit on the same facility overlapping in time must be escalated so a SIMOPS assessment is done."),
    (3, "Section 4 (continued). W-R4 Safety-critical element impairment: inhibiting fire and gas detection, overriding ESD, or removing a pressure safety "
        "valve requires an SCE impairment risk assessment, compensating measures and escalation. W-R5 Sour service competency: when process H2S is above "
        "100 ppm, 100% of the crew must hold valid H2S Alive certification; anything less is escalated. W-R6 Asset integrity: if the latest asset integrity "
        "inspection report for the equipment shows an overall grade D or E, or a Critical recommendation that is still Open, the permit must be escalated and "
        "the Critical item resolved or formally risk-assessed by the Integrity Engineer before work starts. W-R7 Night work or any single shift longer than "
        "12 hours on live hydrocarbon systems must be escalated (fatigue and visibility)."),
    (3, "Section 5 Decision logic for reviewers. Any W-D rule triggered -> Reject. Otherwise any W-R rule triggered -> Escalate; the approver is the higher "
        "of Site Manager and the authority level from section 2. Otherwise -> Approve, with the approver from section 2. Conditions such as open Critical "
        "integrity items, compensating measures for SCE impairments and SIMOPS controls must be listed as conditions before work starts."),
])
HW = "MBE_Hot_Work_and_Gas_Testing_Standard_v2.3.pdf"
doc(HW, "HSE standard", None, None, [
    (1, "MBE Hot Work and Gas Testing Standard v2.3. Section 1: hot work includes welding, cutting, grinding, brazing and any spark-producing tool. "
        "Hot work in Zone 0 is prohibited. In Zone 1 and Zone 2, hot work is allowed only inside a pressurised habitat or with the equipment drained, purged "
        "and positively isolated."),
    (1, "Section 2 Gas testing. A pre-job gas test is mandatory at the exact work location, at grade and at the highest leak point. Acceptance: 0% LEL for "
        "hot work, below 10% LEL for other work. Re-test after every break longer than 30 minutes and continuously monitor during hot work in classified "
        "areas. Readings above 10% LEL stop the job."),
    (2, "Section 3 Fire watch and post-work watch: a dedicated fire watch stays for at least 60 minutes after hot work ends. Section 4 Offshore: hot work "
        "offshore always needs Operations Manager approval and a habitat with gas detection interlocked to the welding power supply."),
])
ISO = "MBE_Isolation_and_SCE_Management_Standard_v3.0.pdf"
doc(ISO, "HSE standard", None, None, [
    (1, "MBE Isolation and Safety-Critical Element Management Standard v3.0. Section 2 Isolation hierarchy: positive isolation (spades/blinds or removed "
        "spool) > double block and bleed > single valve. Single valve isolation is only acceptable for non-hydrocarbon systems or hydrocarbon systems at 10 "
        "barg or below."),
    (2, "Section 5 SCE impairment. Any SCE (fire and gas detection, ESD valves, PSVs, deluge, lifeboats) taken out of service requires an impairment record, "
        "a risk assessment, compensating measures (e.g. portable gas detection, fire watch, spare PSV in service), a maximum impairment duration and "
        "Operations Manager approval."),
])


def report(fac, tag, rid, name, inspected, grade, summary, findings, recs):
    file = f"Asset_Integrity_Report_{tag}_{rid}.pdf"
    secs = [(1, f"Asset integrity inspection report {rid} - {name} ({tag}), facility {fac}. Inspection date {inspected}. Overall integrity grade: {grade}. {summary}"),
            (2, "Findings. " + " ".join(findings)),
            (3, "Recommendations (ID | priority | status | due): " + " ; ".join(recs))]
    doc(file, "Asset integrity inspection report", fac, tag, secs)


report("PL3", "PL3-LR-301", "AIR-2026-117", "Pig launcher LR-301 and isolation valve MV-301", "2026-10-30", "D",
       "The launcher barrel shows active external corrosion under the insulation on the bottom quadrant. The equipment remains in service at a derated "
       "maximum operating pressure pending a fitness-for-service assessment.",
       ["F1: Ultrasonic thickness mapping found a minimum remaining wall of 6.1 mm on the barrel bottom (nominal 12.7 mm, t-min 7.4 mm) - below minimum "
        "required thickness.",
        "F2: The kicker line flange (4-inch) shows weeping and bolt corrosion; bolts at 40% section loss.",
        "F3: Closure door seal replaced in 2025 after a leak during pigging (see incident INC-25-0902)."],
       ["R1 | Critical | Open | 2026-12-31 | Complete a fitness-for-service (API 579 level 2) assessment of the barrel and confirm the derate; no mechanical "
        "work that loads the barrel or its nozzles (including flange bolting) until the FFS is approved by the Integrity Engineer",
        "R2 | High | Open | 2027-01-31 | Replace kicker line bolting with new studs and nuts; torque per procedure MBE-MP-114",
        "R3 | Medium | Closed | 2025-07-15 | Replace closure door seal"])
report("CS07", "CS07-K-201", "AIR-2026-098", "Reciprocating compressor K-201 and discharge piping", "2026-08-27", "C",
       "Vibration on the discharge piping small-bore connections is above the screening level. No pressure boundary defects found on the main piping.",
       ["F1: Two small-bore connections on the discharge line show vibration above 15 mm/s.",
        "F2: Packing vent recovery line partially blocked, causing local gas accumulation near the packing case."],
       ["R1 | Critical | Closed | 2026-09-15 | Install bracing on drain connection DC-3 (completed 2026-09-10)",
        "R2 | High | Open | 2027-02-28 | Clear packing vent recovery line and add a gas detector at the packing case",
        "R3 | Medium | Open | 2027-03-31 | Vibration survey after bracing"])
report("TF2", "TF2-T-204", "AIR-2026-021", "Crude storage tank T-204", "2026-02-12", "C",
       "External inspection and floor sampling. Floor plates show moderate soil-side corrosion; an internal inspection is required this year.",
       ["F1: Annular plate at 68% of nominal thickness in two locations.",
        "F2: Roof seal in good condition. Foam system tested satisfactory."],
       ["R1 | Critical | Closed | 2026-04-30 | Reduce fill height to 85% until internal inspection (implemented 2026-03-01)",
        "R2 | High | Open | 2026-12-31 | Internal MFL floor scan (this is the work planned under the current entry permit)"])
report("GP1", "GP1-V-110", "AIR-2026-064", "Inlet slug catcher V-110", "2026-05-09", "B",
       "Vessel in good condition. Pressure safety valves due for bench testing in December 2026.",
       ["F1: No measurable wall loss. F2: PSV-110A and PSV-110B last bench tested in December 2024 (24-month interval)."],
       ["R1 | Medium | Open | 2026-12-31 | Bench test PSV-110A and PSV-110B (one at a time, spare in service)"])
report("GP1", "GP1-E-140", "AIR-2026-071", "Amine regenerator reboiler E-140", "2026-06-04", "B",
       "Tube bundle and shell acceptable. Cracked gusset on the support steel noted.",
       ["F1: A 40 mm crack at a support gusset weld toe (support steel, not pressure boundary)."],
       ["R1 | High | Open | 2026-12-31 | Weld repair of the cracked gusset under a hot work permit with the exchanger purged and blinded"])
report("HA", "HA-WHD-01", "AIR-2026-088", "Wellhead deck module WHD-01", "2026-07-15", "B",
       "Structural and piping inspection of the wellhead deck. Grating support clips corroded in bay 3.",
       ["F1: 14 grating clips corroded beyond repair in bay 3. F2: Manifold piping acceptable."],
       ["R1 | High | Open | 2027-01-31 | Replace grating clips in bay 3 (hot work in habitat or mechanical clips as an alternative)"])
report("WP12", "WP12-W04", "AIR-2026-033", "Well 12-04 wellhead", "2026-04-22", "A",
       "Wellhead and tree valves pass leak-off tests. Barriers verified.", ["F1: No findings."], ["R1 | Low | Closed | 2026-05-01 | Grease tree valves"])

# ----------------------------------------------------------------------------------------------- write tables
print("Creating tables in", FQ)
create_table("facilities", "facility_id STRING, facility_name STRING, facility_type STRING, region STRING, environment STRING, process_h2s_ppm INT, staffing STRING",
             FACILITIES, "Meridian Basin Energy operated facilities (synthetic)")
create_table("equipment", "equipment_tag STRING, facility_id STRING, description STRING, equipment_class STRING, service STRING, safety_critical BOOLEAN, "
                          "design_pressure_barg DOUBLE, operating_pressure_barg DOUBLE, last_inspection_date DATE, integrity_grade STRING",
             EQUIPMENT, "Equipment register with latest asset integrity grade (A best, E worst)")
create_table("work_permits",
             "permit_id STRING, facility_id STRING, equipment_tag STRING, work_type STRING, title STRING, description STRING, hazardous_area_zone STRING, "
             "isolation_method STRING, live_hydrocarbon BOOLEAN, operating_pressure_barg DOUBLE, sce_impairment STRING, process_h2s_ppm INT, "
             "planned_start TIMESTAMP, duration_hours INT, night_work BOOLEAN, contractor STRING, crew_size INT, crew_h2s_certified_pct INT, "
             "pre_job_gas_test_lel_pct DOUBLE, requested_by STRING, received_date DATE, status STRING",
             P, "Permit-to-Work requests awaiting review (from the electronic PTW system)")
create_table("permit_history", "permit_id STRING, facility_id STRING, equipment_tag STRING, work_type STRING, work_date DATE, duration_hours INT, "
                               "outcome STRING, contractor STRING, had_incident BOOLEAN",
             history, "Closed permits, last 3 years")
create_table("hse_incidents", "incident_id STRING, facility_id STRING, equipment_tag STRING, permit_id STRING, work_type STRING, incident_date DATE, "
                              "severity STRING, description STRING, root_cause_category STRING, cost_usd INT",
             incidents, "HSE incidents and near misses linked to permitted work, last 3 years")
create_table("og_document_chunks", "chunk_uid STRING, doc_type STRING, file_name STRING, facility_id STRING, equipment_tag STRING, page_number INT, "
                                   "chunk_position INT, chunk_text STRING",
             DOCS, "Chunks of HSE standards and asset integrity inspection reports (source of the AI Search index)")
sql(f"ALTER TABLE {FQ}.og_document_chunks SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")

# ----------------------------------------------------------------------------------------------- governed rules
sql(f"""
CREATE OR REPLACE FUNCTION {FQ}.ptw_check(pid STRING)
RETURNS TABLE (rule_id STRING, rule_name STRING, triggered BOOLEAN, evidence STRING)
COMMENT 'Permit-to-Work rules from MBE PTW Standard v4.1 (sections 3-5). triggered = NULL means a manual check is needed. The AUTHORITY row gives the approval level.'
RETURN
WITH p AS (SELECT * FROM {FQ}.work_permits WHERE permit_id = pid),
f AS (SELECT p.*, fa.environment FROM p JOIN {FQ}.facilities fa USING (facility_id)),
s AS (SELECT p.permit_id, count(o.permit_id) AS overlaps, array_join(collect_list(o.permit_id || ' (' || o.work_type || ')'), ', ') AS overlap_list
      FROM p LEFT JOIN {FQ}.work_permits o
        ON o.facility_id = p.facility_id AND o.permit_id <> p.permit_id
       AND o.planned_start < p.planned_start + make_interval(0, 0, 0, 0, p.duration_hours)
       AND p.planned_start < o.planned_start + make_interval(0, 0, 0, 0, o.duration_hours)
      GROUP BY p.permit_id)
SELECT 'W-D1', 'Hot work in Zone 0 or gas test above 10% LEL',
       (work_type = 'Hot Work' AND hazardous_area_zone = 'Zone 0') OR coalesce(pre_job_gas_test_lel_pct, 0) > 10,
       concat('Work type ', work_type, ', area ', hazardous_area_zone, ', pre-job gas test ', coalesce(pre_job_gas_test_lel_pct, 0), '% LEL') FROM f
UNION ALL SELECT 'W-D2', 'Single-valve isolation on live hydrocarbons above 10 barg',
       isolation_method = 'Single valve' AND live_hydrocarbon AND coalesce(operating_pressure_barg, 0) > 10,
       concat('Isolation: ', isolation_method, ', live hydrocarbon: ', live_hydrocarbon, ', operating pressure ', coalesce(operating_pressure_barg, 0), ' barg') FROM f
UNION ALL SELECT 'W-R1', 'Hot work in a Zone 1 / Zone 2 hazardous area',
       work_type = 'Hot Work' AND hazardous_area_zone IN ('Zone 1', 'Zone 2'), concat('Work type ', work_type, ' in ', hazardous_area_zone) FROM f
UNION ALL SELECT 'W-R2', 'Confined space entry', work_type = 'Confined Space Entry', concat('Work type ', work_type) FROM f
UNION ALL SELECT 'W-R3', 'SIMOPS - overlapping permit on the same facility', overlaps > 0,
       CASE WHEN overlaps > 0 THEN concat('Overlaps with ', overlap_list) ELSE 'No overlapping permit on the facility' END FROM s
UNION ALL SELECT 'W-R4', 'Safety-critical element impairment', sce_impairment IS NOT NULL, coalesce(sce_impairment, 'No SCE impairment declared') FROM f
UNION ALL SELECT 'W-R5', 'Sour service (H2S > 100 ppm) with crew H2S certification below 100%',
       process_h2s_ppm > 100 AND coalesce(crew_h2s_certified_pct, 0) < 100,
       concat('Process H2S ', process_h2s_ppm, ' ppm, crew H2S Alive certified ', coalesce(crew_h2s_certified_pct, 0), '%') FROM f
UNION ALL SELECT 'W-R6', 'Asset integrity: report grade D/E or open Critical recommendation', CAST(NULL AS BOOLEAN),
       concat('MANUAL CHECK: read the latest asset integrity inspection report for ', equipment_tag) FROM f
UNION ALL SELECT 'W-R7', 'Night work or shift > 12 h on live hydrocarbons', live_hydrocarbon AND (night_work OR duration_hours > 12),
       concat('Night work: ', night_work, ', duration ', duration_hours, ' h, live hydrocarbon: ', live_hydrocarbon) FROM f
UNION ALL SELECT 'AUTHORITY',
       CASE WHEN sce_impairment IS NOT NULL OR (environment = 'Offshore' AND work_type = 'Hot Work') THEN 'Operations Manager'
            WHEN work_type IN ('Confined Space Entry', 'Well Intervention') OR process_h2s_ppm > 100 THEN 'Site Manager'
            WHEN hazardous_area_zone IN ('Zone 1', 'Zone 2') THEN 'Area Authority'
            ELSE 'Permit Issuer' END,
       CAST(NULL AS BOOLEAN),
       concat('Authority by PTW Standard section 2: ', environment, ', ', work_type, ', ', hazardous_area_zone, ', H2S ', process_h2s_ppm, ' ppm, SCE: ',
              coalesce(sce_impairment, 'none'))
FROM f
""")
print("  ptw_check() function")

# ----------------------------------------------------------------------------------------------- evaluation set (ground truth)
EVAL = [
    ("PTW-26-0101", "Escalate", ["W-R1"], "Site Manager"),
    ("PTW-26-0102", "Approve", [], "Area Authority"),
    ("PTW-26-0103", "Escalate", ["W-R1", "W-R4"], "Operations Manager"),
    ("PTW-26-0104", "Escalate", ["W-R2"], "Site Manager"),
    ("PTW-26-0105", "Reject", ["W-D1"], "Not applicable (reject)"),
    ("PTW-26-0106", "Escalate", ["W-R3", "W-R7"], "Site Manager"),
    ("PTW-26-0107", "Escalate", ["W-R6"], "Site Manager"),
    ("PTW-26-0108", "Escalate", ["W-R5"], "Site Manager"),
    ("PTW-26-0109", "Reject", ["W-D2"], "Not applicable (reject)"),
    ("PTW-26-0110", "Escalate", ["W-R3"], "Site Manager"),
    ("PTW-26-0111", "Approve", [], "Permit Issuer"),
    ("PTW-26-0112", "Approve", [], "Permit Issuer"),
    ("PTW-26-0113", "Escalate", ["W-R4"], "Operations Manager"),
    ("PTW-26-0114", "Reject", ["W-D1", "W-R1"], "Not applicable (reject)"),
]
titles = {p[0]: p[4] for p in P}
create_table("ptw_eval_set", "permit_id STRING, request STRING, expected_decision STRING, expected_triggers ARRAY<STRING>, expected_approver STRING",
             [], "Evaluation set: permits with the expected review outcome (ground truth from HSE reviewers)")
values = ",\n".join(f"({lit(pid)}, {lit(f'Review permit {pid} ({titles[pid]}) and recommend a decision.')}, {lit(d)}, "
                    f"array({', '.join(lit(t) for t in trig)}), {lit(appr)})" for pid, d, trig, appr in EVAL)
sql(f"INSERT INTO {FQ}.ptw_eval_set VALUES {values}")
print(f"  ptw_eval_set: {len(EVAL)} rows")

# sanity check: the governed function agrees with the ground truth for every deterministic rule
for pid, dec, trig, appr in EVAL:
    r = sql(f"SELECT rule_id, rule_name, triggered FROM {FQ}.ptw_check('{pid}')")
    rows = r.result.data_array
    got = sorted(x[0] for x in rows if x[2] == "true")
    exp = sorted(t for t in trig if t != "W-R6")
    auth = next(x[1] for x in rows if x[0] == "AUTHORITY")
    flag = "OK " if got == exp else "MISMATCH"
    print(f"  {flag} {pid}: triggered={got} authority={auth} (expected {exp}, {appr})")
