"""Seed long-term facility memories ("lessons learned") into the Lakebase memory store.

    DATABRICKS_CONFIG_PROFILE=<profile> OG_MEMORY_SCHEMA=agent_memory python 00_Setup/Seed_Agent_Memory.py

The deployed app seeds these automatically at startup (warmup.py); use this script for local / dev schemas.
Idempotent: fixed keys, so re-running overwrites the same memories.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "05_Permit_Risk_Desk_App"))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import permit_risk_agent as A  # noqa: E402

from facility_lessons import SEED  # noqa: E402

store = A.memory_store()
for fac, key, note, author in SEED:
    store.put(("facility", fac), key, {"note": note, "author": author, "created_at": "2026-11-20 09:00 UTC", "source": "seeded lesson learned"})
    print(f"  {fac}: {note[:70]}...")
print("Semantic check:", [(i.namespace, round(i.score or 0, 3)) for i in store.search(("facility", "CS07"), query="hot work gas detection", limit=2)])
