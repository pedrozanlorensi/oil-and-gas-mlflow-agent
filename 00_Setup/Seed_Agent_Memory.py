"""Seed long-term district memories ("lessons learned" from field crews) into the Lakebase memory store.

    DATABRICKS_CONFIG_PROFILE=<profile> GAS_MEMORY_SCHEMA=agent_memory python 00_Setup/Seed_Agent_Memory.py

The deployed app seeds these automatically at startup (warmup.py); use this script for local / dev schemas.
Idempotent: fixed keys, so re-running overwrites the same memories.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "05_Leak_Response_Desk_App"))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import leak_triage_agent as A  # noqa: E402

from district_lessons import SEED  # noqa: E402

store = A.memory_store()
for district, key, note, author in SEED:
    store.put(("district", district), key, {"note": note, "author": author, "created_at": "2026-11-20 09:00 UTC", "source": "seeded lesson learned"})
    print(f"  {district}: {note[:70]}...")
print("Semantic check:", [(i.namespace, round(i.score or 0, 3)) for i in store.search(("district", "D1"), query="corrosion protection river crossing", limit=2)])
