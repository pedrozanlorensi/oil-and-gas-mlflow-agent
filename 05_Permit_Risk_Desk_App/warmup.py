"""Runs as the app's service principal before Streamlit starts: creates (and so owns) the Lakebase memory schema and tables,
and seeds the facility lessons learned once if the store is empty. Never blocks the app from starting."""
import os
import sys
import traceback

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
try:
    import permit_risk_agent as A
    A.checkpointer()
    store = A.memory_store()
    print(f"[warmup] Lakebase memory ready: project={A.LAKEBASE_PROJECT} branch={A.LAKEBASE_BRANCH} schema={A.MEMORY_SCHEMA}")
    if not store.search(("facility",), limit=1):
        from facility_lessons import SEED
        for fac, key, note, author in SEED:
            store.put(("facility", fac), key, {"note": note, "author": author, "created_at": "2026-11-20 09:00 UTC", "source": "seeded lesson learned"})
        print(f"[warmup] seeded {len(SEED)} facility lessons learned")
except Exception:
    traceback.print_exc()
    print("[warmup] memory setup failed - the app will start and show the error in the sidebar", file=sys.stderr)
