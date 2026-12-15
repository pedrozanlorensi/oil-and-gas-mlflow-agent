"""Runs as the app's service principal before Streamlit starts. It never blocks the app from starting.

1. Creates (and so owns) the Lakebase memory schema and tables.
2. Turns on per-user isolation: the conversation ownership table and forced row-level security on every memory table.
3. Retention: deletes conversations with no activity for GAS_CONVERSATION_TTL_DAYS days.
4. Self-test: proves that one user cannot read, list, take over or write another user's conversations and private memories.
5. Seeds the district lessons learned once, if the store has none.
"""
import os
import sys
import traceback

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
try:
    import leak_triage_agent as A
    A.checkpointer()
    store = A.memory_store()
    print(f"[warmup] Lakebase memory ready: project={A.LAKEBASE_PROJECT} branch={A.LAKEBASE_BRANCH} schema={A.MEMORY_SCHEMA}")
    A.setup_security()
    print("[warmup] row-level security enabled on conversations and private memories")
    print(f"[warmup] retention: deleted {A.purge_expired_conversations()} conversations inactive for {A.CONVERSATION_TTL_DAYS}+ days")
    result = A.rls_self_test()
    print(f"[warmup] isolation self-test: {'PASSED' if result.get('passed') else 'FAILED' if 'passed' in result else 'SKIPPED'} {result}")
    if not store.search(("district",), limit=1):
        from district_lessons import SEED
        for fac, key, note, author in SEED:
            store.put(("district", fac), key, {"note": note, "author": author, "created_at": "2026-11-20 09:00 UTC", "source": "seeded lesson learned"})
        print(f"[warmup] seeded {len(SEED)} district lessons learned")
except Exception:
    traceback.print_exc()
    print("[warmup] memory setup failed - the app will start and show the error in the sidebar", file=sys.stderr)
