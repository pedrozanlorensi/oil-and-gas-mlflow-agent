"""Permit-to-Work Risk Agent (LangGraph) with Lakebase memory, for oil and gas permit-to-work reviews.

An HSE assistant for Meridian Basin Energy (fictional, synthetic data). The person with authority decides; the agent recommends.
A message that mentions a permit ID starts a structured review; anything else is chat.
  intake    -> load the permit request + governed rule check (ptw_check) + recall memories from Lakebase
  research  -> ReAct loop over tools: AI Search over HSE standards / inspection reports, the Genie Agent, rule check
  decide    -> structured recommendation (Approve / Escalate / Reject) + memo, saved to the review log in Lakebase
  chat      -> any other message: answer with the same tools (+ save_memory), on the conversation restored from Lakebase

Memory (Lakebase Postgres, autoscaling project):
  short-term : LangGraph checkpointer (CheckpointSaver) -> every conversation survives restarts
  long-term  : LangGraph store (DatabricksStore, pgvector + GTE embeddings) with namespaces
                 ("facility", <id>)  lessons learned at a site (from supervisors, or the agent when asked to remember)
                 ("user", <user key>) reviewer preferences (memo style, language, ...), private to the reviewer
                 ("reviews", <id>)   log of past reviews of a permit (thread id, decision, approver)

Isolation: every conversation has an owner (table conversation_owners). Lakebase row-level security, keyed on a hash of the
reviewer's e-mail, only lets a reviewer read their own conversations and private memories; facility lessons and the review log
are shared on purpose. Conversations expire after OG_CONVERSATION_TTL_DAYS without activity. E-mails are masked in MLflow traces.

Runs the same way in a notebook, a Databricks App and MLflow (models-from-code via ResponsesAgent).
"""
from __future__ import annotations

import contextvars, hashlib, json, os, re, uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from operator import add
from typing import Annotated, Any, Literal, Optional, TypedDict

import mlflow
from mlflow.entities import SpanType
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import StatementParameterListItem, StatementState
from databricks_langchain import ChatDatabricks
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import InjectedState, ToolNode
from pydantic import BaseModel, Field

# ----------------------------------------------------------------------------- configuration
# Settings come from environment variables. The YOUR_* defaults are placeholders: fill them in once with
#   python 00_Setup/Configure.py --catalog <catalog> --warehouse <warehouse-id> --genie-space <genie-space-id>
CATALOG = os.environ.get("OG_CATALOG", "YOUR_CATALOG")
SCHEMA = os.environ.get("OG_SCHEMA", "og_permit_desk")
WAREHOUSE_ID = os.environ.get("OG_WAREHOUSE_ID", "YOUR_WAREHOUSE_ID")
GENIE_SPACE_ID = os.environ.get("OG_GENIE_SPACE_ID", "YOUR_GENIE_SPACE_ID")
VS_INDEX = os.environ.get("OG_VS_INDEX", f"{CATALOG}.{SCHEMA}.og_document_chunks_index")
LLM_ENDPOINT = os.environ.get("OG_LLM_ENDPOINT", "databricks-claude-sonnet-5-5")
# Optional: governed LLM access through a Unity Gateway model service (OpenAI-compatible). Empty = call the FMAPI endpoint directly.
LLM_MODEL_SERVICE = os.environ.get("OG_LLM_MODEL_SERVICE", "")
# Lakebase memory. Set OG_LAKEBASE_PROJECT="" to fall back to in-process memory (nothing persisted).
LAKEBASE_PROJECT = os.environ.get("OG_LAKEBASE_PROJECT", "og-permit-desk-memory")
LAKEBASE_BRANCH = os.environ.get("OG_LAKEBASE_BRANCH", "production")
MEMORY_SCHEMA = os.environ.get("OG_MEMORY_SCHEMA", "agent_memory")
EMBEDDING_ENDPOINT = os.environ.get("OG_EMBEDDING_ENDPOINT", "databricks-gte-large-en")
EMBEDDING_DIMS = 1024
FQ = f"{CATALOG}.{SCHEMA}"

_w: Optional[WorkspaceClient] = None


def ws() -> WorkspaceClient:
    global _w
    if _w is None:
        _w = WorkspaceClient()
    return _w


def make_llm():
    """Chat model for the agent: Unity Gateway model service (OpenAI-compatible API) or a direct FMAPI endpoint."""
    if LLM_MODEL_SERVICE:
        import httpx
        from langchain_openai import ChatOpenAI

        class _DatabricksAuth(httpx.Auth):   # fresh Databricks token on every call (user, notebook or app identity)
            def auth_flow(self, request):
                for k, v in ws().config.authenticate().items():
                    request.headers[k] = v
                yield request

        host = ws().config.host.rstrip("/")
        return ChatOpenAI(model=LLM_MODEL_SERVICE, base_url=f"{host}/ai-gateway/mlflow/v1", api_key="databricks",
                          http_client=httpx.Client(auth=_DatabricksAuth(), timeout=240), max_tokens=16000)
    return ChatDatabricks(endpoint=LLM_ENDPOINT, max_tokens=16000)


def run_sql(statement: str, params: dict | None = None) -> list[dict]:
    """Run a parameterized SQL statement on the serverless warehouse and return rows as dicts."""
    r = ws().statement_execution.execute_statement(
        warehouse_id=WAREHOUSE_ID, statement=statement, wait_timeout="50s",
        parameters=[StatementParameterListItem(name=k, value=str(v)) for k, v in (params or {}).items()])
    while r.status.state in (StatementState.PENDING, StatementState.RUNNING):
        r = ws().statement_execution.get_statement(r.statement_id)
    if r.status.state != StatementState.SUCCEEDED:
        raise RuntimeError(r.status.error.message if r.status.error else str(r.status.state))
    cols = [c.name for c in r.manifest.schema.columns]
    return [dict(zip(cols, row)) for row in (r.result.data_array or [])] if r.result else []


# ----------------------------------------------------------------------------- Lakebase memory, with per-user isolation
# Who is acting is set per request (send / stream / get_thread / the app) in a context variable. Every Lakebase connection
# used by the checkpointer and the store sends it to Postgres (set_config('og.user_key', ...)), where row-level security policies
# (setup_security) only return that user's conversations and private memories.
_CURRENT_USER: contextvars.ContextVar[str] = contextvars.ContextVar("og_user_key", default="")
_MAINTENANCE: contextvars.ContextVar[bool] = contextvars.ContextVar("og_maintenance", default=False)
CONVERSATION_TTL_DAYS = int(os.environ.get("OG_CONVERSATION_TTL_DAYS", "90"))
_IDENTITY_SQL = "SELECT set_config('og.user_key', %s, false), set_config('og.maintenance', %s, false)"
_store = None
_checkpointer = None
_LOCAL_OWNERS: dict[str, dict] = {}     # ownership registry when Lakebase is disabled (OG_LAKEBASE_PROJECT="")


class ConversationAccessError(PermissionError):
    """Raised when a user tries to open, continue or delete a conversation that is not theirs."""


def user_key(user_id: str) -> str:
    """Stable, non-reversible key for a user: SHA-256 of the normalised e-mail. Used for namespaces, ownership and traces."""
    norm = (user_id or "anonymous").strip().lower()
    return "u_" + hashlib.sha256(norm.encode()).hexdigest()[:32]


def user_ns(user_id: str) -> tuple:
    """Store namespace for a reviewer's private memories (preferences)."""
    return ("user", user_key(user_id))


@contextmanager
def as_user(user_id: str):
    """Run the block as this user: Lakebase row-level security only shows their conversations and private memories."""
    token = _CURRENT_USER.set(user_key(user_id))
    try:
        yield
    finally:
        _CURRENT_USER.reset(token)


@contextmanager
def _maintenance():
    """Retention jobs only: lets the row-level security policies see every user's conversations."""
    token = _MAINTENANCE.set(True)
    try:
        yield
    finally:
        _MAINTENANCE.reset(token)


def _identity_params() -> tuple:
    return (_CURRENT_USER.get(), "on" if _MAINTENANCE.get() else "off")


def _bind(config: RunnableConfig | None) -> None:
    """Inside graph nodes and tools: make sure the acting user is set, even if a worker thread lost the context."""
    _CURRENT_USER.set(user_key(_user(config)))


def memory_store():
    """Long-term memory: LangGraph store on Lakebase with semantic search (pgvector + GTE embeddings), user-scoped connections."""
    global _store
    if _store is None:
        if LAKEBASE_PROJECT:
            from databricks_langchain import DatabricksStore
            from langgraph.store.postgres import PostgresStore

            class _UserScopedStore(DatabricksStore):
                def _with_store(self, fn, *args, **kwargs):
                    with self._lakebase.connection() as conn:
                        conn.execute(_IDENTITY_SQL, _identity_params())
                        store = PostgresStore(conn=conn, index=self.index_config) if self.index_config is not None else PostgresStore(conn=conn)
                        return fn(store, *args, **kwargs)

            _store = _UserScopedStore(project=LAKEBASE_PROJECT, branch=LAKEBASE_BRANCH, workspace_client=ws(), schema=MEMORY_SCHEMA,
                                      embedding_endpoint=EMBEDDING_ENDPOINT, embedding_dims=EMBEDDING_DIMS, embedding_fields=["note"])
        else:
            from langgraph.store.memory import InMemoryStore
            _store = InMemoryStore()
        if hasattr(_store, "setup"):
            _store.setup()   # creates the schema / tables on first use (idempotent)
    return _store


def checkpointer():
    """Short-term memory: LangGraph checkpointer on Lakebase (one thread per conversation), user-scoped connections."""
    global _checkpointer
    if _checkpointer is None:
        if LAKEBASE_PROJECT:
            from databricks_langchain import CheckpointSaver

            class _UserScopedCheckpointSaver(CheckpointSaver):
                @contextmanager
                def _cursor(self, *, pipeline: bool = False):
                    with super()._cursor(pipeline=pipeline) as cur:
                        cur.execute(_IDENTITY_SQL, _identity_params())
                        yield cur

            _checkpointer = _UserScopedCheckpointSaver(project=LAKEBASE_PROJECT, branch=LAKEBASE_BRANCH, workspace_client=ws(), schema=MEMORY_SCHEMA)
            _checkpointer.setup()
        else:
            from langgraph.checkpoint.memory import InMemorySaver
            _checkpointer = InMemorySaver()
    return _checkpointer


@contextmanager
def _db():
    """A Lakebase connection that carries the acting user's identity (for row-level security)."""
    with memory_store()._lakebase.connection() as conn:
        conn.execute(_IDENTITY_SQL, _identity_params())
        yield conn


def _t(name: str) -> str:
    """Schema-qualified, quoted table name in the memory schema."""
    return f'"{MEMORY_SCHEMA}"."{name}"'


def setup_security() -> None:
    """Create the conversation ownership table and force row-level security on every memory table. Idempotent.
    Must run as the tables' owner (the app's service principal, at app start), after the checkpointer and store are set up."""
    if not LAKEBASE_PROJECT:
        return
    checkpointer(), memory_store()
    me = "current_setting('og.user_key', true)"
    maint = "coalesce(current_setting('og.maintenance', true), '') = 'on'"
    owns_thread = f"thread_id IN (SELECT o.thread_id FROM {_t('conversation_owners')} o WHERE o.owner_key = {me})"
    private_ok = (f"((prefix NOT LIKE 'user.%' AND prefix NOT LIKE 'threads.%') "
                  f"OR prefix = 'user.' || {me} OR prefix = 'threads.' || {me})")
    policies = {
        "conversation_owners": f"owner_key = {me} OR {maint}",
        "checkpoints": f"{owns_thread} OR {maint}",
        "checkpoint_writes": f"{owns_thread} OR {maint}",
        "checkpoint_blobs": f"{owns_thread} OR {maint}",
        "store": f"{private_ok} OR {maint}",
        "store_vectors": f"{private_ok} OR {maint}",
    }
    with _db() as conn:
        conn.execute(f"""CREATE TABLE IF NOT EXISTS {_t('conversation_owners')} (
            thread_id text PRIMARY KEY, owner_key text NOT NULL, title text,
            created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now())""")
        conn.execute(f"CREATE INDEX IF NOT EXISTS conversation_owners_owner_idx ON {_t('conversation_owners')} (owner_key, updated_at DESC)")
        for table, rule in policies.items():
            conn.execute(f"ALTER TABLE {_t(table)} ENABLE ROW LEVEL SECURITY")
            conn.execute(f"ALTER TABLE {_t(table)} FORCE ROW LEVEL SECURITY")     # applies to the table owner (the app) too
            conn.execute(f"DROP POLICY IF EXISTS og_isolation ON {_t(table)}")
            conn.execute(f"CREATE POLICY og_isolation ON {_t(table)} FOR ALL USING ({rule}) WITH CHECK ({rule})")


def claim_conversation(thread_id: str, user_id: str, title: str = "") -> None:
    """Make sure a conversation belongs to this user: claim it if it is new, refuse it if it is someone else's."""
    key = user_key(user_id)
    if not LAKEBASE_PROJECT:
        row = _LOCAL_OWNERS.setdefault(thread_id, {"owner_key": key, "title": title[:120], "created_at": _now(), "updated_at": _now()})
        if row["owner_key"] != key:
            raise ConversationAccessError("This conversation belongs to another user.")
        return
    with as_user(user_id), _db() as conn:
        conn.execute(f"INSERT INTO {_t('conversation_owners')} (thread_id, owner_key, title) VALUES (%s, %s, %s) "
                     "ON CONFLICT (thread_id) DO NOTHING", (thread_id, key, title[:120]))
        row = conn.execute(f"SELECT owner_key FROM {_t('conversation_owners')} WHERE thread_id = %s", (thread_id,)).fetchone()
    if not row or row["owner_key"] != key:      # invisible under row-level security, or (for admins) owned by someone else
        raise ConversationAccessError("This conversation belongs to another user.")


def owns_conversation(thread_id: str, user_id: str) -> bool:
    key = user_key(user_id)
    if not LAKEBASE_PROJECT:
        return _LOCAL_OWNERS.get(thread_id, {}).get("owner_key") == key
    with as_user(user_id), _db() as conn:
        row = conn.execute(f"SELECT 1 FROM {_t('conversation_owners')} WHERE thread_id = %s AND owner_key = %s", (thread_id, key)).fetchone()
    return row is not None


def touch_conversation(thread_id: str, user_id: str) -> None:
    if not LAKEBASE_PROJECT:
        _LOCAL_OWNERS.get(thread_id, {})["updated_at"] = _now()
        return
    with as_user(user_id), _db() as conn:
        conn.execute(f"UPDATE {_t('conversation_owners')} SET updated_at = now() WHERE thread_id = %s AND owner_key = %s",
                     (thread_id, user_key(user_id)))


def list_conversations(user_id: str, limit: int = 30) -> list[dict]:
    """The user's own conversations, newest first (for the app sidebar)."""
    key = user_key(user_id)
    if not LAKEBASE_PROJECT:
        rows = [{"thread_id": t, **v} for t, v in _LOCAL_OWNERS.items() if v["owner_key"] == key]
        return sorted(rows, key=lambda r: r["updated_at"], reverse=True)[:limit]
    with as_user(user_id), _db() as conn:
        rows = conn.execute(f"SELECT thread_id, title, created_at, updated_at FROM {_t('conversation_owners')} "
                            "WHERE owner_key = %s ORDER BY updated_at DESC LIMIT %s", (key, limit)).fetchall()
    return [{**r, "updated_at": r["updated_at"].strftime("%Y-%m-%d %H:%M UTC")} for r in rows]


def delete_conversation(thread_id: str, user_id: str) -> None:
    """Delete one of the user's conversations: every checkpoint and the ownership record. Past review-log entries are kept (audit)."""
    if not owns_conversation(thread_id, user_id):
        raise ConversationAccessError("This conversation belongs to another user.")
    with as_user(user_id):
        checkpointer().delete_thread(thread_id)
        if not LAKEBASE_PROJECT:
            _LOCAL_OWNERS.pop(thread_id, None)
            return
        with _db() as conn:
            conn.execute(f"DELETE FROM {_t('conversation_owners')} WHERE thread_id = %s AND owner_key = %s", (thread_id, user_key(user_id)))


def purge_expired_conversations(days: int = CONVERSATION_TTL_DAYS) -> int:
    """Retention: delete every conversation with no activity for `days` days. Returns how many were deleted."""
    if not LAKEBASE_PROJECT or days <= 0:
        return 0
    with _maintenance(), _db() as conn:
        ids = [r["thread_id"] for r in conn.execute(
            f"SELECT thread_id FROM {_t('conversation_owners')} WHERE updated_at < now() - make_interval(days => %s)", (days,)).fetchall()]
        if ids:
            for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints", "conversation_owners"):
                conn.execute(f"DELETE FROM {_t(table)} WHERE thread_id = ANY(%s)", (ids,))
    return len(ids)


def rls_self_test() -> dict:
    """Prove that row-level security isolates users, running as the current Lakebase identity (the app at start-up).
    Uses two throwaway users and removes everything it creates. Skipped for roles that bypass RLS (workspace admins)."""
    if not LAKEBASE_PROJECT:
        return {"skipped": "Lakebase disabled"}
    with _db() as conn:
        if conn.execute("SELECT rolbypassrls FROM pg_roles WHERE rolname = current_user").fetchone()["rolbypassrls"]:
            return {"skipped": "this role bypasses row-level security (admin); run the self-test as the app"}
    from langgraph.checkpoint.base import empty_checkpoint
    a, b = "rls-selftest-a@example.invalid", "rls-selftest-b@example.invalid"
    tid = f"rls-selftest-{uuid.uuid4().hex[:8]}"
    cfg = {"configurable": {"thread_id": tid, "checkpoint_ns": ""}}
    checks = {}
    try:
        with as_user(a):
            claim_conversation(tid, a, "self-test")
            checkpointer().put(cfg, empty_checkpoint(), {"source": "input", "step": -1, "writes": {}}, {})
            memory_store().put(user_ns(a), "selftest", {"note": "private preference of user A"})
            checks["owner_sees_own_conversation"] = checkpointer().get_tuple(cfg) is not None
        with as_user(b):
            checks["other_user_cannot_read_conversation"] = checkpointer().get_tuple(cfg) is None
            checks["other_user_cannot_list_it"] = all(c["thread_id"] != tid for c in list_conversations(b))
            with _db() as conn:
                checks["other_user_cannot_see_owner_row"] = conn.execute(
                    f"SELECT count(*) AS n FROM {_t('conversation_owners')} WHERE thread_id = %s", (tid,)).fetchone()["n"] == 0
            try:
                claim_conversation(tid, b)
                checks["other_user_cannot_take_over"] = False
            except ConversationAccessError:
                checks["other_user_cannot_take_over"] = True
            checks["other_user_cannot_read_private_memory"] = memory_store().get(user_ns(a), "selftest") is None
            try:
                memory_store().put(user_ns(a), "intrusion", {"note": "written by user B"})
                checks["other_user_cannot_write_private_memory"] = False
            except Exception:
                checks["other_user_cannot_write_private_memory"] = True
    finally:
        with _maintenance(), _db() as conn:
            for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints", "conversation_owners"):
                conn.execute(f"DELETE FROM {_t(table)} WHERE thread_id = %s", (tid,))
            for t in ("store_vectors", "store"):
                conn.execute(f"DELETE FROM {_t(t)} WHERE prefix IN (%s, %s)", (".".join(user_ns(a)), ".".join(user_ns(b))))
    checks["passed"] = all(checks.values())
    return checks


# ----------------------------------------------------------------------------- trace hygiene
# OG_TRACE_REDACTION: "emails" (default) masks e-mail addresses in every span; "content" also replaces all message text with
# [redacted] (the trace keeps its structure, timings and tool names); "off" logs everything.
TRACE_REDACTION = os.environ.get("OG_TRACE_REDACTION", "emails").lower()
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def _mask(value, mode: str):
    if isinstance(value, str):
        return "[redacted]" if mode == "content" else _EMAIL_RE.sub("[email]", value)
    if isinstance(value, dict):
        return {k: _mask(v, mode) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_mask(v, mode) for v in value]
    return value


def _redact_span(span) -> None:
    if span.inputs is not None:
        span.set_inputs(_mask(span.inputs, TRACE_REDACTION))
    if span.outputs is not None:
        span.set_outputs(_mask(span.outputs, TRACE_REDACTION))
    for k, v in list((span.attributes or {}).items()):
        if not k.startswith("mlflow.span") and isinstance(v, (str, dict, list)) and _EMAIL_RE.search(json.dumps(v, default=str)):
            span.set_attribute(k, _mask(v, "emails"))


if TRACE_REDACTION in ("emails", "content"):
    mlflow.tracing.configure(span_processors=[_redact_span])


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


@mlflow.trace(span_type="MEMORY", name="lakebase_recall")
def recall(namespace: tuple, query: Optional[str] = None, limit: int = 5) -> list[dict]:
    items = memory_store().search(namespace, query=query, limit=limit)
    return [{"key": i.key, "namespace": "/".join(i.namespace), "score": getattr(i, "score", None), **i.value} for i in items]


@mlflow.trace(span_type="MEMORY", name="lakebase_remember")
def remember(namespace: tuple, note: str, author: str, **extra) -> str:
    key = str(uuid.uuid4())
    memory_store().put(namespace, key, {"note": note, "author": author, "created_at": _now(), **extra})
    return key


def list_reviews(permit_id: str, limit: int = 20) -> list[dict]:
    """Past reviews of a permit (written by the decide node), newest first."""
    items = memory_store().search(("reviews", permit_id), limit=limit)
    return sorted(({"key": i.key, **i.value} for i in items), key=lambda r: r.get("created_at", ""), reverse=True)


def _fmt_memories(rows: list[dict]) -> str:
    return "\n".join(f"- {r['note']} (by {r.get('author', '?')}, {r.get('created_at', '')})" for r in rows) or "- none"


# ----------------------------------------------------------------------------- data access
def load_permit(permit_id: str) -> dict:
    rows = run_sql(f"SELECT p.*, f.facility_name, f.facility_type, f.environment, e.description AS equipment_description, "
                   f"e.safety_critical AS equipment_safety_critical, e.integrity_grade AS equipment_integrity_grade, e.last_inspection_date "
                   f"FROM {FQ}.work_permits p JOIN {FQ}.facilities f USING (facility_id) LEFT JOIN {FQ}.equipment e USING (equipment_tag) "
                   f"WHERE p.permit_id = :pid", {"pid": permit_id})
    if not rows:
        return {"error": f"No permit {permit_id} found"}
    return {k: v for k, v in rows[0].items() if v is not None}


def rule_check(permit_id: str) -> list[dict]:
    return run_sql(f"SELECT * FROM {FQ}.ptw_check(:pid)", {"pid": permit_id})


def find_permit_id(text: str) -> Optional[str]:
    m = re.search(r"PTW-\d{2}-\d{4}", text or "")
    return m.group(0) if m else None


@mlflow.trace(span_type=SpanType.RETRIEVER, name="ai_search_hse_documents")
def retrieve_documents(query: str, doc_type: Optional[str] = None, k: int = 5, equipment_tag: Optional[str] = None) -> list[dict]:
    """AI Search (Vector Search) over HSE standards and asset integrity inspection reports."""
    f = {k_: v for k_, v in {"doc_type": doc_type, "equipment_tag": equipment_tag}.items() if v}
    res = ws().vector_search_indexes.query_index(
        index_name=VS_INDEX, columns=["chunk_uid", "doc_type", "file_name", "page_number", "chunk_text"],
        query_text=query, num_results=k, filters_json=json.dumps(f) if f else None)
    cols = [c.name for c in res.manifest.columns]
    docs = []
    for row in res.result.data_array or []:
        d = dict(zip(cols, row))
        docs.append({"page_content": d["chunk_text"],
                     "metadata": {"doc_uri": d["file_name"], "doc_type": d["doc_type"], "page": int(float(d["page_number"] or 1)),
                                  "chunk_id": d["chunk_uid"]}})
    return docs


@mlflow.trace(span_type=SpanType.RETRIEVER, name="fetch_inspection_report")
def fetch_report(equipment_tag: str) -> list[dict]:
    """Find the equipment's latest asset integrity report with AI Search, then return all of its sections from Delta."""
    hits = retrieve_documents(f"Asset integrity inspection report for {equipment_tag}", "Asset integrity inspection report", k=3,
                              equipment_tag=equipment_tag)
    if not hits:
        return []
    rows = run_sql(f"SELECT file_name, page_number, chunk_text, chunk_uid FROM {FQ}.og_document_chunks WHERE file_name = :f ORDER BY chunk_position",
                   {"f": hits[0]["metadata"]["doc_uri"]})
    return [{"page_content": r["chunk_text"], "metadata": {"doc_uri": r["file_name"], "doc_type": "Asset integrity inspection report",
                                                             "page": int(r["page_number"] or 1), "chunk_id": r["chunk_uid"]}} for r in rows]


# ----------------------------------------------------------------------------- tools
@tool
def search_hse_documents(query: str, doc_type: Optional[Literal["HSE standard", "Asset integrity inspection report"]] = None) -> str:
    """Search the HSE standards (Permit to Work v4.1, Hot Work and Gas Testing v2.3, Isolation and SCE Management v3.0) and the asset
    integrity inspection reports. Use doc_type='HSE standard' to quote rule text and the approval authority. Returns cited passages."""
    docs = retrieve_documents(query, doc_type)
    if not docs:
        return "No matching passages."
    return "\n\n".join(f"[{i}] {d['metadata']['doc_uri']} (page {d['metadata']['page']}, {d['metadata']['doc_type']})\n{d['page_content']}"
                       for i, d in enumerate(docs, 1))


@tool
def get_inspection_report(equipment_tag: str) -> str:
    """Get the FULL latest asset integrity inspection report for an equipment tag (e.g. 'PL3-LR-301'): overall grade, findings and every
    recommendation with priority and status. Use it to check rule W-R6. Returns 'No report found' if there is none."""
    docs = fetch_report(equipment_tag)
    if not docs:
        return f"No asset integrity inspection report found for {equipment_tag}."
    return f"{docs[0]['metadata']['doc_uri']}\n\n" + "\n\n".join(f"(page {d['metadata']['page']})\n{d['page_content']}" for d in docs)


@tool
def ask_operations_genie(question: str) -> str:
    """Ask the 'Meridian Basin Operations & HSE' Genie Agent about historical data: closed permits, incident rates by facility / work type /
    contractor, HSE incidents on an equipment tag, equipment register. Ask one specific, self-contained question at a time."""
    with mlflow.start_span(name="genie_agent", span_type=SpanType.TOOL) as span:
        span.set_inputs({"question": question, "space_id": GENIE_SPACE_ID})
        m = ws().genie.start_conversation_and_wait(GENIE_SPACE_ID, question, timeout=timedelta(seconds=180))
        parts = []
        for a in m.attachments or []:
            if a.text and a.text.content:
                parts.append(a.text.content)
            if a.query:
                try:
                    q = ws().genie.get_message_attachment_query_result(GENIE_SPACE_ID, m.conversation_id, m.id, a.attachment_id)
                    sr = q.statement_response
                    cols = [c.name for c in sr.manifest.schema.columns]
                    rows = (sr.result.data_array or [])[:15]
                    parts.append("Query result:\n" + " | ".join(cols) + "\n" + "\n".join(" | ".join(str(v) for v in r) for r in rows))
                    parts.append(f"(SQL used: {a.query.query[:500]})")
                except Exception as e:  # keep the text answer even if the result fetch fails
                    parts.append(f"(query result unavailable: {e})")
        out = "\n".join(parts) or "Genie returned no answer."
        span.set_outputs(out)
        return out


@tool
def check_permit_rules(permit_id: str) -> str:
    """Run the governed Unity Catalog function ptw_check for a permit. Returns every PTW rule with triggered true/false and evidence,
    plus the AUTHORITY row (approval level). triggered=null means manual check."""
    return json.dumps(rule_check(permit_id), indent=1)


@tool
def get_permit(permit_id: str) -> str:
    """Get the permit-to-work request: work type, equipment, hazardous area, isolation, SCE impairment, timing, crew and gas test."""
    return json.dumps(load_permit(permit_id), indent=1, default=str)


@tool
def list_open_permits() -> str:
    """List the permit-to-work requests awaiting review (ID, title, work type, facility, equipment, planned start)."""
    rows = run_sql(f"SELECT permit_id, title, work_type, facility_id, equipment_tag, hazardous_area_zone, planned_start, duration_hours "
                   f"FROM {FQ}.work_permits WHERE status = 'Awaiting review' ORDER BY planned_start")
    return json.dumps(rows, indent=1, default=str)


@tool
def recall_memories(query: str, scope: Literal["facility", "user", "both"], state: Annotated[dict, InjectedState],
                    config: RunnableConfig, facility_id: Optional[str] = None) -> str:
    """Search long-term memory in Lakebase: lessons learned at a facility ('facility') and the current reviewer's saved preferences
    ('user'). facility_id defaults to the facility of the permit under review (codes: GP1, CS07, HA, WP12, PL3, TF2)."""
    _bind(config)
    out = []
    fac = facility_id or state.get("facility_id")
    if scope in ("facility", "both") and fac:
        out += recall(("facility", fac), query)
    if scope in ("user", "both"):
        out += recall(user_ns(_user(config)), query)
    return _fmt_memories(out)


@tool
def save_memory(note: str, scope: Literal["facility", "user"], state: Annotated[dict, InjectedState], config: RunnableConfig,
                facility_id: Optional[str] = None) -> str:
    """Save a durable memory to Lakebase. scope='user' for the reviewer's personal preferences (memo style, language, what to always check);
    scope='facility' for a lasting fact or lesson about a site that future reviews should consider (facility_id defaults to the permit
    under review; codes GP1, CS07, HA, WP12, PL3, TF2). Write one self-contained sentence. Only call this when the user asks you to remember
    something or states a lasting preference or site fact."""
    _bind(config)
    uid = _user(config)
    if scope == "facility":
        fac = facility_id or state.get("facility_id")
        if not fac:
            return "Which facility is this about? Memory not saved."
        key = remember(("facility", fac), note, uid, source="agent (asked by reviewer)", permit_id=state.get("permit_id"))
        return f"Saved to facility memory {fac} (key {key})."
    key = remember(user_ns(uid), note, uid, source="agent (asked by reviewer)")
    return f"Saved to your personal memory (key {key})."


def _user(config: RunnableConfig | None) -> str:
    return ((config or {}).get("configurable") or {}).get("user_id") or "anonymous"


# ----------------------------------------------------------------------------- output schema
class PermitDecision(BaseModel):
    decision: Literal["Approve", "Escalate", "Reject"] = Field(description="Approve = can be issued at the authority level; Escalate = needs higher approval and controls; Reject = must be re-planned")
    triggered_rules: list[str] = Field(description="PTW rule IDs that are triggered, e.g. ['W-R1', 'W-R6']. Empty if none.")
    required_approver: str = Field(description="Permit Issuer, Area Authority, Site Manager, Operations Manager, or 'Not applicable (reject)'")
    key_risks: list[str] = Field(description="The 2-5 most important risk observations, each with its evidence")
    conditions_before_work: list[str] = Field(description="Controls / actions required before work starts (empty for a reject)")
    missing_information: list[str] = Field(description="Information that is missing or should be verified on site")
    operational_context: str = Field(description="Relevant history from the Genie Agent (incident rates, past incidents on the equipment), or '' if not checked")
    memory_used: list[str] = Field(description="Memories recalled from Lakebase (facility lessons, reviewer preferences, past reviews) that influenced this recommendation. Empty if none.")
    citations: list[str] = Field(description="Sources relied on, e.g. 'MBE_Permit_to_Work_Standard_v4.1.pdf p.3 (section 4, W-R6)'")
    confidence: Literal["High", "Medium", "Low"] = Field(description="Confidence in the recommendation")
    memo: str = Field(description="Review memo in markdown (at most 400 words): summary, rules triggered with evidence, risks, conditions, recommendation")


# ----------------------------------------------------------------------------- prompts
PROMPTS = {
    "research": (
        "You are the Permit-to-Work risk assistant for HSE reviewers at Meridian Basin Energy (oil and gas, Alberta and offshore Newfoundland).\n"
        "You already have the permit request, the governed rule check (ptw_check) and the memories recalled from Lakebase. Do this research, "
        "then stop calling tools:\n"
        "1. Rule W-R6 needs the latest asset integrity inspection report: call get_inspection_report with the permit's equipment_tag. Record the "
        "overall grade and every Critical recommendation that is still Open (quote it). If no report exists, say so (missing information for "
        "safety-critical equipment).\n"
        "2. Search doc_type='HSE standard' once or twice to quote the triggered rules (and the authority section) with file and page.\n"
        "3. Ask the Genie Agent ONE question for operational context, e.g. past incidents on this equipment tag or the incident rate for this "
        "work type at this facility.\n"
        "Call independent tools in parallel in the same turn. Never contradict the rule check: it is the system of record for thresholds. "
        "Memories are lessons from people at the site and reviewer preferences: use them as context and to add conditions, never to override rules."),
    "decide": (
        "You write the final permit review recommendation for a Meridian Basin Energy HSE reviewer. The authority decides; you recommend.\n"
        "Decision logic (PTW Standard v4.1 section 5):\n"
        "- Any rule starting with W-D triggered -> Reject (required_approver = 'Not applicable (reject)').\n"
        "- Otherwise any W-R rule triggered, including W-R6 from the inspection report -> Escalate; required_approver is the higher of "
        "'Site Manager' and the AUTHORITY level (order: Permit Issuer < Area Authority < Site Manager < Operations Manager).\n"
        "- Otherwise -> Approve, with required_approver = the AUTHORITY level.\n"
        "triggered_rules must list every rule with triggered=true in the rule check, plus W-R6 if the inspection report shows grade D/E or an open "
        "Critical recommendation. Cite the standard file and page for each rule and the inspection report you used. Put open Critical "
        "recommendations, SCE compensating measures, SIMOPS controls and relevant facility lessons from memory under conditions_before_work. "
        "List the memories you relied on in memory_used. Follow the reviewer's saved preferences for the memo (language, length, format) if any. "
        "Be factual: use only facts from the tools and memory."),
    "chat": (
        "You are the Permit Risk Desk assistant for HSE reviewers at Meridian Basin Energy (fictional oil and gas operator, synthetic data). "
        "You chat with the reviewer. Earlier turns of this conversation (restored from Lakebase) may contain permit reviews with the rule "
        "check, research and your recommendation.\n"
        "- Answer concisely and factually, using tools when you need data: list_open_permits for the review queue, get_permit and "
        "check_permit_rules for a permit, get_inspection_report for an equipment tag, search_hse_documents for the standards, "
        "ask_operations_genie for history and incident statistics, recall_memories for lessons learned and the reviewer's preferences.\n"
        "- A full structured review starts automatically when the reviewer's message mentions a permit ID (PTW-YY-NNNN). If they ask for a "
        "review without an ID, help them find the permit and tell them to write e.g. 'Review PTW-26-0107'.\n"
        "- If new information would change a recommendation, explain what changes and who must approve; never relax a governed rule.\n"
        "- If the reviewer asks you to remember something, or states a lasting preference (scope 'user') or a lasting fact about a site "
        "(scope 'facility', with its facility_id), call save_memory, then confirm what you saved.\n"
        "- The permit authority decides; you recommend. Use markdown, keep answers short."),
}


def _for_decision(messages: list) -> list:
    """Flatten tool calls/results into plain text so the next call has no dangling tool_use blocks."""
    out = []
    for m in messages:
        if isinstance(m, AIMessage):
            calls = "; ".join(f"{c['name']}({json.dumps(c['args'])})" for c in (m.tool_calls or []))
            text = _text(m)
            out.append(AIMessage(content=(text + (f"\n[called tools: {calls}]" if calls else "")).strip() or "(no text)"))
        elif m.type == "tool":
            out.append(HumanMessage(content=f"Tool result ({m.name}):\n{m.content}"))
        else:
            out.append(m)
    return out


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    permit_id: Optional[str]                        # permit of the latest review in this conversation
    facility_id: Optional[str]
    decision: Optional[dict]                        # latest structured recommendation
    memories: Optional[list[dict]]
    review_start: Optional[int]                     # index in messages where the current review starts
    turn_start: Optional[int]                       # index in messages where the current chat turn starts
    chat_log: Annotated[list[dict], add]            # what the reviewer sees: {role, content, decision?}


DECISION_SCHEMA = json.dumps(PermitDecision.model_json_schema(), indent=1)


def _text(msg) -> str:
    """Visible text of a chat message (drops reasoning / tool-use content blocks)."""
    c = getattr(msg, "content", msg)
    if isinstance(c, str):
        return c
    return "".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") in ("text", "output_text")) if isinstance(c, list) else str(c)


def parse_decision(text: str) -> PermitDecision:
    """Pull the JSON object out of the model's reply and validate it against the schema."""
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S) or re.search(r"(\{.*\})", text, re.S)
    if not m:
        raise ValueError("no JSON object in the reply")
    return PermitDecision.model_validate_json(m.group(1))


def build_graph(with_checkpointer: bool = True):
    llm = make_llm()
    research_tools = [get_inspection_report, search_hse_documents, ask_operations_genie, check_permit_rules, get_permit, recall_memories]
    chat_tools = research_tools + [list_open_permits, save_memory]
    llm_research = llm.bind_tools(research_tools)
    llm_chat = llm.bind_tools(chat_tools)

    def entry(state: AgentState):
        """A message that names a permit not reviewed yet in this conversation starts a structured review; anything else is chat."""
        pid = find_permit_id(_text(state["messages"][-1]))
        if pid and (pid != state.get("permit_id") or not state.get("decision")):
            return "intake"
        return "start_chat"

    def intake(state: AgentState, config: RunnableConfig):
        _bind(config)
        request = _text(state["messages"][-1])
        start = len(state["messages"]) - 1
        pid = find_permit_id(request)
        permit = load_permit(pid)
        log = [{"role": "user", "content": request}]
        if "error" in permit:
            msg = f"I could not find permit {pid}. Ask me to list the open permits."
            return {"review_start": start, "messages": [AIMessage(content=msg)], "chat_log": log + [{"role": "assistant", "content": msg}],
                    "permit_id": None, "decision": None}
        fac = recall(("facility", permit.get("facility_id")), f"{permit.get('work_type')} {permit.get('title')} {permit.get('equipment_tag')}", 5)
        usr = recall(user_ns(_user(config)), "memo preferences and review habits", 5)
        past = list_reviews(pid, 3)
        ctx = (f"Permit {pid} - request from the electronic PTW system:\n{json.dumps(permit, indent=1, default=str)}"
               f"\n\nGoverned rule check (UC function {FQ}.ptw_check):\n{json.dumps(rule_check(pid), indent=1)}"
               f"\n\nLong-term memory recalled from Lakebase:\nFacility {permit.get('facility_id')} lessons learned:\n{_fmt_memories(fac)}"
               f"\nReviewer ({_user(config)}) preferences:\n{_fmt_memories(usr)}"
               "\nPrevious reviews of this permit:\n" + ("\n".join(f"- {r['created_at']}: {r['decision']} (approver {r['required_approver']}, "
                                                                   f"rules {', '.join(r.get('triggered_rules') or []) or 'none'}) by {r['user']}"
                                                                   for r in past) or "- none"))
        return {"permit_id": pid, "facility_id": permit.get("facility_id"), "memories": fac + usr, "review_start": start, "decision": None,
                "messages": [HumanMessage(content=ctx)], "chat_log": log}

    def route_intake(state: AgentState):
        return "research" if state.get("permit_id") else END

    def research(state: AgentState):
        msgs = state["messages"][state.get("review_start") or 0:]
        return {"messages": [llm_research.invoke([SystemMessage(content=PROMPTS["research"])] + msgs)]}

    def route_research(state: AgentState):
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else "decide"

    def decide(state: AgentState, config: RunnableConfig):
        _bind(config)
        ask = HumanMessage(content=("Produce the final permit review recommendation now. Reply with ONE JSON object only, in a ```json block, "
                                    f"that validates against this JSON schema:\n{DECISION_SCHEMA}"))
        msgs = [SystemMessage(content=PROMPTS["decide"])] + _for_decision(state["messages"][state.get("review_start") or 0:]) + [ask]
        reply = llm.invoke(msgs)
        try:
            d = parse_decision(_text(reply))
        except Exception as e:   # one repair attempt with the validation error
            reply = llm.invoke(msgs + [AIMessage(content=_text(reply) or '(empty)'), HumanMessage(content=f"That reply was not valid ({e}). Return only the corrected JSON object in a ```json block.")])
            d = parse_decision(_text(reply))
        cfg = (config or {}).get("configurable") or {}
        if cfg.get("save_review", True):
            memory_store().put(("reviews", state["permit_id"]), str(uuid.uuid4()), {
                "note": f"{state['permit_id']}: {d.decision} - approver {d.required_approver}", "thread_id": cfg.get("thread_id"),
                "decision": d.decision, "required_approver": d.required_approver, "triggered_rules": d.triggered_rules,
                "user": _user(config), "created_at": _now()})
        dd = d.model_dump() | {"permit_id": state["permit_id"]}
        return {"decision": dd, "messages": [AIMessage(content=d.memo)],
                "chat_log": [{"role": "assistant", "content": d.memo, "decision": dd}]}

    def start_chat(state: AgentState):
        q = state["messages"][-1]
        return {"turn_start": len(state["messages"]) - 1, "chat_log": [{"role": "user", "content": _text(q)}]}

    def chat_node(state: AgentState):
        i = state.get("turn_start")
        if i is None:          # 0 is a valid index (first message of a new conversation)
            i = len(state["messages"]) - 1
        history = _for_decision(state["messages"][:i])
        return {"messages": [llm_chat.invoke([SystemMessage(content=PROMPTS["chat"])] + history + state["messages"][i:])]}

    def route_chat(state: AgentState):
        last = state["messages"][-1]
        return "chat_tools" if isinstance(last, AIMessage) and last.tool_calls else "finish_chat"

    def finish_chat(state: AgentState):
        return {"chat_log": [{"role": "assistant", "content": _text(state["messages"][-1])}]}

    g = StateGraph(AgentState)
    g.add_node("intake", intake)
    g.add_node("research", research)
    g.add_node("tools", ToolNode(research_tools, handle_tool_errors=True))   # tool failures go back to the LLM as messages
    g.add_node("decide", decide)
    g.add_node("start_chat", start_chat)
    g.add_node("chat", chat_node)
    g.add_node("chat_tools", ToolNode(chat_tools, handle_tool_errors=True))
    g.add_node("finish_chat", finish_chat)
    g.add_conditional_edges(START, entry, {"intake": "intake", "start_chat": "start_chat"})
    g.add_conditional_edges("intake", route_intake, {"research": "research", END: END})
    g.add_conditional_edges("research", route_research, {"tools": "tools", "decide": "decide"})
    g.add_edge("tools", "research")
    g.add_edge("decide", END)
    g.add_edge("start_chat", "chat")
    g.add_conditional_edges("chat", route_chat, {"chat_tools": "chat_tools", "finish_chat": "finish_chat"})
    g.add_edge("chat_tools", "chat")
    g.add_edge("finish_chat", END)
    return g.compile(checkpointer=checkpointer() if with_checkpointer else None, store=memory_store())


_GRAPH: Any = None


def graph():
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph()
    return _GRAPH


def run_config(thread_id: str, user_id: str = "anonymous", save_review: bool = True) -> dict:
    return {"recursion_limit": 40, "configurable": {"thread_id": thread_id, "user_id": user_id, "save_review": save_review}}


def send(thread_id: str, message: str, user_id: str = "anonymous", save_review: bool = True) -> dict:
    """Send one message to one of the user's conversations. Returns the assistant's reply: {role, content, decision?}.
    Raises ConversationAccessError if the conversation belongs to someone else."""
    with as_user(user_id):
        claim_conversation(thread_id, user_id, title=message)
        out = graph().invoke({"messages": [HumanMessage(content=message)]}, run_config(thread_id, user_id, save_review))
        touch_conversation(thread_id, user_id)
    return (out.get("chat_log") or [{}])[-1]


def stream(thread_id: str, message: str, user_id: str = "anonymous"):
    """Like send(), but yields LangGraph updates as they happen (used by the app to show progress)."""
    with as_user(user_id):
        claim_conversation(thread_id, user_id, title=message)
        yield from graph().stream({"messages": [HumanMessage(content=message)]}, run_config(thread_id, user_id), stream_mode="updates")
        touch_conversation(thread_id, user_id)


def review_permit(request: str, user_id: str = "anonymous", thread_id: Optional[str] = None, save_review: bool = True) -> dict:
    """Used by evaluation and notebooks: run a review on a new conversation and return the structured decision (+ thread id)."""
    thread_id = thread_id or f"review-{uuid.uuid4()}"
    reply = send(thread_id, request, user_id, save_review)
    return dict(reply.get("decision") or {"memo": reply.get("content", "")}) | {"thread_id": thread_id}


def chat(thread_id: str, message: str, user_id: str = "anonymous") -> str:
    """Send a message and return the reply text."""
    return send(thread_id, message, user_id).get("content", "")


def get_thread(thread_id: str, user_id: str) -> dict:
    """Current state of one of the user's conversations (chat log, latest decision, permit).
    Returns {} for a new conversation, and also for someone else's (nothing is revealed about it)."""
    if not owns_conversation(thread_id, user_id):
        return {}
    with as_user(user_id):
        snap = graph().get_state({"configurable": {"thread_id": thread_id}})
    return dict(snap.values or {})


# ----------------------------------------------------------------------------- MLflow ResponsesAgent wrapper (models-from-code)
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse


class PermitRiskAgent(ResponsesAgent):
    """custom_inputs: thread_id (continue a conversation). The user comes from the request context (the authenticated caller);
    custom_inputs.user_id is only a fallback for trusted callers (notebooks, evaluation). Ownership is enforced by send()."""

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        ci = request.custom_inputs or {}
        conv = getattr(request.context, "conversation_id", None) if request.context else None
        user = (getattr(request.context, "user_id", None) if request.context else None) or ci.get("user_id") or "anonymous"
        thread_id = ci.get("thread_id") or conv or f"chat-{uuid.uuid4()}"
        text = " ".join(str(getattr(i, "content", "") or (i.get("content") if isinstance(i, dict) else "")) for i in request.input[-1:])
        reply = send(thread_id, text, user)
        extra = {"decision": {k: v for k, v in reply["decision"].items() if k != "memo"}} if reply.get("decision") else {}
        return ResponsesAgentResponse(output=[self.create_text_output_item(text=reply.get("content", ""), id=str(uuid.uuid4()))],
                                      custom_outputs={"thread_id": thread_id, **extra})


mlflow.langchain.autolog()
AGENT = PermitRiskAgent()
mlflow.models.set_model(AGENT)
