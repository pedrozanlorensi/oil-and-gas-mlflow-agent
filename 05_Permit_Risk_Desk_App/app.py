"""Permit Risk Desk - a chat app (Streamlit, Databricks Apps) for the Permit-to-Work Risk Agent, with Lakebase memory.

Meridian Basin Energy is fictional and all data is synthetic.
Chat with the agent: mention a permit ID to get a structured review, ask anything else in plain language.
Every conversation is stored in Lakebase (reopen it from the sidebar), and the agent remembers site lessons and your preferences.
"""
import json
import os
import uuid
from pathlib import Path

import mlflow
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from mlflow.entities import AssessmentSource, AssessmentSourceType, SpanType

import permit_risk_agent as A

st.set_page_config(page_title="Permit Risk Desk", page_icon=":material/local_fire_department:", layout="wide")
st.markdown(f"<style>{(Path(__file__).parent / 'styles.css').read_text()}</style>", unsafe_allow_html=True)

EXPERIMENT_ID = os.environ.get("MLFLOW_EXPERIMENT_ID")    # from the app's "experiment" resource (app.yaml)
mlflow.set_tracking_uri("databricks")
if EXPERIMENT_ID:
    mlflow.set_experiment(experiment_id=EXPERIMENT_ID)

RULES = {
    "W-D1": "Hot work in Zone 0 or gas test > 10% LEL", "W-D2": "Single-valve isolation > 10 barg",
    "W-R1": "Hot work in Zone 1/2", "W-R2": "Confined space entry", "W-R3": "SIMOPS overlap", "W-R4": "SCE impairment",
    "W-R5": "Sour service, crew H2S cert < 100%", "W-R6": "Integrity grade D/E or open Critical rec", "W-R7": "Night / > 12 h on live HC",
}
STARTERS = [
    ("Which permits are waiting for review?", "See the review queue"),
    ("Review PTW-26-0107", "Flange work on a pig launcher: the risk is hidden in the inspection report"),
    ("Review PTW-26-0106", "Night well intervention next to a crane lift"),
    ("What incidents have happened on pig launcher PL3-LR-301?", "Ask the Operations & HSE Genie Agent"),
]


def current_user() -> str:
    """The signed-in user, from the headers the Databricks Apps proxy adds after workspace sign-in.
    Deployed, a request without an identity is refused, so conversations are never shared through a fallback user."""
    try:
        user = st.context.headers.get("X-Forwarded-Email") or st.context.headers.get("X-Forwarded-Preferred-Username")
    except Exception:
        user = None
    if user:
        return user
    if os.environ.get("DATABRICKS_APP_PORT"):       # running as a Databricks App: no identity -> no access
        st.error("Could not identify the signed-in user. Please sign in to the workspace again.")
        st.stop()
    return "local-user"                              # local development only


@st.cache_data(ttl=300, show_spinner=False)
def open_permits() -> list[dict]:
    return A.run_sql(f"SELECT permit_id, title, work_type, facility_id FROM {A.FQ}.work_permits WHERE status = 'Awaiting review' ORDER BY permit_id")


@st.cache_resource(show_spinner="Connecting to the agent and its Lakebase memory...")
def agent_graph():
    return A.graph()


def trace_url(trace_id: str) -> str:
    return f"{A.ws().config.host.rstrip('/')}/ml/experiments/{EXPERIMENT_ID}/traces/{trace_id.split('/')[-1]}"


def new_conversation():
    st.session_state["thread_id"] = f"chat-{uuid.uuid4().hex[:12]}"


def ask(prompt: str):
    st.session_state["pending"] = prompt


def step_lines(node: str, payload: dict) -> list[str]:
    lines = []
    if node == "intake" and payload.get("permit_id"):
        lines.append(f"Loaded permit **{payload['permit_id']}** and ran the governed rule check `ptw_check`")
        lines.append(f"Recalled **{len(payload.get('memories') or [])}** memories from Lakebase (site lessons and your preferences)")
    for m in payload.get("messages", []) or []:
        if isinstance(m, AIMessage) and m.tool_calls:
            for c in m.tool_calls:
                args = ", ".join(f"{k}={json.dumps(v)[:50]}" for k, v in c["args"].items())
                lines.append(f"`{c['name']}`({args})")
        elif isinstance(m, ToolMessage):
            lines.append(f"`{m.name}` returned {len(str(m.content)):,} characters")
    if node == "decide":
        lines.append("Wrote the recommendation and saved the review to Lakebase")
    return lines


def render_decision(d: dict):
    st.markdown(f"""<div class="rd-decision rd-{d['decision']}"><div class="label">{d.get('permit_id', '')} - recommendation - confidence {d.get('confidence', '')}</div>
<div class="value">{d['decision']}</div><div class="sub">Approval needed: {d.get('required_approver', '')}</div></div>""", unsafe_allow_html=True)
    rules = d.get("triggered_rules") or []
    st.markdown(" ".join(f"<span class='rd-chip'>{r} - {RULES.get(r, '')}</span>" for r in rules)
                or "<span class='rd-chip ok'>No PTW rules triggered</span>", unsafe_allow_html=True)
    st.markdown(d.get("memo", ""))
    if d.get("memory_used"):
        st.markdown("<div class='rd-section-title'>Remembered from Lakebase</div>", unsafe_allow_html=True)
        st.markdown("\n".join(f"- <span class='rd-mem'>{x}</span>" for x in d["memory_used"]), unsafe_allow_html=True)
    with st.expander("Conditions, risks and sources"):
        for title, key in [("Conditions before work starts", "conditions_before_work"), ("Key risks", "key_risks"),
                           ("Missing or to verify", "missing_information"), ("Sources", "citations")]:
            if d.get(key):
                st.markdown(f"**{title}**\n" + "\n".join(f"- {x}" for x in d[key]))
        if d.get("operational_context"):
            st.markdown(f"**Operational history (Genie Agent)**\n\n{d['operational_context']}")


# ----------------------------------------------------------------------------- state
user = current_user()
if "thread_id" not in st.session_state:
    new_conversation()
st.session_state.setdefault("traces", {})          # thread_id -> trace id of the latest answer (this browser session only)
st.session_state.setdefault("feedback_logged", set())
thread_id = st.session_state["thread_id"]

try:
    agent_graph()
    state = A.get_thread(thread_id, user)              # {} unless this user owns the conversation
    threads = A.list_conversations(user)               # only this user's conversations
    memory_error = None
except Exception as e:
    state, threads, memory_error = {}, [], f"{type(e).__name__}: {e}"
log = state.get("chat_log") or []

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Permit Risk Desk")
    st.caption("Meridian Basin Energy (fictional) - AI assistant for permit-to-work reviews")
    st.button("New conversation", icon=":material/add:", use_container_width=True, on_click=new_conversation)
    if memory_error:
        st.error(f"Lakebase memory unavailable: {memory_error}")

    st.markdown("**Your conversations**")
    st.caption(f"Only you can see these. They are deleted after {A.CONVERSATION_TTL_DAYS} days without activity.")
    for t in threads[:15]:
        label = (t.get("title") or t["thread_id"])[:42]
        st.button(label, key=f"t-{t['thread_id']}", use_container_width=True, type="primary" if t["thread_id"] == thread_id else "secondary",
                  on_click=lambda tid=t["thread_id"]: st.session_state.update(thread_id=tid), help=f"Last message {t.get('updated_at', '')}")
    if not threads:
        st.caption("None yet. They are saved in Lakebase, so you can come back to them later.")
    if log:
        if st.button("Delete this conversation", icon=":material/delete:", use_container_width=True):
            try:
                A.delete_conversation(thread_id, user)
                st.toast("Conversation deleted")
            except A.ConversationAccessError as e:
                st.toast(str(e))
            new_conversation()
            st.rerun()

    with st.expander("Permits awaiting review"):
        for p in open_permits():
            st.button(f"{p['permit_id']} - {p['title'][:34]}", key=f"p-{p['permit_id']}", use_container_width=True,
                      on_click=ask, args=(f"Review {p['permit_id']}",))

    if not memory_error:
        with st.expander("What the agent remembers about you"):
            with A.as_user(user):
                mine = A.recall(A.user_ns(user), None, 10)
            for m in mine:
                st.caption(f"- {m['note']}")
            if not mine:
                st.caption('Nothing yet. Try: "Remember that I want memos as 5 bullet points".')
        if state.get("facility_id"):
            with st.expander(f"Site lessons learned - {state['facility_id']}"):
                for m in A.recall(("facility", state["facility_id"]), None, 10):
                    st.caption(f"- {m['note']}  \n_{m.get('author', '')}_")
    st.divider()
    st.caption(f"Signed in as {user}")

# ----------------------------------------------------------------------------- conversation
st.markdown("""<div class="rd-hero"><h1>Permit Risk Desk</h1>
<p>Ask about the permit queue, or name a permit (e.g. <b>Review PTW-26-0107</b>) and the agent applies the PTW standard, reads the equipment's
inspection report, checks the site's incident history and lessons learned, and recommends a decision. The permit authority decides.</p></div>""",
            unsafe_allow_html=True)

if not log:
    st.markdown("<div class='rd-section-title'>Try one of these</div>", unsafe_allow_html=True)
    cols = st.columns(len(STARTERS))
    for col, (prompt, hint) in zip(cols, STARTERS):
        with col:
            st.button(prompt, key=f"s-{prompt}", use_container_width=True, on_click=ask, args=(prompt,), help=hint)
            st.caption(hint)

for msg in log:
    with st.chat_message(msg["role"], avatar=":material/person:" if msg["role"] == "user" else ":material/engineering:"):
        if msg.get("decision"):
            render_decision(msg["decision"])
        else:
            st.markdown(msg["content"])

# feedback on the latest answer -> MLflow assessment on its trace
last_trace = st.session_state["traces"].get(thread_id)
if log and log[-1]["role"] == "assistant" and last_trace:
    c1, c2 = st.columns([1, 6])
    with c1:
        fb = st.feedback("thumbs", key=f"fb-{last_trace}")
    with c2:
        st.link_button("View trace in MLflow", trace_url(last_trace), type="tertiary", icon=":material/timeline:")
    if fb is not None and last_trace not in st.session_state["feedback_logged"]:
        try:
            mlflow.log_feedback(trace_id=last_trace, name="reviewer_agrees", value=bool(fb),
                                source=AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id=user))
            st.session_state["feedback_logged"].add(last_trace)
            st.toast("Thanks - feedback saved on the MLflow trace")
        except Exception as e:
            st.toast(f"Could not save feedback yet ({type(e).__name__}); try again in a few seconds")

prompt = st.chat_input("Ask about permits, or e.g. 'Review PTW-26-0107' / 'Remember that I want memos as 5 bullets'")
prompt = prompt or st.session_state.pop("pending", None)
if prompt:
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(prompt)
    with st.chat_message("assistant", avatar=":material/engineering:"):
        with st.status("Working on it...", expanded=True) as status:
            with mlflow.start_span(name="permit_desk_message", span_type=SpanType.AGENT) as root:
                root.set_inputs({"message": prompt, "thread_id": thread_id})
                ukey = A.user_key(user)                   # traces carry a hashed user key, never the e-mail
                mlflow.update_current_trace(tags={"app": "permit-risk-desk", "user": ukey, "thread_id": thread_id},
                                            metadata={"mlflow.trace.session": thread_id, "mlflow.trace.user": ukey})
                reply = None
                try:
                    for update in A.stream(thread_id, prompt, user):     # ownership-checked, runs under the user's identity
                        for node, payload in update.items():
                            for line in step_lines(node, payload or {}):
                                st.markdown(f"<div class='rd-step'>- {line}</div>", unsafe_allow_html=True)
                            if payload and payload.get("chat_log"):
                                reply = payload["chat_log"][-1]
                except A.ConversationAccessError as e:
                    status.update(label="Not allowed", state="error")
                    st.error(f"{e} Starting a new conversation.")
                    new_conversation()
                    st.stop()
                root.set_outputs(reply)
            status.update(label="Done", state="complete", expanded=False)
    st.session_state["traces"][thread_id] = mlflow.get_last_active_trace_id()
    st.rerun()

st.markdown("<div class='rd-footer'>Demo with synthetic data. Recommendations support, and never replace, the permit authority's judgment.</div>",
            unsafe_allow_html=True)
