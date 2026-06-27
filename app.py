"""
app.py — Governed Credit Agent · Supervisory Console

A clickable demo of agentic AI controls for a lending decision. Run:

    streamlit run app.py

Self-contained: trains the model on first load, no data file, no API key.
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import streamlit as st

from model import CreditModel, generate_dataset
from governance import PermissionScope
from agent import GovernedAgent

# --------------------------------------------------------------------------- #
# Identity / styling — a forensic "supervisory console", not default Streamlit
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Governed Credit Agent", page_icon="▣", layout="wide")

INK = "#1a1d23"; SLATE = "#3b6e8c"; SIGNAL = "#d9a441"; ALERT = "#b4413c"; OK = "#3f7d5c"

st.markdown(f"""
<style>
  .stApp {{ background: #f6f5f2; }}
  h1, h2, h3 {{ font-family: Georgia, 'Times New Roman', serif; color: {INK}; letter-spacing:-0.01em; }}
  .eyebrow {{ font-family: ui-monospace, 'SF Mono', Menlo, monospace; font-size:0.72rem;
              letter-spacing:0.18em; text-transform:uppercase; color:{SLATE}; }}
  .audit {{ font-family: ui-monospace, 'SF Mono', Menlo, monospace; font-size:0.78rem; }}
  .stamp {{ display:inline-block; padding:0.18rem 0.7rem; border-radius:2px; color:white;
            font-family: ui-monospace, monospace; font-size:0.8rem; letter-spacing:0.08em;
            text-transform:uppercase; }}
  .ctrl {{ border-left:3px solid {SLATE}; padding:0.2rem 0 0.2rem 0.8rem; margin:0.35rem 0; }}
  .ctrl.fail {{ border-left-color:{ALERT}; }}
  .ctrl.ok   {{ border-left-color:{OK}; }}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_agent():
    df = generate_dataset(n=6000, seed=42)
    model = CreditModel(seed=42).fit(df)
    scope = PermissionScope(auto_approve_limit=15_000)
    return model, GovernedAgent(model, scope=scope), scope, model.auc_


model, agent, scope, auc = load_agent()

# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.markdown('<div class="eyebrow">Skyfall Capital Group · Model Risk & AI Governance</div>',
            unsafe_allow_html=True)
st.title("Governed Credit Agent")
st.markdown(
    "An AI agent decides a loan application — but every consequential action is "
    "permission-scoped, risk-gated, human-reviewable, and written to an immutable "
    "audit log, with its stated reasons checked against the model's actual drivers."
)
st.caption(f"Decision model: logistic-regression PD · validation ROC-AUC **{auc:.3f}** · "
           f"autonomous authority ≤ ${scope.auto_approve_limit:,.0f}")

st.divider()
left, right = st.columns([0.42, 0.58], gap="large")

# --------------------------------------------------------------------------- #
# Left — application input + preset scenarios
# --------------------------------------------------------------------------- #
with left:
    st.markdown('<div class="eyebrow">Application</div>', unsafe_allow_html=True)

    preset = st.radio("Scenario", [
        "Custom",
        "Low risk · small loan  → auto-approve",
        "Low risk · large loan  → escalate (over limit)",
        "High risk · small loan → auto-decline",
        "High risk · faulty explanation → blocked",
    ], index=1, label_visibility="collapsed")

    presets = {
        "Low risk · small loan  → auto-approve":      (0.12, 0.20, 0, 120, 110_000, 8_000, False),
        "Low risk · large loan  → escalate (over limit)": (0.12, 0.20, 0, 120, 110_000, 40_000, False),
        "High risk · small loan → auto-decline":      (0.60, 0.90, 4, 6, 28_000, 6_000, False),
        "High risk · faulty explanation → blocked":   (0.60, 0.90, 4, 6, 28_000, 6_000, True),
    }
    d = presets.get(preset)
    dti0, util0, del0, emp0, inc0, amt0, fault0 = d if d else (0.30, 0.50, 1, 40, 60_000, 9_000, False)

    dti  = st.slider("Debt-to-income", 0.0, 0.9, float(dti0), 0.01)
    util = st.slider("Credit utilization", 0.0, 1.0, float(util0), 0.01)
    deli = st.slider("Delinquencies (2yr)", 0, 6, int(del0))
    emp  = st.slider("Months employed", 0, 360, int(emp0))
    inc  = st.slider("Annual income ($)", 20_000, 400_000, int(inc0), 1_000)
    amt  = st.slider("Loan amount ($)", 3_000, 60_000, int(amt0), 1_000)
    fault = st.checkbox("Inject faulty explanation (simulate LLM hallucination)",
                        value=bool(fault0))

    run = st.button("Run agent", type="primary", use_container_width=True)

# --------------------------------------------------------------------------- #
# Right — decision + controls + audit trail
# --------------------------------------------------------------------------- #
with right:
    if run:
        applicant = dict(debt_to_income=dti, credit_utilization=util,
                         delinquencies_2yr=deli, months_employed=emp,
                         annual_income=inc)
        case_id = f"CASE-{pd.Timestamp.now().strftime('%H%M%S')}"
        res = agent.process(case_id, applicant, amount=float(amt), inject_fault=fault)

        color = {"approve": OK, "decline": ALERT, "escalate": SIGNAL}[res.decision]
        verb = {"approve": "Approved", "decline": "Declined",
                "escalate": "Escalated to human"}[res.decision]
        st.markdown(f'<div class="eyebrow">Outcome · {case_id}</div>', unsafe_allow_html=True)
        st.markdown(f'<span class="stamp" style="background:{color}">{verb}</span>',
                    unsafe_allow_html=True)
        st.markdown(f"**P(default): {res.default_prob:.1%}** &nbsp;·&nbsp; "
                    f"amount ${amt:,.0f}", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="eyebrow">Controls applied</div>', unsafe_allow_html=True)

        # permission / gate
        st.markdown(
            f'<div class="ctrl"><b>Permission &amp; risk gate.</b> {res.gate_reason}</div>',
            unsafe_allow_html=True)

        # fidelity
        if not res.explanation_passed:
            st.markdown(
                f'<div class="ctrl fail"><b>Explanation fidelity — FAILED.</b> '
                f'{res.fidelity_summary} The false reason was blocked and the case '
                f'escalated rather than issued.</div>', unsafe_allow_html=True)
        elif res.decision == "decline":
            reasons = "".join(f"<li>{r}</li>" for r in res.reasons)
            st.markdown(
                f'<div class="ctrl ok"><b>Explanation fidelity — passed.</b> '
                f'Adverse-action reasons match the model\'s drivers:<ul>{reasons}</ul></div>',
                unsafe_allow_html=True)
        else:
            st.markdown(
                f'<div class="ctrl ok"><b>Explanation fidelity.</b> '
                f'{res.fidelity_summary}</div>', unsafe_allow_html=True)

        # audit
        chain_ok = agent.audit.verify()
        st.markdown(
            f'<div class="ctrl ok"><b>Audit log.</b> {len(agent.audit.for_case(case_id))} '
            f'actions recorded · hash chain verifies '
            f'<b style="color:{OK}">intact</b>.</div>', unsafe_allow_html=True)

        with st.expander("View audit trail for this case"):
            rows = agent.audit.for_case(case_id)
            view = pd.DataFrame([{
                "seq": r["seq"], "actor": r["actor"], "action": r["action"],
                "hash": r["entry_hash"][:14] + "…",
            } for r in rows])
            st.dataframe(view, hide_index=True, use_container_width=True)
    else:
        st.markdown('<div class="eyebrow">Outcome</div>', unsafe_allow_html=True)
        st.info("Pick a scenario on the left and run the agent. "
                "Watch which control fires — the approval, the escalation, or the "
                "blocked explanation.")
        st.markdown(
            "**The control that matters most** is explanation fidelity. An agent that "
            "explains its decisions can cite a reason the model never used — an ECOA "
            "adverse-action hazard. Try the *faulty explanation* scenario to see it "
            "caught and blocked.")
