# Governed Credit Agent

**A reference implementation of agentic AI controls for consumer-lending decisions.**

Skyfall Capital Group · Model Risk & AI Governance series · Project 2

---

As AI moves from *generating outputs* to *executing work*, the governance
question shifts from the user to the **agent**: what it can access, what it can
do autonomously, and where human judgment must stay in the loop. This project
is a working, self-contained implementation of that control layer for a
consumer-lending decision, aligned to the supervisory expectations for model
risk management (**SR 26-2**, successor to SR 11-7) and the adverse-action
accuracy requirements of **ECOA / Regulation B**.

The decision model and the governance layer are deliberately separated: the
controls are validated independently of the thing they control — exactly how a
model-risk function operates relative to the business that owns a model.

## The five controls

| # | Control | Governance question it answers |
|---|---------|-------------------------------|
| 1 | **Permission scoping** | What may the agent do without a human? Authority is bounded by a hard dollar/risk ceiling enforced *outside* the agent. |
| 2 | **Risk gate (human-in-the-loop)** | Where does autonomous authority stop? Clear approvals and clear declines run autonomously; large loans and ambiguous-risk cases escalate. |
| 3 | **Hash-chained audit log** | Can every action be reconstructed and *proven* un-altered? Each entry carries the prior entry's hash; any tampering breaks the chain. |
| 4 | **Explanation-fidelity check** | Do the stated reasons match what the model actually did? Generated reasons are validated against the model's SHAP drivers and **blocked if they disagree**. |
| 5 | **Operational visibility** | Can a supervisor see the decision portfolio — autonomous-vs-escalated rate, declines, and any blocked explanations? |

**Control 4 is the contribution that goes beyond standard model risk.** An
agent that *explains* its decisions can state a reason the model never used — a
fair-lending hazard, since ECOA requires adverse-action reasons to be accurate.
This control closes the gap between what the model did and what the agent *says*
it did.

## What's here

```
governance.py   The control layer (permissions, gate, audit log, fidelity check)
model.py        Self-contained PD model + synthetic data + SHAP drivers
agent.py        The orchestrator + swappable (offline) explanation generator
app.py          Streamlit "supervisory console" — the clickable demo
Governed_Credit_Agent.ipynb   The validation narrative (run this to read it)
```

## Run it

Self-contained — no data file, no API key, no setup beyond install.

```bash
pip install -r requirements.txt

# the demo
streamlit run app.py

# the validation notebook
jupyter notebook Governed_Credit_Agent.ipynb
```

## Design notes for a reviewer

- **Self-contained on purpose.** The dataset is synthetic with known, signed
  relationships, so the fitted model can be checked against the data-generating
  process. Validation ROC-AUC ≈ 0.80, comparable to a real lending baseline.
- **The LLM is swappable.** The explanation generator runs fully offline by
  default and can be replaced with a live model call without touching the
  governance layer — the controls behave identically either way.
- **Controls fail closed.** A failed fidelity check does not issue a corrected
  explanation; it escalates to a human. The system prefers a human over a
  plausible-but-unverified machine reason.

---

*Skyfall Capital Group — reference implementations for model risk and AI
governance in regulated lending. Not affiliated with, or representative of, any
employer. Synthetic data only.*
