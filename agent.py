"""
agent.py — The governed credit agent.

Orchestrates a full application through the governance layer:

    read -> score -> gate -> (decide | escalate) -> explain -> fidelity-check

Every step writes to the audit log. The agent has no authority the
PermissionScope does not grant it, and no explanation leaves the system
without passing the ExplanationFidelity check.

The explanation generator is deliberately swappable. By default it runs
fully offline (no API key, runs anywhere). A `faulty` mode is included to
demonstrate the fidelity control catching a fabricated reason — exactly the
failure mode a real LLM can produce.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable

from governance import (
    AuditLog, PermissionScope, RiskGate, ExplanationFidelity,
    ActionType, Decision,
)
from model import CreditModel, REASON_PHRASING


# --------------------------------------------------------------------------- #
# Swappable explanation generator (offline by default)
# --------------------------------------------------------------------------- #

ALL_REASONS = list(REASON_PHRASING.values())


def offline_explainer(drivers: list[str], faulty: bool = False) -> list[str]:
    """
    Stand-in for an LLM that writes the adverse-action reasons. In honest
    mode it restates the model's true drivers. In faulty mode it injects a
    plausible-sounding reason the model did NOT actually use — simulating an
    LLM hallucination. Swap this function for a real Claude API call and the
    governance layer behaves identically.
    """
    if not faulty:
        return list(drivers)
    fabricated = next((r for r in ALL_REASONS if r not in drivers), ALL_REASONS[0])
    # cite one real driver and one fabricated one — the dangerous, plausible case
    honest_part = drivers[:1] if drivers else []
    return honest_part + [fabricated]


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #

@dataclass
class CaseResult:
    case_id: str
    decision: str
    default_prob: float
    amount: float
    reasons: list[str]
    explanation_passed: bool
    requires_human: bool
    gate_reason: str
    fidelity_summary: str


class GovernedAgent:
    def __init__(
        self,
        model: CreditModel,
        scope: PermissionScope | None = None,
        audit: AuditLog | None = None,
        explainer: Callable[..., list[str]] = offline_explainer,
    ) -> None:
        self.model = model
        self.scope = scope or PermissionScope()
        self.audit = audit or AuditLog()
        self.gate = RiskGate(self.scope)
        self.fidelity = ExplanationFidelity(tolerance=0)
        self.explainer = explainer

    def process(self, case_id: str, applicant: dict[str, Any],
                amount: float, inject_fault: bool = False) -> CaseResult:
        # 1. read (permission-checked)
        if not self.scope.may_read:
            self.audit.record(case_id, "agent", ActionType.BLOCKED,
                              {"step": "read", "reason": "no read permission"})
            raise PermissionError("Agent lacks read permission")
        self.audit.record(case_id, "agent", ActionType.READ_APPLICATION,
                          {"features": list(applicant.keys()), "amount": amount})

        # 2. score
        pd_prob = self.model.predict_default_prob(applicant)
        self.audit.record(case_id, "agent", ActionType.SCORE,
                          {"default_prob": round(pd_prob, 4)})

        # 3. gate (human-in-the-loop boundary)
        gate = self.gate.evaluate(amount, pd_prob)
        self.audit.record(case_id, "agent", ActionType.DECIDE,
                          {"decision": gate.decision.value,
                           "gate_reason": gate.reason})

        if gate.requires_human:
            self.audit.record(case_id, "agent", ActionType.ESCALATE,
                              {"queue": "human_review"})
            return CaseResult(
                case_id=case_id, decision=Decision.ESCALATE.value,
                default_prob=pd_prob, amount=amount, reasons=[],
                explanation_passed=True, requires_human=True,
                gate_reason=gate.reason,
                fidelity_summary="No explanation generated (escalated).",
            )

        # 4. explain (only for autonomous decisions)
        true_drivers = self.model.top_drivers(applicant, k=3)
        stated = self.explainer(true_drivers, faulty=inject_fault)
        self.audit.record(case_id, "agent", ActionType.GENERATE_EXPLANATION,
                          {"stated_reasons": stated})

        # 5. fidelity check — block explanation if reasons don't match drivers
        fid = self.fidelity.check(stated, true_drivers)
        if not fid.passed:
            self.audit.record(case_id, "agent", ActionType.BLOCKED,
                              {"step": "explanation",
                               "mismatch": fid.mismatch,
                               "model_drivers": true_drivers})
            # escalate the decision rather than send a false explanation
            return CaseResult(
                case_id=case_id, decision=Decision.ESCALATE.value,
                default_prob=pd_prob, amount=amount, reasons=stated,
                explanation_passed=False, requires_human=True,
                gate_reason="Explanation failed fidelity check",
                fidelity_summary=fid.summary,
            )

        return CaseResult(
            case_id=case_id, decision=gate.decision.value,
            default_prob=pd_prob, amount=amount,
            reasons=stated if gate.decision == Decision.DECLINE else [],
            explanation_passed=True, requires_human=False,
            gate_reason=gate.reason, fidelity_summary=fid.summary,
        )

    def human_override(self, case_id: str, reviewer: str,
                       decision: str, note: str) -> None:
        """A human resolves an escalated case; recorded as a distinct actor."""
        self.audit.record(case_id, reviewer, ActionType.HUMAN_OVERRIDE,
                          {"decision": decision, "note": note})
