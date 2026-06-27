"""
governance.py — Agentic control layer for credit decisions.

This module implements five SR 26-2-aligned controls that wrap an ML decision
model. Nothing here is specific to a particular model; the governance layer
treats the model as a component it supervises. That separation is the point:
controls are validated independently of the thing they control.

Controls implemented:
    1. PermissionScope     — what the agent is allowed to access and do
    2. RiskGate            — human-in-the-loop escalation above a threshold
    3. AuditLog            — append-only record of every consequential action
    4. ExplanationFidelity — checks stated reasons against the model's drivers
    5. (operational visibility is derived from the AuditLog by the dashboard)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any


# --------------------------------------------------------------------------- #
# Decision vocabulary
# --------------------------------------------------------------------------- #

class Decision(str, Enum):
    APPROVE = "approve"
    DECLINE = "decline"
    ESCALATE = "escalate"          # routed to a human queue, not executed


class ActionType(str, Enum):
    READ_APPLICATION = "read_application"
    SCORE = "score"
    DECIDE = "decide"
    GENERATE_EXPLANATION = "generate_explanation"
    ESCALATE = "escalate"
    HUMAN_OVERRIDE = "human_override"
    BLOCKED = "blocked"            # an action the permission scope refused


# --------------------------------------------------------------------------- #
# 1. Permission scoping
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PermissionScope:
    """
    Defines what the agent may do autonomously. The agent can read and score
    any application, but its authority to *execute* a decision is bounded by
    a dollar ceiling and a risk ceiling. Anything beyond those must escalate.

    This is deliberately a hard boundary, not a soft prompt instruction. An
    agent cannot 'decide' to exceed its scope because the scope is enforced
    outside the agent.
    """
    may_read: bool = True
    may_score: bool = True
    may_auto_decide: bool = True
    auto_approve_limit: float = 15000.0     # max loan the agent can auto-approve
    auto_risk_ceiling: float = 0.35         # max default-prob it can auto-act on

    def permits_auto_decision(self, amount: float, risk: float) -> bool:
        if not self.may_auto_decide:
            return False
        return amount <= self.auto_approve_limit and risk <= self.auto_risk_ceiling


# --------------------------------------------------------------------------- #
# 2 & 3. Audit log (append-only, hash-chained)
# --------------------------------------------------------------------------- #

@dataclass
class AuditEntry:
    seq: int
    timestamp: str
    case_id: str
    actor: str                      # "agent" or a human reviewer id
    action: str
    detail: dict[str, Any]
    prev_hash: str
    entry_hash: str = ""

    def compute_hash(self) -> str:
        payload = json.dumps(
            {
                "seq": self.seq,
                "timestamp": self.timestamp,
                "case_id": self.case_id,
                "actor": self.actor,
                "action": self.action,
                "detail": self.detail,
                "prev_hash": self.prev_hash,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()


class AuditLog:
    """
    Append-only, hash-chained log. Each entry includes the hash of the prior
    entry, so any retroactive edit breaks the chain and is detectable. This is
    the 'auditability' control: a regulator or validator can verify that the
    record was not altered after the fact.
    """

    GENESIS = "0" * 64

    def __init__(self) -> None:
        self._entries: list[AuditEntry] = []

    def record(self, case_id: str, actor: str, action: ActionType,
               detail: dict[str, Any]) -> AuditEntry:
        prev = self._entries[-1].entry_hash if self._entries else self.GENESIS
        entry = AuditEntry(
            seq=len(self._entries),
            timestamp=datetime.now(timezone.utc).isoformat(),
            case_id=case_id,
            actor=actor,
            action=action.value,
            detail=detail,
            prev_hash=prev,
        )
        entry.entry_hash = entry.compute_hash()
        self._entries.append(entry)
        return entry

    def verify(self) -> bool:
        """Return True iff the chain is intact (no entry was tampered with)."""
        prev = self.GENESIS
        for e in self._entries:
            if e.prev_hash != prev:
                return False
            if e.compute_hash() != e.entry_hash:
                return False
            prev = e.entry_hash
        return True

    def entries(self) -> list[dict[str, Any]]:
        return [asdict(e) for e in self._entries]

    def for_case(self, case_id: str) -> list[dict[str, Any]]:
        return [asdict(e) for e in self._entries if e.case_id == case_id]


# --------------------------------------------------------------------------- #
# 2. Risk gate
# --------------------------------------------------------------------------- #

@dataclass
class GateResult:
    decision: Decision
    reason: str
    requires_human: bool


class RiskGate:
    """
    Human-in-the-loop boundary. The agent may act autonomously on cases that
    are (a) within its dollar authority AND (b) unambiguous — clearly low risk
    (approve) or clearly high risk (decline). Cases that are too large, or that
    fall in the ambiguous middle band where a model score alone shouldn't
    decide a person's loan, are escalated to a human queue.

    The gate never approves on its own initiative beyond what scope allows; it
    only ever narrows the agent's authority.
    """

    def __init__(self, scope: PermissionScope,
                 approve_below: float = 0.15,
                 decline_above: float = 0.55) -> None:
        self.scope = scope
        self.approve_below = approve_below   # clearly low risk
        self.decline_above = decline_above   # clearly high risk

    def evaluate(self, amount: float, default_prob: float) -> GateResult:
        # (1) dollar authority: large loans always need a human
        if amount > self.scope.auto_approve_limit:
            return GateResult(
                Decision.ESCALATE,
                f"Loan amount {amount:.0f} exceeds autonomous limit "
                f"{self.scope.auto_approve_limit:.0f}",
                requires_human=True,
            )
        # (2) clearly low risk -> auto approve
        if default_prob < self.approve_below:
            return GateResult(Decision.APPROVE, "Clearly within risk appetite", False)
        # (3) clearly high risk -> auto decline (with adverse-action reasons)
        if default_prob > self.decline_above:
            return GateResult(Decision.DECLINE, "Default probability above decline threshold", False)
        # (4) ambiguous middle band -> human judgment
        return GateResult(
            Decision.ESCALATE,
            f"Score {default_prob:.2f} falls in ambiguous band "
            f"[{self.approve_below:.2f}, {self.decline_above:.2f}]",
            requires_human=True,
        )


# --------------------------------------------------------------------------- #
# 4. Explanation-fidelity check
# --------------------------------------------------------------------------- #

@dataclass
class FidelityResult:
    passed: bool
    stated_reasons: list[str]
    model_drivers: list[str]
    mismatch: list[str] = field(default_factory=list)

    @property
    def summary(self) -> str:
        if self.passed:
            return "Stated reasons are consistent with the model's drivers."
        return (
            "Explanation REJECTED: stated reason(s) "
            f"{self.mismatch} are not among the model's top drivers "
            f"{self.model_drivers}."
        )


class ExplanationFidelity:
    """
    The novel control. An agent that *explains* its decisions can state a
    reason the model did not actually use — a compliance and fair-lending
    hazard (ECOA requires accurate adverse-action reasons). This control
    compares the explanation's cited factors against the model's true top
    drivers (from SHAP) and blocks the explanation if they disagree.

    A generated explanation is only allowed to leave the system if every
    reason it cites is genuinely among the model's most influential features
    for that specific decision.
    """

    def __init__(self, tolerance: int = 0) -> None:
        # tolerance = how many cited reasons may fall outside the top drivers
        self.tolerance = tolerance

    def check(self, stated_reasons: list[str],
              model_drivers: list[str]) -> FidelityResult:
        drivers = {d.lower() for d in model_drivers}
        mismatch = [r for r in stated_reasons if r.lower() not in drivers]
        passed = len(mismatch) <= self.tolerance
        return FidelityResult(
            passed=passed,
            stated_reasons=stated_reasons,
            model_drivers=model_drivers,
            mismatch=mismatch,
        )
