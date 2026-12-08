"""Evaluate evidence for a recorded full-close request without contacting a broker."""
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class CloseIdentity:
    account: str
    position: str
    request: str
    order: str | None

    def __post_init__(self):
        keys = (self.account, self.position, self.request)
        if any(not isinstance(key, str) or not key.strip() for key in keys):
            raise ValueError("account, position and request identifiers are required")
        if self.order is not None and (not isinstance(self.order, str) or not self.order.strip()):
            raise ValueError("order identifier must be non-empty when known")


@dataclass(frozen=True)
class PendingClose:
    identity: CloseIdentity
    units: int

    def __post_init__(self):
        if type(self.units) is not int or self.units <= 0:
            raise ValueError("full-close quantity must be a positive number of lot steps")


@dataclass(frozen=True)
class CloseEvidence:
    identity: CloseIdentity
    fresh: bool
    outcome: Literal["active", "terminal_fill", "terminal_no_fill"]
    filled_units: int
    remaining_units: int


@dataclass(frozen=True)
class CloseDecision:
    status: Literal["hold", "closed", "retry_candidate"]
    reason: str
    retry_units: int | None = None


def reconcile_close(pending: PendingClose, evidence: CloseEvidence | None) -> CloseDecision:
    """Evaluate one attempt. A retry candidate is a quantity, never permission to send.

    The caller supplies independently reconciled evidence. A terminal outcome
    means the original order can no longer fill and the remaining units come
    from the same position. Quantities are integer lot steps.
    """
    if evidence is None:
        return CloseDecision("hold", "evidence_unavailable")
    if pending.identity.order is None:
        return CloseDecision("hold", "original_order_unknown")
    if evidence.identity != pending.identity:
        return CloseDecision("hold", "identity_mismatch")
    if evidence.fresh is not True:
        return CloseDecision("hold", "evidence_not_fresh")
    if evidence.outcome not in ("terminal_fill", "terminal_no_fill"):
        return CloseDecision("hold", "order_not_terminal")

    filled, remaining = evidence.filled_units, evidence.remaining_units
    if (type(filled) is not int or type(remaining) is not int
            or min(filled, remaining) < 0 or filled + remaining != pending.units
            or (evidence.outcome == "terminal_fill") != (filled > 0)):
        return CloseDecision("hold", "quantity_mismatch")
    if remaining == 0:
        return CloseDecision("closed", "full_close_confirmed")
    reason = "partial_close_confirmed" if filled else "no_fill_confirmed"
    return CloseDecision("retry_candidate", reason, remaining)
