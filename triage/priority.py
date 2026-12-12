"""Rule-based priority.

Priority is not learned. It comes from two questions a help-desk agent asks:
how many people are hit (impact) and how bad is it right now (urgency).
Keyword rules answer both, then an impact x urgency matrix picks P1-P4.
Security incidents get a floor of P2, and ransomware is always P1.

Rules are easy to audit and explain, which matters more for priority than
for category: a wrong P1 pages someone at 2am.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

SITE_PATTERNS = [
    r"\b(entire|whole) (office|building|site|company|floor|branch)\b",
    r"\beveryone\b", r"\bnobody\b", r"\bno one\b",
    r"\ball (users|staff|employees|of us)\b",
    r"\bcompany[- ]?wide\b", r"\bwhole company\b",
]
TEAM_PATTERNS = [
    r"\b(whole|entire|our) (team|department|dept)\b",
    r"\b(several|multiple|a few|some) (people|users|coworkers)\b",
    r"\b\d+ of us\b", r"\bsame problem\b", r"\bnoticed it too\b",
    r"\b(team|department) (is|are|can't|cannot)\b",
]
HIGH_URGENCY_PATTERNS = [
    r"\bcan'?t work\b", r"\bcannot work\b", r"(?<!not )\burgent\b", r"\basap\b",
    r"\bblocking\b", r"\bdeadline\b", r"\bin an hour\b", r"\bright now\b",
    r"\bnothing works\b", r"\blosing (sales|money|customers)\b", r"\bdemo\b",
    r"\b(is|are|went) down\b", r"\boutage\b",
    r"!!",
]
LOW_URGENCY_PATTERNS = [
    r"\bno rush\b", r"\bnot urgent\b", r"\bwhen(ever)? you (get a chance|have time)\b",
    r"\bjust a question\b", r"\bthis week is fine\b",
    r"\bcan (i|you|we) (get|add|install|set up)\b", r"\bi need (a |an )?(license|access)\b",
    r"\bnew hire\b",
]
CRITICAL_SECURITY_PATTERNS = [r"\bransom", r"\bencrypted\b", r"\bbitcoin\b"]

PRIORITY_MATRIX = {
    "site": {"high": "P1", "medium": "P2", "low": "P4"},
    "team": {"high": "P2", "medium": "P3", "low": "P4"},
    "user": {"high": "P3", "medium": "P3", "low": "P4"},
}


@dataclass
class PriorityResult:
    priority: str
    impact: str
    urgency: str
    reasons: list[str] = field(default_factory=list)


def _first_match(patterns: list[str], text: str) -> str | None:
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(0)
    return None


def assign_priority(text: str, category: str) -> PriorityResult:
    """Pick P1-P4 for a ticket, given its text and (predicted) category."""
    lowered = text.lower()
    reasons = []

    impact = "user"
    if hit := _first_match(SITE_PATTERNS, lowered):
        impact = "site"
        reasons.append(f"impact=site (\"{hit}\")")
    elif hit := _first_match(TEAM_PATTERNS, lowered):
        impact = "team"
        reasons.append(f"impact=team (\"{hit}\")")

    urgency = "medium"
    if hit := _first_match(HIGH_URGENCY_PATTERNS, lowered):
        urgency = "high"
        reasons.append(f"urgency=high (\"{hit}\")")
    elif hit := _first_match(LOW_URGENCY_PATTERNS, lowered):
        urgency = "low"
        reasons.append(f"urgency=low (\"{hit}\")")

    priority = PRIORITY_MATRIX[impact][urgency]
    if category == "security_incident":
        if hit := _first_match(CRITICAL_SECURITY_PATTERNS, lowered):
            priority = "P1"
            reasons.append(f"possible ransomware (\"{hit}\")")
        elif impact == "site":
            priority = "P1"
            reasons.append("security incident affecting a whole site")
        elif priority > "P2":
            priority = "P2"
            reasons.append("security incidents are at least P2")

    if not reasons:
        reasons.append("no impact or urgency words, so one user / normal urgency")
    return PriorityResult(priority, impact, urgency, reasons)
