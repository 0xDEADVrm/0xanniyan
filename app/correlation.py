"""Cross-modal temporal correlation.

Compares what two *explicitly linked* evidence items say about WHEN, and reports one of:

* ``temporally_consistent``   - the observations agree within the stated tolerance.
* ``contradiction_candidate`` - they disagree by more than the tolerance.
* ``not_comparable``          - the link or the clock relationship is not established, so no
                                comparison is made (this is a legitimate, expected outcome).

Policy (enforced in code and tested):

* A disagreement is NEVER a tampering verdict. It is a candidate for investigation, and every
  result lists the ordinary explanations that would produce the same observation.
* Nothing is compared unless a link (who asserted it, and on what basis) names both items.
* Different clocks are comparable only when the case record states they were synchronised to
  the same named reference *and* gives both uncertainties. These are assertions by the analyst
  or case record; this module records them but cannot verify them.
* Every result keeps the source observations, supporting findings, tolerance breakdown,
  limitations and (when run through the pipeline) references to audit events.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.schemas import Finding

Outcome = Literal["temporally_consistent", "contradiction_candidate", "not_comparable"]
VERDICT_POLICY = "A timestamp disagreement is an inconsistency to investigate, never a tampering verdict."


# --------------------------------------------------------------------------- inputs
class ClockSpec(BaseModel):
    """What is asserted about the clock that produced an observation."""
    clock_id: str = Field(min_length=1)
    description: str = ""
    utc_offset_minutes: int | None = None      # None = unknown
    uncertainty_s: float | None = Field(default=None, ge=0)  # bound on |clock - reference|; None = unknown
    synchronized_to: str | None = None         # named reference (e.g. "NTP"); None = not asserted
    asserted_by: str = Field(min_length=1)     # case record / analyst making these statements

    @field_validator("clock_id", "asserted_by")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be blank")
        return v


class Interval(BaseModel):
    start: datetime
    end: datetime

    @model_validator(mode="after")
    def _ordered(self):
        if self.end <= self.start:
            raise ValueError("interval end must be after start")
        return self

    @property
    def length_s(self) -> float:
        return (self.end - self.start).total_seconds()


class Observation(BaseModel):
    """A time observation measured from an actual evidence item (not typed in)."""
    observation_id: str
    evidence_id: str
    kind: str                                   # e.g. video_overlay_clock, image_exif_datetime_original
    clock: ClockSpec
    intervals: list[Interval] = Field(min_length=1)  # clock-local times the item is observed to cover
    resolution_s: float = Field(gt=0)
    gaps: list[Interval] = Field(default_factory=list)   # clock-time skipped inside the item (informational)
    source_findings: list[str] = Field(default_factory=list)
    source_artifact: dict[str, Any] | None = None        # {artifact_id, sha256, hash_verified}
    method: str = ""
    notes: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    detail: dict[str, Any] = Field(default_factory=dict)  # e.g. frame mapping


class ObservationUnavailable(BaseModel):
    """An extractor could not produce a trustworthy observation; the reason is kept."""
    evidence_id: str
    kind: str
    reason: str
    source_findings: list[str] = Field(default_factory=list)


class EventLink(BaseModel):
    """An explicit, attributed statement that two items concern the same event/recording context."""
    link_id: str
    subject_evidence_id: str
    reference_evidence_id: str
    relation: Literal["captured_during", "same_instant"]
    asserted_by: str = Field(min_length=1)
    basis: str = Field(min_length=1)   # why the items are believed to be related

    @field_validator("asserted_by", "basis")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be blank")
        return v


# -------------------------------------------------------------------------- output
class CorrelationResult(BaseModel):
    correlation_id: str
    outcome: Outcome
    relation: str
    link: EventLink | None
    subject: Observation | ObservationUnavailable | None
    reference: Observation | ObservationUnavailable | None
    reasons: list[str]                          # why this outcome (not_comparable: what is missing)
    computed: dict[str, Any] = Field(default_factory=dict)
    clock_assumptions: list[str] = Field(default_factory=list)
    supporting_findings: list[dict[str, Any]] = Field(default_factory=list)
    alternative_explanations: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    audit_references: list[dict[str, Any]] = Field(default_factory=list)
    verdict_policy: str = VERDICT_POLICY

    def digest(self) -> str:
        """SHA-256 of the result content excluding audit references (which are added around it)."""
        body = self.model_dump(mode="json", exclude={"audit_references"})
        return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    # ------------------------------------------------------------- Finding output
    def to_finding(self, finding_id: str) -> Finding:
        ids = [x for x in (self.link and [self.link.subject_evidence_id, self.link.reference_evidence_id]) or []]
        primary = (self.link.reference_evidence_id if self.link else "correlation")
        loc = {"correlation_id": self.correlation_id, "outcome": self.outcome, "evidence_ids": ids,
               "link_id": self.link.link_id if self.link else None,
               "distance_s": self.computed.get("distance_s"), "tolerance_s": self.computed.get("tolerance_s")}
        common = dict(finding_id=finding_id, evidence_id=primary, modality="metadata",
                      detector="cross_modal_correlation", location=loc,
                      limitations=self.limitations,
                      alternative_explanations=self.alternative_explanations)
        if self.outcome == "temporally_consistent":
            return Finding(severity="info", status="no_anomaly_detected",
                           category="cross_modal_timestamp_consistent",
                           observations=self.reasons + self.clock_assumptions,
                           recommended_action="None required for this check. Agreement of two timestamps does not "
                                              "establish that either item is authentic.", **common)
        if self.outcome == "contradiction_candidate":
            return Finding(severity="medium", status="inconsistency",
                           category="cross_modal_timestamp_contradiction_candidate",
                           observations=self.reasons + self.clock_assumptions,
                           confidence_rationale="Both observations were measured from the evidence files and the "
                                                "clocks were asserted comparable, but those assertions and the link "
                                                "are unverified; several non-tampering causes remain open.",
                           recommended_action="Verify the clock assertions and the link against independent records "
                                              "(DVR logs, device settings, witness statements) before drawing any "
                                              "conclusion.", **common)
        return Finding(severity="low", status="inconclusive", category="cross_modal_not_comparable",
                       observations=self.reasons,
                       confidence_rationale="No comparison was made because the link or the clock relationship is "
                                            "not established; this says nothing about whether the items agree.",
                       recommended_action="Establish the missing facts (see observations) and re-run.", **common)

    # ------------------------------------------------------------------ graph
    def evidence_graph(self) -> dict[str, list[dict[str, Any]]]:
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        for role, o in (("subject", self.subject), ("reference", self.reference)):
            if o is None:
                continue
            nodes.append({"id": f"evidence:{o.evidence_id}", "type": "evidence", "role": role})
            oid = o.observation_id if isinstance(o, Observation) else f"unavailable:{o.evidence_id}"
            nodes.append({"id": f"observation:{oid}", "type": "observation" if isinstance(o, Observation)
                          else "observation_unavailable",
                          "label": o.kind, **({"intervals": [[i.start.isoformat(), i.end.isoformat()]
                                                              for i in o.intervals]} if isinstance(o, Observation) else
                                              {"reason": o.reason})})
            edges.append({"from": f"evidence:{o.evidence_id}", "to": f"observation:{oid}", "type": "measured_as"})
            for fid in o.source_findings:
                nodes.append({"id": f"finding:{fid}", "type": "finding"})
                edges.append({"from": f"finding:{fid}", "to": f"observation:{oid}", "type": "supports"})
        if self.link:
            nodes.append({"id": f"link:{self.link.link_id}", "type": "asserted_link",
                          "relation": self.link.relation, "asserted_by": self.link.asserted_by})
            for eid in (self.link.subject_evidence_id, self.link.reference_evidence_id):
                edges.append({"from": f"link:{self.link.link_id}", "to": f"evidence:{eid}", "type": "links"})
        nodes.append({"id": f"correlation:{self.correlation_id}", "type": "correlation_result",
                      "outcome": self.outcome})
        for n in list(nodes):
            if n["type"] in ("observation", "observation_unavailable", "asserted_link"):
                edges.append({"from": n["id"], "to": f"correlation:{self.correlation_id}", "type": "input_to"})
        for ref in self.audit_references:
            nid = f"audit:{ref.get('sequence')}"
            nodes.append({"id": nid, "type": "audit_event", "event_type": ref.get("event_type"),
                          "event_hash": ref.get("event_hash")})
            edges.append({"from": nid, "to": f"correlation:{self.correlation_id}", "type": "recorded"})
        seen, unique = set(), []
        for n in nodes:
            if n["id"] not in seen:
                seen.add(n["id"]); unique.append(n)
        return {"nodes": unique, "edges": edges}


# ------------------------------------------------------------------------ engine
GENERAL_ALTERNATIVES = [
    "The device clock was mis-set, in a different time zone, or not adjusted for daylight saving.",
    "One device clock drifted by more than the declared uncertainty.",
    "Burned-in overlay text and EXIF metadata are ordinary data: they can be wrong, reset or rewritten "
    "by software without any malicious intent.",
    "The link may be wrong: the items may not belong to the same event or recording context.",
    "Tampering with one of the items is one possibility among these; this check does not establish it.",
]
GENERAL_LIMITS = [
    "Clock synchronisation and uncertainty values are assertions by the case record or analyst; they were "
    "not independently verified.",
    "Timestamps have limited resolution (see each observation); sub-resolution differences cannot be judged.",
    "This check compares times only. Agreement does not show that either item is authentic.",
]


def _clock_problems(a: ClockSpec, b: ClockSpec) -> tuple[list[str], list[str], float]:
    """Return (problems, assumptions, clock_uncertainty_s). Problems empty => clocks comparable."""
    if a.clock_id == b.clock_id:
        if a.model_dump() != b.model_dump():
            return ([f"Both items name clock '{a.clock_id}' but the clock descriptions differ; the clock "
                     "assertions are inconsistent."], [], 0.0)
        return ([], [f"Both items are asserted to come from the same clock '{a.clock_id}' (asserted by "
                     f"{a.asserted_by}); offset and synchronisation are irrelevant, relative drift is neglected."],
                0.0)
    problems = []
    for s in (a, b):
        if s.utc_offset_minutes is None:
            problems.append(f"UTC offset of clock '{s.clock_id}' is unknown.")
        if s.uncertainty_s is None:
            problems.append(f"Uncertainty of clock '{s.clock_id}' is unknown.")
    if a.synchronized_to is None or b.synchronized_to is None:
        missing = [s.clock_id for s in (a, b) if s.synchronized_to is None]
        problems.append("Clock synchronisation is not asserted for: " + ", ".join(missing) + ".")
    elif a.synchronized_to != b.synchronized_to:
        problems.append(f"The clocks are tied to different references ('{a.synchronized_to}' vs "
                        f"'{b.synchronized_to}').")
    if problems:
        return problems, [], 0.0
    unc = float(a.uncertainty_s) + float(b.uncertainty_s)  # type: ignore[arg-type]
    return ([], [f"Clock '{a.clock_id}' (UTC{a.utc_offset_minutes:+d} min, +/-{a.uncertainty_s}s, asserted by "
                 f"{a.asserted_by}) and clock '{b.clock_id}' (UTC{b.utc_offset_minutes:+d} min, "
                 f"+/-{b.uncertainty_s}s, asserted by {b.asserted_by}) are both asserted synchronised to "
                 f"'{a.synchronized_to}'."], unc)


def _to_common(obs: Observation, same_clock: bool) -> list[tuple[datetime, datetime]]:
    shift = timedelta(0) if same_clock else timedelta(minutes=obs.clock.utc_offset_minutes or 0)
    return [(i.start - shift, i.end - shift) for i in obs.intervals]


def _distance(a: list[tuple[datetime, datetime]], b: list[tuple[datetime, datetime]]) -> tuple[float, int, int]:
    best = (float("inf"), 0, 0)
    for i, (s1, e1) in enumerate(a):
        for j, (s2, e2) in enumerate(b):
            if s1 < e2 and s2 < e1:
                d = 0.0
            else:
                d = max((s2 - e1).total_seconds(), (s1 - e2).total_seconds())
            if d < best[0]:
                best = (d, i, j)
    return best


def _not_comparable(cid, relation, link, subject, reference, reasons, supporting, limits=None):
    return CorrelationResult(correlation_id=cid, outcome="not_comparable", relation=relation, link=link,
                             subject=subject, reference=reference, reasons=reasons,
                             supporting_findings=supporting,
                             limitations=(limits or []) + GENERAL_LIMITS)


def summarize_findings(findings: list[Finding]) -> list[dict[str, Any]]:
    return [{"finding_id": f.finding_id, "evidence_id": f.evidence_id, "category": f.category,
             "status": f.status, "severity": f.severity} for f in findings]


def correlate(link: EventLink | None, subject: Observation | ObservationUnavailable | None,
              reference: Observation | ObservationUnavailable | None, *,
              supporting_findings: list[Finding] | None = None, stated_tolerance_s: float = 0.0,
              correlation_id: str | None = None) -> CorrelationResult:
    if stated_tolerance_s < 0:
        raise ValueError("stated_tolerance_s must be >= 0")
    supporting = summarize_findings(supporting_findings or [])
    cid = correlation_id or "COR-" + hashlib.sha256(
        json.dumps([link.model_dump() if link else None,
                    getattr(subject, "evidence_id", None), getattr(reference, "evidence_id", None)],
                   sort_keys=True).encode()).hexdigest()[:12]
    relation = link.relation if link else "none"

    # 1. explicit link
    if link is None:
        return _not_comparable(cid, relation, None, subject, reference,
                               ["No explicit link between the two items was provided. Items are never "
                                "correlated just because both carry a timestamp."], supporting)
    named = {getattr(subject, "evidence_id", None), getattr(reference, "evidence_id", None)}
    if named != {link.subject_evidence_id, link.reference_evidence_id} or \
            link.subject_evidence_id == link.reference_evidence_id:
        return _not_comparable(cid, relation, link, subject, reference,
                               [f"The link {link.link_id} does not name exactly these two distinct evidence items."],
                               supporting)
    if getattr(subject, "evidence_id", None) != link.subject_evidence_id:
        return _not_comparable(cid, relation, link, subject, reference,
                               ["Subject and reference observations are swapped relative to the link."], supporting)

    # 2. usable observations
    reasons = [f"{o.kind} for {o.evidence_id} is unavailable: {o.reason}"
               for o in (subject, reference) if isinstance(o, ObservationUnavailable)]
    if reasons:
        return _not_comparable(cid, relation, link, subject, reference, reasons, supporting)
    assert isinstance(subject, Observation) and isinstance(reference, Observation)
    if link.relation == "same_instant" and (len(subject.intervals) != 1 or len(reference.intervals) != 1):
        return _not_comparable(cid, relation, link, subject, reference,
                               ["'same_instant' requires a single time interval on each side; one item covers "
                                "several separate intervals."], supporting)

    # 3. clock comparability
    problems, assumptions, clock_unc = _clock_problems(subject.clock, reference.clock)
    if problems:
        return _not_comparable(cid, relation, link, subject, reference,
                               problems + ["Without comparable clocks a time difference cannot be interpreted."],
                               supporting)
    same_clock = subject.clock.clock_id == reference.clock.clock_id
    tolerance = clock_unc + stated_tolerance_s
    components = {"clock_uncertainty_s": clock_unc, "stated_extra_tolerance_s": stated_tolerance_s}

    # 4. compare (each observation already includes its own resolution in its interval widths)
    dist, si, ri = _distance(_to_common(subject, same_clock), _to_common(reference, same_clock))
    margin = dist - tolerance
    s_iv, r_iv = subject.intervals[si], reference.intervals[ri]
    computed = {"distance_s": dist, "tolerance_s": tolerance, "margin_s": margin,
                "tolerance_components": components, "same_clock": same_clock,
                "nearest_subject_interval": [s_iv.start.isoformat(), s_iv.end.isoformat()],
                "nearest_reference_interval": [r_iv.start.isoformat(), r_iv.end.isoformat()],
                "subject_resolution_s": subject.resolution_s, "reference_resolution_s": reference.resolution_s}
    limits = list(subject.limitations) + list(reference.limitations)

    if dist <= tolerance:
        what = ("falls within the recorded span" if dist == 0 else
                f"is {dist:g}s from the recorded span, inside the {tolerance:g}s tolerance")
        in_gap = dist > 0 and any(g.start < s_iv.end and s_iv.start < g.end for g in reference.gaps)
        gap_note = (["The subject time lies inside a period the reference clock skips (a clock jump). It matches "
                     "only through the tolerance at the edge of the recorded span, so this agreement is weak."]
                    if in_gap else [])
        return CorrelationResult(
            correlation_id=cid, outcome="temporally_consistent", relation=link.relation, link=link,
            subject=subject, reference=reference,
            reasons=[f"The {subject.kind} of {subject.evidence_id} ({s_iv.start.isoformat()} to "
                     f"{s_iv.end.isoformat()}) {what} of the {reference.kind} of {reference.evidence_id}."]
            + gap_note,
            computed=computed, clock_assumptions=assumptions, supporting_findings=supporting,
            alternative_explanations=["Agreement can also result from two clocks that are wrong by the same "
                                      "amount, or from metadata set to match."],
            limitations=limits + GENERAL_LIMITS)

    alts = list(GENERAL_ALTERNATIVES)
    if reference.gaps and any(g.start <= s_iv.start and s_iv.end <= g.end for g in reference.gaps):
        alts.insert(0, "The reference recording's own clock skips this period (a jump or reset in the burned-in "
                       "clock), which can arise from a recorder clock adjustment as well as from an edit.")
    if dist >= 900 and min(dist % 900, 900 - dist % 900) <= 60:
        alts.insert(0, f"The difference ({dist:g}s) is close to a multiple of 15 minutes, which is typical of a "
                       "time-zone or daylight-saving mismatch.")
    if any("misread" in n or "low-confidence" in n for n in reference.notes):
        alts.append("Some overlay OCR reads were excluded as low-confidence or inconsistent; check the overlay "
                    "manually.")
    return CorrelationResult(
        correlation_id=cid, outcome="contradiction_candidate", relation=link.relation, link=link,
        subject=subject, reference=reference,
        reasons=[f"The {subject.kind} of {subject.evidence_id} ({s_iv.start.isoformat()} to {s_iv.end.isoformat()}) "
                 f"is {dist:g}s outside the {reference.kind} of {reference.evidence_id} "
                 f"(nearest span {r_iv.start.isoformat()} to {r_iv.end.isoformat()}); the allowed tolerance is "
                 f"{tolerance:g}s, so it exceeds it by {margin:g}s.",
                 "This is a contradiction candidate for investigation, not a finding that either item was altered."],
        computed=computed, clock_assumptions=assumptions, supporting_findings=supporting,
        alternative_explanations=alts, limitations=limits + GENERAL_LIMITS)
