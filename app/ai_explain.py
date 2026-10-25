"""Guarded AI explanations of forensic findings.

The language model never decides anything. It only rewrites *already measured* findings in plain language, and
its output is accepted only if it passes deterministic checks. Otherwise a fixed template summary is returned
and the rejection reasons are shown. The AI is opt-in (``ECHOFORENSICS_AI_ENABLED=1`` plus ``ANTHROPIC_API_KEY``);
without it the template is used and no network call is made.

Checks (fail closed):
  * every number in the text appears in the facts (no invented or recomputed values);
  * every EVD-/COR-/finding identifier in the text exists in the facts;
  * no verdict words (forged, fake, tampered, authentic, ... ) unless negated ("not proof of tampering");
  * a limitation or uncertainty statement is present;
  * for a correlation, the outcome name is stated and no other outcome name is used;
  * length limit; no links.
What is sent to the provider: the finding text, measurements and identifiers in the brief, never file bytes.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Protocol

import httpx

OUTCOME_LABELS = {"temporally_consistent": "temporally consistent",
                  "contradiction_candidate": "contradiction candidate",
                  "not_comparable": "not comparable"}
MAX_CHARS = 1500
VERDICT_WORDS = ["forged", "forgery", "fake", "fabricated", "doctored", "tampered", "manipulated", "authentic",
                 "genuine", "proves", "proven", "definitely", "certainly", "guilty", "undoubtedly"]
NEGATORS = ("not", "no ", "never", "cannot", "can't", "n't", "without", "nor", "neither", "rather than", "does not")
UNCERTAINTY_MARKERS = ("not proof", "does not prove", "do not prove", "not a verdict", "not a finding", "candidate",
                       "inconclusive", "limitation", "cannot", "alternative", "does not show", "not establish",
                       "may ", "could ", "unverified", "indicator")
ID_RE = re.compile(r"\b(?:EVD|COR|LINK|OBS)-[A-Za-z0-9][A-Za-z0-9\-]*")
NUM_RE = re.compile(r"\d+(?:\.\d+)?")

SYSTEM_PROMPT = (
    "You write short plain-language summaries of automated digital-forensics findings for an investigator. "
    "Use ONLY the facts in the JSON the user sends. Rules: (1) Copy numbers exactly; never add, compute, round or "
    "estimate a number. (2) Cite findings by their exact finding_id in square brackets. (3) Never say or imply "
    "that a file is forged, fake, tampered, manipulated, authentic or genuine: findings are indicators to "
    "investigate, and the absence of findings proves nothing. (4) Always state at least one limitation and one "
    "alternative explanation taken from the facts. (5) For a correlation, name the outcome exactly as given "
    "('temporally consistent', 'contradiction candidate' or 'not comparable') and do not use the other names. "
    "(6) At most 180 words, plain prose, no headings, no links.")


class LLMClient(Protocol):
    model: str

    def complete(self, system: str, user: str) -> str: ...


class AnthropicClient:
    """Minimal Messages API client (httpx only). The key comes from the environment and is never logged."""

    def __init__(self, api_key: str, model: str | None = None, *, timeout: float = 30.0,
                 base_url: str = "https://api.anthropic.com", transport: httpx.BaseTransport | None = None):
        self.api_key = api_key
        self.model = model or os.environ.get("ECHOFORENSICS_AI_MODEL", "claude-sonnet-5-5")
        self.base_url, self.timeout, self.transport = base_url.rstrip("/"), timeout, transport

    def complete(self, system: str, user: str) -> str:
        with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
            r = client.post(f"{self.base_url}/v1/messages",
                            headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01",
                                     "content-type": "application/json"},
                            json={"model": self.model, "max_tokens": 600, "temperature": 0, "system": system,
                                  "messages": [{"role": "user", "content": user}]})
        r.raise_for_status()
        parts = [b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text"]
        text = "".join(parts).strip()
        if not text:
            raise ValueError("empty response from the model")
        return text


def default_client() -> LLMClient | None:
    if os.environ.get("ECHOFORENSICS_AI_ENABLED", "").lower() not in ("1", "true", "yes"):
        return None
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    return AnthropicClient(key) if key else None


# ------------------------------------------------------------------------------ facts
def findings_brief(evidence_id: str, filename: str, kind: str, findings: list[dict[str, Any]]) -> dict[str, Any]:
    by_status: dict[str, int] = {}
    for f in findings:
        by_status[f["status"]] = by_status.get(f["status"], 0) + 1
    return {"subject": "evidence", "evidence_id": evidence_id, "file_name": filename, "media_kind": kind,
            "counts": {"findings": len(findings), **by_status},
            "findings": [{"finding_id": f["finding_id"], "category": f["category"], "status": f["status"],
                          "severity": f["severity"], "observations": f.get("observations", [])[:4],
                          "limitations": f.get("limitations", [])[:2],
                          "alternative_explanations": f.get("alternative_explanations", [])[:2]}
                         for f in findings[:12]]}


def correlation_brief(result: dict[str, Any]) -> dict[str, Any]:
    c = result.get("computed", {})
    return {"subject": "correlation", "correlation_id": result["correlation_id"], "outcome": result["outcome"],
            "outcome_label": OUTCOME_LABELS[result["outcome"]], "reasons": result.get("reasons", [])[:3],
            "distance_seconds": c.get("distance_s"), "tolerance_seconds": c.get("tolerance_s"),
            "clock_assumptions": result.get("clock_assumptions", [])[:2],
            "alternative_explanations": result.get("alternative_explanations", [])[:3],
            "limitations": result.get("limitations", [])[:3],
            "evidence_ids": [
                evidence_id
                for evidence_id in (
                    (result.get("link") or {}).get("subject_evidence_id"),
                    (result.get("link") or {}).get("reference_evidence_id"),
                )
                if evidence_id
            ]}


def brief_sha256(brief: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(brief, sort_keys=True, default=str).encode()).hexdigest()


# --------------------------------------------------------------------------- template
def template_text(brief: dict[str, Any]) -> str:
    if brief["subject"] == "correlation":
        lines = [f"Outcome: {brief['outcome_label']}."]
        if brief.get("reasons"):
            lines.append(brief["reasons"][0])
        if brief.get("distance_seconds") is not None:
            lines.append(f"Measured distance {brief['distance_seconds']:g} s against an allowed tolerance of "
                         f"{brief['tolerance_seconds']:g} s.")
        if brief["outcome"] == "contradiction_candidate":
            lines.append("This is a contradiction candidate for investigation, not a finding that either item "
                         "was altered.")
        if brief.get("alternative_explanations"):
            lines.append("Alternative explanations: " + "; ".join(brief["alternative_explanations"][:2]))
        if brief.get("limitations"):
            lines.append("Limitation: " + brief["limitations"][0])
        return "\n".join(lines)
    counts = brief["counts"]
    lines = [f"{brief['file_name']} ({brief['evidence_id']}) was analysed as {brief['media_kind']}; "
             f"{counts['findings']} finding(s) were recorded."]
    for f in brief["findings"][:6]:
        lines.append(f"- [{f['finding_id']}] {f['category'].replace('_', ' ')}: {f['status'].replace('_', ' ')} "
                     f"({f['severity']}). " + (f["observations"][0] if f["observations"] else ""))
    if any(f["limitations"] for f in brief["findings"]):
        lines.append("Limitation: " + next(f["limitations"][0] for f in brief["findings"] if f["limitations"]))
    lines.append("These are indicators to investigate. They are not proof, and an absence of findings does not "
                 "show a file is unaltered.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------- guard
def _strip_ids(text: str) -> str:
    return ID_RE.sub(" ", text)


def allowed_numbers(brief: dict[str, Any]) -> set[float]:
    text = _strip_ids(json.dumps(brief, default=str))
    # finding ids are free-form; drop every id-valued field before collecting numbers
    return {float(n) for n in NUM_RE.findall(text)}


def known_ids(brief: dict[str, Any]) -> set[str]:
    ids = set(ID_RE.findall(json.dumps(brief, default=str)))
    for f in brief.get("findings", []):
        ids.add(f["finding_id"])
    return ids


def _negated(text: str, pos: int) -> bool:
    window = text[max(0, pos - 45):pos].lower()
    return any(n in window for n in NEGATORS)


def check_output(text: str, brief: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if not text.strip():
        return ["empty output"]
    if len(text) > MAX_CHARS:
        problems.append(f"too long ({len(text)} > {MAX_CHARS} characters)")
    if re.search(r"https?://|www\.", text):
        problems.append("contains a link")
    ids = known_ids(brief)
    bracketed = set(re.findall(r"\[([^\]\s]+)\]", text))
    for token in set(ID_RE.findall(text)) | {b for b in bracketed if b.startswith(("EVD-", "COR-"))}:
        if token not in ids:
            problems.append(f"identifier not in the findings: {token}")
    for b in bracketed:
        if not b.startswith(("EVD-", "COR-")) and b not in ids:
            problems.append(f"cited finding id not in the findings: {b}")
    allowed = allowed_numbers(brief)
    scrubbed = _strip_ids(re.sub(r"\[[^\]\s]+\]", " ", text))
    invented = sorted({n for n in NUM_RE.findall(scrubbed) if float(n) not in allowed})
    if invented:
        problems.append("numbers not in the findings: " + ", ".join(invented))
    low = text.lower()
    for w in VERDICT_WORDS:
        for m in re.finditer(r"\b" + w, low):
            if not _negated(low, m.start()):
                problems.append(f"verdict word used without negation: '{w}'")
                break
    if not any(m in low for m in UNCERTAINTY_MARKERS):
        problems.append("no limitation or uncertainty statement")
    if brief["subject"] == "correlation":
        own = brief["outcome_label"]
        if own not in low:
            problems.append(f"outcome '{own}' is not stated")
        for other in OUTCOME_LABELS.values():
            if other != own and other in low:
                problems.append(f"names a different outcome: '{other}'")
    return problems


# ---------------------------------------------------------------------------- main
def explain(brief: dict[str, Any], client: LLMClient | None) -> dict[str, Any]:
    base = {"facts_sha256": brief_sha256(brief), "assistive_notice":
            "AI-assisted summary. It restates the findings and is not evidence; the findings are authoritative."}
    fallback = template_text(brief)
    if client is None:
        return {**base, "source": "template", "text": fallback, "model": None, "rejected_reasons": [],
                "note": "AI is not enabled (set ECHOFORENSICS_AI_ENABLED=1 and ANTHROPIC_API_KEY); showing the "
                        "fixed template summary."}
    try:
        text = client.complete(SYSTEM_PROMPT, "Facts (JSON):\n" + json.dumps(brief, indent=1, default=str))
    except Exception as exc:  # network, auth, quota, timeout
        return {**base, "source": "template", "text": fallback, "model": client.model,
                "rejected_reasons": [f"model call failed: {type(exc).__name__}"],
                "note": "The AI call failed; showing the fixed template summary."}
    problems = check_output(text, brief)
    if problems:
        return {**base, "source": "template", "text": fallback, "model": client.model,
                "rejected_reasons": problems, "rejected_output_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "note": "The AI summary failed the safety checks and was discarded; showing the fixed template "
                        "summary."}
    return {**base, "source": "ai", "text": text.strip(), "model": client.model, "rejected_reasons": [],
            "output_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "note": "Passed all checks: numbers, identifiers, verdict wording, limitation statement."}
