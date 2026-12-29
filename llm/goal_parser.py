"""Natural-language campaign goal parser (`llm/goal_parser.py`).

Converts a marketing manager's free-text campaign prompt into a validated
`CampaignBrief` dataclass with minimal clarification questions. Uses the
configured LLM (`gemini` or `openai`), with an explicit rule-based fallback
(labelled `parse_source = "fallback_rules"`) if the LLM key is unavailable.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any
from uuid import uuid4

from llm.client import call_llm_text, extract_json_object, is_llm_configured

KNOWN_CATEGORIES: list[str] = [
    "skincare",
    "beauty",
    "college_lifestyle",
    "lifestyle",
    "fitness",
    "tech_gadgets",
]


@dataclass
class CampaignBrief:
    """Structured campaign brief consumed by agents, resolver, and optimiser."""

    brief_id: str
    raw_prompt: str
    product: str
    target_audience: str
    budget_inr: float
    objective: str = "engagement"                  # "engagement" | "views"
    preferred_categories: list[str] = field(default_factory=list)
    restrictions: str = ""
    excluded_creators: list[str] = field(default_factory=list)
    risk_tolerance: str = "medium"                 # "low" | "medium" | "high"
    category_focus_boost: dict[str, float] = field(default_factory=dict)
    clarifications_needed: list[str] = field(default_factory=list)
    parse_source: str = "llm"                      # "llm" | "fallback_rules" | "manual_edit"
    parse_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CampaignBrief":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


def _extract_budget_inr_rule(text: str) -> float | None:
    """Parse INR amounts like '₹10,00,000', '10 lakh', '6L', '500000', or '1.5 crore'."""
    t = text.lower().replace(",", "").replace("₹", "").replace("rs.", "").replace("inr", "")
    crore_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:crore|cr)\b", t)
    if crore_m:
        return float(crore_m.group(1)) * 10_000_000.0
    lakh_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:lakhs?|lacs?|l)\b", t)
    if lakh_m:
        return float(lakh_m.group(1)) * 100_000.0
    num_m = re.search(r"\b(\d{5,9})\b", t)
    if num_m:
        return float(num_m.group(1))
    return None


def _rule_parse(raw_prompt: str, note: str = "") -> CampaignBrief:
    """Deterministic fallback parser when LLM is unavailable."""
    low = raw_prompt.lower()
    budget = _extract_budget_inr_rule(raw_prompt)
    clarifications: list[str] = []
    if budget is None:
        budget = 1_000_000.0
        clarifications.append("Budget was not detected; defaulted to ₹10,00,000 — please confirm.")

    objective = "views" if any(k in low for k in ("reach", "awareness", "maximum views", "most views")) else "engagement"
    if "engagement" in low:
        objective = "engagement"

    risk = "low" if any(k in low for k in ("low risk", "safe", "conservative", "low-risk")) else "medium"
    if any(k in low for k in ("high risk", "aggressive")):
        risk = "high"

    cats = [c for c in KNOWN_CATEGORIES if c.replace("_", " ") in low or c.split("_")[0] in low]
    if "college" in low and "college_lifestyle" not in cats:
        cats.append("college_lifestyle")
    if ("makeup" in low or "cosmetic" in low) and "beauty" not in cats:
        cats.append("beauty")
    if ("sunscreen" in low or "serum" in low or "moistur" in low) and "skincare" not in cats:
        cats.append("skincare")

    # Extract concise product & audience phrases even without an LLM key.
    product = "Brand Campaign"
    prod_m = re.search(
        r"(?:launching|promoting|promote|for|marketing)\s+(?:a|an|our)?\s*([a-zA-Z0-9\s\-]{3,35}?)(?:\s+(?:targeting|for|aimed|in|with|budget)\b|[.,]|$)",
        raw_prompt,
        flags=re.IGNORECASE,
    )
    if prod_m:
        product = prod_m.group(1).strip().title()

    audience = "General target audience"
    aud_m = re.search(
        r"(?:targeting|aimed at|audience is|for)\s+([a-zA-Z0-9\s\-–]{3,45}?)(?:\.|,|our\s+total|our\s+budget|budget\b|$)",
        raw_prompt,
        flags=re.IGNORECASE,
    )
    if aud_m:
        audience = aud_m.group(1).strip()

    return CampaignBrief(
        brief_id=f"brief-{uuid4().hex[:8]}",
        raw_prompt=raw_prompt.strip(),
        product=product,
        target_audience=audience,
        budget_inr=float(budget),
        objective=objective,
        preferred_categories=sorted(set(cats)),
        risk_tolerance=risk,
        clarifications_needed=clarifications,
        parse_source="fallback_rules",
        parse_note=note or "Parsed using deterministic rules (no LLM call).",
    )


def parse_campaign_brief(raw_prompt: str) -> CampaignBrief:
    """Parse a natural-language campaign prompt into a validated `CampaignBrief`."""
    cleaned = (raw_prompt or "").strip()
    if len(cleaned) < 10:
        raise ValueError("Please describe your campaign in at least one short sentence.")

    ok, info = is_llm_configured()
    if not ok:
        return _rule_parse(cleaned, note=f"LLM unavailable ({info}); used rule-based fallback parser.")

    prompt = (
        "You are extracting a structured marketing campaign brief from natural language.\n"
        f"Available creator dataset categories: {KNOWN_CATEGORIES}\n\n"
        f'User brief: """{cleaned}"""\n\n'
        "Return STRICT JSON only (no markdown fences) with these exact keys:\n"
        "{\n"
        '  "product": "<short product description>",\n'
        '  "target_audience": "<audience summary>",\n'
        '  "budget_inr": <number in INR; convert lakh=100000, crore=10000000; null if missing>,\n'
        '  "objective": "engagement" or "views",\n'
        '  "preferred_categories": [<subset of available categories>],\n'
        '  "restrictions": "<any restrictions mentioned, else empty string>",\n'
        '  "risk_tolerance": "low" or "medium" or "high",\n'
        '  "clarifications_needed": [<0 to 2 essential missing questions only>]\n'
        "}"
    )

    try:
        raw_reply = call_llm_text(prompt, temperature=0.1)
        data = extract_json_object(raw_reply)

        budget_val = data.get("budget_inr")
        clarifications = [str(q).strip() for q in (data.get("clarifications_needed") or []) if str(q).strip()]
        if budget_val is None or float(budget_val) <= 0:
            fallback_b = _extract_budget_inr_rule(cleaned)
            if fallback_b:
                budget_val = fallback_b
            else:
                budget_val = 1_000_000.0
                clarifications.append("Budget was not specified; defaulted to ₹10,00,000 — please confirm.")

        obj = str(data.get("objective", "engagement")).lower().strip()
        if obj not in ("engagement", "views"):
            obj = "engagement"

        risk = str(data.get("risk_tolerance", "medium")).lower().strip()
        if risk not in ("low", "medium", "high"):
            risk = "medium"

        cats = [
            str(c).lower().strip()
            for c in (data.get("preferred_categories") or [])
            if str(c).lower().strip() in KNOWN_CATEGORIES
        ]

        return CampaignBrief(
            brief_id=f"brief-{uuid4().hex[:8]}",
            raw_prompt=cleaned,
            product=str(data.get("product") or "Brand Campaign").strip(),
            target_audience=str(data.get("target_audience") or "General audience").strip(),
            budget_inr=float(budget_val),
            objective=obj,
            preferred_categories=sorted(set(cats)),
            restrictions=str(data.get("restrictions") or "").strip(),
            risk_tolerance=risk,
            clarifications_needed=clarifications[:2],
            parse_source="llm",
            parse_note=f"Extracted via {info.upper()} LLM.",
        )
    except Exception as exc:
        return _rule_parse(cleaned, note=f"LLM parsing failed ({exc}); fell back to rule parser.")
