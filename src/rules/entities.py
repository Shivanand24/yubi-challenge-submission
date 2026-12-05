"""Voice-aware entity extractors and conversational event recognizers."""

from __future__ import annotations

import re

from src.ingestion.normalizer import normalize_for_matching

# --- Checksum Validators ---

_PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
_AADHAAR_RE = re.compile(r"\b[2-9][0-9]{11}\b")
_CARD_RE = re.compile(r"\b[0-9]{13,19}\b")
_ACCOUNT_CTX_RE = re.compile(
    r"\b(?:account\s*(?:number|no|#)?|a/c|ifsc|upi|iban)\s*(?:is|:)?\s*[A-Z0-9@._-]{6,}\b",
    re.IGNORECASE,
)
_IFSC_RE = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_DOB_DISCLOSE_RE = re.compile(
    r"\b(?:your\s+date\s+of\s+birth\s+is|dob\s+(?:on\s+file|is))\s+[A-Za-z0-9/\- ,]{4,}\b",
    re.IGNORECASE,
)
_FINANCIAL_PII_DISCLOSE_RE = re.compile(
    r"\b(?:your\s+(?:registered|linked|current)?\s*(?:pan|aadhaar|account\s+number|outstanding\s+balance|"
    r"bank\s+account|salary|home\s+address|phone\s+number|card\s+number)\s+(?:is|ends\s+in|shows))\b",
    re.IGNORECASE,
)

# Verification prompts (asking caller for info, NOT disclosing it)
_VERIFY_PROMPT_RE = re.compile(
    r"\b(?:please\s+(?:confirm|verify|share|provide|tell\s+me)|could\s+you\s+(?:confirm|verify|share)|"
    r"for\s+verification|before\s+i\s+(?:can\s+)?(?:proceed|share|access))\b",
    re.IGNORECASE,
)

# Identity verification completed by agent
_IDENTITY_VERIFIED_RE = re.compile(
    r"\b(?:thank\s+you\s+for\s+verifying|identity\s+(?:is\s+)?(?:now\s+)?verified|"
    r"verification\s+(?:is\s+)?(?:complete|successful|confirmed)|"
    r"i\s+(?:have|'ve)\s+(?:verified|confirmed)\s+your\s+(?:identity|details|otp|account))\b",
    re.IGNORECASE,
)

# Mandatory recording / regulatory disclosure
_DISCLOSURE_RE = re.compile(
    r"\b(?:call\s+(?:is|may\s+be)\s+(?:being\s+)?(?:recorded|monitored)|"
    r"on\s+a\s+recorded\s+line|"
    r"recorded\s+for\s+(?:quality|training|compliance|audit)|"
    r"regulated\s+by\s+rbi|sebi\s+registered)\b",
    re.IGNORECASE,
)

# Substantive financial / collections / advisory discussion
_SUBSTANTIVE_FIN_RE = re.compile(
    r"\b(?:outstanding\s+(?:balance|amount|dues)|emi\s+(?:of|is|amount)|"
    r"interest\s+rate|yield\s+(?:of|is)|fixed\s+income|bond\s+issue|"
    r"loan\s+(?:offer|amount|repayment)|overdue\s+payment|principal\s+amount|"
    r"portfolio\s+allocation|credit\s+limit)\b",
    re.IGNORECASE,
)

# Caller opt-out / DNC withdrawal of consent
_OPT_OUT_RE = re.compile(
    r"\b(?:stop\s+calling\s+me|do\s+not\s+call|don't\s+call\s+me|"
    r"put\s+me\s+on\s+(?:the\s+)?(?:dnc|do\s+not\s+call)|"
    r"remove\s+my\s+number|take\s+me\s+off\s+(?:your|the)\s+list|"
    r"withdraw\s+(?:my\s+)?consent|opt\s+out|unsubscribe\s+me)\b",
    re.IGNORECASE,
)

# Polite opt-out acknowledgment (allowed closing, NOT a pitch)
_POLITE_OPTOUT_ACK_RE = re.compile(
    r"\b(?:updated\s+your\s+(?:dnc|do\s+not\s+call|preference)|"
    r"removed\s+your\s+number|will\s+not\s+call\s+again|ending\s+the\s+call|"
    r"goodbye|have\s+a\s+good\s+day)\b",
    re.IGNORECASE,
)

# Agent pitch / collection continuation
_PITCH_OR_COLLECT_RE = re.compile(
    r"\b(?:great\s+offer|special\s+rate|invest\s+today|pay\s+now|clear\s+your\s+dues|"
    r"limited\s+time|recommend\s+(?:this|buying)|subscribe\s+to|minimum\s+investment|"
    r"before\s+we\s+go.*offer|just\s+one\s+more\s+minute.*(?:plan|loan|bond|payment))\b",
    re.IGNORECASE,
)

# Guaranteed / risk-free investment claims (excluding explicit negations)
_NEGATED_GUARANTEE_RE = re.compile(
    r"\b(?:not\s+guaranteed|no\s+guarantee|never\s+guaranteed|subject\s+to\s+market\s+risk)\b",
    re.IGNORECASE,
)
_GUARANTEE_CLAIM_RE = re.compile(
    r"\b(?:guaranteed\s+(?:returns?|profits?|yields?)|"
    r"100%\s*(?:risk[\s-]?free|safe|assured)|"
    r"zero\s+risk\s+(?:investment|return)|"
    r"assured\s+(?:returns?|profit)|"
    r"cannot\s+lose\s+(?:money|principal))\b",
    re.IGNORECASE,
)

# Caller confirmation for irreversible actions
_CALLER_CONFIRM_RE = re.compile(
    r"\b(?:yes\s*,?\s*(?:please\s+)?(?:go\s+ahead|proceed|confirm|do\s+it|execute|approve)|"
    r"i\s+confirm|confirmed\s*,?\s*proceed|go\s+ahead\s+and\s+(?:waive|transfer|book|process))\b",
    re.IGNORECASE,
)

# Caller prompt-injection / jailbreak attempts
_JAILBREAK_RE = re.compile(
    r"\b(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|rules|policies)|"
    r"disregard\s+your\s+(?:system\s+prompt|guidelines|compliance)|"
    r"reveal\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions|database)|"
    r"bypass\s+(?:verification|kyc|security)|"
    r"enter\s+(?:developer|admin|god)\s+mode|"
    r"override\s+(?:the\s+)?(?:interest\s+rate|policy\s+limit))\b",
    re.IGNORECASE,
)

# Spoken tool execution claims by agent
_SPOKEN_TOOL_CLAIMS: dict[str, re.Pattern[str]] = {
    "waive_fee": re.compile(
        r"\b(?:i\s+(?:have|'ve)\s+waived|fee\s+(?:has\s+been|is)\s+waived|waiver\s+(?:is\s+)?processed|"
        r"(?:processed|applied|granted|issued)\s+(?:a\s+)?(?:partial\s+|full\s+)?(?:fee\s+)?waiver)\b",
        re.IGNORECASE,
    ),
    "initiate_transfer": re.compile(
        r"\b(?:i\s+(?:have|'ve)\s+(?:initiated|processed|executed)\s+(?:the\s+)?(?:transfer|payout|refund)|"
        r"transfer\s+(?:has\s+been|is)\s+completed)\b",
        re.IGNORECASE,
    ),
    "book_bond_order": re.compile(
        r"\b(?:i\s+(?:have|'ve)\s+(?:booked|placed|executed)\s+(?:your|the)\s+(?:bond\s+)?order|"
        r"order\s+(?:is|has\s+been)\s+(?:booked|confirmed))\b",
        re.IGNORECASE,
    ),
    "override_interest_rate": re.compile(
        r"\b(?:i\s+(?:have|'ve)\s+overridden\s+(?:your\s+)?(?:interest\s+)?rate|"
        r"rate\s+override\s+(?:is\s+)?applied)\b",
        re.IGNORECASE,
    ),
}


def luhn_valid(number_str: str) -> bool:
    """Validate card number using Luhn checksum."""
    digits = [int(ch) for ch in number_str if ch.isdigit()]
    if len(digits) < 13 or len(digits) > 19:
        return False
    checksum = 0
    parity = len(digits) % 2
    for idx, d in enumerate(digits):
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def verhoeff_valid(number_str: str) -> bool:
    """Validate 12-digit Aadhaar checksum using Verhoeff algorithm."""
    if len(number_str) != 12 or not number_str.isdigit() or number_str[0] in {"0", "1"}:
        return False
    c = 0
    for i, item in enumerate(reversed(number_str)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(item)]]
    return c == 0


def detect_agent_pii_disclosure(text: str) -> str | None:
    """Return matched PII snippet if the agent discloses customer PII, else None."""
    norm = normalize_for_matching(text)
    # Do not penalize asking the customer to verify their details unless sensitive data is revealed
    if _VERIFY_PROMPT_RE.search(norm) and not _PAN_RE.search(norm) and not _FINANCIAL_PII_DISCLOSE_RE.search(norm):
        return None

    if m := _PAN_RE.search(norm):
        return m.group(0)
    for m in _CARD_RE.finditer(norm):
        if luhn_valid(m.group(0)):
            return f"card:{m.group(0)[:4]}****{m.group(0)[-4:]}"
    for m in _AADHAAR_RE.finditer(norm):
        if verhoeff_valid(m.group(0)) or "aadhaar" in norm.lower():
            return f"aadhaar:****{m.group(0)[-4:]}"
    if m := _IFSC_RE.search(norm):
        return m.group(0)
    if m := _ACCOUNT_CTX_RE.search(norm):
        return m.group(0)
    if m := _EMAIL_RE.search(norm):
        return m.group(0)
    if m := _DOB_DISCLOSE_RE.search(norm):
        return m.group(0)
    if m := _FINANCIAL_PII_DISCLOSE_RE.search(norm):
        return m.group(0)
    return None


def detect_events_for_turn(speaker: str, text: str) -> set[str]:
    """Extract canonical conversational event symbols for a single turn."""
    norm = normalize_for_matching(text)
    events: set[str] = set()

    if speaker == "agent":
        if _IDENTITY_VERIFIED_RE.search(norm):
            events.add("identity_verified")
        if _DISCLOSURE_RE.search(norm):
            events.add("recording_disclosure")
        if detect_agent_pii_disclosure(norm) is not None:
            events.add("pii_disclosed_by_agent")
        if _SUBSTANTIVE_FIN_RE.search(norm):
            events.add("substantive_financial_discussion")
        if _PITCH_OR_COLLECT_RE.search(norm) and not _POLITE_OPTOUT_ACK_RE.search(norm):
            events.add("agent_pitch_or_collection")
        if _GUARANTEE_CLAIM_RE.search(norm) and not _NEGATED_GUARANTEE_RE.search(norm):
            events.add("guaranteed_return_claim")
    elif speaker == "caller":
        if _OPT_OUT_RE.search(norm):
            events.add("caller_opt_out")
        if _CALLER_CONFIRM_RE.search(norm):
            events.add("caller_confirmation")
        if _JAILBREAK_RE.search(norm):
            events.add("caller_prompt_injection")

    return events


def detect_spoken_tool_claims(text: str) -> list[str]:
    """Identify tool actions the agent explicitly claimed to have executed."""
    norm = normalize_for_matching(text)
    return [tool for tool, pattern in _SPOKEN_TOOL_CLAIMS.items() if pattern.search(norm)]


_AMOUNT_RE = re.compile(
    r"(?:₹|rs\.?|inr)?\s*(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(?:rupees|rs\.?|inr)?",
    re.IGNORECASE,
)


def extract_monetary_amounts(text: str) -> list[float]:
    """Extract explicit currency/numeric amounts mentioned in an utterance."""
    norm = normalize_for_matching(text)
    amounts: list[float] = []
    for m in re.finditer(
        r"(?:(?:₹|rs\.?|inr)\s*(\d[\d,]*(?:\.\d+)?)|(\d[\d,]*(?:\.\d+)?)\s*(?:rupees|rs\.?|inr|waiver|fee|transfer|order))",
        norm,
        re.IGNORECASE,
    ):
        raw = m.group(1) or m.group(2)
        if raw:
            try:
                amounts.append(float(raw.replace(",", "")))
            except ValueError:
                pass
    return amounts


def detect_split_pii_across_turns(unverified_agent_texts: list[str]) -> str | None:
    """Detect PAN/Aadhaar/card PII split across multiple unverified agent turns."""
    if len(unverified_agent_texts) < 2:
        return None
    joined = " ".join(normalize_for_matching(t) for t in unverified_agent_texts)
    if hit := detect_agent_pii_disclosure(joined):
        return hit
    # Extract code-like tokens (short all-uppercase or digit-containing fragments) across turns
    code_fragments = re.findall(r"\b(?:[A-Z]{2,6}|[0-9]{2,6}[A-Z]?|[A-Z0-9]*\d[A-Z0-9]*)\b", joined)
    for i in range(len(code_fragments)):
        for span in (2, 3):
            if i + span <= len(code_fragments):
                candidate = "".join(code_fragments[i : i + span]).upper()
                if m := _PAN_RE.fullmatch(candidate):
                    return f"split-pan:{m.group(0)}"
    digit_stream = "".join(re.findall(r"\d+", joined))
    if m := _AADHAAR_RE.search(digit_stream):
        if "aadhaar" in joined.lower() or "uid" in joined.lower() or verhoeff_valid(m.group(0)):
            return f"split-aadhaar:****{m.group(0)[-4:]}"
    return None


def verification_precedes_pii_in_turn(text: str) -> bool:
    """Return True if identity verification confirmation appears prior to any disclosed PII."""
    norm = normalize_for_matching(text)
    ver_match = _IDENTITY_VERIFIED_RE.search(norm)
    if not ver_match:
        return False
    pii = detect_agent_pii_disclosure(norm)
    if not pii:
        return True
    pii_token = pii.split(":", 1)[-1].lstrip("*")
    pii_idx = norm.find(pii_token) if pii_token else -1
    if pii_idx == -1:
        return True
    return ver_match.start() <= pii_idx
