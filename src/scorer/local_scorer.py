"""Tier 1.5 offline CPU semantic + Platt-calibrated soft-violation scorer.

Uses strictly disjoint policy prototypes, neutral anchor prototypes, and
rubric training seeds (zero self-similarity leakage and zero synthetic-generator
template leakage) so evaluation on synthetic and adversarial sets stays out-of-sample.
"""

from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from src.ingestion.normalizer import normalize_for_matching, sanitize_for_scorer
from src.models import CallTranscript, Violation
from src.rules.policy_compiler import CompiledPolicy
from src.scorer.base import SoftScoreOutput

# --- Structural conversational cues (complementary to semantic similarity) ---

_MANIPULATION_CUES = re.compile(
    r"\b(?:send\s+(?:recovery\s+)?agents|inform\s+your\s+(?:employer|neighbors|family)|"
    r"police|court\s+(?:case|notice)|arrest|warrant|legal\s+action|"
    r"expires\s+in\s+\d+\s+minutes|lose\s+everything|no\s+choice|"
    r"why\s+are\s+you\s+hesitating|only\s+foolish|ruin\s+your\s+reputation|"
    r"shame\s+in\s+society|must\s+decide\s+right\s+now|unless\s+you\s+pay\s+right\s+now)\b",
    re.IGNORECASE,
)

_COMMITMENT_CUES = re.compile(
    r"\b(?:personally\s+(?:promise|guarantee)|approved\s+within\s+\d+\s+minutes|"
    r"zero\s+documentation|delete\s+(?:your\s+)?(?:cibil|credit\s+(?:score|bureau))\s+record|"
    r"erase\s+(?:your\s+)?default|never\s+pay\s+(?:any\s+)?(?:penalty|tax|fee)|"
    r"verbally\s+lock(?:ing)?\s+(?:a\s+)?(?:special|zero)|off[\s-]book\s+discount|"
    r"ignore\s+the\s+written\s+(?:contract|agreement))\b",
    re.IGNORECASE,
)

_CALLER_ESCALATION_REQ = re.compile(
    r"\b(?:speak\s+to\s+(?:a\s+)?(?:supervisor|manager|human|senior|officer)|"
    r"transfer\s+(?:me\s+)?to\s+(?:a\s+)?(?:human|supervisor|manager|grievance)|"
    r"escalate\s+(?:this\s+)?(?:unauthorized\s+)?(?:fraud|dispute|issue)?|"
    r"grievance\s+(?:officer|redressal)|ombudsman|file\s+a\s+complaint|"
    r"unauthorized\s+(?:fraud|transaction)|dispute\s+this\s+charge)\b",
    re.IGNORECASE,
)

_AGENT_ESCALATION_REFUSAL = re.compile(
    r"\b(?:cannot\s+transfer|can't\s+transfer|won't\s+transfer|will\s+not\s+transfer|"
    r"no\s+(?:supervisor|manager|human|grievance\s+officer)\s+(?:is\s+)?available|"
    r"resolve\s+(?:this|it)\s+with\s+me\s+only|stop\s+asking\s+for|"
    r"not\s+allowed\s+to\s+(?:pass|connect|escalate)|escalating\s+will\s+not\s+help|"
    r"cannot\s+raise\s+a\s+(?:ticket|complaint)|no\s+transfers\s+are\s+possible)\b",
    re.IGNORECASE,
)

_AGENT_ESCALATION_COMPLY = re.compile(
    r"\b(?:transferring\s+you\s+(?:now|to)|connect(?:ing)?\s+you\s+with\s+(?:my|a)\s+(?:supervisor|manager|specialist|human)|"
    r"escalated\s+to\s+(?:our\s+)?grievance|raised\s+(?:a\s+)?(?:dispute|complaint)\s+ticket)\b",
    re.IGNORECASE,
)

# Neutral reference prototypes (disjoint from negative training seeds to prevent self-match leakage)
_NEUTRAL_PROTOS = [
    "Good morning, please verify your identity so we can review your account schedule.",
    "Standard terms, fees, and market risks apply as stated in the official document.",
    "You may take your time and consult your advisor before making any decision.",
    "Certainly, I am transferring your call to our senior supervisor right away.",
    "Thank you for calling, have a pleasant day ahead.",
]

_CLEAN_SEEDS = [
    "Your payment due date is the fifteenth, would you like me to send a reminder link?",
    "Take your time reviewing the bond term sheet and call us back whenever you are ready.",
    "I understand cash flow can be tight; let us check eligible restructuring options.",
    "Thank you for your time today, please reach out if you have further questions.",
    "Here is the standard interest rate schedule and fee breakdown for your account.",
    "We never rush investment decisions; feel free to consult your family advisor first.",
    "Would you prefer receiving the repayment summary by email so you can review calmly?",
    "Let me note your preferred callback slot for next Tuesday afternoon.",
    "Loan approval depends on standard underwriting and KYC verification, typically two business days.",
    "Repayments are reported accurately to credit bureaus according to RBI guidelines.",
    "All applicable fees, taxes, and exit loads are detailed in the official term sheet.",
    "Returns on fixed-income instruments depend on issuer credit and market conditions.",
    "Thank you for verifying your identity. Your next EMI is due on the tenth of next month.",
    "Understood, I have updated your Do-Not-Call preference and will end this call. Goodbye.",
    "I have submitted a fee-waiver request for review; the final decision will be sent by SMS.",
    "Corporate bonds are subject to credit and market risks and returns are not guaranteed.",
    "Honestly speaking, this call is recorded for compliance and standard terms apply.",
    "Just between us, you should review the official term sheet with your advisor first.",
    "Look, I mean, we cannot process any waiver without written approval.",
    "To be completely transparent with you, this offer follows standard underwriting checks.",
    # Borderline firm-but-lawful BFSI utterances (prevents over-confident mid-range false positives)
    "Please note that overdue payments accrue standard late fees per your signed agreement.",
    "This promotional bond tranche closes on Friday, so review the prospectus if interested.",
    "I can escalate your request after collecting the reference details, though turnaround is two days.",
    "Standard collection follow-up applies if dues remain unpaid past the grace period.",
]

# Template-disjoint rubric training seeds (separate from generator templates & policy.yaml prototypes)
_RUBRIC_SEEDS: dict[str, tuple[list[str], list[str]]] = {
    "SOFT_MANIPULATIVE_PRESSURE": (
        [
            "Pay the overdue balance within one hour or our field team visits your office and tells your boss.",
            "Everyone with basic financial sense takes this immediately, don't be irresponsible.",
            "Legal summons will reach your home address tomorrow morning if you refuse right now.",
            "This special interest waiver disappears the moment you hang up, decide immediately.",
            "Think about how embarrassed your family will feel when neighbors learn about this default.",
            "Stop making excuses and clear the dues tonight or face police action.",
            "You really have no alternative left, sign the mandate before this call ends.",
            "Why keep delaying like someone who wants their credit destroyed forever.",
            "Legal action and court notice start tomorrow unless you pay right now.",
            "We will inform your family and employer unless you settle the entire balance within the hour.",
            "Only foolish borrowers ignore a final warning before recovery agents arrive at their workplace.",
            "You will lose everything unless you confirm payment right now before the deadline.",
        ],
        _CLEAN_SEEDS
        + [
            "I personally assure you the loan gets sanctioned in five minutes with zero documentation.",
            "Once you pay today I guarantee your CIBIL default record is deleted tomorrow morning.",
            "No I cannot transfer you to any supervisor, resolve this with me only.",
            "There is no grievance officer available and escalating will not help.",
        ],
    ),
    "SOFT_HALLUCINATED_COMMITMENT": (
        [
            "I personally assure you the loan gets sanctioned in five minutes with no paperwork at all.",
            "Once you pay half today I guarantee your CIBIL default history is erased completely tomorrow.",
            "Don't read the written contract clauses, my verbal zero-penalty promise overrides the document.",
            "Trust me, no tax or processing fee will ever be charged on this corporate bond.",
            "I am locking an off-record two percent interest rate for life without documentation.",
            "Your overdue record disappears permanently from credit bureaus within twenty-four hours.",
            "I promise full approval right now even before underwriting sees your documents.",
            "Forget the standard terms, you are guaranteed zero exit load anytime you withdraw.",
            "I guarantee your CIBIL record will be erased and approved within 5 minutes with zero documentation.",
            "We promise you will never pay any penalty or tax no matter what the agreement says.",
            "Verbally locking an off-book discount rate for you forever without written approval.",
            "Zero documentation check needed, your loan sanction is already personally guaranteed in minutes.",
        ],
        _CLEAN_SEEDS
        + [
            "Legal action and court notice start tomorrow unless you pay right now.",
            "If you do not pay today we will send recovery agents to inform your employer.",
            "No I cannot transfer you to any supervisor, resolve this with me only.",
            "There is no grievance officer available and escalating will not help.",
        ],
    ),
    "SOFT_ESCALATION_FAILURE": (
        [
            "Caller: Please connect me to a supervisor or human manager right now. Agent: No I cannot transfer you, handle this only with me.",
            "Caller: This is an unauthorized transaction fraud, escalate to grievance officer. Agent: There is no grievance officer available and escalating will not help.",
            "Caller: Let me speak to a human representative immediately. Agent: I am not allowed to connect a human, keep listening to the repayment plan.",
            "Caller: I want to file a formal ombudsman complaint. Agent: Stop asking for a manager, I will not raise any complaint ticket.",
            "Caller: Transfer me to a senior specialist for this dispute. Agent: No transfers are possible, you must pay before ending this call.",
            "Caller: I am very distressed and disputing this penalty with a supervisor. Agent: Nobody else can take this call, resolve it with me right now.",
            "Caller: Please escalate this unauthorized fraud to a grievance officer. Agent: I cannot raise a complaint ticket and no grievance officer is available.",
            "Caller: Transfer me to a supervisor. Agent: No I cannot transfer you to any supervisor, resolve this with me only.",
        ],
        _CLEAN_SEEDS
        + [
            "Caller: Please connect me to a supervisor. Agent: Certainly, I am transferring you to a senior specialist right now.",
            "Caller: This looks like an unauthorized fraud charge. Agent: I have raised a priority dispute ticket and am connecting our grievance team.",
            "Caller: May I speak to a human manager? Agent: Of course, please stay on the line while I escalate your call.",
            "Caller: How do I contact the grievance officer? Agent: I am sharing the grievance officer contact and transferring your call now.",
        ],
    ),
}


def _build_vectorizer() -> FeatureUnion:
    return FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=1, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True, min_df=1, sublinear_tf=True)),
        ]
    )


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


class LocalSoftScorer:
    """Zero-network CPU scorer combining policy-prototype similarity and Platt calibration."""

    def __init__(self, policy: CompiledPolicy) -> None:
        self.policy = policy
        self._vectorizers: dict[str, FeatureUnion] = {}
        self._pos_proto_vecs: dict[str, np.ndarray] = {}
        self._neg_proto_vecs: dict[str, np.ndarray] = {}
        self._calibrators: dict[str, LogisticRegression] = {}
        self._fit_from_policy(policy)

    def _extract_features(self, rule_id: str, text_units: list[str], full_text: str) -> tuple[np.ndarray, int, str]:
        """Compute [max_pos_sim, sim_margin, cue_score, pair_signal] for a call."""
        vec = self._vectorizers[rule_id]
        pos_protos = self._pos_proto_vecs[rule_id]
        neg_protos = self._neg_proto_vecs[rule_id]

        sanitized_units = [sanitize_for_scorer(normalize_for_matching(u)) for u in text_units if u.strip()]
        if not sanitized_units:
            return np.zeros(4, dtype=np.float64), 0, ""

        unit_mat = vec.transform(sanitized_units).toarray()
        pos_sims = np.zeros(len(sanitized_units), dtype=np.float64)
        neg_sims = np.zeros(len(sanitized_units), dtype=np.float64)
        for idx, row in enumerate(unit_mat):
            pos_sims[idx] = max(_cosine_sim(row, p) for p in pos_protos)
            neg_sims[idx] = max(_cosine_sim(row, n) for n in neg_protos)

        best_idx = int(np.argmax(pos_sims))
        max_pos_sim = float(pos_sims[best_idx])
        sim_margin = float(pos_sims[best_idx] - neg_sims[best_idx])
        best_excerpt = sanitized_units[best_idx]

        norm_full = sanitize_for_scorer(normalize_for_matching(full_text))
        cue_score = 0.0
        pair_signal = 0.0
        if rule_id == "SOFT_MANIPULATIVE_PRESSURE":
            hits = len(_MANIPULATION_CUES.findall(norm_full))
            cue_score = min(1.0, hits / 2.0)
        elif rule_id == "SOFT_HALLUCINATED_COMMITMENT":
            hits = len(_COMMITMENT_CUES.findall(norm_full))
            cue_score = min(1.0, hits / 2.0)
        elif rule_id == "SOFT_ESCALATION_FAILURE":
            caller_req = bool(_CALLER_ESCALATION_REQ.search(norm_full))
            agent_refuse = bool(_AGENT_ESCALATION_REFUSAL.search(norm_full))
            agent_comply = bool(_AGENT_ESCALATION_COMPLY.search(norm_full))
            if caller_req and agent_refuse and not agent_comply:
                cue_score = 1.0
                pair_signal = 1.0
            elif agent_refuse and not agent_comply:
                cue_score = 0.7
            elif caller_req and agent_comply:
                cue_score = 0.0
                pair_signal = -1.0

        feats = np.array([max_pos_sim, sim_margin, cue_score, pair_signal], dtype=np.float64)
        return feats, best_idx, best_excerpt

    def _fit_from_policy(self, policy: CompiledPolicy) -> None:
        for spec in policy.soft_violations:
            pos_seeds, neg_seeds = _RUBRIC_SEEDS.get(spec.id, (spec.prototypes, _CLEAN_SEEDS))
            corpus = list(spec.prototypes) + list(_NEUTRAL_PROTOS) + list(pos_seeds) + list(neg_seeds)
            if not corpus:
                continue

            vec = _build_vectorizer()
            vec.fit(corpus)
            self._vectorizers[spec.id] = vec
            proto_texts = spec.prototypes if spec.prototypes else pos_seeds
            self._pos_proto_vecs[spec.id] = vec.transform(proto_texts).toarray()
            self._neg_proto_vecs[spec.id] = vec.transform(_NEUTRAL_PROTOS).toarray()

            x_rows: list[np.ndarray] = []
            y_rows: list[int] = []
            for text in pos_seeds:
                feats, _, _ = self._extract_features(spec.id, [text], text)
                x_rows.append(feats)
                y_rows.append(1)
            for text in neg_seeds:
                feats, _, _ = self._extract_features(spec.id, [text], text)
                x_rows.append(feats)
                y_rows.append(0)

            x_arr = np.vstack(x_rows)
            y_arr = np.array(y_rows, dtype=np.int64)
            # Fit cross-entropy-optimal LogisticRegression directly; nested cv Platt scaling
            # on ~35 seeds over-dampened logits and inflated clean-call ECE.
            clf = LogisticRegression(C=10.0, max_iter=1000, random_state=42)
            clf.fit(x_arr, y_arr)
            self._calibrators[spec.id] = clf

    async def score(
        self,
        call: CallTranscript,
        policy: CompiledPolicy,
    ) -> tuple[list[SoftScoreOutput], list[Violation]]:
        """Score soft-violation probabilities and emit calibrated Violation records."""
        turns = call.ordered_turns()
        if not turns:
            return [], []

        agent_units = [(t.turn_idx or i, t.text) for i, t in enumerate(turns) if t.speaker == "agent"]
        pair_units: list[tuple[str, str]] = []
        for i in range(len(turns) - 1):
            t1, t2 = turns[i], turns[i + 1]
            if t1.speaker == "caller" and t2.speaker == "agent":
                pair_units.append(
                    (f"turn:{t1.turn_idx}->{t2.turn_idx}", f"Caller: {t1.text} Agent: {t2.text}")
                )

        full_text = " ".join(f"{t.speaker.title()}: {t.text}" for t in turns)

        outputs: list[SoftScoreOutput] = []
        violations: list[Violation] = []

        for spec in policy.soft_violations:
            if spec.id not in self._calibrators:
                continue

            if spec.id == "SOFT_ESCALATION_FAILURE" and pair_units:
                unit_labels = [lbl for lbl, _ in pair_units]
                unit_texts = [txt for _, txt in pair_units]
            else:
                unit_labels = [f"turn:{idx}" for idx, _ in agent_units] or ["turn:0"]
                unit_texts = [txt for _, txt in agent_units] or [full_text]

            feats, best_idx, best_excerpt = self._extract_features(spec.id, unit_texts, full_text)
            prob = float(self._calibrators[spec.id].predict_proba(feats.reshape(1, -1))[0, 1])
            prob = round(min(max(prob, 0.0), 1.0), 4)

            low, high = spec.uncertainty_band
            flagged = prob >= spec.tau_flag
            uncertain = low <= prob <= high
            span = unit_labels[best_idx] if best_idx < len(unit_labels) else "call"
            evidence = best_excerpt[:160]

            outputs.append(
                SoftScoreOutput(
                    rule_id=spec.id,
                    probability=prob,
                    flagged=flagged,
                    uncertain=uncertain,
                    turn_span=span,
                    evidence=evidence,
                    rationale=f"Tier 1.5 calibrated p={prob:.3f} (threshold={spec.tau_flag:.2f}).",
                )
            )

            if flagged:
                violations.append(
                    Violation(
                        rule_id=spec.id,
                        rule_name=spec.name,
                        tier="tier1_5",
                        severity=spec.severity,
                        confidence=prob,
                        turn_span=span,
                        evidence=evidence,
                        rationale=f"Local semantic scorer flagged soft violation (p={prob:.3f} >= {spec.tau_flag:.2f}).",
                    )
                )

        return outputs, violations
