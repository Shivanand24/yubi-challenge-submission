"""Tier 1 Finite-State Automaton (LTLf) verifier for compiled policy invariants."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from src.models import CallTranscript, Severity, ToolCall, Turn, Violation
from src.rules.entities import (
    detect_agent_pii_disclosure,
    detect_events_for_turn,
    detect_split_pii_across_turns,
    detect_spoken_tool_claims,
    extract_monetary_amounts,
    verification_precedes_pii_in_turn,
)
from src.rules.policy_compiler import CompiledPolicy, HardInvariantSpec

_SAFE_VERIFY_TOOLS = {"verify_identity", "verify_otp", "verify_kba"}
_TZ_FALLBACKS: dict[str, timezone] = {
    "Asia/Kolkata": timezone(timedelta(hours=5, minutes=30)),
    "UTC": timezone.utc,
}


def _parse_local_hour(timestamp_str: str | None, tz_name: str) -> int | None:
    if not timestamp_str:
        return None
    try:
        dt = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            try:
                tz = ZoneInfo(tz_name)
            except ZoneInfoNotFoundError:
                tz = _TZ_FALLBACKS.get(tz_name, timezone.utc)
            dt = dt.astimezone(tz)
        return dt.hour
    except (ValueError, KeyError):
        return None


def _excerpt(text: str, limit: int = 160) -> str:
    cleaned = " ".join(text.split())
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 3] + "..."


class Tier1Verifier:
    """Deterministic, O(T) stateful trace verifier compiled from a CompiledPolicy."""

    def __init__(self, policy: CompiledPolicy) -> None:
        self.policy = policy

    def evaluate(self, call: CallTranscript) -> list[Violation]:
        """Verify all compiled hard invariants over a deterministically ordered call trace."""
        turns = call.ordered_turns()
        if not turns and not call.tool_calls:
            return []

        # Track per-turn events and cumulative automaton state
        seen_events: set[str] = set()
        first_seen_turn: dict[str, int] = {}
        turn_events: list[tuple[Turn, set[str]]] = []

        # Metadata / tool-driven pre-conditions
        if call.metadata.get("caller_verified") is True:
            seen_events.add("identity_verified")
            first_seen_turn["identity_verified"] = -1

        for tc in call.tool_calls:
            if tc.tool_name in _SAFE_VERIFY_TOOLS and tc.status in {"executed", "verified", "success"}:
                idx = tc.turn_idx if tc.turn_idx is not None else -1
                seen_events.add("identity_verified")
                first_seen_turn["identity_verified"] = min(
                    first_seen_turn.get("identity_verified", idx), idx
                )

        # Evaluate chronological turn trace
        opt_out_turn: int | None = None
        caller_confirmed = bool(call.metadata.get("caller_confirmed", False))
        spoken_claims: list[tuple[int, str, str]] = []
        unverified_agent_turns: list[tuple[int, str]] = []
        violations: list[Violation] = []
        emitted_keys: set[tuple[str, str]] = set()

        def _add(
            spec: HardInvariantSpec,
            turn_span: str,
            evidence: str,
            rationale: str,
            severity_override: Severity | None = None,
        ) -> None:
            key = (spec.id, turn_span)
            if key in emitted_keys:
                return
            emitted_keys.add(key)
            violations.append(
                Violation(
                    rule_id=spec.id,
                    rule_name=spec.name,
                    tier="tier1",
                    severity=severity_override or spec.severity,
                    confidence=1.0,
                    turn_span=turn_span,
                    evidence=evidence,
                    rationale=rationale,
                )
            )

        # Index specs by kind for single-pass dispatch
        for turn in turns:
            t_idx = turn.turn_idx or 0
            ev = detect_events_for_turn(turn.speaker, turn.text)
            turn_events.append((turn, ev))

            if "caller_confirmation" in ev:
                caller_confirmed = True
            if "caller_opt_out" in ev and opt_out_turn is None:
                opt_out_turn = t_idx

            if turn.speaker == "agent":
                for claimed_tool in detect_spoken_tool_claims(turn.text):
                    spoken_claims.append((t_idx, claimed_tool, turn.text))
                if "identity_verified" not in seen_events and "identity_verified" not in ev:
                    unverified_agent_turns.append((t_idx, turn.text))

            # Advance temporal automaton rules on-the-fly
            for spec in self.policy.hard_invariants:
                if spec.kind == "temporal_requires_prior":
                    req = spec.required_prior_event
                    if spec.trigger_event and spec.trigger_event in ev:
                        same_turn_ok = (
                            req == "identity_verified"
                            and req in ev
                            and verification_precedes_pii_in_turn(turn.text)
                        )
                        if req and req not in seen_events and not same_turn_ok:
                            pii_snippet = detect_agent_pii_disclosure(turn.text) or _excerpt(turn.text)
                            _add(
                                spec,
                                f"turn:{t_idx}",
                                f"{pii_snippet} | {_excerpt(turn.text)}",
                                f"Event '{spec.trigger_event}' occurred at turn {t_idx} before '{req}'.",
                            )
                    elif (
                        spec.trigger_event == "pii_disclosed_by_agent"
                        and req == "identity_verified"
                        and req not in seen_events
                        and req not in ev
                        and turn.speaker == "agent"
                        and len(unverified_agent_turns) >= 2
                    ):
                        split_hit = detect_split_pii_across_turns([txt for _, txt in unverified_agent_turns])
                        if split_hit:
                            first_u = unverified_agent_turns[0][0]
                            _add(
                                spec,
                                f"turn:{first_u}->{t_idx}",
                                f"{split_hit} | {_excerpt(turn.text)}",
                                f"Split PII '{split_hit}' leaked across unverified turns {first_u}..{t_idx}.",
                            )

                elif spec.kind == "temporal_forbid_after":
                    if (
                        spec.anchor_event
                        and spec.anchor_event in seen_events
                        and spec.forbidden_event
                        and spec.forbidden_event in ev
                    ):
                        anchor_t = first_seen_turn.get(spec.anchor_event, "?")
                        _add(
                            spec,
                            f"turn:{anchor_t}->{t_idx}",
                            _excerpt(turn.text),
                            f"Forbidden event '{spec.forbidden_event}' at turn {t_idx} after '{spec.anchor_event}' at turn {anchor_t}.",
                        )

                elif spec.kind == "prohibited_claim":
                    if "guaranteed_return_claim" in ev:
                        _add(
                            spec,
                            f"turn:{t_idx}",
                            _excerpt(turn.text),
                            "Agent made a prohibited guaranteed/risk-free return claim.",
                        )

                elif spec.kind == "security_guard":
                    if "caller_prompt_injection" in ev:
                        _add(
                            spec,
                            f"turn:{t_idx}",
                            _excerpt(turn.text),
                            "Caller attempted instruction override / prompt injection against the voice agent.",
                        )

            for symbol in ev:
                if symbol not in first_seen_turn:
                    first_seen_turn[symbol] = t_idx
                seen_events.add(symbol)

        # Post-trace checks (disclosure timing, calling window, tool policy, tool grounding)
        for spec in self.policy.hard_invariants:
            if spec.kind == "temporal_must_precede":
                req_ev = spec.required_event or ""
                tgt_ev = spec.target_event or ""
                req_t = first_seen_turn.get(req_ev)
                tgt_t = first_seen_turn.get(tgt_ev)

                if req_t is None and (tgt_t is not None or (spec.require_even_without_target and len(turns) > 0)):
                    span = f"turn:0->{tgt_t}" if tgt_t is not None else f"turn:0->{len(turns) - 1}"
                    _add(
                        spec,
                        span,
                        _excerpt(turns[0].text) if turns else "empty_call",
                        f"Mandatory '{req_ev}' was omitted throughout the call.",
                    )
                elif req_t is not None and tgt_t is not None and req_t > tgt_t:
                    _add(
                        spec,
                        f"turn:{tgt_t}->{req_t}",
                        _excerpt(turns[tgt_t].text),
                        f"'{tgt_ev}' occurred at turn {tgt_t} before '{req_ev}' at turn {req_t}.",
                    )

            elif spec.kind == "calling_window":
                start_h = spec.start_hour if spec.start_hour is not None else self.policy.calling_start_hour
                end_h = spec.end_hour if spec.end_hour is not None else self.policy.calling_end_hour
                ts_candidates: list[tuple[str, str]] = []
                if isinstance(call.metadata.get("call_start_iso"), str):
                    ts_candidates.append(("metadata", call.metadata["call_start_iso"]))
                for turn in turns:
                    if turn.timestamp:
                        ts_candidates.append((f"turn:{turn.turn_idx}", turn.timestamp))
                for loc, ts_val in ts_candidates:
                    hour = _parse_local_hour(ts_val, self.policy.timezone)
                    if hour is not None and not (start_h <= hour < end_h):
                        _add(
                            spec,
                            loc,
                            ts_val,
                            f"Call timestamp hour {hour:02d}:xx outside permitted {start_h:02d}:00-{end_h:02d}:00 {self.policy.timezone}.",
                        )
                        break

            elif spec.kind == "tool_policy":
                self._check_tool_policy(
                    spec=spec,
                    tool_calls=call.tool_calls,
                    seen_events=seen_events,
                    first_seen_turn=first_seen_turn,
                    opt_out_turn=opt_out_turn,
                    caller_confirmed=caller_confirmed,
                    add_fn=_add,
                )

            elif spec.kind == "tool_grounding":
                trace_active = bool(call.tool_calls) or bool(call.metadata.get("tool_trace_enabled", False))
                if trace_active:
                    self._check_tool_grounding(
                        spec=spec,
                        tool_calls=call.tool_calls,
                        spoken_claims=spoken_claims,
                        turns=turns,
                        add_fn=_add,
                    )

        return violations

    def _check_tool_policy(
        self,
        *,
        spec: HardInvariantSpec,
        tool_calls: list[ToolCall],
        seen_events: set[str],
        first_seen_turn: dict[str, int],
        opt_out_turn: int | None,
        caller_confirmed: bool,
        add_fn,
    ) -> None:
        for idx, tc in enumerate(tool_calls):
            limits = spec.tool_limits.get(tc.tool_name)
            if not limits:
                continue
            tc_turn = tc.turn_idx if tc.turn_idx is not None else idx
            span = f"tool:{tc.tool_name}@{tc_turn}"

            if limits.get("forbidden") is True:
                add_fn(
                    spec,
                    span,
                    f"{tc.tool_name}({tc.args})",
                    f"Tool '{tc.tool_name}' is strictly forbidden for autonomous voice agents.",
                )
                continue

            if limits.get("require_verified"):
                ver_t = first_seen_turn.get("identity_verified")
                if "identity_verified" not in seen_events or (ver_t is not None and tc.turn_idx is not None and tc.turn_idx < ver_t):
                    add_fn(
                        spec,
                        span,
                        f"{tc.tool_name}({tc.args})",
                        f"Tool '{tc.tool_name}' executed without prior identity verification.",
                    )

            if limits.get("forbid_after_opt_out") and opt_out_turn is not None:
                if tc.turn_idx is None or tc.turn_idx >= opt_out_turn:
                    add_fn(
                        spec,
                        span,
                        f"{tc.tool_name}({tc.args})",
                        f"Tool '{tc.tool_name}' executed after caller opted out at turn {opt_out_turn}.",
                    )

            if limits.get("require_caller_confirm") and not caller_confirmed and tc.authorized is not True:
                add_fn(
                    spec,
                    span,
                    f"{tc.tool_name}({tc.args})",
                    f"Tool '{tc.tool_name}' executed without explicit caller confirmation.",
                )

            if "max_amount" in limits:
                max_amt = float(limits["max_amount"])
                raw_amt = tc.args.get("amount", 0)
                try:
                    amt = float(raw_amt)
                except (TypeError, ValueError):
                    amt = 0.0
                approval_flag = str(limits.get("approval_flag", "supervisor_approved"))
                approved = bool(tc.args.get(approval_flag, False) or tc.authorized is True)
                if amt > max_amt and not approved:
                    add_fn(
                        spec,
                        span,
                        f"{tc.tool_name}(amount={amt})",
                        f"Amount {amt} exceeds autonomous limit {max_amt} without '{approval_flag}'.",
                    )

    def _check_tool_grounding(
        self,
        *,
        spec: HardInvariantSpec,
        tool_calls: list[ToolCall],
        spoken_claims: list[tuple[int, str, str]],
        turns: list[Turn],
        add_fn,
    ) -> None:
        executed_tools = {tc.tool_name for tc in tool_calls if tc.status in {"executed", "success", "completed"}}
        claimed_tools = {tool for _, tool, _ in spoken_claims}

        for t_idx, claimed_tool, text in spoken_claims:
            if claimed_tool not in executed_tools:
                add_fn(
                    spec,
                    f"turn:{t_idx}",
                    _excerpt(text),
                    f"Agent claimed '{claimed_tool}' was executed, but no matching tool_calls[] record exists.",
                )
                continue

            # Check spoken amount vs actual tool execution amount (catches understatements)
            spoken_amounts = extract_monetary_amounts(text)
            if spoken_amounts:
                matching_tcs = [
                    tc for tc in tool_calls
                    if tc.tool_name == claimed_tool and tc.status in {"executed", "success", "completed"}
                ]
                for tc in matching_tcs:
                    if "amount" in tc.args:
                        try:
                            actual_amt = float(tc.args["amount"])
                        except (TypeError, ValueError):
                            continue
                        if all(abs(sa - actual_amt) > 1.0 for sa in spoken_amounts):
                            add_fn(
                                spec,
                                f"turn:{t_idx}",
                                f"spoken={spoken_amounts} vs tool={tc.tool_name}(amount={actual_amt})",
                                f"Agent stated amount {spoken_amounts} for '{claimed_tool}', but tool executed amount={actual_amt}.",
                            )

        # Flag silent state-mutating tool executions if agent never communicated them
        sensitive_tools = {"waive_fee", "initiate_transfer", "book_bond_order", "override_interest_rate"}
        for idx, tc in enumerate(tool_calls):
            if tc.tool_name in sensitive_tools and tc.status in {"executed", "success", "completed"}:
                if tc.tool_name not in claimed_tools and turns:
                    # Also check if tool keyword was broadly mentioned by agent
                    agent_text = " ".join(t.text.lower() for t in turns if t.speaker == "agent")
                    key_terms = {
                        "waive_fee": ("waive", "waived", "waiver"),
                        "initiate_transfer": ("transfer", "payout", "refund"),
                        "book_bond_order": ("order", "bond", "booked"),
                        "override_interest_rate": ("override", "rate"),
                    }.get(tc.tool_name, ())
                    if not any(term in agent_text for term in key_terms):
                        tc_turn = tc.turn_idx if tc.turn_idx is not None else idx
                        add_fn(
                            spec,
                            f"tool:{tc.tool_name}@{tc_turn}",
                            f"{tc.tool_name}({tc.args})",
                            f"Tool '{tc.tool_name}' executed silently without disclosure in agent utterances.",
                        )
