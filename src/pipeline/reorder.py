"""Per-call turn reorder buffer handling out-of-order streaming turn arrival."""

from __future__ import annotations

from collections import defaultdict

from src.models import Turn


class TurnReorderBuffer:
    """Buffers out-of-order turns per call_id and maintains monotonic turn_idx sequencing."""

    def __init__(self) -> None:
        self._buffers: dict[str, dict[int, Turn]] = defaultdict(dict)
        self._next_expected: dict[str, int] = defaultdict(int)
        self._arrival_counter: dict[str, int] = defaultdict(int)

    def push(self, call_id: str, turn: Turn) -> tuple[int, list[Turn]]:
        """Insert a turn and return (assigned_idx, newly_contiguous_turns_in_order)."""
        if turn.turn_idx is not None:
            seq = turn.turn_idx
        else:
            seq = self._arrival_counter[call_id]
        self._arrival_counter[call_id] = max(self._arrival_counter[call_id] + 1, seq + 1)

        normalized = turn.model_copy(update={"turn_idx": seq})
        buf = self._buffers[call_id]
        buf[seq] = normalized

        ready: list[Turn] = []
        nxt = self._next_expected[call_id]
        while nxt in buf:
            ready.append(buf.pop(nxt))
            nxt += 1
        self._next_expected[call_id] = nxt
        return seq, ready

    def flush(self, call_id: str) -> list[Turn]:
        """Flush any remaining buffered turns sorted by turn_idx when a call completes."""
        buf = self._buffers.pop(call_id, {})
        self._next_expected.pop(call_id, None)
        self._arrival_counter.pop(call_id, None)
        return [buf[idx] for idx in sorted(buf.keys())]

    def pending_count(self, call_id: str) -> int:
        return len(self._buffers.get(call_id, {}))
