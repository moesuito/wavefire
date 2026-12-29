"""What a model does over and over: a passage in its thinking, or a tool call across the turns of a conversation."""
from __future__ import annotations

import json
from collections import deque

SPAN = 64               # a token repeats when the SPAN tokens that end on it were written before,
TIMES = 2               # at least this many times: quoting a passage once is no loop
RECENT = 1024           # and a loop is this share of the last RECENT tokens repeating
SHARE = 0.9
HISTORY = 16384         # how far back a passage is looked for
_MOD = (1 << 61) - 1
_BASE = 1_000_003
_DROP = pow(_BASE, SPAN, _MOD)


class PassageWatch:
    """Reads the thinking's tokens one by one, in constant time and memory. A span counts only when it repeats word for
    word, so rows that differ in one number, as in a table or a list of records, do not add up to a loop."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._last: deque[int] = deque()            # the last SPAN tokens
        self._hash = 0                              # their rolling hash
        self._spans: deque[int] = deque()           # the hash of every span in the history
        self._seen: dict[int, int] = {}             # how often each stands in it
        self._repeats: deque[bool] = deque()        # of the last RECENT tokens
        self._count = 0

    def push(self, token: int) -> bool:
        """Takes the next token; True while the thinking is a loop."""
        token = int(token) + 1
        self._last.append(token)
        self._hash = (self._hash * _BASE + token) % _MOD
        if len(self._last) > SPAN:
            self._hash = (self._hash - self._last.popleft() * _DROP) % _MOD
        repeats = False
        if len(self._last) == SPAN:
            seen = self._seen.get(self._hash, 0)
            repeats = seen >= TIMES
            self._seen[self._hash] = seen + 1
            self._spans.append(self._hash)
            if len(self._spans) > HISTORY:
                old = self._spans.popleft()
                left = self._seen[old] - 1
                if left:
                    self._seen[old] = left
                else:
                    del self._seen[old]
        self._repeats.append(repeats)
        self._count += repeats
        if len(self._repeats) > RECENT:
            self._count -= self._repeats.popleft()
        return self._count >= SHARE * RECENT


def repeated_call(messages: list[dict]) -> tuple[str, int]:
    """The tool the conversation ends on and how many turns in a row made the same calls and got the same results:
    ("", 0) where the last turn called nothing. Reads only the end that repeats."""
    first, name, times = None, "", 0
    results: list[str] = []
    for m in reversed(messages):
        role = m.get("role")
        if role == "tool":
            results.append(json.dumps(m.get("content"), sort_keys=True, default=str))
            continue
        calls = m.get("tool_calls") if role == "assistant" else None
        if not calls or not results:
            break
        functions = [c.get("function") or c for c in calls]
        turn = (json.dumps([[f.get("name"), f.get("arguments")] for f in functions], sort_keys=True, default=str), results)
        if first is None:
            first, name = turn, str(functions[0].get("name"))
        elif turn != first:
            break
        times += 1
        results = []
    return name, times
