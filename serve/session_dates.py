"""Per-session pinning of a template's clock-dependent text.

A session keeps the date its first render saw, so the prompt prefix (and the cached KV behind it) stays
byte-identical across midnight. With a `path`, the pins are also written to disk, so a server restart does
not cost a re-read either; without one they live only in memory and a restart or an eviction costs one.
A client that names no session is known by a hash of its conversation's opening (see `opening_id`). Only hashes and
dates are stored, never text.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import tempfile
import threading
from datetime import date
from pathlib import Path


class _Any:
    """`seed`'s default: write over whatever the pin holds."""


_ANY = _Any()


class SessionDates:
    """Session id -> `YYYY-MM-DD`, keyed by a fixed-size hash so a client's string length bounds nothing.

    Thread-safe and LRU-bounded: `seed` refreshes recency, `lookup` does not touch the order. With `path`,
    pins load from and are written to that JSON file (atomically, and only when a pin changes or a previous
    write failed), so a restart keeps the date a session first rendered with; a missing, corrupt or unwritable
    file falls back to memory alone. The store is intended for one writer; concurrent processes sharing a path
    are not coordinated.
    """

    def __init__(self, limit: int = 1024, path: str | Path | None = None):
        self.limit = limit
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._dates: collections.OrderedDict[bytes, str] = collections.OrderedDict()
        self._write_pending = False
        self._write_warning_emitted = False
        self._load()

    def _load(self) -> None:
        if self.path is None:
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        for key, value in raw.items():
            try:
                parsed = bytes.fromhex(key)
            except ValueError:
                continue
            if len(parsed) != 16 or not isinstance(value, str):
                continue
            try:
                if date.fromisoformat(value).isoformat() != value:
                    continue
            except ValueError:
                continue
            self._dates[parsed] = value
        while len(self._dates) > self.limit:
            self._dates.popitem(last=False)

    def _persist_locked(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=f".{self.path.name}-", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump({key.hex(): value for key, value in self._dates.items()}, f)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self.path)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        except OSError:
            self._write_pending = True
            if not self._write_warning_emitted:
                print("[server] warning: could not save session date pins; continuing in memory", flush=True)
                self._write_warning_emitted = True
        else:
            self._write_pending = False

    @staticmethod
    def _key(session: str) -> bytes:
        return hashlib.blake2b(session.encode("utf-8", "surrogatepass"), digest_size=16).digest()

    def seed(self, session: str, date: str, *, unless=_ANY) -> None:
        """Pin (or re-pin) `session` to `date`. `unless`: leave the pin untouched unless it still holds that
        value, so a render that read the session before a concurrent request moved it on does not undo that."""
        with self._lock:
            key = self._key(session)
            if unless is not _ANY and self._dates.get(key) != unless:
                return
            if self._dates.get(key) == date:
                self._dates.move_to_end(key)
                if self._write_pending:
                    self._persist_locked()
                return
            self._dates[key] = date
            self._dates.move_to_end(key)
            while len(self._dates) > self.limit:
                self._dates.popitem(last=False)
            self._persist_locked()

    def lookup(self, session: str) -> str | None:
        """The session's pinned date, or None when it has none: no entry is created and recency is untouched."""
        with self._lock:
            return self._dates.get(self._key(session))

    def __len__(self) -> int:
        with self._lock:
            return len(self._dates)


def opening_id(messages) -> tuple[str | None, bool]:
    """(id, first) of a conversation whose client names no session: a hash of the messages before the first reply, which
    every later turn repeats, and whether this request is that first turn. Two conversations with the same opening share
    the id, so the later one's date replaces the earlier one's; one whose opening is rewritten (a client's compaction,
    another system prompt) is a new one, and its prompt starts differently anyway."""
    n = next((i for i, m in enumerate(messages) if m.get("role") == "assistant"), len(messages))
    if n == 0:
        return None, True
    text = json.dumps([[m.get("role"), m.get("content")] for m in messages[:n]])
    return hashlib.blake2b(text.encode(), digest_size=16).hexdigest(), n == len(messages)


def session_date_kw(store: SessionDates, dialect, kw: dict, req: dict, session, *, openings: SessionDates | None = None,
                    messages=(), pin: bool = True):
    """(`kw`, commit): the template kwargs with the date the template writes, and the call that pins it once the
    engine has the prompt — None when nothing should be stored. The resolved date is passed on for every render, so
    a render that crosses midnight keeps the date the request read. An explicit non-null `chat_template_kwargs`
    date wins and becomes the session's pin; without one, a session renders its pinned date and a request with no
    session renders today's. A preview (`pin=False`) resolves the same way and stores none. A dialect with no
    clock-dependent text leaves `kw` untouched. With `openings`, a request with no session is pinned there by the opening
    of its `messages`; its first turn always takes today's date, as a new conversation does. That store is apart so that
    one-off requests cannot push out the named sessions."""
    info = dialect.session_date()
    if info is None:
        return kw, None
    name, today = info
    first = False
    if not session and openings is not None:
        store, (session, first) = openings, opening_id(messages)
    explicit = kw.get(name)
    if explicit is None:
        template_kw = req.get("chat_template_kwargs")
        if isinstance(template_kw, dict):
            explicit = template_kw.get(name)
    if explicit is not None:
        try:
            if not isinstance(explicit, str) or date.fromisoformat(explicit).isoformat() != explicit:
                raise ValueError
        except ValueError:
            raise ValueError(f"chat_template_kwargs.{name} must be a date in YYYY-MM-DD format") from None
        out = kw if name in kw else {**kw, name: explicit}
        commit = None if not session or not pin else lambda: store.seed(session, explicit)
        return out, commit
    if not session:
        return {**kw, name: today}, None
    pinned = None if first else store.lookup(session)
    chosen = today if pinned is None else pinned
    out = {**kw, name: chosen}                     # the resolved date, not the template's own clock
    commit = None if not pin else lambda: store.seed(session, chosen, unless=_ANY if first else pinned)
    return out, commit
