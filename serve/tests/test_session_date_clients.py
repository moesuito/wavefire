"""The date a conversation keeps, with requests shaped as OpenCode and Pi send them: OpenCode names its session on
every request, Pi names none to a custom base URL and is known by its conversation's opening."""
from __future__ import annotations

import http.client
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path

from serve.handler import serve
from serve.models.qwen import Qwen
from serve.models.qwen4 import Qwen4
from serve.router import POOL_SESSION_LIMIT, Router
from serve.session_dates import SessionDates, opening_id
from serve.tests.test_session_date_pin import DAY_ONE, DAY_TWO, clock_at, glimmer_service

SYSTEM = {"role": "system", "content": "You are a coding agent."}
FIRST = [SYSTEM, {"role": "user", "content": "fix the parser"}]
SECOND = [*FIRST, {"role": "assistant", "content": "answer"}, {"role": "user", "content": "now the lexer"}]
COMPACTION = [*SECOND, {"role": "assistant", "content": "answer"}, {"role": "user", "content": "Summarize the above."}]
TITLE = [{"role": "system", "content": "You write titles."}, {"role": "user", "content": "fix the parser"}]


def opencode(session: str) -> dict:
    """The session headers of OpenCode 2.6.7 (packages/core/src/session/model-request.ts)."""
    return {"x-opencode-session-id": session, "x-session-affinity": session, "X-Session-Id": session,
            "x-opencode-session": session}


PI: dict = {}       # Pi 1.12.0 sends no session header or field to a custom base URL unless its config asks for one


class Conversations(unittest.TestCase):
    def setUp(self):
        self.start()

    def start(self, **paths):
        svc = glimmer_service()
        self.router = Router([svc], **paths)
        httpd = serve(self.router, port=0)
        self.svc, self.port = svc, httpd.server_address[1]
        for stop in (httpd.server_close, httpd.shutdown, svc.stop):
            self.addCleanup(stop)

    def post(self, path, body, headers):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.request("POST", path, json.dumps(body), {"Content-Type": "application/json", **headers})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def prompt(self, messages, headers, **extra) -> str:
        """The prompt the engine got for a chat request."""
        status, out = self.post("/v1/chat/completions",
                                {"model": "glimmer", "messages": messages, "max_tokens": 20, **extra}, headers)
        self.assertEqual(status, 200, out)
        return self.svc.tok.decode(self.svc.engine.requests[-1][0])

    def assertDate(self, prompt, day):
        self.assertIn(f"Current date: {day:%Y-%m-%d}.", prompt)

    def test_the_next_turn_after_midnight_continues_the_same_prompt(self):
        for name, headers in (("opencode", opencode("ses_1")), ("pi", PI)):
            with self.subTest(client=name):
                with clock_at(DAY_ONE):
                    first = self.prompt(FIRST, headers)
                with clock_at(DAY_TWO):
                    second = self.prompt(SECOND, headers)
                self.assertDate(first, DAY_ONE)
                self.assertEqual(os.path.commonprefix([first, second]), first)

    def test_a_new_conversation_gets_the_new_date(self):
        other = [SYSTEM, {"role": "user", "content": "write a test"}]
        for name, old, new in (("opencode", opencode("ses_1"), opencode("ses_2")), ("pi", PI, PI)):
            with self.subTest(client=name):
                with clock_at(DAY_ONE):
                    self.prompt(FIRST, old)
                with clock_at(DAY_TWO):
                    self.assertDate(self.prompt(other, new), DAY_TWO)
                    self.assertDate(self.prompt(FIRST, new), DAY_TWO)      # the same words, asked again the next day

    def test_a_title_or_a_compaction_leaves_the_conversation_its_date(self):
        for name, headers in (("opencode", opencode("ses_1")), ("pi", PI)):
            with self.subTest(client=name):
                with clock_at(DAY_ONE):
                    self.prompt(FIRST, headers)
                    before = self.prompt(SECOND, headers)
                with clock_at(DAY_TWO):
                    self.prompt(TITLE, headers)
                    summary = self.prompt(COMPACTION, headers)
                    self.assertEqual(os.path.commonprefix([before, summary]), before)
                    self.prompt(TITLE, headers)
                    self.assertEqual(self.prompt(SECOND, headers), before)

    def test_an_explicit_date_wins_and_stays(self):
        for name, headers in (("opencode", opencode("ses_1")), ("pi", PI)):
            with self.subTest(client=name), clock_at(DAY_ONE):
                self.prompt(FIRST, headers)
                named = self.prompt(SECOND, headers, chat_template_kwargs={"current_date": "2026-02-02"})
                self.assertIn("Current date: 2026-02-02.", named)
                self.assertEqual(self.prompt(SECOND, headers), named)

    def test_a_preview_and_a_count_show_the_date_of_the_request(self):
        for name, headers in (("opencode", opencode("ses_1")), ("pi", PI)):
            with self.subTest(client=name):
                with clock_at(DAY_ONE):
                    self.prompt(FIRST, headers)
                with clock_at(DAY_TWO):
                    preview = self.post("/apply-template", {"messages": SECOND}, headers)[1]["prompt"]
                    self.assertEqual(preview, self.prompt(SECOND, headers))
                    self.assertDate(preview, DAY_ONE)
        # the count's length cannot show a date, so read what it encodes
        ask = {"model": "glimmer", "system": SYSTEM["content"], "messages": SECOND[1:], "max_tokens": 20}
        with clock_at(DAY_TWO):
            seen, encode = [], self.svc.encode_prompt
            self.svc.encode_prompt = lambda m, t, kw, *a: seen.append(kw) or encode(m, t, kw, *a)
            self.assertEqual(self.post("/v1/messages/count_tokens", ask, PI)[0], 200)
            self.assertEqual(seen[0]["current_date"], "2026-01-02")

    def test_the_same_opening_twice_shares_one_date(self):
        """The limit of the fallback: the later conversation's date replaces the earlier one's."""
        with clock_at(DAY_ONE):
            self.prompt(FIRST, PI)
        with clock_at(DAY_TWO):
            self.prompt(FIRST, PI)
            self.assertDate(self.prompt(SECOND, PI), DAY_TWO)

    def test_one_off_requests_do_not_push_out_a_named_session(self):
        with clock_at(DAY_ONE):
            self.prompt(FIRST, opencode("ses_1"))
        for i in range(POOL_SESSION_LIMIT + 1):
            self.router.opening_dates.seed(f"one-off {i}", "2026-01-02")
        self.assertEqual(len(self.router.opening_dates), POOL_SESSION_LIMIT)
        with clock_at(DAY_TWO):
            self.assertDate(self.prompt(SECOND, opencode("ses_1")), DAY_ONE)

    def test_a_restart_keeps_the_date_and_the_files_hold_no_text(self):
        with tempfile.TemporaryDirectory() as d:
            paths = {"session_dates_path": Path(d) / "session-dates.json",
                     "opening_dates_path": Path(d) / "opening-dates.json"}
            clients = (opencode("ses_1"), PI)
            self.start(**paths)
            with clock_at(DAY_ONE):
                before = [self.prompt(FIRST, h) for h in clients]
            for path in paths.values():
                (key, value), = json.loads(path.read_text(encoding="utf-8")).items()
                self.assertRegex(key, "^[0-9a-f]{32}$")
                self.assertEqual(value, "2026-01-02")
            self.start(**paths)
            with clock_at(DAY_TWO):
                for first, headers in zip(before, clients):
                    self.assertTrue(self.prompt(SECOND, headers).startswith(first))


class Openings(unittest.TestCase):
    def test_the_id_is_the_messages_before_the_first_reply(self):
        self.assertEqual(opening_id(FIRST), (opening_id(SECOND)[0], True))
        self.assertFalse(opening_id(SECOND)[1])
        self.assertNotEqual(opening_id(FIRST)[0], opening_id(TITLE)[0])
        self.assertEqual(opening_id([]), (None, True))
        self.assertEqual(opening_id([{"role": "assistant", "content": "hello"}]), (None, True))
        self.assertTrue(opening_id([{"role": "user", "content": "\ud800"}])[0])     # a lone surrogate is hashed too

    def test_threads_keep_their_own_dates_and_the_bound(self):
        store, wrong = SessionDates(limit=64), []

        def work(n):
            for i in range(200):
                store.seed(f"{n}-{i % 8}", f"2026-01-{n + 1:02}")
                if store.lookup(f"{n}-{i % 8}") != f"2026-01-{n + 1:02}":
                    wrong.append((n, i))
        threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual((wrong, len(store)), ([], 64))

    def test_the_qwen_dialects_write_no_date(self):
        self.assertIsNone(Qwen().session_date())
        self.assertIsNone(Qwen4().session_date())


if __name__ == "__main__":
    unittest.main()
