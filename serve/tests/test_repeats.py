"""PassageWatch: thinking that writes the same passage again and again is a loop; long, regular text is not."""
import random
import unittest

from serve.util.repeats import HISTORY, RECENT, SPAN, PassageWatch, repeated_call


def flagged_at(tokens):
    watch = PassageWatch()
    return next((i + 1 for i, t in enumerate(tokens) if watch.push(t)), None)


def words(n, seed=1):
    rng = random.Random(seed)
    return [rng.randrange(200_000) for _ in range(n)]


class Loops(unittest.TestCase):
    def test_a_passage_written_again_and_again(self):
        for period in (3, 50, 250, 700, 1500):
            at = flagged_at(words(period) * (8000 // period))
            self.assertIsNotNone(at, period)
            self.assertLessEqual(at, 2 * period + SPAN + RECENT, period)

    def test_a_loop_that_changes_a_word_now_and_then(self):
        rng = random.Random(3)
        out = []
        for _ in range(12):
            copy = words(700)
            copy[rng.randrange(700)] = 7
            out += copy
        self.assertIsNotNone(flagged_at(out))

    def test_it_starts_over_after_a_reset(self):
        watch = PassageWatch()
        for t in words(600) * 2:
            self.assertFalse(watch.push(t))
        watch.reset()
        self.assertFalse(any(watch.push(t) for t in words(600) * 2))


class NoLoops(unittest.TestCase):
    def test_new_text_of_any_length(self):
        self.assertIsNone(flagged_at(words(3 * HISTORY)))

    def test_a_draft_written_a_second_time(self):
        draft = words(3000)
        self.assertIsNone(flagged_at(words(500, 2) + draft + words(200, 3) + draft))

    def test_a_table_of_every_combination(self):
        rows = [t for i in range(512) for bit in f"{i:09b}" for t in (124, 48 + int(bit))]
        self.assertIsNone(flagged_at(rows))

    def test_records_that_differ_in_one_number(self):
        for length in (20, 60, 100):
            self.assertIsNone(flagged_at([t for i in range(300) for t in [*words(length), 300_000 + i]]), length)

    def test_memory_stays_bounded(self):
        watch = PassageWatch()
        for t in words(2 * HISTORY):
            watch.push(t)
        self.assertLessEqual(max(len(watch._spans), len(watch._seen)), HISTORY)


class RepeatedCalls(unittest.TestCase):
    @staticmethod
    def turn(args="a", result="r", calls=1):
        return [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read", "arguments": {"p": args}}}] * calls},
                *[{"role": "tool", "content": result}] * calls]

    def test_the_same_call_with_the_same_result(self):
        start = [{"role": "user", "content": "go"}]
        self.assertEqual(repeated_call(start), ("", 0))
        self.assertEqual(repeated_call(start + self.turn() * 4), ("read", 4))
        self.assertEqual(repeated_call(start + self.turn(calls=2) * 3), ("read", 3))
        self.assertEqual(repeated_call(start + self.turn("b") + self.turn() * 2), ("read", 2))

    def test_what_is_no_repeat(self):
        for other in (self.turn("b"), self.turn(result="new"), self.turn(calls=2)):
            self.assertEqual(repeated_call(self.turn() * 3 + other)[1], 1)
        self.assertEqual(repeated_call(self.turn() * 3 + [{"role": "user", "content": "stop"}]), ("", 0))


if __name__ == "__main__":
    unittest.main()
