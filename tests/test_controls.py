"""Small regression checks for the paired-run file format and time boundary."""

from fractions import Fraction
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate import atomic_json
from fixed_time import verify_fixed_history
from prepare import _select_frames
from summarize import read_rows


class TimeBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.frames = [{"pts": index, "time_seconds": Fraction(index, 4)} for index in range(401)]
        self.query = Fraction(60)

    def test_uniform_and_fixed_protocols_share_the_same_recent_frames(self):
        recent, history, reason = _select_frames(self.frames, self.query)
        fixed_recent, fixed_history, fixed_reason = _select_frames(self.frames, self.query, fixed_1hz=True)
        self.assertIsNone(reason)
        self.assertIsNone(fixed_reason)
        self.assertEqual(recent, fixed_recent)
        self.assertEqual([row["time_seconds"] for row in recent], list(range(53, 61)))
        for rows in (history, fixed_history):
            self.assertEqual(len({row["pts"] for row in rows + recent}), 40)
            self.assertLess(rows[-1]["time_seconds"], 52)

    def test_fixed_history_rejects_a_frame_exactly_at_the_boundary(self):
        recent, history, _ = _select_frames(self.frames, self.query, fixed_1hz=True)
        sample = {"query_timestamp": 60, "recent_frames": recent,
                  "video_time_base_fraction": [1, 4], "timeline_origin_fraction": [0, 1]}
        verify_fixed_history(sample, history)
        boundary = self.query - 8
        changed = history[:-1] + [{**history[-1], "pts": int(boundary * 4),
                                  "time_seconds": float(boundary)}]
        with self.assertRaisesRegex(ValueError, "Invalid historical PTS"):
            verify_fixed_history(sample, changed)

    def test_very_early_questions_have_an_explicit_exclusion(self):
        self.assertEqual(_select_frames(self.frames, Fraction(7)),
                         (None, None, "incomplete_eight_second_window"))
        self.assertEqual(_select_frames(self.frames, Fraction(9)),
                         (None, None, "insufficient_distinct_history_frames"))


class ResultFormatTests(unittest.TestCase):
    def test_summary_reads_pretty_printed_per_question_json_and_jsonl(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "example.json"
            original = {"pair_id": "synthetic-001", "conditions": {"A": {"response": "B"},
                                                                  "B": {"response": "D"}}}
            expected = [{**original, "condition": label, **fields}
                        for label, fields in original["conditions"].items()]
            self.assertTrue(atomic_json(path, original))
            self.assertEqual(read_rows(Path(directory)), expected)
            manifest = Path(directory) / "samples.jsonl"
            manifest.write_text(json.dumps(original) + "\n", encoding="utf-8")
            self.assertEqual(read_rows(manifest), expected)


if __name__ == "__main__":
    unittest.main()
