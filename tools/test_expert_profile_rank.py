"""tools/expert_profile_rank.py: max-min ranking keeps experts every family uses, and the
written profile round-trips the engine layout core::write_expert_profile produces."""

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import expert_profile_rank as rank  # noqa: E402


def family(counts):
    return {"n_layers": len(counts), "n_expert": len(counts[0]), "counts": counts}


class MaxMin(unittest.TestCase):
    def test_maxmin_prefers_the_expert_every_family_uses(self):
        # Expert 0 is hot in family A only, expert 1 is moderate in both, expert 2 cold.
        fams = [[[100, 40, 1]], [[1, 40, 1]]]
        ranked = rank.rank_pairs(1, 3, fams, "maxmin")
        self.assertEqual(ranked[0], (0, 1))
        by_count = rank.rank_pairs(1, 3, fams, "count")
        self.assertEqual(by_count[0], (0, 0))

    def test_profile_layout_matches_the_engine(self):
        with tempfile.TemporaryDirectory() as d:
            counts = Path(d) / "counts"
            counts.mkdir()
            (counts / "a.json").write_text(json.dumps(family([[3, 1], [0, 5]])))
            (counts / "b.json").write_text(json.dumps(family([[2, 2], [4, 1]])))
            out = Path(d) / "out.prof"
            self.assertEqual(rank.main([str(out), str(counts)]), 0)
            raw = out.read_bytes()
            version, nl, ne, want, ranked_n = struct.unpack("<5I", raw[:20])
            self.assertEqual((version, nl, ne, want, ranked_n), (1, 2, 2, 4, 4))
            self.assertEqual(len(raw), 20 + 4 * 2 * 2 + 2 * 2 * 4)
            pairs = struct.unpack("<8H", raw[20:36])
            self.assertEqual(sorted(zip(pairs[0::2], pairs[1::2])),
                             [(0, 0), (0, 1), (1, 0), (1, 1)])

    def test_holdout_coverage_scores_both_rankings(self):
        fams = [[[100, 40, 1]], [[1, 40, 1]]]
        holdout = [[[1, 40, 1]]]
        ranked = rank.rank_pairs(1, 3, fams, "maxmin")
        self.assertEqual(rank.coverage(ranked, holdout, 1, 3, 1), 40 / 42)


if __name__ == "__main__":
    unittest.main()
