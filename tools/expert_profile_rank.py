"""Rank experts for a Basalt expert profile by the lowest family share (max-min).

The engine's frequency ranking keeps the experts a calibration corpus uses most in
total. That set overfits the corpus: experts for text the corpus lacks start cold.
This tool ranks each (layer, expert) by its smallest pick share over the calibration
families, so the head of the ranking holds experts every family uses. Ties break by
total share, then by (layer, expert), so the output is deterministic.

Input: a directory of per-family JSON files, one per family, each
{"n_layers": L, "n_expert": E, "counts": [[...], ...]} with counts[layer][expert]
pick counts over that family's routing trace. Output: an engine expert profile
(the .prof layout of core::write_expert_profile) ranking every pair, hottest first.

    python3 tools/expert_profile_rank.py OUT.prof COUNTS_DIR [--holdout DIR --top-k K]

--holdout scores the top-K experts per layer of the max-min ranking and of the plain
total-count ranking against held-out family counts, and prints both coverages as JSON.
"""

import argparse
import json
import struct
import sys
from pathlib import Path


def load_family(path):
    data = json.loads(Path(path).read_text())
    counts = data["counts"]
    n_layers = int(data.get("n_layers", len(counts)))
    n_expert = int(data.get("n_expert", len(counts[0]) if counts else 0))
    if len(counts) != n_layers or any(len(row) != n_expert for row in counts):
        raise ValueError(f"{path}: counts are not {n_layers}x{n_expert}")
    return n_layers, n_expert, counts


def load_dir(directory):
    files = sorted(Path(directory).glob("*.json"))
    if not files:
        raise ValueError(f"{directory}: no family JSON files")
    shape = None
    families = []
    for path in files:
        nl, ne, counts = load_family(path)
        if shape is None:
            shape = (nl, ne)
        elif (nl, ne) != shape:
            raise ValueError(f"{path}: shape {nl}x{ne}, expected {shape}")
        families.append(counts)
    return shape[0], shape[1], families


def rank_pairs(n_layers, n_expert, families, mode):
    totals = [[sum(f[l][e] for f in families) for e in range(n_expert)] for l in range(n_layers)]
    layer_totals = [sum(row) for row in totals]
    keys = {}
    for l in range(n_layers):
        fam_totals = [sum(f[l]) for f in families]
        for e in range(n_expert):
            total_share = totals[l][e] / layer_totals[l] if layer_totals[l] else 0.0
            if mode == "maxmin":
                key = min(
                    (f[l][e] / t if t else 0.0) for f, t in zip(families, fam_totals)
                )
            else:
                key = total_share
            keys[(l, e)] = (key, total_share)
    ranked = sorted(keys, key=lambda le: (-keys[le][0], -keys[le][1], le[0], le[1]))
    return ranked


def coverage(ranked, holdout_families, n_layers, n_expert, top_k):
    keep = [set() for _ in range(n_layers)]
    for l, e in ranked:
        if len(keep[l]) < top_k:
            keep[l].add(e)
    hit = 0
    total = 0
    for f in holdout_families:
        for l in range(n_layers):
            for e in range(n_expert):
                total += f[l][e]
                if e in keep[l]:
                    hit += f[l][e]
    return hit / total if total else 0.0


def write_profile(path, n_layers, n_expert, ranked, slots=0):
    table = [-1] * (n_layers * n_expert)
    pairs = []
    for r, (l, e) in enumerate(ranked):
        table[l * n_expert + e] = r
        pairs.extend((l, e))
    header = struct.pack("<5I", 1, n_layers, n_expert, slots or len(ranked), len(ranked))
    body = struct.pack("<%dH" % len(pairs), *pairs) if pairs else b""
    body += struct.pack("<%di" % len(table), *table)
    tmp = Path(str(path) + ".tmp")
    tmp.write_bytes(header + body)
    tmp.replace(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", help="output .prof path")
    ap.add_argument("counts", help="directory of per-family count JSON files")
    ap.add_argument("--holdout", help="directory of held-out family JSON files to score against")
    ap.add_argument("--top-k", type=int, default=0, help="experts per layer for holdout coverage")
    ap.add_argument("--slots", type=int, default=0, help="header slot count (default: every pair)")
    args = ap.parse_args(argv)
    n_layers, n_expert, families = load_dir(args.counts)
    ranked = rank_pairs(n_layers, n_expert, families, "maxmin")
    write_profile(Path(args.out), n_layers, n_expert, ranked, args.slots)
    if args.holdout:
        _, _, holdout = load_dir(args.holdout)
        top_k = args.top_k or max(1, n_expert // 2)
        by_count = rank_pairs(n_layers, n_expert, families, "count")
        print(json.dumps({
            "top_k": top_k,
            "maxmin_coverage": coverage(ranked, holdout, n_layers, n_expert, top_k),
            "count_coverage": coverage(by_count, holdout, n_layers, n_expert, top_k),
        }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
