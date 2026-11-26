"""DeepSeek-V4.1-Flash (GGUF architecture `deepseek41`).

Every tensor is stored as published: the float tensors in `dense`, the quantized non-expert tensors in `gguf`, the routed
experts in `experts`, and the Engram table (`per_layer_token_embd.weight`, rows of 256 IQ4_NL, Q5_K or MXFP4 values) in a
section of its own so it can be read by row with O_DIRECT. There is no hc8 section. `--mmproj` adds the vision
projector GGUF as the `vision/mmproj` section, `--dspark` the DSpark drafter GGUF as `dspark/gguf` (meta.dspark).
`--engram` takes a split model (ISTA-DASLab's GGUFs: the Engram tables in a file of their own) as that layout.
"""
from __future__ import annotations

import pathlib

from . import Arch, gguf_stem, register

ENGRAM_TENSOR = "per_layer_token_embd.weight"
ENGRAM_SECTION = "engram"
ENGRAM_ROW_VALUES = 256
IQ4_NL, Q5_K, MXFP4 = 20, 13, 39
# the Engram types the engine reads: ggml type -> (values in a block, bytes in a block)
ENGRAM_BLOCKS = {IQ4_NL: (32, 18), Q5_K: (256, 176), MXFP4: (32, 17)}
ENGRAM_TYPES = "IQ4_NL, Q5_K or MXFP4"

# The LICENSE file of the official model repository, with LF line endings.
MIT = """MIT License

Copyright (c) 2023 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

P = "deepseek41."
# GGUF keys of the geometry, copied to meta.geometry under the key without the prefix
GEOMETRY_KEYS = (
    "block_count", "context_length", "embedding_length", "attention.head_count", "attention.head_count_kv",
    "attention.key_length", "attention.value_length", "attention.q_lora_rank", "attention.sliding_window",
    "attention.output_group_count", "attention.output_lora_rank", "rope.dimension_count", "rope.freq_base",
    "attention.compress_rope_freq_base", "rope.scaling.factor", "rope.scaling.original_context_length",
    "attention.layer_norm_rms_epsilon",
    "expert_count", "expert_used_count", "expert_shared_count", "expert_feed_forward_length", "expert_gating_func",
    "expert_weights_scale", "expert_weights_norm", "swiglu_clamp_exp", "swiglu_clamp_shexp",
    "attention.indexer.head_count", "attention.indexer.key_length", "attention.indexer.top_k",
    "attention.compress_ratios", "hyper_connection.count", "hyper_connection.sinkhorn_iterations",
    "hyper_connection.epsilon", "embedding_length_out", "hash_layer_count",
)
# the hash and layout constants of the Engram row lookup, copied to meta.engram (the token map stays in gguf_kv)
ENGRAM_KEYS = (
    "ple.layers", "ple.ngram_size", "ple.heads_per_ngram", "ple.layer_multipliers", "ple.head_offsets",
    "ple.head_vocab_sizes", "embedding_length_per_layer_input", "engram.vocab_size", "engram.pad_token_id",
    "engram.compressed_vocab_size",
)


def engram_row_bytes(type_id: int, row_values: int) -> int:
    """Bytes of one Engram row of `type_id` holding `row_values` values; 0 for a type the rows cannot have, and for a
    row that is not whole blocks of it. The engine's own check (src/models/deepseek41/engram_rows.hpp) is the same."""
    block = ENGRAM_BLOCKS.get(type_id)
    if block is None or row_values <= 0 or row_values % block[0]:
        return 0
    return row_values // block[0] * block[1]


# A split model (--engram): the hash constants are integer tensors of shard 1, the tables one tensor a layer in the
# Engram GGUF, the gate its two factors. Its keys (without the prefix) -> the keys above
SPLIT_HASH = {"engram_token_map.weight": "I32", "engram_primes.weight": "I64", "engram_offsets.weight": "I64",
              "engram_multipliers.weight": "I64"}
SPLIT_KEYS = {"engram.layer_ids": "ple.layers", "engram_max_ngram_size": "ple.ngram_size",
              "engram_n_heads": "ple.heads_per_ngram", "engram_head_dim": "embedding_length_per_layer_input",
              "engram_vocab_size": "engram.vocab_size", "engram_pad_token_id": "engram.pad_token_id",
              "engram_compressed_vocab_size": "engram.compressed_vocab_size"}


def split_engram(model, path, tmp) -> dict:
    """A split model as the layout the engine reads; returns the GGUF keys to add. In `model.where`: the layers' tables
    (one after the other in `path`) become ENGRAM_TENSOR, byte for byte; blk.N.engram_q x engram_k becomes
    blk.N.engram_gate.weight (F32, in a GGUF written to `tmp`); blk.N.engram_wkv is renamed engram_kv. The head offsets,
    which count from each layer's own table, are moved to rows of the one table. `model` was read without SPLIT_HASH."""
    import dataclasses
    import numpy as np
    import model_sections as S
    from gguf_reader import GGUFFile
    from gguf_writer import GGUFWriter
    g0, src, eg = model.files[0], model.paths[0], GGUFFile(path)
    layers = [int(l) for l in g0.metadata.get(P + "engram.layer_ids") or []]
    ht = {t.name: t for t in g0.tensors if SPLIT_HASH.get(t.name) == t.type_name}
    tabs = [t for l in layers for t in eg.tensors if t.name == f"blk.{l}.engram_embd.weight"]
    parts = [f"blk.{l}.engram_{x}.weight" for l in layers for x in ("q", "k", "wkv")]
    if not layers or len(ht) != len(SPLIT_HASH) or len(tabs) != len(layers) or any(n not in model.where for n in parts):
        raise S.ConvertError(f"--engram: {src.name} and {path.name} are not a split model (engram.layer_ids, the "
                             f"engram_* tensors of shard 1, blk.N.engram_q / k / wkv, a blk.N.engram_embd.weight a layer)")
    at = tabs[0].offset
    for t in tabs:   # ponytail: one byte range of `path`; tables with a gap between them would need a section of parts
        if t.offset != at or t.type_id != tabs[0].type_id or len(t.shape) != 2 or t.expected_bytes() is None:
            raise S.ConvertError(f"{path.name}: {t.name} is not the next table of rows of one type")
        at += t.expected_bytes()
    if eg.data_start + at > path.stat().st_size:
        raise S.ConvertError(f"{path.name}: truncated")
    rows = np.array([int(t.shape[1]) for t in tabs], np.int64)
    ints = {n: np.fromfile(src, "<i4" if t.type_name == "I32" else "<i8", t.elements, offset=g0.data_start + t.offset)
            for n, t in ht.items()}
    primes, offsets, mult = (ints[f"engram_{n}.weight"].reshape(len(layers), -1) for n in ("primes", "offsets", "multipliers"))
    if (offsets < 0).any() or (primes <= 0).any() or (offsets + primes > rows[:, None]).any():
        raise S.ConvertError(f"{src.name}: an Engram head's rows are not inside its layer's table")
    first = np.cumsum(rows) - rows   # each layer's first row in the one table
    g = GGUFWriter()
    for l in layers:
        b = f"blk.{l}.engram_"
        tq = model.where[b + "q.weight"][1]
        q, k = (S._dequantize(model.bytes(b + x), model.where[b + x][1].type_name) for x in ("q.weight", "k.weight"))
        if tq.type_name not in S.FLOAT or q.shape != k.shape or not np.isfinite(q * k).all():
            raise S.ConvertError(f"{b}q.weight and {b}k.weight are not two finite float tensors of one shape")
        g.add_raw(b + "gate.weight", tq.shape, "F32", (q * k).astype("<f4").tobytes())   # as checkpoint_deepseek41.py's gate_product
        del model.where[b + "q.weight"], model.where[b + "k.weight"]
        gw, t, p = model.where.pop(b + "wkv.weight")
        model.where[b + "kv.weight"] = (gw, dataclasses.replace(t, name=b + "kv.weight"), p)
    gate = GGUFFile(g.write(pathlib.Path(tmp) / "engram_gate.gguf"))
    for t in gate.tensors:
        model.where[t.name] = (gate, t, gate.path)
    model.where[ENGRAM_TENSOR] = (eg, dataclasses.replace(tabs[0], name=ENGRAM_TENSOR, shape=[tabs[0].shape[0], int(rows.sum())]), path)
    kv = {P + new: g0.metadata[P + old] for old, new in SPLIT_KEYS.items() if P + old in g0.metadata}
    kv.update({P + "ple.head_vocab_sizes": primes.ravel().tolist(), P + "ple.head_offsets": (offsets + first[:, None]).ravel().tolist(),
               P + "ple.layer_multipliers": mult.ravel().tolist(), P + "engram.token_map": ints["engram_token_map.weight"].tolist()})
    return kv


class DeepSeek41(Arch):
    name = "deepseek41"
    not_in_dense = frozenset({ENGRAM_TENSOR})
    own_sections = {ENGRAM_TENSOR: ENGRAM_SECTION}
    side_sections = False
    mmproj_only = True
    dspark_ok = True
    projector_type = "deepseek41v"
    sampling_kv = {"general.sampling.temp": 1.0, "general.sampling.top_p": 1.0, "general.sampling.top_k": 0}

    def license(self, kv):
        lic = {"name": "MIT", "text": MIT}
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        base = kv.get("general.name") or "DeepSeek-V4.1-Flash"
        stem = gguf_stem(first_gguf)
        rest = stem[len(base):] if stem.startswith(base) else ""
        tail = rest.strip("-_. ") if not rest or rest[0] in "-_. " else ""   # the base must end at a boundary
        return f"{base} {tail}" if tail else base

    def check(self, kv, own):
        from model_sections import ConvertError
        t = own.get(ENGRAM_TENSOR)
        if t is None:
            raise ConvertError(f"the model has no {ENGRAM_TENSOR} (the Engram table)")
        if engram_row_bytes(t.type_id, ENGRAM_ROW_VALUES) == 0 or len(t.shape) != 2 \
                or int(t.shape[0]) != ENGRAM_ROW_VALUES or t.expected_bytes() is None:
            raise ConvertError(f"{ENGRAM_TENSOR} is {t.type_name} {list(t.shape)}; expected rows of "
                               f"{ENGRAM_ROW_VALUES} {ENGRAM_TYPES} values")
        want = kv.get(P + "embedding_length_per_layer_input")
        if want is not None and int(want) != ENGRAM_ROW_VALUES:
            raise ConvertError(f"embedding_length_per_layer_input is {want}, the Engram rows hold {ENGRAM_ROW_VALUES}")
        sizes = kv.get(P + "ple.head_vocab_sizes")
        if sizes and sum(int(x) for x in sizes) != int(t.shape[1]):
            raise ConvertError(f"the Engram heads hold {sum(int(x) for x in sizes)} rows, the table {int(t.shape[1])}")

    def meta_extra(self, kv, tensors, own):
        t = own[ENGRAM_TENSOR]
        row_bytes = engram_row_bytes(t.type_id, ENGRAM_ROW_VALUES)
        return {
            "arch": self.name,
            "geometry": {k: kv[P + k] for k in GEOMETRY_KEYS if P + k in kv},
            "engram": {"section": ENGRAM_SECTION, "tensor": ENGRAM_TENSOR, "type": t.type_name, "type_id": t.type_id,
                       "rows": int(t.shape[1]), "row_values": ENGRAM_ROW_VALUES, "row_bytes": row_bytes,
                       "bytes": int(t.shape[1]) * row_bytes,
                       **{k: kv[P + k] for k in ENGRAM_KEYS if P + k in kv},
                       "token_map": "gguf_kv:" + P + "engram.token_map"},
        }


register(DeepSeek41())
