# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tensor roles: the converter's own vocabulary. Every checkpoint tensor of a converted model gets exactly one role
from its model's settings file (fitq.convert.settings: the `roles` table maps the model's tensor names onto these roles, the
`linear_roles` table its decoder-layer linears); a tensor that matches no row is a hard error. A tensor kind that fits
none of these roles needs new code (a new role and how it is stored), not a settings entry.

Roles and how the default recipe stores them (examples use Qwen3.5 / Qwen3.8-Flash-Next names):

| role        | what (example names)                                                      | stored as                         |
|-------------|---------------------------------------------------------------------------|-----------------------------------|
| attn        | attention projections: self_attn.{q,k,v,o}_proj                           | packed (the model's code)         |
| indexer     | attention token-selection projection: self_attn.indexer.index_qk_proj     | packed                            |
| linear_attn | linear-attention projections: linear_attn.{in_proj_qkv, in_proj_z, out_proj} | packed                         |
| linear_gate | linear-attention gate projections: linear_attn.{in_proj_a, in_proj_b} (16 / 32 / 48 rows, read un-rotated by default) | exact by default; `plain8` / `plain6` only when the plan names them (width-map unit or `--role-code linear_gate=plain8`; OPTIONAL_ROLES) |
| mlp         | dense MLP: mlp.{gate,up,down}_proj                                        | packed                            |
| shared      | shared expert: mlp.shared_expert.{gate,up,down}_proj                      | packed                            |
| experts     | routed experts, fused: mlp.experts.gate_up_proj / down_proj ([E, 2I, D] / [E, D, I]) | packed, per expert      |
| router      | routers: mlp.gate.weight, mlp.shared_expert_gate.weight                   | exact (BF16)                      |
| mixer       | residual-stream mixers, read gates: {attn,mlp}_hyper_connection.input_mix_weight_{down,up} | packed           |
| mixer_inject| residual-stream mixers, write gate: {attn,mlp}_hyper_connection.block_inject_weight | exact                   |
| mixer_final | the final mixer standing for the final norm: hyper_connection_mixer.*     | exact                             |
| ple_proj    | n-gram table projections: ple.{key,value}_proj                            | packed                            |
| table       | n-gram lookup table: ple.ple_embedding.ngram_embedding.shard_<i>.weight   | exact (as shipped; `--table` int8row / int6row / packed4row / rows in any code) |
| table_const | the table's integer constants (I64)                                       | exact                             |
| norms       | every norm weight (layer norms, q/k norms, the model's final norm)        | exact                             |
| exact_misc  | small exact parts: linear_attn.{conv1d.weight, A_log, dt_bias}, ple.conv1d.weight | exact                    |
| embedding   | token embedding: embed_tokens.weight                                      | int8 rows; `--embedding` int6row / exact / rows in any code |
| head        | output layer: lm_head.weight (or the tied embedding)                      | plain 8-bit, LDLQ; `--head plain6` / `packed4` / CODE |
| vision      | vision tower: model.visual.*                                              | exact                             |
| mtp         | drafting block: mtp.* (its linears packed by role with the 4-bit code, the rest exact) | packed by role with the 4-bit code (default) or `--mtp CODE`, the rest exact; `--mtp asshipped`: all exact as shipped |
| mtp_experts | the drafting block's routed experts (per-expert or fused)                 | as mtp                            |
| mtp_fc      | the drafting block's own input linears (decoder-layer linear role only)   | as mtp                            |
"""
from __future__ import annotations

ROLES = frozenset({"attn", "indexer", "linear_attn", "linear_gate", "mlp", "shared", "experts", "router", "mixer",
                   "mixer_inject", "mixer_final", "ple_proj", "table", "table_const", "norms", "exact_misc",
                   "embedding", "head", "vision", "mtp", "mtp_experts", "mtp_fc"})
PACKED_ROLES = {"attn", "indexer", "linear_attn", "mlp", "shared", "experts", "mtp_fc", "mixer", "ple_proj"}
# Roles stored EXACT unless the plan names them (width-map unit / --role-code ROLE=plain8|plain6): the plan's explicit
# choice wins over the protection rule (no tiny-exact override); never a coded width. linear_gate: DeltaNet in_proj_a / b
# (48 x 2560), rounded like the other linears of their input group (the input rotation of in_proj_qkv / z, one-sided).
OPTIONAL_ROLES = frozenset({"linear_gate"})
OPTIONAL_STORES = ("exact", "plain8", "plain6")


class UnknownRole(KeyError):
    pass
