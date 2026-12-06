# FITQ weight file format

FITQ (Fewest-Instruction Trellis Quantization) stores the weights of one large language model, including mixture-of-
experts models, so that a GPU, Mac or other inference device can unpack them with a few integer instructions per weight and multiply them in 8-bit
integer arithmetic. This document is enough to write a reader: §6.6 gives a complete reference decoder in C99 and §6.8
gives test vectors it reproduces.

**Licence.** Copyright 2026 Morrowmake. This document and its test vectors (§6.8) are licensed under Creative Commons
Attribution 4.0 International (CC BY 4.0, `LICENSE-CC-BY-4.0`). The C reference code in §6.6 and the scripts that ship
with it are licensed under Apache-2.0 (`LICENSE`), so the code can be copied into software.

**Status.** Published **FITQ** specification (container version `1`, `meta.snapshot` = `"1.0"`). FITQ defines a unified
seven-code trellis lineup — all `V = 4` values per step, phase period 4, zero `dp4a` instructions: `t2`, `t2p5`, `t3`
(§6.2) and `t3p5`, `t4`, `t5`, `t6` (§6.3) — alongside six orthogonal storage kinds: `packed`, `plain8`, `int8row`,
`packedrow`, `exact`, and `signs`. FITQ uses the self-verifying header form (`meta.snapshot` = `"1.0"`, §4.2.1: no
`sizes`, converter statistics in a sidecar `fitq_stats.json`, signature over the stored header bytes, weight identity
`weights_sha256`), scopes refusals to records a reader needs (§11.1), fixes the rotation blocks engines must run
(§7.2), and fixes what later 1.x snapshots may add (§12). The container version stored in the file is 1 for the 1.x
series (§3.1).

**Model mappings.** The numbered sections are model-independent: they define roles and records generically. The tensor
names, model-specific header keys and worked examples of reference models are in Annex A (informative, at the end).

Contents: 1 conventions · 2 the model folder · 3 container · 4 header · 5 storage kinds · 6 code types (bit layouts,
decode rules, reference code, test vectors) · 7 rotation and signs · 8 roles and routed experts · 9 working numbers
· 10 sizes · 11 reader obligations and conformance · 12 versioning · 13 not in this snapshot · Annex A model mappings
(informative).

## 1. Conventions and terms

### 1.1 Notation

- MUST / MUST NOT / SHOULD / MAY as in RFC 2119.
- All multi-byte numbers in the file are **little-endian**. `u8`, `u16`, `u32`, `u64` are unsigned integers; `i64` is
  signed. `fp16` = IEEE 754 binary16, `bf16` = bfloat16 (the top 16 bits of a binary32), `fp32` = binary32, `fp64` =
  binary64. **Byte e** of a u32 word is bits 8e … 8e+7 (byte 0 = least significant); **bit i** of a word has value 2^i.
- u32 arithmetic wraps modulo 2^32 (C `uint32_t`). `<<`, `>>` are logical shifts; `&`, `|`, `^` are bitwise;
  `popcount(x)` counts 1 bits; `a ÷ b` is integer division rounded down, `⌈a/b⌉` rounded up; `x ⊙ y` is the
  element-wise product.
- `RNE` = round to nearest, ties to even; every conversion to a narrower float type uses RNE. `fl32(e)` = e evaluated
  exactly and rounded once to fp32; `fl64(e)` likewise to fp64.
- A linear layer computes y = W x with W of shape `[N, K]` (N outputs, K inputs). Shapes are `[rows, columns]`;
  row-major = the column index varies fastest. D = hidden width, E = number of routed experts, I = an expert's
  intermediate width.
- Local letters: in §5-§6, **W** is the number of u32 words of a stream and **V** the number of values per step
  (V = 4 for every FITQ code type); in §7, V is the output rotation. **R** is the number of rows of a table in §5.
  **u** is a stored byte value.
- "The converter" is the program that writes files. Rules marked *converter rule* say how it chooses values; they are
  information for readers: any value the format allows is legal.

### 1.2 Terms

| term | meaning |
|---|---|
| tensor record | one entry of the header's `tensors` object: a tensor's kind, shape and where its bytes are (§4.3) |
| part | one contiguous byte range of the payload belonging to one tensor record (§3.3) |
| kind | how a tensor is stored: `packed`, `plain8`, `int8row`, `packedrow`, `exact` or `signs` (§5) |
| role | what a tensor is in the model (attention, expert, router, ...; §8); information only, never changes decoding |
| rotated basis | a matrix W is stored as W̃ = V W Uᵀ, U and V the input- and output-side rotations (§7) |
| rotation, block | a sign flip per coordinate followed by a Hadamard transform applied to consecutive blocks of b coordinates; `rot_in`, `rot_out` are the block sizes; block 1 = no rotation (§7) |
| sign vector | the stored ±1 values of one rotation, one bit each (§5.5) |
| input group | tensors that read the same activation vector and share one input sign vector (§7.3) |
| tile | a 16 × 16 block of W̃; a packed matrix is stored tile by tile (§5.1) |
| stream (ring) | the bits of one tile, or of one piece of a packed table row: a circular bit sequence held in u32 words (monolithic or split coarse + planar fine, §6.1) |
| step, kS, V | a stream is decoded in steps; step t consumes kS bits and yields V = 4 values |
| state, L | the state of step t is the L-bit window of the coarse/monolithic bit-stream ending just before stream bit (t+1)·kS (or (t+1)·kS_c) (§6.1) |
| tail-biting | the bit-stream is circular: windows that reach before bit 0 continue at the end; no start state is stored |
| trellis code | the stored bits are a path through a trellis whose states are overlapping L-bit windows; the converter searches for the path whose decoded values best fit the weights, the reader only decodes |
| code type | a named rule mapping a step (state, phase, and fine bits for split-trellis codes) to 4 unsigned 8-bit values q (§6) |
| phase | the step index modulo 4 (every FITQ code type has phase period 4) |
| centre, unit | per code type the centre c, per tensor the unit: rotated weight = (q − c) · unit · s_row (§6.7) |
| row scale, s_row | one fp16 scale per row of a stored matrix or table |
| effort | how hard the converter's search worked; recorded, never changes decoding |
| working numbers | the activations an engine multiplies the weights with: 16-bit (A16) or 8-bit per token (A8) (§9) |
| trunk | the decoder layers of the main model, as opposed to multi-token-prediction (MTP) drafting layers |

## 2. The model folder

A converted model is a **folder** holding **exactly one `*.fitq` weights file** (default `model.fitq`, or a branded
filename such as `<Model>-FITQ-<bpw>bpw-<Publisher>.fitq`; a folder with two or more `*.fitq` files is ambiguous and
MUST be refused) and, beside it, byte-exact copies of the source
checkpoint's own standard files that engines and licence notices require: `config.json`, `generation_config.json`,
`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `special_tokens_map.json`, `vocab.json`,
`merges.txt`, `preprocessor_config.json`, `video_preprocessor_config.json`, and `LICENSE` (the source model's licence
text, so that its notice stays in every copy), each when the source has it (`config.json`, `tokenizer.json` and
`tokenizer_config.json` are required). In FITQ, the folder also contains `fitq_stats.json` (the converter's
per-tensor statistics sidecar, §4.2.2). The header lists every copied file and `fitq_stats.json` with its size and
sha256 (`meta.source_files`, §4.2.1); a reader verifies the listed files it uses. Other non-`.fitq` files in the folder
are ignored. A weights file without `meta.source_files` (a test file) is complete on its own.

The model's architecture is the source checkpoint's own, given by its `config.json`, whose content the file also
carries in `meta.model.config`. Every tensor of the source checkpoint appears in the weights file exactly once, under
its original name, except:

- routed experts, stored one record per expert and matrix (§8.2), whether the source stores them fused
  (`<layer>.mlp.experts.gate_up_proj` `[E, 2I, D]`, `<layer>.mlp.experts.down_proj` `[E, D, I]`) or one tensor per
  expert and matrix;
- sign vectors, which are records of their own (§5.5);
- the output layer, which is always its own record (`lm_head.weight`, or the name in `meta.names.head`, §4.2.3), also
  when the source ties it to the embedding;
- optional built-in multi-token-prediction (`mtp`, §8.1) layers, which a converter MAY omit (`--mtp omit`, recorded in
  `meta.recipe`) when the model is paired with an external speculative drafter (§4.2.4).

Vision-tower tensors (role `vision`, §8.1) remain in the weights file and MAY be stored either all `exact` or with
`--vision int8row` (2D projection weights stored as `int8row`, 1D norms/biases and non-2D parameters kept `exact`).

A reader that knows the architecture SHOULD refuse a file in which a tensor it needs is missing (the format itself
does not list an architecture's tensors). A test file holding only some decoder layers says so in `meta.partial`.

A **drafter file** (§4.2.4) holds a speculative-decoding drafter made for one target file; it is read with the same
rules.

## 3. Container

### 3.1 Byte layout

| offset | size | content |
|---|---|---|
| 0 | 4 | magic: ASCII `FITQ` (bytes 46 49 54 51) |
| 4 | 4 | u32 container version = 1 |
| 8 | 8 | u64 H = length of the header in bytes |
| 16 | H | header: UTF-8 JSON (§3.2) followed by ASCII spaces (0x20); H is the smallest length ≥ the JSON text's length such that 16 + H is a multiple of 64. The JSON text is the H bytes without their trailing spaces (a canonical object ends with `}`) |
| 16 + H | rest | payload: the parts (§3.3) |

The name appears in exactly three constants: the magic `FITQ`, the header's `format` value `"FITQ"` and the file
extension `.fitq`.

### 3.2 Header encoding (canonical JSON)

The header is one JSON object in exactly one spelling, the **canonical form** (what Python's `json.dumps(obj,
sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)` writes):

- no whitespace between tokens; members of every object sorted by key in Unicode code-point order of the unescaped
  key (not UTF-16 order); array order as stored;
- strings: `"` and `\` written `\"` and `\\`; the characters 0x08, 0x09, 0x0A, 0x0C, 0x0D written `\b`, `\t`, `\n`,
  `\f`, `\r`; every other character outside 0x20 … 0x7E written `\uXXXX` with four lowercase hex digits, characters
  above U+FFFF as a UTF-16 surrogate pair of two such escapes; `/` not escaped. The header text is pure ASCII;
- integers: decimal, `-` for negative values, no leading zeros, no fraction, no exponent; integers of any size occur
  (e.g. inside `meta.model.config`) and are re-encoded digit for digit;
- real numbers (fp64): the shortest decimal digit string d₁…dₙ that reads back as the same fp64 value (ties: the
  one closest to the exact value), with decimal exponent x (value = 0.d₁…dₙ × 10^x). If −4 < x ≤ 16 it is written
  positionally with at least one digit on each side of the point (`118.0`, `0.0001`, `1000000000000000.0`);
  otherwise as d₁[.d₂…dₙ]`e`±XX with exponent x − 1, a sign and at least two digits (`1e-05`, `1e+16`). 0.0 is `0.0`,
  −0.0 is `-0.0`; a negative real is `-` and the spelling of its magnitude. A real with an integral value keeps its
  `.0`; integers and reals are different values (`30` ≠ `30.0`). NaN and infinities do not occur;
- `true`, `false`, `null` as in JSON; no object has two members with the same key.

A writer MUST produce the canonical form. In the **1.0 header form** (`meta.snapshot` `"1.0"` or later), a reader needs
no canonical encoder: it checks minimal padding, parses the text (refusing duplicate keys) and checks `meta.signature`
and `meta.weights_sha256` over the header bytes as stored (§4.2.1); it MAY also check the canonical form. The 13 bytes
`"signature":"` MUST occur exactly once in the header text (the key of `meta.signature` and the opening quote of its
value), so a byte search finds the value directly.

### 3.3 Parts

Every byte range of the payload is a **part** of exactly one tensor record, given as `[offset, nbytes]` with the
offset counted from the start of the payload (file offset 16 + H). Rules:

- parts are laid out in code-point order of tensor names, and within a tensor in code-point order of part names; the
  first part starts at payload offset 0 and every further part at the first multiple of 64 at or after the end of the
  previous part;
- bytes between parts are zero;
- the file ends exactly at the end of the last part;
- `nbytes` equals the size the kind's definition gives (§5); a part of 0 bytes does not occur.

The file size is therefore a function of the header alone; a reader checks it on open.

## 4. Header

### 4.1 Top level

| key | type | value |
|---|---|---|
| `format` | string | `"FITQ"` |
| `version` | integer | 1 |
| `meta` | object | §4.2 |
| `tensors` | object | tensor name → tensor record (§4.3) |

No other top-level key is allowed.

### 4.2 `meta`

`meta` never changes decoding: every tensor record is decodable on its own. A reader MUST NOT refuse a file because
of a `meta` key it does not know or misses, except the integrity keys (§4.2.1) and `names` (§4.2.3).

#### 4.2.1 Integrity keys (checked by every reader)

| key | type | value |
|---|---|---|
| `tensor_sha256` | object | tensor name → lowercase hex sha256 of the bytes of the tensor's parts (each part's `nbytes` bytes, without gap bytes) concatenated in code-point order of the part names; exactly the names of `tensors` |
| `weights_sha256` | string | lowercase hex sha256 of the bytes `{"tensor_sha256":` T `,"tensors":` R `}`, with T the stored header text of the value of `meta.tensor_sha256` and R the stored header text of the top-level `tensors` value (= sha256 of the canonical JSON of `{"tensor_sha256": …, "tensors": …}`). It covers every record field, every offset and, through `tensor_sha256`, every payload byte, and no provenance: the file's weight identity, unchanged by a header-only update that changes no record. Drafters bind to it (§4.2.4) |
| `signature` | string | lowercase hex sha256 of the header's JSON text as stored (without the trailing space padding) with the 64 hex digits of the `meta.signature` value replaced by 64 ASCII `0` (0x30) bytes; covers every byte of the header, every record field, every offset, all of `meta` and, through `tensor_sha256`, every payload byte |
| `source_files` | object (absent in test files) | the folder's other files (§2): file name → `{"bytes": size, "sha256": lowercase hex}`; in 1.0 files includes `fitq_stats.json` and, whenever present in the source checkpoint, `LICENSE` |
| `snapshot` | string | information, never a reason to refuse: `"1.0"` or a later `"1.x"` (§12). A 1.0 header MUST NOT carry `meta.sizes` or `meta.stats` |

#### 4.2.2 Provenance keys (information)

Written by the converter so that a file says exactly what produced it; readers treat them as opaque JSON. Nothing in
them depends on the host, the GPU or the time, so identical inputs give a byte-identical file.

| key | meaning |
|---|---|
| `activation_route` | `"a8"`: the working-number route the file is made for (§9.2) |
| `converter` | `commit` (source revision of the converter) and `dirty` (true = the converter differed from that revision) |
| `code` | the file's default packed code: name, bits, rate, effort, search width (`keep`), unit, centre, end rule, L, kS, V, the code definition's hash, and `setting` (the exact search setting the effort label meant) |
| `recipe` | every converter setting that can change a stored bit, by option name (rounding mode, damping, seeds, rotation caps, per-role codes, width map with its hash and per-tensor choices, table and embedding kinds, drafting-layer and output-layer codes, ...) |
| `model` | the source checkpoint: hashes of `config.json` and of the safetensors headers, `model_type`, decoder layers, hidden width, whether MoE / tied / with MTP layers, the `config.json` content; and optional model-specific keys (Annex A.5) |
| `model_sums` | the source folder was checked against a checksum record before conversion: the record's hash and the number of files |
| `text`, `coverage` | the calibration text (kind, id, hash of the token ids, rows, sequence length) and, for MoE models, the routed-expert coverage top-up |
| `hout` | the output statistics used by two-sided rounding (hashes of the files read) |
| `seeds`, `rotation` | the seed the sign vectors were drawn from; the rotation block caps |
| `signature_inputs`, `signature_sha256` | the converter's record of everything that determines the result (recipe, code, model, text, hashes of the source weight files, of the encoder kernels and of the converter's sources, library versions) and its hash |
| `num_experts`, `experts_per_token` | from the model's configuration (null for dense models) |
| `partial` | null for a complete file; `{"layers": [...]}` for a test file holding only those decoder layers (with `"ends": true` it also holds every tensor outside the decoder layers). A reader MUST NOT treat a partial file as a model unless asked |
| `cut` | absent unless the file is a layer cut of another file (such a file is also `partial`): `layers` (decoder layers kept), `of` (the source's decoder-layer count), `source_header_sha256`, `source_signature`, `source_bytes`, and with records left out on request `dropped` = {pattern: count}; every kept record's payload and `tensor_sha256` are the source's; information only, not a model |

Per-tensor converter error statistics are stored outside the header in `fitq_stats.json` beside the folder's `.fitq`
weights file (canonical JSON `{"stats": …}`), listed in `meta.source_files` so its bytes remain covered by
`meta.signature`.

#### 4.2.3 `names`: the model's own part names

| key | type | value |
|---|---|---|
| `names` | object (required) | `layers` (the decoder-layer prefix, the text before `<l>.`), `experts` (the routed experts' module inside a layer, the text between `<l>.` and `.<e>.gate_up`), `embedding` (the embedding record's name), `head` (the output layer's record name) |

There are no implicit model-name defaults in FITQ: every writer MUST write `meta.names` explicitly with all four
non-empty string keys (`embedding`, `experts`, `head`, `layers`; examples: Annex A.2). A reader MUST read record names
from `meta.names` and MUST refuse a file whose `meta.names` is absent or not an object of exactly these four non-empty
string keys.

Drafting layers that a checkpoint keeps under the layer prefix after its decoder layers (example: Annex A.2) are
recognised by their role `mtp` (§8.1) and a layer index ≥ the configuration's decoder-layer count.

#### 4.2.4 `drafter`: drafter files

A drafter file holds a speculative-decoding drafter made for a target model architecture (or optionally pinned to one
specific quantized target file): a standalone drafter checkpoint or a drafter built into a model's own checkpoint
(examples: Annex A.2). Every record keeps its checkpoint name and has role `drafter`; `meta.names.layers` is the
drafter's own layer prefix. Drafter linear matrices support both `plain8` and FITQ `packed` trellis codes
(`t4`, `t5`, `t6`, with `t6` as the flagship default), rotated per §7 (one input sign vector per matrix or shared input
group); every other tensor is `exact`. The file is complete on its own (`partial` null).

| key | type | value |
|---|---|---|
| `drafter` | object (absent in every other file) | `target` {`model_type` (required non-empty string: the target model's `meta.model.model_type`), `config_sha256` (required 64 lowercase hex digits: the target model's `meta.model.config_sha256`), and optional `weights_sha256` (64 lowercase hex digits: the target file's `weights_sha256`, §4.2.1; omitted by default for generic base-model drafters and written only when pinned to one specific quantized target)}; `source` {`config_sha256`, `config`, `headers_sha256`, `prefix` (tensor-name prefix of a built-in drafter; empty for a standalone one)}; `linear` (`plain8`, `t4`, `t5`, or `t6`; flagship default `t6`); `linear_re` (the pattern selecting the matrices); `statistics` (null or calibration summary) |

An engine that loads a drafter file MUST check the pair and MUST refuse it otherwise:

- `drafter.target.model_type` MUST equal the target's `meta.model.model_type`, and `drafter.target.config_sha256` MUST
  equal the target's `meta.model.config_sha256`. A drafter missing either key (or with a malformed value) is refused.
- When optional `drafter.target.weights_sha256` is present, it MUST ALSO equal the `weights_sha256` of the target file
  it serves, so a header-only update of the target keeps a pinned pair and a changed record or payload byte breaks it.
  When absent, the drafter pairs generically with any FITQ quantization of the matching `(model_type, config_sha256)`
  target model.

### 4.3 Tensor records

| key | type | meaning |
|---|---|---|
| `kind` | string | §5 |
| `layer` | integer | information: l for a tensor named `<layer prefix><l>.…` or a sign vector keyed `L<l>.…`; −1 otherwise |
| `role` | string | information (§8.1) |
| `shape` | array of integers | the logical shape (for matrices `[N, K]`) |
| `parts` | object | part name → `[offset, nbytes]` (§3.3); part names per kind are fixed by §5 |

A record has exactly these keys plus its kind's keys (§5). A reader meeting a kind, code type, dtype, key or part it
does not know treats that record as unknown (§11.1).

## 5. Storage kinds

Overview of the six orthogonal FITQ storage kinds (`packedrow` handles lookup-table rows in all seven FITQ
code types, and `t6` handles 6-bit matrices):

| kind | what | basis | reader requirement |
|---|---|---|---|
| `packed` | matrix in a FITQ trellis code type (§6) | rotated | MUST read |
| `plain8` | matrix, 8 bits per weight | rotated | MUST read |
| `int8row` | lookup table, 8-bit rows (the default for embeddings) | original | MUST read |
| `packedrow` | lookup table, rows in any FITQ code type (`t2` … `t6`) | original | MUST read |
| `exact` | any tensor as shipped | original | MUST read |
| `signs` | one sign vector of a rotation | — | MUST read |

### 5.1 `packed`: a matrix in a code type

Keys:

| key | type | meaning |
|---|---|---|
| `code` | string | FITQ code type (§6: `t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`) |
| `effort` | string | information: the converter's effort label |
| `unit` | real | the unit of §6.7; MUST be finite, positive and exactly an fp32 value |
| `centre` | real | redundant copy of the code type's centre (§6.1); MUST equal it |
| `L`, `kS`, `V` | integer | redundant copies of the code type's constants; MUST equal them |
| `rot_in`, `rot_out` | integer | Hadamard block sizes (§7): powers of two dividing K and N; 1 = no rotation on that side |
| `sign_in` | string or null | name of the input `signs` record; null if and only if `rot_in` = 1 |

Shape `[N, K]`, N and K positive multiples of 16 (no padding, no partial tiles).

Parts:

- `streams`: the streams of all tiles. Tile (i, j) covers rows 16i … 16i+15 and columns 16j … 16j+15 of W̃. Tiles are
  stored in row-major tile order (index i·(K/16) + j); each tile is its code type's W u32 words (§6.1), little-endian.
  nbytes = (N/16)·(K/16)·W·4.
- `s_row`: fp16 row scales `[N]`, each finite and non-zero. nbytes = 2N.
- `out_signs`: the output-side sign bits, N bits in the layout of §5.5; present if and only if `rot_out` > 1.
  nbytes = 4·⌈N/32⌉.

Every record carries its own code type, unit and effort, so one file may give every matrix (and every routed expert
of a layer, §8.2) its own code type and width.

### 5.2 `plain8`: a matrix at 8 bits per weight

Keys `rot_in`, `rot_out`, `sign_in` (as §5.1). Shape `[N, K]`, N and K positive multiples of 16. Parts: `u8` = the
bytes u of W̃ `[N, K]` row-major (every value 0 … 255 legal; q = u − 128), nbytes = N·K; `s_row` = fp16 `[N]`, finite
and non-zero, nbytes = 2N; `out_signs` as §5.1. Rotated weight: w̃[r, c] = fl32(fl32(s_row[r]) · fl32(u[r, c] − 128)).

### 5.3 `int8row`: a lookup table with 8-bit rows

No further keys. Shape `[R, d]`. Parts: `scale` = fp16 `[R]`, finite and non-zero, nbytes = 2R; `u8` = `[R, d]`
row-major, nbytes = R·d (every value 0 … 255 legal; q = u − 128, unified with `plain8`). Value: e[r, c] =
fl32(fl32(scale[r]) · fl32(u[r, c] − 128)). No rotation. *Converter rule:* scale = fp16(absmax / 127) of the row,
values RNE; a row whose scale underflows to 0 in fp16 gets scale 2⁻¹⁴ and all u = 128, so it decodes to exactly 0.

### 5.4 `exact`: a tensor as shipped

Key `dtype` (string), the source tensor's safetensors dtype: `BOOL`, `U8`, `I8`, `U16`, `I16`, `U32`, `I32`, `U64`,
`I64`, `F16`, `BF16`, `F32`, `F64`, `F8_E4M3`, `F8_E5M2` (item sizes 1, 1, 1, 2, 2, 4, 4, 8, 8, 2, 2, 4, 8, 1, 1
bytes; `BOOL` bytes are 0 or 1; `F8_E4M3` / `F8_E5M2` are the OCP 8-bit float formats E4M3 (no infinities; S.1111.111
is NaN) and E5M2 (IEEE-style)). Values are stored as shipped, NaN and infinities included. Where a reader needs fp32
(§9) it converts with RNE. Shape: the original shape, any rank (a 0-dimensional tensor has shape `[]` and one
element). Part `data`: the values row-major, little-endian, nbytes = product(shape) · item size.

### 5.5 `signs`: one sign vector

Keys `n` (integer = `shape[0]`, ≥ 1) and `block` (the Hadamard block size the vector is used with, a power of two
dividing n). Shape `[n]`. Part `bits`: ⌈n/32⌉ u32 words, nbytes = 4·⌈n/32⌉; sign i is bit (i mod 32) of word i ÷ 32;
bit value 1 means the coordinate is multiplied by −1, 0 means +1; unused high bits of the last word are 0. An
`out_signs` part (§5.1) has the same layout. Every matrix naming the record in `sign_in` has K = n and `rot_in` =
`block`.

### 5.6 `packedrow`: a lookup table with rows in any FITQ code type

Keys `code` (any FITQ code type of §6.1: `t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, or `t6`), `effort`, `unit`,
`centre`, `L`, `kS`, `V` (as §5.1). Shape `[R, d]`, `d` a positive multiple of 32.

A row is cut into ⌊d/256⌋ full pieces of 256 values followed by one tail piece of r = d mod 256 values (only if r > 0).
A full piece is one stream of the code type's W words (as a tile). The tail piece has n = r / 4 steps (a multiple of 8
steps) and occupies w_t = ⌈(n · kS) / 32⌉ u32 words (for both monolithic §6.2 and split-trellis §6.3 layouts: for
split-trellis codes, W_c + W_f = ⌈(n · kS) / 32⌉ for every r = 32·m, with zero fine pad bits). Every piece is decoded
on its own as a ring of its r values (§6.1, §6.2, §6.3), with phase = the step index within the piece and step t
holding values 4·t … 4·t + 3. All unused pad bits in a tail piece (monolithic trailing bits for `t2p5` and split-trellis
coarse trailing bits for `t3p5`, §6.3) MUST be zero. Row stride S = ⌊d/256⌋ · W + w_t words: full piece p occupies
words W·p … W·p + W − 1 of the row, the tail piece the row's last w_t words, rows one after the other.

Parts: `scale` = fp16 `[R]`, finite and non-zero, nbytes = 2R; `streams` = R · S u32 words, nbytes = 4·R·S. Value of
q in row r: §6.7 with s_row = scale[r]. No rotation. *Converter rule:* scale = fp16(RMS of the row); the states come
from the code type's own tail-biting encoder.

Information: a worked example of tail pad bits for rows with d = 160 is in Annex A.5.

## 6. Code types

### 6.1 Streams, states and tiles

FITQ defines seven code types (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`), all with `V = 4` values per step and
phase period 4. A stream holds `n = n_values / 4` steps (64 steps for a 16 × 16 tile of 256 values; `8·m` steps for a
`packedrow` tail piece of `32·m` values) in `⌈(n · kS) / 32⌉` little-endian u32 words (`W` words for a
256-value tile). Two stream layouts are used:

- **Monolithic stream** (`t2`, `t2p5`, `t3`, §6.2): one circular bit-stream of `B = n · kS` bits in `⌈B / 32⌉` u32
  words. **Stream bit x** (0 ≤ x < B) is bit `31 − (x mod 32)` of word `x ÷ 32` (most significant bit first). Positions
  outside `0 … B − 1` are taken modulo `B` (tail-biting). Step `t` (`0 ≤ t < n`) reads the `L`-bit state window `s_t`
  ending just before bit `(t + 1) · kS` (bits `(t + 1) · kS − L … (t + 1) · kS − 1` modulo `B`, oldest MSB, newest LSB).
- **Split-trellis stream** (`t3p5`, `t4`, `t5`, `t6`, §6.3): `W_c = ⌈(n · kS_c) / 32⌉` words holding a circular
  MSB-first coarse bit-stream of `B_c = n · kS_c` bits (step `t` reads the `L`-bit coarse state ending just before bit
  `(t + 1) · kS_c` modulo `B_c`), followed immediately by `W_f` words holding planar byte-lane uncoded fine bits (`f`
  bits per weight, total `kS = kS_c + 4·f` bits per 4-weight step; `W_c + W_f == ⌈(n · kS) / 32⌉` for every legal
  `n_values = 32·m`).

The code type maps step `t` (state `s_t`, phase `t mod 4`, and fine word for split-trellis codes) to a 32-bit **value
word** `r_t`; the step's 4 values are `q_{t,v} = (r_t >> 8v) & 255` for `v = 0 … 3`. **Tile order:** value index
`p = 4·t + v` is weight `(p ÷ 16, p mod 16)` of the tile, i.e. row `p ÷ 16`, column `p mod 16` (a step holds 4
consecutive columns of one row).

Every bit pattern of a 256-value tile stream is a legal stream (zero pad bits on all 256-value tiles; unused pad bits
on short `packedrow` tail rings MUST be zero, §5.6, §6.3).

| code type | bits | V | L | kS (`kS_c+4f`) | W (`W_c+W_f`) | phase period | centre c | family |
|---|---|---|---|---|---|---|---|---|
| `t2` | 2 | 4 | 32 | 8 | 16 | 4 | 32347 / 256 = 126.35546875 | `SyAv` (§6.2) |
| `t2p5` | 2.5 | 4 | 32 | 10 | 20 | 4 | 32347 / 256 = 126.35546875 | `SyAv` (§6.2) |
| `t3` | 3 | 4 | 32 | 12 | 24 | 4 | 32347 / 256 = 126.35546875 | `SyAv` (§6.2) |
| `t3p5` | 3.5 | 4 | 24 | 14 (`6+8`) | 28 (`12+16`) | 4 | 5376 / 256 = 21.0 | split-trellis `Q2` (§6.3) |
| `t4` | 4 | 4 | 32 | 16 (`8+8`) | 32 (`16+16`) | 4 | 7296 / 256 = 28.5 | split-trellis `Q3` (§6.3) |
| `t5` | 5 | 4 | 32 | 20 (`8+12`) | 40 (`16+24`) | 4 | 29312 / 256 = 114.5 | split-trellis `Q3` (§6.3) |
| `t6` | 6 | 4 | 32 | 24 (`8+16`) | 48 (`16+32`) | 4 | 28800 / 256 = 112.5 | split-trellis `Q3` (§6.3) |

Code types are named by their (case-sensitive) string; there are no code-type numbers. **Must-read in 1.0:** all seven
code types (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`) and all six storage kinds (`packed`, `plain8`, `int8row`,
`packedrow`, `exact`, `signs`). A reader that meets
any other code type or kind treats that record as unknown (§11.1: skips when not needed, refuses by name when needed).
FITQ writers emit ONLY these seven code types and the storage kinds of §5.

### 6.2 `t2`, `t2p5`, `t3`: unified `SyAv` family (2, 2.5, 3 bits)

All three low-bit codes (`t2`, `t2p5`, `t3`) share one 3-instruction `V = 4`, `L = 32` `SyAv` decoder and one
4-constant table `K` (phase `t mod 4`, `centre = 32347 / 256 = 126.35546875`):

    K = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED),   M = 0x87878787

For state `x` (32 bits) at step `t`:

    r1 = x · K[t mod 4]
    r  = (r1 & M) · 0x11 + r1                             (all u32, wrapping)

Values: the four bytes of `r` (byte 0 = weight 0 of the step). Only the step width `kS` differs across `t2` (`kS = 8`),
`t2p5` (`kS = 10`), and `t3` (`kS = 12`). **All-zero invariant:** an all-zero stream decodes identically to
`q[0 … n_values − 1] == 0`.

### 6.3 `t3p5`, `t4`, `t5`, `t6`: unified `V = 4` split-trellis family (3.5, 4, 5, 6 bits)

All four mid/high-bit codes (`t3p5`, `t4`, `t5`, `t6`) share one zero-`dp4a`, `V = 4` split-trellis decoder and one
8-constant odd-multiplier table `FITQ_K0` / `FITQ_K1` (phase `t mod 4`):

    FITQ_K0[4] = { 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 }
    FITQ_K1[4] = { 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 }

| code type | bits | V | coarse | L | `kS_c` | `f` | `sc` | `delta` | W (`W_c + W_f`) | q range | centre (`c256/256`) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `t3p5` | 3.5 | 4 | `Q2` | 24 | 6 | 2 | 1 | 4 | 28 (`12 + 16`) | 0 … 42 | 5376 / 256 = 21.0 |
| `t4` | 4.0 | 4 | `Q3` | 32 | 8 | 2 | 1 | 4 | 32 (`16 + 16`) | 0 … 57 | 7296 / 256 = 28.5 |
| `t5` | 5.0 | 4 | `Q3` | 32 | 8 | 3 | 4 | 7 | 40 (`16 + 24`) | 0 … 229 | 29312 / 256 = 114.5 |
| `t6` | 6.0 | 4 | `Q3` | 32 | 8 | 4 | 4 | 3 | 48 (`16 + 32`) | 0 … 225 | 28800 / 256 = 112.5 |

For any ring of `n_values = 32 · m` values (`n_steps = n_values / 4 = 8 · m`; `n_values = 256` for a `16 × 16` tile):

1. **Coarse sub-stream `w[0 … W_c − 1]`:** holds `B_c = n_steps · kS_c` bits in `W_c = ⌈B_c / 32⌉` little-endian u32
   words, MSB-first, tail-biting modulo `B_c` (§6.1). The `32 · W_c − B_c` lowest bits of `w[W_c − 1]` are coarse pad
   bits and MUST be zero (zero pad bits on all 256-value tiles; `t3p5` `ring 160` has 16 pad bits in `w[7]`; `t3p5`
   `ring 32` has 16 pad bits in `w[1]`). Step `t` reads the `L`-bit coarse window `x` ending just before bit
   `(t + 1) · kS_c` modulo `B_c`.
2. **Planar fine sub-stream `wf = w + W_c` (`W_f` u32 words):** byte lane `v ∈ {0, 1, 2, 3}` holds the `f`-bit uncoded
   fine value for weight `4·t + v` (row-major tile order), with zero fine pad bits for every legal `n_values = 32·m`:
   - **`f = 2` (`t3p5`, `t4`), `W_f = n_steps / 4`:** 4 steps per word; `f_t = (wf[t >> 2] >> (2·(t & 3))) & 0x03030303`.
   - **`f = 3` (`t5`), `W_f = 3·n_steps / 8`:** 8 steps per 3-word group `g = t >> 3`, `s = t & 7` (`u0 = wf[3g]`,
     `u1 = wf[3g+1]`, `u2 = wf[3g+2]`):
     - `s = 0`: `u0 & 0x07070707`; `s = 1`: `(u0 >> 3) & 0x07070707`
     - `s = 2`: `u1 & 0x07070707`; `s = 3`: `(u1 >> 3) & 0x07070707`
     - `s = 4`: `u2 & 0x07070707`; `s = 5`: `(u2 >> 3) & 0x07070707`
     - `s = 6`: `((u0 >> 6) & 0x03030303) | ((u1 >> 4) & 0x04040404)`
     - `s = 7`: `((u1 >> 7) & 0x01010101) | ((u2 >> 5) & 0x06060606)`
   - **`f = 4` (`t6`), `W_f = n_steps / 2`:** 2 steps per word; `f_t = (wf[t >> 1] >> (4·(t & 1))) & 0x0F0F0F0F`.
3. **Coarse SWAR kernel & combination (all u32, wrapping):**

    Q2 (t3p5):       A = x · FITQ_K0[t & 3]
                     c = (A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F)                      (1 mul; 0 … 30)
    Q3 (t4, t5, t6): A = x · FITQ_K0[t & 3];   B = x · FITQ_K1[t & 3]
                     c = (A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F) + (B & 0x0F0F0F0F)   (2 muls; 0 … 45)
    r_t = sc · c + delta · f_t

   Every byte lane stays in `0 … q_max ≤ 255` with zero cross-byte carry. **All-zero invariant:** an all-zero stream
   decodes identically to `q[0 … n_values − 1] == 0`.

Why these shapes: every FITQ value word above uses only 32-bit integer multiplies, shifts, masks, and additions —
zero `dp4a` instructions and zero lookup tables — producing 4 packed uint8 weights per step on both NVIDIA CUDA and
Apple Metal GPUs.

### 6.6 Reference code (normative; C99)

The code below is the complete FITQ reference decoder. It has no `main`; compiled with
`-std=c99 -O2 -Wall -Wextra -Werror` together with a driver that reads §6.8, it reproduces every test vector. It
assumes a compiler that evaluates `float` arithmetic in fp32 (FLT_EVAL_METHOD 0: every x86-64 and arm64 compiler by
default).

<!-- spec-c:begin -->
```c
#include <stdint.h>
#include <string.h>

/* Stream bit x of a stream of B bits: bit 31 - (x mod 32) of word x / 32, circular (tail-biting) modulo B. */
static uint32_t stream_bit(const uint32_t *w, long B, long x) {
    x %= B;
    if (x < 0) x += B;
    return (w[x >> 5] >> (31 - (x & 31))) & 1u;
}

/* The L-bit state window ending before stream bit e: bits e-L .. e-1, oldest bit most significant. */
static uint32_t window(const uint32_t *w, long B, long e, int L) {
    uint32_t s = 0;
    for (int i = 0; i < L; i++) s = (s << 1) | stream_bit(w, B, e - L + i);
    return s;
}

/* 6.2: unified low-bit SyAv family (t2, t2p5, t3) */
static uint32_t word_syav(uint32_t x, int t) {
    static const uint32_t K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    uint32_t r1 = x * K[t & 3];
    return (r1 & 0x87878787u) * 0x11u + r1;
}

/* 6.3: FITQ unified V = 4 split-trellis family (t3p5, t4, t5, t6) */
static const uint32_t FITQ_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static const uint32_t FITQ_K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

static uint32_t fitq_coarse_q2(uint32_t x, int phase) {
    uint32_t A = x * FITQ_K0[phase & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}

static uint32_t fitq_coarse_q3(uint32_t x, int phase) {
    uint32_t A = x * FITQ_K0[phase & 3], B = x * FITQ_K1[phase & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

static uint32_t fitq_fine_word(const uint32_t *wf, int t, int f_bits) {
    if (f_bits == 2) return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    if (f_bits == 3) {
        int g = t >> 3, s = t & 7;
        switch (s) {
            case 0: return wf[3 * g + 0] & 0x07070707u;
            case 1: return (wf[3 * g + 0] >> 3) & 0x07070707u;
            case 2: return wf[3 * g + 1] & 0x07070707u;
            case 3: return (wf[3 * g + 1] >> 3) & 0x07070707u;
            case 4: return wf[3 * g + 2] & 0x07070707u;
            case 5: return (wf[3 * g + 2] >> 3) & 0x07070707u;
            case 6: return ((wf[3 * g + 0] >> 6) & 0x03030303u) | ((wf[3 * g + 1] >> 4) & 0x04040404u);
            default: return ((wf[3 * g + 1] >> 7) & 0x01010101u) | ((wf[3 * g + 2] >> 5) & 0x06060606u);
        }
    }
    if (f_bits == 4) {
        uint32_t u = wf[t >> 1];
        return (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
    return 0u;
}

typedef struct {
    const char *name;
    int bits, V, L, kS, W;
    int32_t centre256;          /* centre c = centre256 / 256 */
    uint32_t (*word)(uint32_t x, int t);   /* monolithic codes; NULL for split-trellis */
    int kS_c, f_bits, is_q2;    /* split-trellis parameters (f_bits == 0 for monolithic; is_q2: 1=Q2, 0=Q3) */
    uint32_t sc, delta;
} code_type;

static const code_type CODE_TYPES[] = {
    {"t2",   2, 4, 32,  8, 16, 32347, word_syav, 0, 0, 0, 0u, 0u},
    {"t2p5", 2, 4, 32, 10, 20, 32347, word_syav, 0, 0, 0, 0u, 0u},
    {"t3",   3, 4, 32, 12, 24, 32347, word_syav, 0, 0, 0, 0u, 0u},
    {"t3p5", 3, 4, 24, 14, 28,  5376, 0,         6, 2, 1, 1u, 4u},
    {"t4",   4, 4, 32, 16, 32,  7296, 0,         8, 2, 0, 1u, 4u},
    {"t5",   5, 4, 32, 20, 40, 29312, 0,         8, 3, 0, 4u, 7u},
    {"t6",   6, 4, 32, 24, 48, 28800, 0,         8, 4, 0, 4u, 3u},
};

static const code_type *code_type_by_name(const char *name) {
    for (int i = 0; i < (int)(sizeof CODE_TYPES / sizeof CODE_TYPES[0]); i++)
        if (strcmp(CODE_TYPES[i].name, name) == 0) return &CODE_TYPES[i];
    return 0;   /* unknown code type: the reader skips the record, or refuses it when needed (11.1) */
}

/* Return 0 iff nvals is a positive multiple of 32 and all pad bits of the ring are zero (5.6, 6.3); non-zero otherwise. */
static int check_pad_bits(const code_type *c, const uint32_t *w, int nvals) {
    if (nvals <= 0 || (nvals & 31)) return 3;
    int n_steps = nvals / c->V;
    if (c->f_bits) {
        long B_c = (long)n_steps * c->kS_c;
        int W_c = (int)((B_c + 31L) / 32L);
        int cpad = (int)(32L * W_c - B_c);
        return (cpad && (w[W_c - 1] & ((1u << cpad) - 1u))) ? 1 : 0;
    }
    long B = (long)n_steps * c->kS;
    int nw = (int)((B + 31L) / 32L);
    int pad = (int)(32L * nw - B);
    return (pad && (w[nw - 1] & ((1u << pad) - 1u))) ? 1 : 0;
}

/* Decode one ring of nvals values (nvals = 32*m; 256 for a 16x16 tile). */
static void decode_ring(const code_type *c, const uint32_t *w, int nvals, uint8_t *q) {
    int n_steps = nvals / c->V;
    if (c->f_bits) {
        long B_c = (long)n_steps * c->kS_c;
        int W_c = (int)((B_c + 31L) / 32L);
        const uint32_t *wf = w + W_c;
        for (int t = 0; t < n_steps; t++) {
            uint32_t x = window(w, B_c, (long)(t + 1) * c->kS_c, c->L);
            uint32_t cv = c->is_q2 ? fitq_coarse_q2(x, t) : fitq_coarse_q3(x, t);
            uint32_t fv = fitq_fine_word(wf, t, c->f_bits);
            uint32_t r = c->sc * cv + c->delta * fv;
            for (int v = 0; v < 4; v++) q[4 * t + v] = (uint8_t)(r >> (8 * v));
        }
        return;
    }
    long B = (long)n_steps * c->kS;
    for (int t = 0; t < n_steps; t++) {
        uint32_t r = c->word(window(w, B, (long)(t + 1) * c->kS, c->L), t);
        for (int v = 0; v < c->V; v++) q[t * c->V + v] = (uint8_t)(r >> (8 * v));
    }
}

static void decode_tile(const code_type *c, const uint32_t *w, uint8_t q[256]) { decode_ring(c, w, 256, q); }

/* fp16 bits -> fp32 (exact, subnormals included) */
static float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31u, m = h & 1023u, f;
    if (e == 31) f = s | 0x7F800000u | (m << 13);
    else if (e) f = s | ((e + 112) << 23) | (m << 13);
    else if (!m) f = s;
    else { e = 113; while (!(m & 1024u)) { m <<= 1; e--; } f = s | (e << 23) | ((m & 1023u) << 13); }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

/* Rotated-basis weight of one packed value (6.7): q from decode_tile, unit from the tensor record, s_row fp16 bits. */
static float packed_weight(const code_type *c, uint8_t q, double unit, uint16_t s_row) {
    float v = ((float)q - (float)(c->centre256 / 256.0)) * (float)unit;
    return v * f16_to_f32(s_row);
}
```
<!-- spec-c:end -->

### 6.7 Value arithmetic (q → rotated weight)

For a record with code type T (centre c), its `unit` and row scale s_row[r] (fp16, converted exactly to fp32), the
rotated-basis weight of value q in row r is, for every code type:

    w̃ = fl32( fl32( fl32( fl32(q) − c ) · unit ) · s_row )

i.e. `((float)q - (float)c) * (float)unit * s_row` evaluated left to right in fp32. The unit is stored per record
(readers never look it up) and MUST be exactly representable in fp32.

Default `e = 1` units the FITQ converter writes (information; the file's value is what counts):

| code type | effort (`e=1` / default `keep`) | unit stored | fp32 bits |
|---|---|---|---|
| `t2` | 1x (2048) | 0.01878814958035946 | 0x3C99E99B |
| `t2p5` | 1x (512) | 0.020539404824376106 | 0x3CA84241 |
| `t3` | 1x (128) | 0.02089974470436573 | 0x3CAB35F1 |
| `t3p5` | `e=1` (1024) | 0.14546477794647217 | 0x3E14F4B8 |
| `t4` | `e=1` (1024) | 0.12019883841276169 | 0x3DF62ACF |
| `t5` | `e=1` (1024) | 0.033017490059137344 | 0x3D073D59 |
| `t6` | `e=1` (1024) | 0.036778420209884644 | 0x3D16A4F8 |

### 6.8 Test vectors

Stream words: for 256-value tiles, the u32 sequence of xorshift32 started at `x = 0x12345678` (each word: `x ^= x << 13;
x ^= x >> 17; x ^= x << 5; output x`), taking the first `W` words of that sequence (`16` `t2`, `20` `t2p5`, `24` `t3`,
`28` `t3p5`, `32` `t4`, `40` `t5`, `48` `t6`). Notation: `words` = the u32 words in hex, in word order; `unit f32:` =
the fp32 bit pattern of the unit; `srow` = the fp16 bits of `s_row`; `q[0:64]` (or `q[0:32]` for `ring 32`) = the first
values in tile (ring) order; `sum` = Σ q_p over all the ring's values; `check` = Σ (p+1) · q_p mod 2^32 over all values,
hex; `w[0:8]` = fp32 bits of the rotated weights of the first 8 values (§6.7) with that unit and `s_row`. Items: one
256-value tile for each of the seven FITQ code types plus `ring 160` and `ring 32` short rings exercising
monolithic pad bits (`t2p5`) and split-trellis coarse pad bits (`t3p5`) with zero fine pad bits across all legal
`32·m` rings (19 vectors total).

<!-- vectors:begin -->
```text
code t2
unit f32:3C99E99B
srow 3555
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
q[0:64]  18 167 117 147  24 207 108  84  92  96 125 129  82 183 223  66
q[0:64]  54  76  73  41 142 204 104 135 168 135  16  89 222  27 166 134
q[0:64] 120 120  85 160  32  40 111  57 120 105  44  59 184 162 184 105
q[0:64] 174   0  65 115 102 133  77 121 176  99  91 170  56   9  66  40
sum 32953
check 0043D88E
w[0:8] BF2DADD8 3E824B99 BD6FEDC0 3E045C8C BF240FD8 3F014321 BDEB5EDD BE87C7B6

code t2p5
unit f32:3CA84241
srow 3555
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94
q[0:64] 148  86 115 106  90  81 219 165 106  71  83 228 130 106 159 126
q[0:64] 120 112  72  65 108  16 148  83  84 174 128 106  32 195  98  79
q[0:64] 170 143 121  73  72 104 148 220 112 229 148 222 128 116 104 124
q[0:64] 206  62 121 104  54  80  63 122  66   0 246 183 104 105 100  44
sum 31815
check 003F11F1
w[0:8] 3E17B545 BE8D6D5D BD9F2EBE BE0EAC46 BE7ED16F BE9EF32B 3F22568A 3E876E60

code t2p5 ring 160
words F41BFF65 F514495E FBC95F61 D487F913 5F1414E1 6C831E85 E5249CAC A095D974
words 6CD1C189 C8F9B4D9 323F96E8 DCBC25B9 596E0000
q[0:64]  48  91 215 128 182 173  77 129  26 220 116 159  98  81 159  51
q[0:64] 222 171 126  67 106 127 127   9 196 120  94 152 106 164 175 126
q[0:64] 142 120 135  54 114  98 126 135  98  97  63 133  90 229 123 158
q[0:64]  62  78 133  89 130  81  65 165 202 106  81 142 162  66 185 140
sum 20388
check 00199276

code t2p5 ring 32
words 87985AA5 155B24A3 48200000
q[0:32] 148 166 115 121  90  81 155  79 106  71  83 228 130 106 159 126
q[0:32] 120 112  72  65 108  16 148  83  84 174 128 106  32 195  98  79
sum 3584
check 0000DE96

code t3
unit f32:3CAB35F1
srow 3555
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94 2D54BEBF EAE37C3E 29FB2F0C CF4BA921
q[0:64] 246 172 230 149 124 140 148 104  18  62  26 238 182 120  57  90
q[0:64] 204 109 185 117  72 174 144 199 214  54 122 117 184 162 184 105
q[0:64] 162 150 128  88 112 183  35 139 206 122  24 166  84 183 206 126
q[0:64]  72 211 110 115  58 118 135 102 148 156 155 117  90  60 165 180
sum 33981
check 0040FF36
w[0:8] 3F5553CD 3EA2C4EE 3F38CC96 3E21806D BC8664F3 3DC2A06B 3E1A5E9F BE1F70A7

code t3 ring 160
words ECDB3505 C501D738 0333B1AB D5DB8E28 27C558C7 17622B89 10777280 3AC6BFF3
words 4A2D848F AD3F23F1 6165CD71 C1BBA394 0CE65770 070EBAF4 DA5A095C
q[0:64]  62 137 138  56 138  92 110 153  96  71 164 148 194 205  96  97
q[0:64] 138 122 145 156  54  18 177 221 126 189 104 203 198 156  68 183
q[0:64] 174 154 120 161 116  99 114  50 132 107  96  72 114  36  51  71
q[0:64]  88 126 187 141 142 144 220 159  36 191  81  41 170  93  79  43
sum 20040
check 0018BCCD

code t3 ring 32
words 87985AA5 155B24A3 4820F4C4
q[0:32] 246 124 135 107 124 140 148 190  18  62  26 238 182 120  57  90
q[0:32] 204 109 185 117  72 174 144 199 214  54 122 117 184 162 184 105
sum 4353
check 00011CC9

code t3p5
unit f32:3E14F4B8
srow 3555
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94 2D54BEBF EAE37C3E 29FB2F0C CF4BA921
words F79556D6 F4B8B651 AC2E0A68 C104A7F9
q[0:64]   6  14  24  21  13  13  39  31  21  26  26  18  26  27  29  20
q[0:64]  19  25  33  13  21  31  15  29  20  23  26  20   8  20  21  25
q[0:64]  29  17  21  28  26  39  20  27  21  17  13   9  33  21  13  19
q[0:64]  21  17  24  20  24  31  24  27  16  15  25  27  28  22  22  16
sum 5395
check 000A6906
w[0:8] BF3A2642 BEADBD4F 3E14EB69 00000000 BEC68F36 BEC68F36 3F5F611D 3EF83304

code t3p5 ring 160
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5180000
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D
q[0:64]  18  27  15  23  17   9  14   2  21  26  34  17  26  27  25  20
q[0:64]  19  29  33  17  17  31  11  33  20  15  30  20   8  12  25  25
q[0:64]  21  13  25  32  30  39  28  23  33  29  25  17  33   9   9  15
q[0:64]  17  17  28  20  24  23  28  35  20  15  21  15  36  14  10   8
sum 3394
check 00042672

code t3p5 ring 32
words 87985AA5 155B0000 4820F4C4 81B3AC98
q[0:32]  10  14   5  20  17  14   4  33  13  30  12  10  30  35  21  12
q[0:32]  15  17  41  13  25  35  11  25  20  23  30   8  16  16  25  33
sum 633
check 00002C29

code t4
unit f32:3DF62ACF
srow 3555
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94 2D54BEBF EAE37C3E 29FB2F0C CF4BA921
words F79556D6 F4B8B651 AC2E0A68 C104A7F9 EA8E0D84 4CED9B7B 0FD213FA F803D0AC
q[0:64]  32  31  20  36  16  31  45  43  21  28  22  14  34  26  31  39
q[0:64]  36  29  31  33  37  17  30  40  17  39  31  23  26  39  26  25
q[0:64]  25  39  42  34  14  12  24  22  22  26  25  23  48  36  36  47
q[0:64]  17  25  20  27  18  30  11  20  31  52  29  33  36  39  31  13
sum 7444
check 000E8E63
w[0:8] 3E0F8FFF 3DCD16DA BEAE536D 3E99D124 BF002E49 3DCD16DA 3F2932DA 3F14B092

code t4 ring 160
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94
q[0:64]  24  19  34  17  24  39  41  35  29  40  34  30  38  22  31  31
q[0:64]  32  21  35  33  33  21  34  40  25  39  27  15  30  31  18  17
q[0:64]  21  27  42  22   6  16  36  30  30  34  37  27  44  32  32  47
q[0:64]  21  25  24  31  18  30  11  24  31  48  37  45  28  39  23   9
sum 4656
check 0005B47D

code t4 ring 32
words 87985AA5 155B24A3 4820F4C4 81B3AC98
q[0:32]  24  12  13  37  20  31  35  26  17  40  30  21  38  34  23  31
q[0:32]  32  17  35  29  33  29  22  28  17  39  39  15  26  39  26  21
sum 879
check 000039F6

code t5
unit f32:3D073D59
srow 3555
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94 2D54BEBF EAE37C3E 29FB2F0C CF4BA921
words F79556D6 F4B8B651 AC2E0A68 C104A7F9 EA8E0D84 4CED9B7B 0FD213FA F803D0AC
words C0D42547 CBE00859 9782E8AC 9876B107 8498B3AC CF42219A E555A062 7A60D10E
q[0:64] 110 134 108 163  78 108 139 131 103 133 102  98 125 116 113 143
q[0:64] 135  89 106 149 107  68  88 140  66 131 122 109 121 159 121 101
q[0:64] 112 122 164  88  38  97  96  72 137 146 128  95 193 161 110 175
q[0:64] 110  96 101 122 105 137  56 115 122 181 165 139 119 129 118  78
sum 29464
check 00395CEA
w[0:8] BD4ACF58 3E5BB5F4 BD92794E 3F089D72 BECDA073 BD92794E 3E8A05FF 3E39E8BB

code t5 ring 160
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94 2D54BEBF EAE37C3E 29FB2F0C CF4BA921
words F79556D6
q[0:64]  96  95 137  59 113 157 165 143  68 147 137 130 153 116  99 115
q[0:64] 128  96 134 128 128  96 137 161 101 124 122  95 107 138 100  94
q[0:64] 119 122 171 123  38  83 124 114 130 146 142  88 144 119  96 147
q[0:64]  75 103  94 150  91 123  49 122 136 209 151 132 133 143 125  85
sum 18894
check 00173B1B

code t5 ring 32
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788
q[0:32] 124  76  52 148  64 150 168  79  68 140 109  91 125 123 134 108
q[0:32] 128 117 106 100 107  68 137 154  73 145 108  67 107 131  79  73
sum 3459
check 0000DCD3

code t6
unit f32:3D16A4F8
srow 3555
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94 2D54BEBF EAE37C3E 29FB2F0C CF4BA921
words F79556D6 F4B8B651 AC2E0A68 C104A7F9 EA8E0D84 4CED9B7B 0FD213FA F803D0AC
words C0D42547 CBE00859 9782E8AC 9876B107 8498B3AC CF42219A E555A062 7A60D10E
words 686504EE D7ECB2D2 776C9329 4431F40D 2CBD43F5 1CB79314 3479EBBE 28CBC819
q[0:64] 102 110 116 167  91 120 156 160 107 121 118  98 131 118 119 150
q[0:64] 155  77  98 121 136  92 124 154  64 154 120  60  99 169 108  64
q[0:64] 129 150 148 127  57  81 111  78 130 140 109  90 153 133 138 182
q[0:64] 104 113 113 135  56  94  73  86 111 187 149 177 118 138  88  72
sum 29236
check 0038D490
w[0:8] BE03C81C BCFB0341 3D2FB57B 3F2B009E BE86EB59 3DBC4270 3F087CF8 3F1509EF

code t6 ring 160
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94 2D54BEBF EAE37C3E 29FB2F0C CF4BA921
words F79556D6 F4B8B651 AC2E0A68 C104A7F9 EA8E0D84 4CED9B7B
q[0:64] 120  99 133  79 109 117 149 126  92 127 133 130 149  94  92 120
q[0:64] 128  80 134 136 130  86 121 157  67 154 123  75  75 166  90  61
q[0:64] 102 150 154 124  60  84 132  96 115 143 130  78 162 142 135 185
q[0:64]  74  86 116 147  83 100  52 116 147 169 146 174 139 138 103  78
sum 18658
check 0016F249

code t6 ring 32
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D
q[0:32] 108  60  52 172 100 153 146  84  92 148  97  87 131 118 125 132
q[0:32] 152  89 122 100 124  68  97 133  91 130 132  87  84 166 102  58
sum 3540
check 0000E2CD
```
<!-- vectors:end -->

## 7. Rotation and signs

### 7.1 Hadamard blocks

H_b (b a power of two) is the b × b matrix with entries H_b[i, j] = (−1)^popcount(i & j) / √b (Sylvester order;
symmetric and orthonormal). For a vector of length n and block size b dividing n, `had_b(x)` applies H_b to each
consecutive block x[kb … kb+b−1]. For a sign vector σ ∈ {+1, −1}^n the rotation is R(x) = had_b(σ ⊙ x) (signs first,
then the Hadamard blocks); its inverse is R⁻¹(y) = σ ⊙ had_b(y).

### 7.2 Stored matrix

For a linear with original weight W `[N, K]`, let R_in be the rotation of §7.1 with b = `rot_in` and σ_in = the signs
of record `sign_in` (length K), and R_out the rotation with b = `rot_out` and σ_out = the `out_signs` part (length N);
had_in, had_out are the block-diagonal Hadamard matrices (U = had_in · diag(σ_in), V = had_out · diag(σ_out)). The
file stores W̃ = V W Uᵀ: R_in applied to every row of W, then R_out applied to every column. Hence

    W = diag(σ_out) · had_out · W̃ · had_in · diag(σ_in)        and        W x = R_out⁻¹( W̃ · R_in(x) ).

Block 1 means no rotation on that side and no stored signs (`sign_in` null; no `out_signs` part). `rot_in` is a power
of two dividing K, `rot_out` a power of two dividing N; a reference reader accepts every legal block. **Engines MUST
support** every `rot_in` from 1 to 4,096 and every `rot_out` from 1 to 128 (powers of two dividing K / N); an engine
MAY refuse a record it needs whose block is larger, naming the record. *Converter rule:* `rot_in` = the largest power
of two dividing K, `rot_out` = min(128, the largest power of two dividing N); a recipe meant for an n-card tensor split
keeps whole blocks in each card's share of a cut matrix (`rot_in` divides K / n, `rot_out` divides N / n).

### 7.3 Input groups

Tensors that read the same activation vector share one input sign vector and the same `rot_in`; such tensors form an
**input group**. The groups follow from the architecture: the matrices that multiply one activation vector, e.g. the
q / k / v matrices of an attention layer, the large projections of a linear-attention layer, a dense layer's gate and
up matrices, and, in a mixture-of-experts layer, every routed expert's stacked `gate_up` (§8.2) together with the
shared expert's gate and up matrices (the groups of the reference models: Annex A.4). Every other rotated matrix has
its own input sign vector, including each routed expert's `down`. Output-side signs belong to each tensor. Tensors
that read the un-rotated input (`exact` matrices, the router, the shared-expert gate) are in no group. The sign bits
are data; `meta.seeds.rotation` records how they were drawn.

### 7.4 Original-basis weight

The original-basis weight W is a derived quantity: computed from W̃ (as fp32) in fp64 by the formula of §7.2 and
rounded once to fp32. Readers that sum in a different order may differ on rare elements where terms cancel. The
normative content is the stored values, scales, signs and blocks; the rotated basis is bit-exact. A reader's
original-basis rows conform when, for every row r, max_j |W[r,j] − ref[r,j]| ≤ 2⁻²² · max_j |ref[r,j]| (an all-zero
reference row must match exactly), ref being the fp64 computation above.

## 8. Tensor roles

### 8.1 Roles

`role` is information (§4.3); a reader decodes every record by its kind alone. The table gives the roles the converter
writes and what their tensors are; the tensor names of the reference models are in Annex A.1, and other models map
onto these roles through their converter settings files and give their prefixes in `meta.names`.

| role | the tensors | typical kind |
|---|---|---|
| `attn` | the attention projections (q, k, v, output) of a decoder layer | packed |
| `indexer` | the token-selection projection of a sparse-attention layer (a model-family role) | packed |
| `linear_attn` | the large projections of a linear-attention layer | packed |
| `linear_gate` | the small gate projections of a linear-attention layer | exact |
| `mlp` | the gate / up / down projections of a dense feed-forward layer | packed |
| `shared` | the gate / up / down projections of the shared expert of a mixture-of-experts layer | packed |
| `experts` | the routed experts: per expert one stacked gate-up record `[2I, D]` and one down record `[D, I]` (§8.2) | packed (any code per expert) |
| `router` | the router (gate) matrix and the shared expert's gate | exact |
| `mixer` | the read gates of a model with a gated residual (a model-family role) | packed or `plain8` |
| `mixer_inject` | the write gate of the gated residual (a model-family role) | exact |
| `mixer_final` | the read gate before the output layer (a model-family role) | exact |
| `ple_proj` | the projections of the rows of a lookup-table embedding (a model-family role) | packed or `plain8` |
| `norms` | layer norms, q/k norms, the final norm and the model's other norm weights | exact |
| `exact_misc` | the small non-matrix parameters (convolution kernels, state-space parameters) | exact |
| `embedding` | the token embedding (`meta.names.embedding`) | `int8row` (or `exact`, `packedrow`) |
| `head` | the output layer (`meta.names.head`) | `plain8`, `rot_out` = 1 (or `packed`) |
| `mtp` | every tensor of the multi-token-prediction (drafting) layers, by convention under `mtp.` or under the layer prefix after the decoder layers | matrices packed (`t4` by default), the rest exact; MAY be omitted altogether (`--mtp omit`) when paired with an external drafter (§4.2.4) |
| `vision` | the vision tower | `int8row` for 2D projection weights and `exact` for 1D norms/biases (`--vision int8row`), or all `exact` |
| `table` | lookup-table rows, e.g. n-gram embeddings | `int8row` (or `exact`, `packedrow`) |
| `table_const` | the tables' integer hash constants | exact |
| `drafter` | every tensor of a drafter file (§4.2.4) | `packed` (`t4`, `t5`, or `t6`; flagship default `t6`) or `plain8` matrices, the rest exact |
| `signs` | the sign vectors | signs |

**Lookup tables.** A model may add to the token embedding a large table of rows looked up through hashes of the
preceding tokens (n-gram embeddings; the model of Annex A.5 has one). The format stores the table's rows like any
lookup table (role `table`, any table kind of §5) and its hash constants `exact` (role `table_const`); how rows are
selected and combined is the model's architecture, defined by its own configuration and modelling code, not by this
format. The rows are read, never multiplied (§9.2), so an engine can keep them in host memory and fetch only the rows
a token needs.

Sign vector names are information (any name is legal); the converter uses `L<l>.in.<first linear of the group>`,
`L<l>.in.<experts>.<e>.down`, `HEAD.in.lm_head`, `MTP.in.<module>` and `DRAFT.in.<module>`.

Every matrix role may be stored in any FITQ code type (`t2` … `t6`) or `plain8`; every lookup role in `int8row`,
`packedrow` (any FITQ code type) or `exact`. Which combinations a file uses is a
converter choice, recorded in `meta.recipe`.

### 8.2 Routed experts

Each routed expert e of decoder layer l is two records: `<layer prefix><l>.<experts>.<e>.gate_up` `[2I, D]` (the
expert's gate rows first, then its up rows; row block e of the fused source tensor, or the expert's own `gate_proj`
and `up_proj` stacked) and `<layer prefix><l>.<experts>.<e>.down` `[D, I]`. The prefixes come from `meta.names.layers`
and `meta.names.experts` (§4.2.3). Each record has its own row scales
and output signs; all experts' `gate_up` of a layer share the layer's input sign vector with the shared expert; each
`down` has its own. The experts of one layer, and `gate_up` and `down` of one expert, may
differ in kind and code type.

## 9. Working numbers

Decoding (§5–§7) is exact and normative. How activations meet the weights is the engine's choice. This section
defines the REFERENCE arithmetic, against which quality is measured, and the room an engine has. "A matrix product
with fp32 output" means: products formed exactly, summed in fp32 in an unspecified order (no reduced-precision modes
such as TF32). Where an architecture has a bias, it is added in fp32 before the cast to bf16.

### 9.1 Reference, 16-bit route (A16)

For every matrix (`packed`, `plain8`, `exact`): W = the fp32 original-basis weight (§7.4; an `exact` matrix converted
to fp32); hi = bf16(W), lo = bf16(fl32(W − hi)); with x the bf16 activation vector of one token: y = fl32(x · hiᵀ) +
fl32(x · loᵀ), cast to bf16.

### 9.2 Reference, 8-bit route (A8; `meta.activation_route` = `"a8"`)

For every `packed` or `plain8` matrix with `rot_in` > 1:

1. W_c = the weight in the input-rotated basis (W Uᵀ = diag(σ_out) · had_out · W̃), computed in fp64, rounded to fp32;
   hi / lo split as in §9.1.
2. Per token, with x the bf16 activation vector (the whole vector, also when the matrix is split over several GPUs):
   x_f = fp32(x); x̃ = R_in(x_f) in fp32 (entries of H_b = fl32(±1/√b)); amax = max(max_j |x̃_j|, fl32(10⁻⁸));
   s = fl32(127 / amax); a_j = clamp(RNE(fl32(x̃_j · s)), −127, 127).
3. y = fl32( (fl32(a · hiᵀ) + fl32(a · loᵀ)) · fl32(amax / 127) ), cast to bf16.

Matrices with `rot_in` = 1 and `exact` matrices use the A16 route on both routes. Lookup rows are
read, not multiplied: a table row gives the fp32 values of its kind (§5.3, §5.6; `exact` converted to fp32), cast
to bf16.

### 9.3 The integer form (what an int8 engine computes)

Equal to §9.2 up to float rounding. For a packed matrix with centre c = c256 / 256 (c256 an integer, §6.1), stored
values q[r, j], activation integers a_j and Σa = Σ_j a_j, acc_r = Σ_j a_j · q[r, j] (int32, exact):

    ỹ_r = (256·acc_r − c256·Σa) · (amax / 127) · unit · s_row[r] / 256

For a `plain8` matrix with stored bytes u[r, j]: acc_r = Σ_j a_j · u[r, j] and ỹ_r = (acc_r − 128·Σa) · (amax / 127) ·
s_row[r]. Then y = R_out⁻¹(ỹ). The scaling after the integer sum (centring, scales, inverse output rotation) is the
**epilogue**. Because the stored values q are small unsigned integers, the inner loop is a plain int8 × uint8 dot
product; the centre is removed once per row through Σa.

**Implementer note (non-normative; signed `int8 × int8` and shift-add lowering):** Hardware whose 8-bit dot-product or
matrix instructions accept only signed `int8 × int8` operands (e.g. AMD RDNA/CDNA `v_dot4_i32_i8`, WMMA/MFMA `i8`)
produces the exact same integer sum without changing the file format:

- **Zero-op form for `t3p5` and `t4`:** Because `q ∈ [0, 42]` (`t3p5`) and `q ∈ [0, 57]` (`t4`) already fit in `[0, 127]`,
  every decoded byte `q` is identical as a signed `int8`, so no bias shift is needed and `c` (`c256`) stays unchanged
  (`21.0` / `5376` for `t3p5`; `28.5` / `7296` for `t4`).
- **Universal `^ 0x80` form (`t2`, `t2p5`, `t3`, `t5`, `t6`, `plain8`, or uniformly across all codes):** Interpreting
  `q_s8 = i8(q ^ 0x80)` (one SWAR XOR `r ^ 0x80808080` per 4 weights) gives the exact identity `q_s8 = q − 128` for
  every `q ∈ [0, 255]`, so `acc_s8 = Σ_j a_j · q_s8[r, j] = acc_r − 128·Σa` and
  `256·acc_r − c256·Σa = 256·acc_s8 − c256'·Σa` with shifted centre `c' = c − 128` (`c256' = c256 − 32768`):
  - `t2`, `t2p5`, `t3`: `c256' = −421` (`c' = −421 / 256 = −1.64453125`);
  - `t3p5` (if XORed): `c256' = −27392` (`c' = −107.0`);
  - `t4` (if XORed): `c256' = −25472` (`c' = −99.5`);
  - `t5`: `c256' = −3456` (`c' = −13.5`);
  - `t6`: `c256' = −3968` (`c' = −15.5`);
  - `plain8`: `c256' = 0` (`c' = 0`, eliminating the `Σa` subtraction term: `ỹ_r = acc_s8 · (amax / 127) · s_row[r]`).
- **Shift-add `SyAv` lowering (e.g. RDNA2):** For `t2`, `t2p5`, and `t3` (§6.2), with `y = r1 & 0x87878787`, the wrapping
  u32 identity `y · 0x11 == y + (y << 4)` holds for every 32-bit `y`, so `r = (y + (y << 4)) + r1` is bit-identical to
  `(r1 & M) · 0x11 + r1` and replaces the second 32-bit multiply with a shift-add.

### 9.4 What an engine may do differently

- MAY: use A16 or A8; any summation order; any float precision at least the reference's in the epilogue; fold the unit
  into the row scale; repack tiles into any kernel order at load time (the file's order is kernel-independent).
- MUST: decode the stored bits exactly (§6); use the stored fp16 row scale, never recompute it; use the stored sign
  bits and block sizes; break the router's top-k ties by the lowest expert index.
- 8-bit activation scale: the reference (§9.2) takes amax over the whole rotated vector. An engine MAY instead take
  amax separately per segment of the input made of whole rotation blocks (per input rotation block, or per card's share
  of whole blocks when a matrix is cut along its inputs over several cards), each segment then computed as §9.2 / §9.3
  with its own amax and the segments' fp32 results summed; it MUST say so. Otherwise it takes amax over the whole
  vector, also when the matrix is split over several GPUs. The reference is unchanged.
- Router logits: the reference computes them as the original model's reference implementation does; an engine MAY
  compute them in fp32 and MUST say so.
- Cross-token state (linear-attention memory, convolution state, stored keys and values): the reference keeps the
  original model's precision; engines may differ and must say so.

## 10. Sizes

Every size figure (file size, bits per weight, bytes per token) counts everything stored; the file size is the size of
the file. Bits per weight quoted over packed matrices only MUST say so; for those the stored bits are exactly each
record's code-type bits per weight (2, 2.5, 3, 3.5, 4, 5, or 6; 8 for `plain8`) plus 16 bits per row (scale), 1 bit per
row for output signs and 1 bit per input column for each input sign vector (shared within an input group). Table rows
are sized by their parts: a `packedrow` row of d values takes 32 · S bits.

## 11. Reader obligations and conformance

### 11.1 What a reader MUST refuse

Refusing means stopping with an error that names the field; a reader MUST NOT guess or fall back.

**Whole file.** A reader refuses the file for:

- container: a wrong magic; a container version other than 1; a header length that breaks §3.1 or runs past the end
  of the file; a header that is not UTF-8 JSON with minimal padding (§3.2); a duplicate key; top-level keys other than
  `format`, `meta`, `tensors`, `version`; `format` ≠ `"FITQ"` or `version` ≠ 1; an empty `tensors`;
- records, every record: not an object, or a common key (§4.3) missing or of the wrong JSON type;
- parts, every record: a part that is misaligned, overlapping, out of order, out of the file, or preceded by non-zero
  gap bytes; trailing bytes after the last part;
- integrity: a missing integrity key, or a `tensor_sha256`, `weights_sha256` or `signature` that does not match; a
  `sizes` or `stats` key in a 1.0 header; hashes that are not 64 lowercase hex digits; when `meta.source_files` is
  present: a listed file the reader uses that is missing beside the weights file or differs in `bytes` or `sha256`, a
  listed name that is not a plain non-`.fitq` file name (letters, digits, `_`, `.`, `-`; not `.`, `..`, or any
  `*.fitq`), or a `source_files` that is not an object of objects with exactly the keys `bytes` and `sha256`; when
  opened via a folder path: zero or two or more `*.fitq` files in the folder (§2);
- names: a missing or malformed `meta.names` (§4.2.3).

**Per record.** A record with a `kind`, code type or `dtype` the reader does not know, or with a key or part its kind
does not define, is an **unknown record**: the reader checks it as above (common keys, layout, sha256), does not use
it, and MUST say which records it skipped (name and reason). It MUST refuse, naming the record and the reason, when it
needs an unknown record to serve the request (a full reader or a check tool needs every record). For every record it
knows and needs, a reader refuses:

- records: a record with a key missing; a field of the wrong JSON type (`unit` and `centre` are reals; `L`, `kS`, `V`,
  `rot_in`, `rot_out`, `n`, `block` and `shape` entries are integers ≥ 0; `layer` is an integer; a part is
  `[integer, integer]`; `kind`, `role`, `code`, `effort`, `dtype` are strings; `sign_in` is a string or null); a
  `shape` that breaks its kind's rules (including `packedrow` with `d mod 32 ≠ 0`); a redundant field (`centre`, `L`,
  `kS`, `V`) that differs from its code type's constant; a part missing or of the wrong size;
- rotation: `rot_in` / `rot_out` not a power of two dividing K / N; `sign_in` null with `rot_in` > 1 or non-null with
  `rot_in` = 1; a `sign_in` that names no `signs` record, or one whose `n` or `block` does not fit (`n` ≠ K, `block` ≠
  `rot_in`); a `signs` record whose `n` ≠ `shape[0]` or whose `block` is not a power of two dividing `n`; non-zero
  unused sign bits; (an engine MAY also refuse a block above the must-support limits of §7.2);
- values: a `unit` that is not finite, positive and exactly an fp32 value; a row scale (`s_row`, `scale`) that is zero
  or not finite; a non-zero pad bit of a `packedrow` tail piece (monolithic trailing bits or split-trellis coarse
  trailing bits, §6.3); a `BOOL` byte other than 0 or 1.

Not checked (information): `role`, `layer`, `effort`, `meta.snapshot`, every `meta` key other than the integrity
keys and `names`, whether every `signs` record is used. The payload checks read the whole file; a reader may run them
once when the file is first opened and record that.

### 11.2 Conformance

A conforming FITQ reader:

1. Reproduces every vector of §6.8 with the arithmetic of §6.1-§6.7 (the reference code of §6.6 does), satisfies the
   all-zero invariant on all seven code types, and rejects non-zero pad bits in `packedrow` tail pieces.
2. Decodes rotated weights, table rows, row scales, sign bits and exact tensors of a file bit for bit, and its
   original-basis weights within the per-row rule of §7.4.
3. Refuses every case of §11.1, and skips (when not needed) or refuses (when needed) an unknown record by name.
4. Reads all seven FITQ code types (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`), all six required storage kinds
   (`packed`, `plain8`, `int8row`, `packedrow`, `exact`, `signs`), and the 1.0 header form (§4.2.1); an
   engine also runs every rotation block within the limits of §7.2.

## 12. Versioning

- The container version (bytes 4-7) and the header's `version` are 1 for every 1.x snapshot.
- `meta.snapshot` names the snapshot: `"1.0"` = this document.
- **Add-only rule for 1.x:** a later 1.x snapshot may ADD code types, storage kinds, dtypes and optional parts or
  record keys, each under a new name, and optional `meta` keys. It never changes the decoding of an existing name,
  never removes a must-read name, and never changes the container, the 1.0 header form or an integrity key. A 1.0
  reader therefore reads every record of a 1.x file whose names it knows and skips or refuses the others per record.
  A change that cannot be made by adding a name needs a new container version.

## 13. Not in this snapshot

Stored refits of scales and norms; per-column or original-basis scales; stored row or column permutations (engines
repack at load); stored exceptions (escapes); plain 4-bit or 6-bit matrices; pass-through of NVFP4 / MXFP8 / MXFP4
checkpoints (eligible under the 1.x add-only rule if needed for future hardware); a
two-step output layer; one shared stored copy of a tied output layer and embedding (the output layer and embedding are
stored separately). No field, kind or code-type name is reserved for any of them. Attention with a compressed latent
(MLA) needs no format change: its matrices are ordinary matrices of §5.

## Annex A: model mappings (informative)

This annex is informative: nothing in it adds to or changes a rule of §1–§13. The numbered sections define roles and
records generically (a role = what a tensor is; tensors that read the same activation share one sign vector; the names
of the records a reader looks up come from `meta.names` and from the model's converter settings file). This annex lists,
for reference models, how those rules land on each model's own tensor names, optional header keys, and worked examples.

### A.1 Reference tensor names per role (§8.1)

Reference names: Qwen3.5 (dense and MoE; decoder-layer prefix `model.language_model.layers.<l>.`). The last column
lists what Qwen3.8-Flash-Next (`qwen4_exp`) adds or names differently. Another model's names are mapped onto the roles
by its converter settings file; its layer prefix and expert names are in `meta.names` (§4.2.3).

| role | Qwen3.5 names | Qwen3.8-Flash-Next (`qwen4_exp`) |
|---|---|---|
| `attn` | `self_attn.{q,k,v,o}_proj.weight` | |
| `indexer` | | `self_attn.indexer.index_qk_proj.weight` (the sparse-attention token selection) |
| `linear_attn` | `linear_attn.{in_proj_qkv,in_proj_z,out_proj}.weight` | |
| `linear_gate` | `linear_attn.{in_proj_a,in_proj_b}.weight` | |
| `mlp` | `mlp.{gate,up,down}_proj.weight` (dense layers) | |
| `shared` | `mlp.shared_expert.{gate,up,down}_proj.weight` | |
| `experts` | `mlp.experts.<e>.gate_up` `[2I, D]`, `mlp.experts.<e>.down` `[D, I]` (§8.2) | |
| `router` | `mlp.gate.weight`, `mlp.shared_expert_gate.weight` | |
| `mixer` | | `{attn,mlp}_hyper_connection.input_mix_weight_{down,up}.weight` (the gated residual's read gates, `[320, 10240]` / `[10240, 320]`) |
| `mixer_inject` | | `{attn,mlp}_hyper_connection.block_inject_weight.weight` (`[4, 10240]`) |
| `mixer_final` | | `model.language_model.hyper_connection_mixer.*` |
| `ple_proj` | | `ple.{key,value}_proj.weight` (projections of the n-gram table rows) |
| `norms` | layer norms, q/k norms, the final norm and the model's other norm weights | `self_attn.indexer.{q,k}_layernorm.weight`, `{attn,mlp}_hyper_connection.hc_norm.weight`, `ple.norm_{conv,key,query}.weight` |
| `exact_misc` | `linear_attn.{conv1d.weight,A_log,dt_bias}` | `ple.conv1d.weight` |
| `embedding` | `model.language_model.embed_tokens.weight` | |
| `head` | `lm_head.weight` | |
| `mtp` | every tensor under `mtp.` | |
| `vision` | `model.visual.*` | |
| `table` | | `ple.ple_embedding.ngram_embedding.shard_<i>.weight`, 128 × `[2500012, 160]` |
| `table_const` | | `ple.ple_embedding.{layer_multipliers,ngram_heads_offsets,ngram_heads_vocab_sizes}` (I64) |

### A.2 Model names, drafting layers, drafters (§4.2.3, §4.2.4)

Every FITQ file writes all four `meta.names` keys explicitly (§4.2.3). For example, Qwen3.5, Qwen3.8 and GLM-5.3
Flash checkpoints record `layers` = `model.language_model.layers.`, `experts` = `mlp.experts`, `embedding` =
`model.language_model.embed_tokens.weight`, `head` = `lm_head.weight`; Llama-family checkpoints record `layers` =
`model.layers.`, `embedding` = `model.embed_tokens.weight`; Inkling-2 checkpoints record `layers` =
`model.llm.layers.`, `embedding` = `model.llm.embed.weight`, `head` = `model.llm.unembed.weight`.

A drafting layer kept under the layer prefix after the decoder layers: GLM-5.3 Flash,
`model.language_model.layers.45.`, with `num_hidden_layers` = 45; its records have role `mtp`.

Drafter files (§4.2.4): a standalone drafter checkpoint (for example a DFlash2 drafter) or a drafter built into a
model's own checkpoint.

### A.3 Routed experts (§8.2)

Qwen expert records: `model.language_model.layers.<l>.mlp.experts.<e>.gate_up` and `….down`, from fused experts or from
one tensor per expert (`gate_proj` and `up_proj` stacked).

### A.4 Input groups of the Qwen3.5 family (§7.3)

q / k / v of one attention layer; `in_proj_qkv` / `in_proj_z` of one linear-attention layer; dense `gate_proj` /
`up_proj`; in an MoE layer every routed expert's stacked `gate_up` (§8.2) together with the shared expert's
`gate_proj` / `up_proj`. Tensors that read the un-rotated input and are in no group: `exact` matrices such as
`in_proj_a` / `in_proj_b`, the router, the shared-expert gate.

### A.5 Model-specific header keys and worked examples (§4.2.2, §5.6, §8.1)

`meta.model` carries, for `qwen4_exp` (Qwen3.8-Flash-Next) only, `carry_width` (width of the hidden state passed
between layers: 4 × hidden) and `ple_layers` (the layers holding the n-gram table). Readers need neither.

Pad bits (§5.6, §6.3): the n-gram rows of Qwen3.8-Flash-Next have `d = 160` and no full piece, so a row is one tail
piece of 160 values (`n_steps = 40`). Only `t2p5` (400 bits in 13 words, 16 pad bits) and `t3p5` (240 coarse bits in 8
words, 16 coarse pad bits, plus 10 fine words = 18 words total) need pad bits; every other code type's 160-value tail
fills whole words (`t2` 10, `t3` 15, `t4` 20, `t5` 25, `t6` 30 words).

The n-gram table: Qwen3.8-Flash-Next adds to the token embedding a large table of n-gram embeddings looked up
through hashes of the preceding tokens (role `table`, hash constants role `table_const`, A.1).
