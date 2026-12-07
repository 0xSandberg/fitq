# Third-Party Data Notices — Bundled FITQ Default Corpora (v3)

The bundled default calibration and held-out evaluation corpora in this directory
(`default_calib.jsonl.gz` and `default_eval.jsonl.gz`, described by `default_corpora_manifest.json`)
consist of **third-party open datasets**. They are **not** owned by Morrowmake and are **not**
covered by Morrowmake's copyright claim over the `fitq` source code. Each subset remains governed
by its original upstream license listed below.

## Modifications Notice

All bundled records were subsampled from the upstream public datasets listed below, filtered to
permissive licenses (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `ODC-BY-1.0`,
`CC-BY-4.0`), strictly deduplicated (with zero exact or 150-character body-shingle overlap between
`default_calib.jsonl.gz` and `default_eval.jsonl.gz`, and zero 80-character overlap against
HumanEval, MBPP, and GSM8K-test), cleaned of truncated or malformed records, and reformatted into
gzipped JSONL (`text` or `messages` schema with `category`, optional `sub_lang`/`sub_domain`, and
native OpenAI `tools`/`tool_calls` for the `tools` bucket) solely for neural-network quantization
calibration and held-out evaluation.

## Required Attribution Notices

- **FineWeb-2 and FineWeb-Edu (ODC-BY 1.0):**
  Contains information from [HuggingFaceFW/fineweb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)
  and [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), which are
  made available under the [Open Data Commons Attribution License (ODC-BY 1.0)](https://opendatacommons.org/licenses/by/1-0/).
  Both datasets are derived from Common Crawl web archives and remain subject to the
  [Common Crawl Terms of Use](https://commoncrawl.org/terms-of-use).
- **APIGen Function Calling (CC BY 4.0 — `default_calib.jsonl.gz` & `self_calib_seeds.jsonl.gz`):**
  Contains subsampled and schema-normalized records from
  [argilla/apigen-function-calling](https://huggingface.co/datasets/argilla/apigen-function-calling)
  (derived from Salesforce APIGen), licensed under
  [Creative Commons Attribution 4.0 International (CC BY 4.0)](../../LICENSE-CC-BY-4.0)
  (<https://creativecommons.org/licenses/by/4.0/>).
- **OpenCodeInstruct (CC BY 4.0 — `default_eval.jsonl.gz`):**
  `default_eval.jsonl.gz` contains subsampled and reformatted records from
  [nvidia/OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) by NVIDIA,
  licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](../../LICENSE-CC-BY-4.0)
  (<https://creativecommons.org/licenses/by/4.0/>).

## Complete Source Dataset Provenance (`default_calib.jsonl.gz`)

| Bucket | Upstream Dataset | Upstream License | License Text / URL |
|---|---|---|---|
| `code` | [`bigcode/the-stack-smol-xl`](https://huggingface.co/datasets/bigcode/the-stack-smol-xl) *(7 balanced languages: Python, C/C++, Rust, TypeScript/JS, Go, SQL/Shell, Java; filtered strictly to MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC)* | MIT / Apache-2.0 / BSD / ISC | [Apache-2.0](../../LICENSE), [MIT](https://opensource.org/licenses/MIT), [BSD](https://opensource.org/licenses/BSD-3-Clause), [ISC](https://opensource.org/licenses/ISC) |
| `code` | [`m-a-p/CodeFeedback-Filtered-Instruction`](https://huggingface.co/datasets/m-a-p/CodeFeedback-Filtered-Instruction) *(balanced multi-language coding Q&A)* | Apache-2.0 | [`LICENSE`](../../LICENSE) |
| `code` | [`ise-uiuc/Magicoder-OSS-Instruct-75K`](https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K) *(multi-language coding Q&A)* | MIT | [MIT](https://opensource.org/licenses/MIT) |
| `tools` | [`NousResearch/hermes-function-calling-v1`](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) (`func_calling`, `glaive_func_calling`, parsed into native OpenAI `tools` + `tool_calls` + `role: "tool"`; derived from [`glaiveai/glaive-function-calling-v2`](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2)) | Apache-2.0 | [`LICENSE`](../../LICENSE) |
| `tools` | [`argilla/apigen-function-calling`](https://huggingface.co/datasets/argilla/apigen-function-calling) *(normalized into native OpenAI `tools` + parallel/single `tool_calls`)* | CC-BY-4.0 | [`LICENSE-CC-BY-4.0`](../../LICENSE-CC-BY-4.0) |
| `math` | [`open-thoughts/OpenThoughts-114k`](https://huggingface.co/datasets/open-thoughts/OpenThoughts-114k) *(math subset, normalized to `reasoning_content` + `content`)* | Apache-2.0 | [`LICENSE`](../../LICENSE) |
| `math` | [`AI-MO/NuminaMath-CoT`](https://huggingface.co/datasets/AI-MO/NuminaMath-CoT) *(excluding `gsm8k` source)* | Apache-2.0 | [`LICENSE`](../../LICENSE) |
| `multilingual` | [`HuggingFaceFW/fineweb-2`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) *(10 balanced languages: `zh`, `ja`, `ko`, `es`, `fr`, `de`, `ru`, `ar`, `hi`, `pt`)* | ODC-BY-1.0 | <https://opendatacommons.org/licenses/by/1-0/> |
| `multilingual` | [`CohereForAI/aya_dataset`](https://huggingface.co/datasets/CohereForAI/aya_dataset) *(substantive Q&A across `zh`, `ja`, `ko`, `es`, `fr`, `de`, `ru`, `ar`, `hi`, `pt`)* | Apache-2.0 | [`LICENSE`](../../LICENSE) |
| `multilingual` | [`OpenAssistant/oasst2`](https://huggingface.co/datasets/OpenAssistant/oasst2) *(multi-turn multilingual chat top-up)* | Apache-2.0 | [`LICENSE`](../../LICENSE) |
| `chat` | [`HuggingFaceTB/smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) (`smol-magpie-ultra`, `everyday-conversations`; clean non-tool conversations) | Apache-2.0 | [`LICENSE`](../../LICENSE) |
| `chat` | [`LibrAI/do-not-answer`](https://huggingface.co/datasets/LibrAI/do-not-answer) *(clean non-branded safety/refusal slice, ~5% of `chat`)* | Apache-2.0 | [`LICENSE`](../../LICENSE) |
| `chat` | [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (`sample-10BT`, `int_score >= 3`, including `8K–16K` essays) | ODC-BY-1.0 | <https://opendatacommons.org/licenses/by/1-0/> |
| `structured` | [`NousResearch/hermes-function-calling-v1`](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) (`json_mode_singleturn`, `json_mode_agentic`, verified valid JSON) | Apache-2.0 | [`LICENSE`](../../LICENSE) |
| `structured` | [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (`sample-10BT`, `int_score >= 3`, structured/technical long & `8K–16K` documents) | ODC-BY-1.0 | <https://opendatacommons.org/licenses/by/1-0/> |
| `structured` | [`bigcode/the-stack-smol-xl`](https://huggingface.co/datasets/bigcode/the-stack-smol-xl) *(Markdown/reStructuredText/SQL/code `8K–16K` technical specs; filtered strictly to MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC)* | MIT / Apache-2.0 / BSD / ISC | [Apache-2.0](../../LICENSE), [MIT](https://opensource.org/licenses/MIT), [BSD](https://opensource.org/licenses/BSD-3-Clause), [ISC](https://opensource.org/licenses/ISC) |

## Held-Out Evaluation Provenance (`default_eval.jsonl.gz`)

`default_eval.jsonl.gz` (540 records, 90 per domain) is preserved unchanged from v2 to maintain
longitudinal eval comparability. In addition to the shared Apache-2.0 / ODC-BY-1.0 sources above,
its `code` and `tools` buckets draw from [`codeparrot/codeparrot-clean`](https://huggingface.co/datasets/codeparrot/codeparrot-clean)
*(filtered to MIT, Apache-2.0, BSD, ISC)*, [`nvidia/OpenCodeInstruct`](https://huggingface.co/datasets/nvidia/OpenCodeInstruct)
*(CC-BY-4.0)*, and [`HuggingFaceTB/smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk)
(`apigen-80k`, Apache-2.0).

## Self-Calibration Prompt Seed Bank Provenance (`self_calib_seeds.jsonl.gz`)

`self_calib_seeds.jsonl.gz` (1,296 prompt-prefix seeds: `240` code across 7 balanced languages,
`336` native OpenAI tool prompts [`240` 1-turn + `96` multi-turn 3–5 turn `role: "tool"` prefixes],
`180` math/STEM, `180` multilingual across 10 balanced languages [18 each], `180` chat [incl. 5%
safety/refusal], and `180` structured output) combines 296 original Morrowmake seeds (`Apache-2.0`)
with 1,000 prompt-only excerpts (user prompts + normalized OpenAI `tools` schemas, zero model
answers) drawn strictly from the permissive upstream datasets already listed above, audited for
zero exact and zero 80-character shingle overlap against `default_eval.jsonl.gz`,
`default_calib.jsonl.gz`, HumanEval, MBPP, and GSM8K (train + test):

| Bucket | Upstream Prompt-Only Sources (Zero Answers Included) | Upstream License |
|---|---|---|
| `code` | [`m-a-p/CodeFeedback-Filtered-Instruction`](https://huggingface.co/datasets/m-a-p/CodeFeedback-Filtered-Instruction) (`114`), [`ise-uiuc/Magicoder-OSS-Instruct-75K`](https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K) (`86`), plus `40` original seeds | Apache-2.0 / MIT |
| `tools` | [`argilla/apigen-function-calling`](https://huggingface.co/datasets/argilla/apigen-function-calling) (`120`), [`NousResearch/hermes-function-calling-v1`](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) (`80`), plus `40` original 1-turn and `96` original multi-turn `role: "tool"` seeds | CC-BY-4.0 / Apache-2.0 |
| `math` | [`AI-MO/NuminaMath-CoT`](https://huggingface.co/datasets/AI-MO/NuminaMath-CoT) (`100`, excluding `gsm8k`), [`open-thoughts/OpenThoughts-114k`](https://huggingface.co/datasets/open-thoughts/OpenThoughts-114k) (`50`), plus `30` original seeds | Apache-2.0 |
| `multilingual` | [`CohereForAI/aya_dataset`](https://huggingface.co/datasets/CohereForAI/aya_dataset) (`150` = `15` × 10 languages), plus `30` original seeds | Apache-2.0 |
| `chat` | [`HuggingFaceTB/smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) (`smol-magpie-ultra`, `104`), [`OpenAssistant/oasst2`](https://huggingface.co/datasets/OpenAssistant/oasst2) (`40`), [`LibrAI/do-not-answer`](https://huggingface.co/datasets/LibrAI/do-not-answer) (`6`), plus `30` original seeds | Apache-2.0 |
| `structured` | [`HuggingFaceTB/smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) (`smol-magpie-ultra`, `73`), [`NousResearch/hermes-function-calling-v1`](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) (`json_mode_singleturn` / `json_mode_agentic`, `55`), [`m-a-p/CodeFeedback-Filtered-Instruction`](https://huggingface.co/datasets/m-a-p/CodeFeedback-Filtered-Instruction) (`22`), plus `30` original seeds | Apache-2.0 |
