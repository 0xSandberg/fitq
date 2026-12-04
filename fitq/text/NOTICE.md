# Third-Party Data Notices — Bundled FITQ Default Corpora

The bundled default calibration and held-out evaluation corpora in this directory
(`default_calib.jsonl.gz` and `default_eval.jsonl.gz`, described by `default_corpora_manifest.json`)
consist of **third-party open datasets**. They are **not** owned by Morrowmake and are **not**
covered by Morrowmake's copyright claim over the `fitq` source code. Each subset remains governed
by its original upstream license listed below.

## Modifications Notice

All bundled records were subsampled from the upstream public datasets listed below, filtered to
permissive licenses, deduplicated (with zero exact or 150-character body-shingle overlap between
`default_calib.jsonl.gz` and `default_eval.jsonl.gz`), and reformatted into gzipped JSONL
(`text` or `messages` schema with a `category` tag) solely for neural-network quantization
calibration and held-out evaluation.

## Required Attribution Notices

- **FineWeb-2 and FineWeb-Edu (ODC-BY 1.0):**
  Contains information from [HuggingFaceFW/fineweb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)
  and [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), which are
  made available under the [Open Data Commons Attribution License (ODC-BY 1.0)](https://opendatacommons.org/licenses/by/1-0/).
  Both datasets are derived from Common Crawl web archives and remain subject to the
  [Common Crawl Terms of Use](https://commoncrawl.org/terms-of-use).
- **OpenCodeInstruct (CC BY 4.0):**
  Contains subsampled and reformatted records from
  [nvidia/OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) by NVIDIA,
  licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](../../LICENSE-CC-BY-4.0)
  (<https://creativecommons.org/licenses/by/4.0/>).

## Complete Source Dataset Provenance

| Bucket | Upstream Dataset | Upstream License | License Text / URL |
|---|---|---|---|
| `code` | [`codeparrot/codeparrot-clean`](https://huggingface.co/datasets/codeparrot/codeparrot-clean) *(filtered to MIT, Apache-2.0, BSD, ISC)* | MIT / Apache-2.0 / BSD / ISC | [Apache-2.0](../../LICENSE), [MIT](https://opensource.org/licenses/MIT), [BSD](https://opensource.org/licenses/BSD-3-Clause), [ISC](https://opensource.org/licenses/ISC) |
| `code` | [`ise-uiuc/Magicoder-OSS-Instruct-75K`](https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K) | Apache-2.0 | [`LICENSE`](../../LICENSE) |
| `code` | [`nvidia/OpenCodeInstruct`](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) | CC-BY-4.0 | [`LICENSE-CC-BY-4.0`](../../LICENSE-CC-BY-4.0) |
| `tools` | [`NousResearch/hermes-function-calling-v1`](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) (`func_calling`, `glaive_func_calling`, filtered to real tool-use turns; derived from [`glaiveai/glaive-function-calling-v2`](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2)) | Apache-2.0 | [`LICENSE`](../../LICENSE) |
| `tools` | [`HuggingFaceTB/smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) (`apigen-80k`) | Apache-2.0 | [`LICENSE`](../../LICENSE) |
| `math` | [`AI-MO/NuminaMath-CoT`](https://huggingface.co/datasets/AI-MO/NuminaMath-CoT) | Apache-2.0 | [`LICENSE`](../../LICENSE) |
| `math` | [`open-thoughts/OpenThoughts-114k`](https://huggingface.co/datasets/open-thoughts/OpenThoughts-114k) *(math subset, normalized to `reasoning_content` + `content`)* | Apache-2.0 | [`LICENSE`](../../LICENSE) |
| `multilingual` | [`HuggingFaceFW/fineweb-2`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (`zh`, `ja`, `ko`, `es`, `fr`, `de`, `ru`, `ar`, `hi`, `pt`) | ODC-BY-1.0 | <https://opendatacommons.org/licenses/by/1-0/> |
| `multilingual` | [`CohereForAI/aya_dataset`](https://huggingface.co/datasets/CohereForAI/aya_dataset) *(filtered to substantive Q&A in `zh`, `ja`, `ko`, `es`, `fr`, `de`, `ru`, `ar`, `hi`, `pt`)* | Apache-2.0 | [`LICENSE`](../../LICENSE) |
| `chat` | [`HuggingFaceTB/smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) (`smol-magpie-ultra`, clean non-tool conversations) | Apache-2.0 | [`LICENSE`](../../LICENSE) |
| `chat` | [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (`sample-10BT`, `int_score >= 3`) | ODC-BY-1.0 | <https://opendatacommons.org/licenses/by/1-0/> |
| `structured` | [`NousResearch/hermes-function-calling-v1`](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) (`json_mode_singleturn`, `json_mode_agentic`, verified valid JSON) | Apache-2.0 | [`LICENSE`](../../LICENSE) |
| `structured` | [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (`sample-10BT`, `int_score >= 3`, structured/technical long documents) | ODC-BY-1.0 | <https://opendatacommons.org/licenses/by/1-0/> |
