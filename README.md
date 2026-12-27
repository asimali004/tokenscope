<p align="center"><img src="assets/banner.svg" width="100%" alt="TokenScope"></p>

# TokenScope

**Know your tokens before you run your model.** A privacy-first, local text analyzer for comparing actual tokenizers, checking raw context budgets and exploring explicitly supplied rate scenarios.

[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![No inference calls](https://img.shields.io/badge/Inference_API-none-success.svg)](#privacy)

## Why?

The same message in different languages can have very different token counts. Character counts alone cannot tell you how a tokenizer behaves, and quoted per-token prices are not a complete invoice. TokenScope separates actual measurements from planning assumptions.

- **Local token counting:** use a cached tiktoken encoding, a local Hugging Face tokenizer.json, or Unicode/codepoint and UTF-8 byte baselines without dependencies.
- **Compare many texts at once:** CSV, JSON, plain text or stdin.
- **Plan context:** check remaining space after a hypothetical output reservation.
- **Estimate token-based costs:** input/output rates, currency, billing unit, date, source and snapshot status travel with results.
- **Visualize:** local browser dashboard, multilingual heatmap and exportable results.

## Quick start

Requires Python 3.10 or newer.

```sh
git clone https://github.com/asimali004/tokenscope.git
cd tokenscope
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -e ".[all]"
```

No model inference, API key, cloud account or GPU is needed.

### First local measurement

```sh
tokenscope compare --text "السلام علیکم" --language Urdu
```

Without configuration, this measures Unicode codepoints and UTF-8 bytes. Neither is a model token count.

### Compare actual tokenizers and export

```sh
tokenscope compare --config examples/models.json --samples examples/phrases.csv \
  --output-tokens 100 --requests 1000 --allow-download --format json --out report.json
```

The first run with `--allow-download` may download public vocabulary files from tiktoken's official sources, not model inference. The next run can omit the switch and use its local cache. The example config includes actual cl100k_base and o200k_base encodings, but their prices and context sizes are **illustrative** and not mapped to production API models.

```sh
tokenscope compare --config examples/models.json --samples examples/phrases.csv \
  --output-tokens 100 --requests 1000 --format csv --out report.csv
```

### Measured sample (local tiktoken 0.14.0)

These are actual raw-text token counts for the original example phrases, not a controlled language-wide survey.

| Language | cl100k_base | o200k_base |
|---|---:|---:|
| English | 13 | 13 |
| Urdu | 55 | 19 |
| Arabic | 40 | 19 |
| Hindi | 70 | 17 |
| Chinese | 26 | 17 |
| Japanese | 29 | 21 |
| Spanish | 15 | 13 |
| German | 20 | 15 |
| Swahili | 29 | 21 |

See the reproducible [sample file](examples/phrases.csv) and [demo report](examples/demo-report.json).

### Interactive dashboard

```sh
tokenscope serve --config examples/models.json
```

Open http://127.0.0.1:8765. Try the built-in nine-language demonstration or paste your own text. Toggle encodings, adjust output reservation and repeated requests, inspect the heatmap and save results. Add `--allow-download` only if you explicitly want vocabulary download on first use.

## Configuration

| Field | Meaning |
|---|---|
| `id`, `label` | Unique model identifier and display name |
| `backend` | `unicode`, `utf8`, `tiktoken` or `hf` |
| `tokenizer` | Encoding name or local path to tokenizer.json |
| `context_window` | User-supplied raw token budget; optional |
| `mapping_source` | Evidence linking named model to its tokenizer, required for verified pricing |
| `pricing` | Optional token-based input/output estimate assumptions |

The config is a JSON object with `schema_version: 1` and a `models` array. To add a local HF tokenizer:

```json
{
  "schema_version": 1,
  "models": [{
    "id": "local", "label": "Local tokenizer", "backend": "hf",
    "tokenizer": "./tokenizer.json"
  }]
}
```

No remote model loading or executable model code. The tokenizer file is hashed (SHA-256) for reproducibility. Backend library versions are included in reports.

For a price snapshot, add:

```json
"pricing": {
  "currency": "USD",
  "input_rate": "1.25",
  "output_rate": "5.00",
  "unit_tokens": 1000000,
  "status": "illustrative",
  "as_of": "2026-12-27",
  "source": "Example rate only"
}
```

If you mark a rate `verified`, supply a dated official pricing URL and mapping-source evidence. This is your assertion; the application checks the structure, not live vendor rates. Don't mark illustrative assumptions verified.

## Calculations and limits

| Metric | Method |
|---|---|
| Model tokens | Actual local raw-text encoding, excluding synthetic special tokens |
| Unicode codepoints | Python string length; not grapheme clusters |
| UTF-8 bytes | Encoded byte length |
| Raw context headroom | context window − input token count − output reservation |
| Estimated input cost | input tokens × input rate × requests ÷ billing unit |
| Estimated output cost | reserved output tokens × output rate × requests ÷ billing unit |

Token-based arithmetic uses decimal calculations. Values below one cent are preserved. Rates are not fetched live. No output is generated. Chat formatting, system prompts, reasoning tokens, caches, tools, attachments, taxes and provider-specific pricing tiers are out of scope. A raw-context fit is optimistic, not an API guarantee. Different currencies are not converted or mixed.

## Privacy

Text never goes to a model API. Optional tiktoken downloads retrieve only public vocabulary files, never sample content. The dashboard binds to loopback, rejects unrelated host/origin requests, stores no submitted text on the server, and sends no telemetry. JSON/CSV reports include sample IDs and labels, not their raw texts. Export files intentionally persist on the user's device. CSV string values that start with spreadsheet formula syntax receive a protective apostrophe; JSON retains exact labels. Use only on a trusted local computer.

## Sources and reproducibility

Original example phrases and code; not a wrapper around copied private workflows or account data. Source notes and upstream license information are in [SOURCES.md](SOURCES.md). Related public Kaggle research: [AI Language Tax](https://www.kaggle.com/datasets/syedasimalishah/ai-language-tax-multilingual-tokenization-and-cost) and [Global AI API Pricing](https://www.kaggle.com/datasets/syedasimalishah/global-ai-api-pricing).

## Tests

```sh
python -m unittest discover -s tests -v
node --check src/tokenscope/web/app.js
```

Tests cover actual tokenizer behavior when cached, local HF tokenization, Unicode, price arithmetic, malformed configuration, context overflow, report exports, HTTP routes and local-only protections.

## Contribute

Ideas, improvements and reproducible adapters are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md). MIT licensed.
