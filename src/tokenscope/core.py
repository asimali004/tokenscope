"""Tokenizer adapters and pure, auditable comparison calculations."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, DecimalException, localcontext
from pathlib import Path
from threading import RLock
from typing import Any, Callable, Sequence
from urllib.parse import urlparse


class ConfigError(ValueError):
    """Configuration or input is invalid; nothing was sent anywhere."""


class BackendError(RuntimeError):
    """A tokenizer is unavailable or needs explicitly authorized vocabulary access."""


def _strict_int(value: Any, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{label} must be an integer >= {minimum}")
    return value


def _decimal(value: Any, label: str) -> Decimal:
    if isinstance(value, bool):
        raise ConfigError(f"{label} must be a nonnegative decimal")
    try:
        result = Decimal(str(value))
    except (DecimalException, ValueError):
        raise ConfigError(f"{label} must be a nonnegative decimal") from None
    if not result.is_finite() or result < 0 or result > Decimal('1000000000'):
        raise ConfigError(f"{label} must be between 0 and 1,000,000,000")
    return result


def _require_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label} must be a nonempty string")
    return value.strip()


@dataclass(frozen=True)
class Pricing:
    currency: str
    input_rate: Decimal
    output_rate: Decimal
    unit_tokens: int
    status: str
    as_of: str
    source: str

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Pricing:
        if not isinstance(raw, dict):
            raise ConfigError("pricing must be an object or null")
        status = raw.get("status")
        if status not in {"verified", "illustrative"}:
            raise ConfigError("pricing.status must be verified or illustrative")
        currency = _require_string(raw.get("currency"), "pricing.currency").upper()
        if len(currency) != 3 or not currency.isascii() or not currency.isalpha():
            raise ConfigError("pricing.currency must be a three-letter code")
        source = _require_string(raw.get("source"), "pricing.source")
        as_of = _require_string(raw.get("as_of"), "pricing.as_of")
        try:
            if date.fromisoformat(as_of).isoformat() != as_of:
                raise ValueError
        except ValueError:
            raise ConfigError("pricing.as_of must be YYYY-MM-DD") from None
        parsed = urlparse(source)
        if status == "verified" and (parsed.scheme not in {"https", "http"} or not parsed.netloc):
            raise ConfigError("verified pricing.source must be an http(s) source URL")
        return cls(currency, _decimal(raw.get("input_rate"), "pricing.input_rate"),
                   _decimal(raw.get("output_rate"), "pricing.output_rate"),
                   _strict_int(raw.get("unit_tokens"), "pricing.unit_tokens", minimum=1),
                   status, as_of, source)

    def estimate(self, input_count: int, output_count: int, requests: int) -> dict[str, str | int]:
        # Do not round intermediate values (including currency totals under a cent).
        with localcontext() as ctx:
            ctx.prec = 40
            inp = Decimal(input_count) * self.input_rate * requests / self.unit_tokens
            out = Decimal(output_count) * self.output_rate * requests / self.unit_tokens
            total = inp + out
        return {"currency": self.currency, "input": format(inp, "f"), "output": format(out, "f"),
                "total": format(total, "f"), "input_rate": format(self.input_rate, "f"),
                "output_rate": format(self.output_rate, "f"), "unit_tokens": self.unit_tokens,
                "status": self.status, "as_of": self.as_of, "source": self.source}


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    backend: str
    tokenizer: str
    context_window: int | None = None
    pricing: Pricing | None = None
    mapping_source: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any], base_dir: Path | None = None) -> ModelSpec:
        if not isinstance(raw, dict):
            raise ConfigError("each model must be an object")
        backend = _require_string(raw.get("backend"), "backend")
        if backend not in {"unicode", "utf8", "tiktoken", "hf"}:
            raise ConfigError(f"unsupported backend: {backend}")
        tokenizer = _require_string(raw.get("tokenizer"), "tokenizer")
        if backend == "hf":
            # HF adapters use tokenizer.json only. Never fetch or execute remote code.
            path = Path(tokenizer).expanduser()
            if not path.is_absolute() and base_dir is not None:
                path = base_dir / path
            tokenizer = str(path.resolve())
        context = raw.get("context_window")
        if context is not None:
            context = _strict_int(context, "context_window", minimum=1)
        pricing = raw.get("pricing")
        mapping = raw.get("mapping_source")
        if mapping is not None:
            mapping = _require_string(mapping, "mapping_source")
        if backend in {"unicode", "utf8"} and (pricing is not None or context is not None):
            raise ConfigError("character/byte baselines are not model tokenizers and cannot have model prices/context")
        if pricing is not None:
            pricing = Pricing.from_dict(pricing)
            if pricing.status == "verified" and not mapping:
                raise ConfigError("verified model pricing requires a mapping_source connecting model to tokenizer")
        return cls(_require_string(raw.get("id"), "model.id"), _require_string(raw.get("label"), "model.label"),
                   backend, tokenizer, context, pricing, mapping)


def load_models(path: str | Path) -> list[ModelSpec]:
    p = Path(path)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"cannot load model config: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("schema_version") != 1 or not isinstance(raw.get("models"), list):
        raise ConfigError("config requires schema_version: 1 and a models list")
    models = [ModelSpec.from_dict(m, p.parent) for m in raw["models"]]
    if not models:
        raise ConfigError("config has no models")
    ids = [m.id for m in models]
    if len(set(ids)) != len(ids):
        raise ConfigError("model IDs must be unique")
    return models


@dataclass(frozen=True)
class TextSample:
    id: str
    text: str
    language: str = "unspecified"


def load_samples(path: str | Path) -> list[TextSample]:
    p = Path(path)
    try:
        if p.suffix.lower() == ".csv":
            with p.open(encoding="utf-8-sig", newline="") as source:
                raw = list(csv.DictReader(source))
        elif p.suffix.lower() == ".json":
            raw = json.loads(p.read_text(encoding="utf-8"))
        else:
            return [TextSample(p.stem, p.read_text(encoding="utf-8"))]
    except (OSError, ValueError) as exc:
        raise ConfigError(f"cannot read samples: {exc}") from exc
    if not isinstance(raw, list) or not raw:
        raise ConfigError("samples must be a nonempty list or CSV with id, language, text columns")
    samples = []
    for i, sample in enumerate(raw):
        if not isinstance(sample, dict) or not isinstance(sample.get("text"), str):
            raise ConfigError(f"sample {i+1} requires a text string")
        samples.append(TextSample(_require_string(sample.get("id", str(i+1)), "sample.id"), sample["text"],
                                  _require_string(sample.get("language", "unspecified"), "sample.language")))
    if len({s.id for s in samples}) != len(samples):
        raise ConfigError("sample IDs must be unique")
    return samples


@dataclass(frozen=True)
class Tokenizer:
    count: Callable[[str], int]
    kind: str
    version: str
    fingerprint: str | None = None


_TIKTOKEN_LOCK = RLock()


def _local_tiktoken(name: str, allow_download: bool) -> Tokenizer:
    try:
        import tiktoken
        import tiktoken.load
    except ImportError:
        raise BackendError("install tokenscope-local[openai] to use tiktoken") from None
    with _TIKTOKEN_LOCK:
        # Official tiktoken encodings may fetch vocabulary resources into the local cache.
        # Deny that I/O by default while still allowing cached vocabularies. The temporary
        # gate is installed only under the lock while loading, never during token counting.
        original = tiktoken.load.read_file
        def local_only(path: str) -> bytes:
            scheme = urlparse(str(path)).scheme
            if scheme in {"http", "https"}:
                raise BackendError("tiktoken vocabulary not cached; explicitly pass --allow-download to fetch the public vocabulary")
            return original(path)
        try:
            if not allow_download:
                tiktoken.load.read_file = local_only
            enc = tiktoken.get_encoding(name)
        except BackendError:
            raise
        except Exception as exc:
            raise BackendError(f"cannot load tiktoken encoding {name!r}: {exc}") from exc
        finally:
            tiktoken.load.read_file = original
    return Tokenizer(lambda text: len(enc.encode_ordinary(text)), "model_tokens", importlib.metadata.version("tiktoken"))


def build_tokenizer(spec: ModelSpec, allow_download: bool = False) -> Tokenizer:
    if spec.backend == "unicode":
        return Tokenizer(len, "unicode_codepoints", "python-str")
    if spec.backend == "utf8":
        return Tokenizer(lambda text: len(text.encode("utf-8")), "utf8_bytes", "UTF-8")
    if spec.backend == "tiktoken":
        return _local_tiktoken(spec.tokenizer, allow_download)
    if spec.backend == "hf":
        try:
            from tokenizers import Tokenizer as HFTokenizer
        except ImportError:
            raise BackendError("install tokenscope-local[hf] to use local tokenizer.json") from None
        path = Path(spec.tokenizer)
        if not path.is_file() or path.name != "tokenizer.json":
            raise BackendError("HF backend requires an existing local file named tokenizer.json")
        try:
            enc = HFTokenizer.from_file(str(path))
            fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
        except Exception as exc:
            raise BackendError(f"cannot load local tokenizer file: {exc}") from exc
        return Tokenizer(lambda text: len(enc.encode(text, add_special_tokens=False).ids),
                         "model_tokens", importlib.metadata.version("tokenizers"), fingerprint)
    raise BackendError(f"unsupported backend {spec.backend}")


def count_samples(samples: Sequence[TextSample], models: Sequence[ModelSpec], *, output_tokens: int = 0,
                  requests: int = 1, allow_download: bool = False) -> dict[str, Any]:
    _strict_int(output_tokens, "output_tokens")
    _strict_int(requests, "requests", minimum=1)
    if output_tokens > 100_000_000 or requests > 100_000_000:
        raise ConfigError("output_tokens and requests must be <= 100,000,000")
    rows = []
    engines = []
    failures = []
    for model in models:
        try:
            engines.append((model, build_tokenizer(model, allow_download)))
        except BackendError as exc:
            failures.append({"model_id": model.id, "label": model.label, "error": str(exc)})
    for sample in samples:
        chars = len(sample.text)
        size = len(sample.text.encode("utf-8"))
        for model, engine in engines:
            try:
                count = engine.count(sample.text)
            except Exception as exc:
                failures.append({"model_id": model.id, "sample_id": sample.id, "label": model.label, "error": str(exc)})
                continue
            genuine = engine.kind == "model_tokens"
            context = model.context_window if genuine else None
            headroom = context - count - output_tokens if context is not None else None
            row = {"sample_id": sample.id, "language": sample.language, "model_id": model.id,
                   "model_label": model.label, "backend": model.backend,
                   "tokenizer": Path(model.tokenizer).name if model.backend == "hf" else model.tokenizer,
                   "backend_version": engine.version, "tokenizer_sha256": engine.fingerprint,
                   "mapping_source": model.mapping_source, "count_kind": engine.kind,
                   "count": count, "codepoints": chars, "utf8_bytes": size,
                   "tokens_per_100_codepoints": round(count * 100 / chars, 4) if chars and genuine else None,
                   "output_tokens_reserved": output_tokens if genuine else None,
                   "requests": requests if genuine else None, "context_window": context,
                   "apparent_headroom": headroom, "fits_raw_budget": headroom >= 0 if headroom is not None else None,
                   "cost_estimate": model.pricing.estimate(count, output_tokens, requests) if genuine and model.pricing else None}
            rows.append(row)
    return {"schema_version": 1, "rows": rows, "errors": failures,
            "limitations": ["Raw text tokens only; chat wrappers, tool definitions, attachments, caching, reasoning tokens, special tokens and provider overhead are excluded.",
                            "Output tokens are a user-selected reservation, not generated or measured.",
                            "Context fit is an optimistic raw-text budget check, not an API guarantee.",
                            "Prices are user-supplied snapshots; TokenScope does not validate provider charges or fetch live prices.",
                            "Codepoint and UTF-8 byte counts are baselines, not billable token estimates."]}


def write_csv(report: dict[str, Any], stream: Any) -> None:
    rows = []
    for raw in report["rows"]:
        row = {k: v for k, v in raw.items() if k != "cost_estimate"}
        estimate = raw.get("cost_estimate") or {}
        for key in ["currency", "input", "output", "total", "input_rate", "output_rate", "unit_tokens", "status", "as_of", "source"]:
            row["cost_" + key] = estimate.get(key)
        # Protect spreadsheet consumers from executable formulas in string fields.
        rows.append({k: ("'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@", "\t", "\r", "\n")) else v) for k, v in row.items()})
    if rows:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
