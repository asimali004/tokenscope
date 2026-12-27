"""Command-line entry point; no network calls unless explicitly enabled for public vocabularies."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from . import __version__
from .core import ConfigError, ModelSpec, TextSample, count_samples, load_models, load_samples, write_csv


def baseline_models() -> list[ModelSpec]:
    return [ModelSpec("unicode", "Unicode codepoints", "unicode", "unicode"),
            ModelSpec("utf8", "UTF-8 bytes", "utf8", "utf8")]


def _models(config: str | None) -> list[ModelSpec]:
    return load_models(config) if config else baseline_models()


def _show_table(report, stream):
    print(f"{'Sample':<19} {'Model / baseline':<30} {'Count':>9} {'Unit':<19} {'Context left':>14} {'Estimated total':>22}", file=stream)
    print('-' * 120, file=stream)
    for row in report['rows']:
        c = row['cost_estimate']
        cost = f"{c['currency']} {c['total']}" + (' (demo)' if c['status'] == 'illustrative' else '') if c else '—'
        headroom = str(row['apparent_headroom']) if row['apparent_headroom'] is not None else '—'
        print(f"{row['sample_id'][:19]:<19} {row['model_label'][:30]:<30} {row['count']:>9,} {row['count_kind']:<19} {headroom:>14} {cost:>22}", file=stream)
    print('\nRaw text only; output reservation and provider-price assumptions are estimates. See JSON report for provenance.', file=stream)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog='tokenscope', description=__doc__)
    parser.add_argument('--version', action='version', version=__version__)
    sub = parser.add_subparsers(dest='command', required=True)
    comp = sub.add_parser('compare', help='Measure text locally and estimate explicitly supplied rates')
    comp.add_argument('--config', help='Versioned model/pricing JSON; default: codepoint and byte baselines')
    src = comp.add_mutually_exclusive_group(required=True)
    src.add_argument('--text', help='One text sample, no normalization')
    src.add_argument('--samples', help='UTF-8 TXT, CSV or JSON with id,language,text')
    src.add_argument('--stdin', action='store_true', help='Read raw text from stdin')
    comp.add_argument('--language', default='unspecified', help='Label for a --text or --stdin sample')
    comp.add_argument('--output-tokens', type=int, default=0, help='Hypothetical output reservation per request')
    comp.add_argument('--requests', type=int, default=1, help='Repeated identical requests per sample for cost only')
    comp.add_argument('--allow-download', action='store_true', help='Allow tiktoken to fetch public vocabulary files; never uploads text')
    comp.add_argument('--format', choices=('table','json','csv'), default='table')
    comp.add_argument('--out', help='Write report to this file (otherwise stdout)')
    serve = sub.add_parser('serve', help='Open the local, browser-based dashboard')
    serve.add_argument('--config')
    serve.add_argument('--port', type=int, default=8765)
    serve.add_argument('--allow-download', action='store_true', help='Allow tiktoken vocabulary download if uncached')
    args = parser.parse_args(argv)
    try:
        models = _models(args.config)
        if args.command == 'serve':
            from .server import run
            run(models, args.port, args.allow_download)
            return 0
        if args.samples:
            samples = load_samples(args.samples)
        else:
            value = sys.stdin.read() if args.stdin else args.text
            samples = [TextSample('input', value, args.language)]
        report = count_samples(samples, models, output_tokens=args.output_tokens, requests=args.requests,
                               allow_download=args.allow_download)
        stream = Path(args.out).open('w', encoding='utf-8', newline='') if args.out else sys.stdout
        try:
            if args.format == 'json':
                json.dump(report, stream, ensure_ascii=False, indent=2)
                print(file=stream)
            elif args.format == 'csv':
                write_csv(report, stream)
            else:
                _show_table(report, stream)
        finally:
            if args.out:
                stream.close()
        for error in report['errors']:
            print(f"Warning: {error['model_id']}: {error['error']}", file=sys.stderr)
        return 1 if not report['rows'] else (2 if report['errors'] else 0)
    except (ConfigError, OSError, UnicodeError, ValueError) as exc:
        print(f"TokenScope: {exc}", file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
