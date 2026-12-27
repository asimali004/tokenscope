"""Loopback-only HTTP UI. No hosted service, telemetry, or storage."""
from __future__ import annotations
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from .core import ConfigError, TextSample, count_samples

_ASSETS = Path(__file__).with_name('web')
_MAX_BODY = 2_000_000
_DEMO = [
    {"id":"en","language":"English","text":"A good explanation turns a difficult idea into a clear next step."},
    {"id":"ur","language":"Urdu","text":"ایک اچھی وضاحت مشکل خیال کو ایک واضح اگلے قدم میں بدل دیتی ہے۔"},
    {"id":"ar","language":"Arabic","text":"يُحوِّل الشرح الجيد الفكرة الصعبة إلى خطوة تالية واضحة."},
    {"id":"hi","language":"Hindi","text":"एक अच्छी व्याख्या कठिन विचार को एक स्पष्ट अगले कदम में बदल देती है।"},
    {"id":"zh","language":"Chinese","text":"好的解释能把一个困难的想法变成清晰的下一步。"},
    {"id":"ja","language":"Japanese","text":"良い説明は難しい考えを明確な次の一歩に変えます。"},
    {"id":"es","language":"Spanish","text":"Una buena explicación convierte una idea difícil en un siguiente paso claro."},
    {"id":"de","language":"German","text":"Eine gute Erklärung macht aus einer schwierigen Idee einen klaren nächsten Schritt."},
    {"id":"sw","language":"Swahili","text":"Maelezo mazuri hubadilisha wazo gumu kuwa hatua inayofuata iliyo wazi."},
]


def make_server(models, port: int = 8765, allow_download: bool = False):
    """For testing use port=0; always binds 127.0.0.1."""
    by_id = {model.id: model for model in models}
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # Never log sample text (or HTTP request paths). No analytics.
            pass

        def _valid_host(self):
            p = self.server.server_address[1]
            return self.headers.get('Host', '') in {f'127.0.0.1:{p}', f'localhost:{p}'}

        def _valid_origin(self):
            p = self.server.server_address[1]
            return self.headers.get('Origin') in {None, f'http://127.0.0.1:{p}', f'http://localhost:{p}'}

        def _send(self, code, body, content_type='application/json; charset=utf-8'):
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
            self.send_header('Referrer-Policy', 'no-referrer')
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, value):
            self._send(code, json.dumps(value, ensure_ascii=False).encode('utf-8'))

        def do_GET(self):
            if not self._valid_host():
                self._json(403, {'error': 'Invalid local host'})
                return
            if self.path == '/api/config':
                self._json(200, {'models': [{'id': m.id, 'label': m.label, 'backend': m.backend,
                                             'context_window': m.context_window,
                                             'pricing_status': m.pricing.status if m.pricing else None}
                                            for m in models], 'demo': _DEMO, 'allow_download': allow_download})
                return
            assets = {'/': ('index.html','text/html; charset=utf-8'), '/style.css': ('style.css','text/css; charset=utf-8'),
                      '/app.js': ('app.js','application/javascript; charset=utf-8')}
            if self.path not in assets:
                self._json(404, {'error': 'Not found'})
                return
            name, mime = assets[self.path]
            self._send(200, (_ASSETS / name).read_bytes(), mime)

        def do_POST(self):
            if self.path != '/api/analyze':
                self._json(404, {'error': 'Not found'})
                return
            if not self._valid_host() or not self._valid_origin():
                self._json(403, {'error': 'Only same-origin local requests are allowed'})
                return
            if self.headers.get_content_type() != 'application/json':
                self._json(415, {'error': 'Use application/json'})
                return
            try:
                size = int(self.headers.get('Content-Length','0'))
                if not 0 < size <= _MAX_BODY:
                    raise ConfigError('Request body must be between 1 byte and 2 MB')
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ConfigError('Expected a JSON object')
                selected = data.get('models')
                if not isinstance(selected, list) or not selected or any(not isinstance(m, str) or m not in by_id for m in selected):
                    raise ConfigError('Select at least one configured model')
                if len(set(selected)) != len(selected):
                    raise ConfigError('Selected model IDs must be unique')
                raw_samples = data.get('samples')
                if not isinstance(raw_samples, list) or not 1 <= len(raw_samples) <= 100:
                    raise ConfigError('Submit 1–100 samples')
                samples = []
                for item in raw_samples:
                    if not isinstance(item, dict) or any(not isinstance(item.get(k), str) for k in ('id','language','text')):
                        raise ConfigError('Each sample requires string id, language and text')
                    if len(item['text']) > 50000 or len(item['id']) > 200 or len(item['language']) > 200:
                        raise ConfigError('Sample text limit is 50,000 characters; label limit is 200')
                    samples.append(TextSample(item['id'], item['text'], item['language']))
                if len({s.id for s in samples}) != len(samples) or sum(len(s.text) for s in samples) > 250000:
                    raise ConfigError('Sample IDs must be unique and combined text limited to 250,000 characters')
                self._json(200, count_samples(samples, [by_id[m] for m in selected],
                           output_tokens=data.get('output_tokens', 0), requests=data.get('requests', 1),
                           allow_download=allow_download))
            except (ConfigError, UnicodeError, ValueError) as exc:
                self._json(400, {'error': str(exc)})

    return HTTPServer(('127.0.0.1', port), Handler)


def run(models, port=8765, allow_download=False):
    if not 1 <= port <= 65535:
        raise ConfigError('port must be between 1 and 65535')
    server = make_server(models, port, allow_download)
    print(f'TokenScope local dashboard: http://127.0.0.1:{port}/ (Ctrl+C to stop)')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
