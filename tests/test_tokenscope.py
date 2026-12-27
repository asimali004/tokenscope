import csv
import io
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from tokenscope.cli import baseline_models, main
from tokenscope.core import (ConfigError, ModelSpec, Pricing, TextSample, count_samples, load_models,
                             load_samples, write_csv)
from tokenscope.server import make_server

ROOT = Path(__file__).resolve().parents[1]

class TokenScopeTests(unittest.TestCase):
    def test_baselines(self):
        report = count_samples([TextSample('1','A你🙂','mixed'), TextSample('2','')], baseline_models())
        self.assertEqual([x['count'] for x in report['rows']], [3,8,0,0])
        self.assertTrue(all(x['cost_estimate'] is None for x in report['rows']))
        self.assertTrue(all(x['tokens_per_100_codepoints'] is None for x in report['rows']))

    def test_pricing(self):
        p = Pricing.from_dict(dict(currency='usd',input_rate='1.25',output_rate='5',
          unit_tokens=1000000,status='illustrative',as_of='2026-12-27',source='demo'))
        self.assertEqual(p.estimate(100,40,1000)['total'],'0.325')
        self.assertEqual(p.estimate(1,0,1)['total'],'0.00000125')
        self.assertEqual(p.estimate(0,0,100)['total'],'0.00')

    def test_invalid_price(self):
        good=dict(currency='USD',input_rate='1',output_rate='5',unit_tokens=1000000,status='illustrative',as_of='2026-12-27',source='demo')
        for change in ({'input_rate':'NaN'},{'input_rate':-1},{'unit_tokens':0},{'as_of':'bad'},{'status':'verified'},{'unit_tokens':True}):
            with self.subTest(change=change), self.assertRaises(ConfigError):
                Pricing.from_dict(dict(good,**change))

    def test_verified_mapping_required(self):
        price=dict(currency='USD',input_rate='1',output_rate='5',unit_tokens=1000000,status='verified',as_of='2026-12-27',source='https://example.org/rates')
        base=dict(id='a',label='A',backend='tiktoken',tokenizer='o200k_base',pricing=price)
        with self.assertRaises(ConfigError): ModelSpec.from_dict(base)
        self.assertEqual(ModelSpec.from_dict(dict(base,mapping_source='https://example.org/model')).pricing.status,'verified')

    def test_baseline_not_billable(self):
        with self.assertRaises(ConfigError): ModelSpec.from_dict(dict(id='x',label='x',backend='utf8',tokenizer='utf8',context_window=3))

    def test_config_and_samples(self):
        models = load_models(ROOT/'examples/models.json')
        samples = load_samples(ROOT/'examples/phrases.csv')
        self.assertEqual(len(models),4)
        self.assertEqual(len(samples),9)
        self.assertEqual(len(set(s.id for s in samples)),9)

    def test_missing_hf(self):
        model=ModelSpec('m','Missing','hf','/no/such/tokenizer.json')
        report=count_samples([TextSample('1','x')],[model])
        self.assertEqual(report['rows'],[])
        self.assertEqual(report['errors'][0]['model_id'],'m')

    def test_invalid_requests(self):
        for requests in (0,True,1.5,10**9):
            with self.assertRaises(ConfigError):
                count_samples([TextSample('1','x')],baseline_models(),requests=requests)

    def test_hf_local(self):
        try:
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
            from tokenizers.pre_tokenizers import Whitespace
        except ImportError: self.skipTest('Optional tokenizers unavailable')
        with tempfile.TemporaryDirectory() as d:
            enc=Tokenizer(WordLevel({'[UNK]':0,'hello':1,'world':2},unk_token='[UNK]'))
            enc.pre_tokenizer=Whitespace()
            path=Path(d)/'tokenizer.json'
            enc.save(str(path))
            model=ModelSpec('local','Local','hf',str(path),3)
            report=count_samples([TextSample('1','hello world')],[model],output_tokens=2)
            row=report['rows'][0]
            self.assertEqual(row['count'],2)
            self.assertEqual(row['count_kind'],'model_tokens')
            self.assertEqual(len(row['tokenizer_sha256']),64)
            self.assertEqual(row['apparent_headroom'],-1)
            self.assertFalse(row['fits_raw_budget'])
            self.assertEqual(row['tokens_per_100_codepoints'],18.1818)

    def test_sample_text_not_exported(self):
        report=count_samples([TextSample('sample','secret text','English')],baseline_models())
        self.assertNotIn('secret text',json.dumps(report))
        out=io.StringIO(); write_csv(report,out)
        self.assertNotIn('secret text',out.getvalue())
        self.assertEqual(len(list(csv.DictReader(io.StringIO(out.getvalue())))),2)

    def test_tiktoken_cached(self):
        try: import tiktoken
        except ImportError: self.skipTest('Optional tiktoken unavailable')
        report=count_samples([TextSample('hello','hello world')],[ModelSpec('o','o','tiktoken','o200k_base')])
        if report['errors']: self.skipTest('Public vocabulary not cached; explicit download required')
        self.assertEqual(report['rows'][0]['count'],2)

    def test_tiktoken_cold_cache_denied(self):
        try: import tiktoken
        except ImportError: self.skipTest('Optional tiktoken unavailable')
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,{'TIKTOKEN_CACHE_DIR':d}):
            report=count_samples([TextSample('hello','hello world')],[ModelSpec('cold','cold','tiktoken','p50k_base')])
            self.assertEqual(len(report['errors']),1)
            self.assertIn('not cached',report['errors'][0]['error'])

    def test_http(self):
        server=make_server(baseline_models(),port=0)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f'http://127.0.0.1:{server.server_address[1]}'
        try:
            with urlopen(base+'/') as r: self.assertIn(b'TokenScope',r.read())
            with urlopen(base+'/app.js') as r: self.assertEqual(r.status,200)
            with urlopen(base+'/style.css') as r: self.assertEqual(r.status,200)
            with urlopen(base+'/api/config') as r: self.assertEqual(len(json.load(r)['demo']),9)
            body=json.dumps({'models':['unicode','utf8'],'samples':[{'id':'x','language':'en','text':'abc'}]}).encode()
            req=Request(base+'/api/analyze',data=body,headers={'Content-Type':'application/json'})
            with urlopen(req) as r: self.assertEqual([x['count'] for x in json.load(r)['rows']],[3,3])
            for headers in ({'Content-Type':'application/json','Origin':'https://evil.example'}, {'Content-Type':'application/json','Host':'evil.example'}):
                with self.assertRaises(HTTPError) as caught:
                    urlopen(Request(base+'/api/analyze',data=body,headers=headers))
                self.assertEqual(caught.exception.code,403)
        finally:
            server.shutdown();server.server_close();thread.join()

if __name__=='__main__': unittest.main()
