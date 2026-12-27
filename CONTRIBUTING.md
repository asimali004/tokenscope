# Contributing

Contributions welcome: tokenizer adapters, reproducible measurements, translations, documentation and accessibility are particularly useful.

1. Fork, create a branch, and install with `pip install -e ".[all]"`.
2. Add an offline test and a minimal original or licensed fixture.
3. Run `python -m unittest discover -s tests -v` and check the browser dashboard.
4. Describe the change, assumptions and test results in your pull request.

Do not commit API keys, unlicensed corpora, private conversations, proprietary tokenizer assets, paid inference dependencies or unlabeled model/price guesses. For any verified rate, include official source, effective date, billing unit and evidence that the selected tokenizer maps to the named model. Rate changes should not silently overwrite older dated snapshots.
