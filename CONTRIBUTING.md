# Contributing to CausalTensor

Issues and pull requests are welcome.

## Development setup

Install Python 3.10 or later and Poetry, then run from the repository root.

```bash
poetry install
poetry run pytest src/causaltensor/tests --cov=causaltensor --cov-report=term-missing
```

## Documentation

To build the Sphinx documentation locally in the project environment.

```bash
poetry run pip install -r docs/requirements.txt
poetry run sphinx-build -b html docs docs/_build/html
```

## Pull requests

- Describe the change and its motivation.
- Add or update tests for behavior changes.
- Update the documentation when the public API changes.
- Run the test suite before submitting. GitHub Actions also runs tests on Windows and Ubuntu.
