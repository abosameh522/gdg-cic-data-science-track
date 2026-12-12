.PHONY: install fetch run test lint clean

install:
	uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt -e .

fetch:
	.venv/bin/python scripts/fetch_data.py --config configs/pipeline.yaml

run:
	.venv/bin/python -m weather_pipeline.cli run --config configs/pipeline.yaml

test:
	.venv/bin/pytest -v

lint:
	.venv/bin/ruff check src scripts tests

clean:
	rm -rf data/raw data/silver data/gold reports .pytest_cache .ruff_cache
