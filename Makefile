.PHONY: install fetch run report benchmark test lint clean

install:
	uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt -e .

fetch:
	.venv/bin/python scripts/fetch_data.py --config configs/pipeline.yaml

run:
	.venv/bin/python -m weather_pipeline.cli run --config configs/pipeline.yaml

report:
	.venv/bin/python -m weather_pipeline.cli report --config configs/pipeline.yaml

benchmark:
	.venv/bin/python -m weather_pipeline.cli benchmark --config configs/pipeline.yaml

test:
	.venv/bin/pytest -v --cov=weather_pipeline --cov-report=term-missing --cov-fail-under=85

lint:
	.venv/bin/ruff check src scripts tests

clean:
	rm -rf data/raw data/silver data/gold data/quarantine .pytest_cache .ruff_cache .coverage
