.PHONY: install test lint experiment quick plots serve

install:
	python3 -m pip install -e ".[rl,serve,dev]"

test:
	python3 -m pytest -q

lint:
	python3 -m ruff check src tests

# Full comparison: trains every learner over all seeds and writes figures.
experiment:
	python3 -m dynpricing.cli experiment --config default

# Reduced protocol, for checking the pipeline runs end to end.
quick:
	python3 -m dynpricing.cli experiment --config quick

plots:
	python3 -m dynpricing.cli plots results/seasonal_comparison

serve:
	python3 -m dynpricing.cli export --agent dp --out results/policy.json
	python3 -m dynpricing.cli serve --policy results/policy.json
