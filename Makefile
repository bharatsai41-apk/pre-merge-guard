.PHONY: install fetch generate train benchmark test serve clean

PYTHON ?= python

install:
	$(PYTHON) -m pip install -r requirements.txt

fetch:
	$(PYTHON) -m src.dataset_fetcher --repos psf/requests pallets/flask pytest-dev/pytest tiangolo/fastapi encode/httpx --limit 2100

generate:
	$(PYTHON) -m src.data_generator --rows 16000 --seed 42

train:
	$(PYTHON) -m src.train_and_eval

benchmark:
	@if [ ! -f data/synthetic_builds.csv ]; then $(PYTHON) -m src.data_generator --rows 16000 --seed 42; fi
	@if [ ! -f data/real_github_builds.csv ]; then $(PYTHON) -m src.dataset_fetcher --repos psf/requests pallets/flask pytest-dev/pytest tiangolo/fastapi encode/httpx --limit 2100; fi
	$(PYTHON) -m src.train_and_eval
	$(PYTHON) -m src.benchmarks

test:
	$(PYTHON) -m pytest -v

serve:
	$(PYTHON) -m uvicorn src.api:app --host 0.0.0.0 --port 7860

clean:
	rm -rf artifacts/*.txt artifacts/*.joblib artifacts/*.json reports/*.json reports/*.md logs/*.log
