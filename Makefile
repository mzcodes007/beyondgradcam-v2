# Linux/macOS/Kaggle. On Windows use `python tasks.py <target>` (same targets).
PY ?= python

.PHONY: setup smoke test lint api web dev demo docker bundle

setup:
	$(PY) -m pip install -r requirements-dev.txt && cd web && npm install

smoke:
	$(PY) kaggle/run_all.py --budget smoke

test:
	$(PY) -m pytest -q tests

lint:
	$(PY) -m ruff check .

api:
	$(PY) -m uvicorn api.main:app --host 0.0.0.0 --port 8000

web:
	cd web && npm run dev

dev:
	$(PY) tasks.py dev

demo:
	$(PY) tasks.py demo $(ZIP)

docker:
	docker compose up --build

bundle:
	$(PY) scripts/make_kaggle_bundle.py
