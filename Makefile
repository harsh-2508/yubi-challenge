PYTHON ?= python3

.PHONY: run test benchmark adversarial clean docker-build docker-run

run:
	PYTHONPATH=. $(PYTHON) -m src.cli run --accounts 50 --days 504 --seed 42 --output-dir reports

test:
	PYTHONPATH=. $(PYTHON) -m pytest tests/

adversarial:
	PYTHONPATH=. $(PYTHON) -m src.cli run --accounts 50 --days 504 --seed 42 --adversarial --output-dir reports

benchmark:
	PYTHONPATH=. $(PYTHON) -m src.cli benchmark --accounts 50 --days 504 --seed 42

docker-build:
	docker build -t yubi-apms:1.0.0 .

docker-run:
	docker run --rm yubi-apms:1.0.0

clean:
	rm -rf reports/ __pycache__ .pytest_cache src/**/__pycache__ tests/**/__pycache__
