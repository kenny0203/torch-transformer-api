.PHONY: help install train serve test lint fmt docker clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install:  ## Install runtime + dev dependencies
	pip install -r requirements-dev.txt

train:  ## Train a model into artifacts/model.pt
	python train.py

serve:  ## Run the API locally
	uvicorn app.api:app --host 127.0.0.1 --port 8000 --reload

test:  ## Run the test suite
	pytest

lint:  ## Check formatting and lint rules
	ruff check .
	ruff format --check .

fmt:  ## Auto-format
	ruff format .
	ruff check --fix .

docker:  ## Build the container image
	docker build -t torch-transformer-api .

clean:
	rm -rf artifacts .pytest_cache .ruff_cache **/__pycache__
