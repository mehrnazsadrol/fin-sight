.PHONY: lint test reproduce deploy-space local-stack

lint:
	ruff check .
	black --check .

test:
	pytest

reproduce:
	@echo "reproduce: data-prep -> train -> eval on small subset (stub)"

deploy-space:
	@echo "deploy-space: build docker + push to HF Space (stub)"

local-stack:
	@echo "local-stack: docker compose up (stub)"
