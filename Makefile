SHELL := bash
.SHELLFLAGS := -euo pipefail -c
.DEFAULT_GOAL := help
MAKEFLAGS += --no-print-directory

UV ?= uv
IMAGE ?= cachet:dev
AUDIT_REQS := .audit-requirements.txt

.PHONY: help setup sync fmt lint type test check audit build clean

help: ## List every target with its description
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  \033[36m%-8s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: sync ## One-time: sync the env and install git hooks (pre-commit + commit-msg)
	$(UV) run --frozen pre-commit install --install-hooks
	install -m 0755 scripts/hooks/commit-msg "$$(git rev-parse --git-path hooks)/commit-msg"

sync: ## Install the locked environment (all workspace packages, dev group)
	$(UV) sync --locked --all-packages

fmt: ## Auto-format and apply safe lint fixes
	$(UV) run --frozen ruff format .
	$(UV) run --frozen ruff check --fix .

lint: ## Lint and check formatting (no changes)
	$(UV) run --frozen ruff check .
	$(UV) run --frozen ruff format --check .

type: ## Strict type-check
	$(UV) run --frozen mypy

test: ## Unit, contract and architecture tests with the coverage gate (asyncio debug on)
	PYTHONASYNCIODEBUG=1 $(UV) run --frozen pytest -m "not integration" \
		--cov --cov-report=term-missing

check: lint type test ## Everything CI's check job runs: lint, types, tests

audit: ## Scan locked dependencies for known vulnerabilities
	$(UV) export --frozen --all-packages --no-emit-workspace --format requirements-txt -o $(AUDIT_REQS) >/dev/null
	$(UV) run --frozen pip-audit --strict --disable-pip --require-hashes -r $(AUDIT_REQS)
	rm -f $(AUDIT_REQS)

build: ## Build the container image (IMAGE=cachet:dev)
	docker build -t $(IMAGE) .

clean: ## Remove caches and build output
	rm -rf .mypy_cache .ruff_cache .pytest_cache .hypothesis .coverage coverage.xml htmlcov dist build $(AUDIT_REQS)
