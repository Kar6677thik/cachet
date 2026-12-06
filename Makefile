SHELL := bash
.SHELLFLAGS := -euo pipefail -c
.DEFAULT_GOAL := help
MAKEFLAGS += --no-print-directory

UV ?= uv
IMAGE ?= cachet:dev
AUDIT_REQS := .audit-requirements.txt
# Benchmarks run natively on Windows (pinnable cores; see ADR-0004). From WSL, Windows tools are
# reachable through interop, so these targets work from either shell.
PWSH := powershell.exe -NoProfile -ExecutionPolicy Bypass
WIN_VENV := .venv-win/Scripts
EXP ?= experiments/m1-overhead.yaml

.PHONY: help setup sync fmt lint type test check audit build clean \
	win-sync replicas-up replicas-down replicas-status bench summarize

help: ## List every target with its description
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  \033[36m%-8s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: sync ## One-time: sync the env and install git hooks (pre-commit + commit-msg)
	$(UV) run --frozen pre-commit install --install-hooks
	install -m 0755 scripts/hooks/commit-msg "$$(git rev-parse --git-path hooks)/commit-msg"

sync: ## Install the locked environment (all workspace packages, dev group)
	$(UV) sync --locked --all-packages --group analysis --group tuning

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

demo: ## Two-minute demo: three stub replicas, the router, and prefix-aware routing in action
	bash scripts/demo.sh

k8s-smoke: ## Deploy the manifests to a fresh kind cluster with stub replicas and test them
	docker build -t cachet:ci .
	kind create cluster --name cachet-smoke --wait 120s
	kind load docker-image cachet:ci --name cachet-smoke
	bash deploy/k8s/ci/smoke.sh; status=$$?; kind delete cluster --name cachet-smoke; exit $$status

kaggle: ## Run experiments on Kaggle GPUs: make kaggle KAGGLE_USER=<user> EXPS="k-pilot k-policies"
	PYTHONUTF8=1 $(UV) run --frozen python deploy/kaggle/push.py --user $(KAGGLE_USER) --experiments $(EXPS)

clean: ## Remove caches and build output
	rm -rf .mypy_cache .ruff_cache .pytest_cache .hypothesis .coverage coverage.xml htmlcov dist build $(AUDIT_REQS)

win-sync: ## Create the Windows-native env used for benchmarks (.venv-win)
	$(PWSH) -Command "$$env:UV_PROJECT_ENVIRONMENT='.venv-win'; uv sync --locked --all-packages --group analysis --group tuning"

replicas-up: ## Start the pinned llama-server pool (Windows)
	$(PWSH) -File deploy/local/replicas.ps1 start

replicas-down: ## Stop the replica pool
	$(PWSH) -File deploy/local/replicas.ps1 stop

replicas-status: ## Show which replicas answer /health
	$(PWSH) -File deploy/local/replicas.ps1 status

bench: ## Run an experiment matrix: make bench EXP=experiments/<name>.yaml
	$(WIN_VENV)/python.exe -m loadgen bench $(EXP) --affinity 2000  # load generator on LP E-core 13

summarize: ## Tables and plots for a result set: make summarize RUN=results/<exp>/<ts>
	$(WIN_VENV)/python.exe analysis/summarize.py $(RUN)
	$(WIN_VENV)/python.exe analysis/plots.py $(RUN)
