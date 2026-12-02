# ADR-0001: Clean architecture with ports, strategies and one composition root

- Status: proposed (M0 review)
- Date: 2026-11-28

## Context

Cachet has three kinds of logic that change for different reasons:

1. **Routing decisions**: policies, scorers, the prefix index, admission rules. This is the part
   we experiment on, auto-tune and property-test, so it must run in tests without servers,
   sockets or an event loop.
2. **Integrations**: llama.cpp's HTTP API and metrics format, Kubernetes discovery, tokenizers,
   Prometheus and OpenTelemetry. These change when an engine or library changes.
3. **Delivery**: the FastAPI app, the CLI and benchmark drivers.

The experiments compare strategies under identical conditions, so swapping a policy or a backend
must be a config change, not a code edit. Tests must be deterministic: no wall-clock sleeps and no
network in unit tests.

## Decision

Use four layers, with imports pointing inwards only:

| Layer | Contains | May import |
|-------|----------|------------|
| `domain/` | entities, value objects, policies, scorers, prefix index, errors; pure Python | stdlib (no I/O, no asyncio) |
| `application/` | use cases plus the **ports** they need (`typing.Protocol`) | `domain` |
| `adapters/` | port implementations (httpx, llama.cpp, k8s, tokenizer, clock) | `application`, `domain` |
| `entrypoints/` | FastAPI, Typer, workers: parse input, call a use case, format output | everything except other entrypoints' internals |

- `bootstrap.py` is the **composition root**: the only module that constructs adapters and
  injects them through constructors. There are no module-level singletons.
- `config.py` (pydantic-settings) is the only place environment variables are read.
- Routing policies, scorers and backends are **strategies** behind small protocols. A new scorer
  is a new class plus a config entry (open/closed).
- Every implementation of a port, fakes included, runs the same contract tests in
  `tests/contract/` (Liskov).
- Domain exceptions live in `domain/errors.py`. Adapters translate library exceptions into them,
  and entry points translate them into HTTP status codes.
- `tests/architecture/test_layers.py` parses every module's imports and fails CI on a violation,
  so the rule is enforced rather than just written down.
- The load generator is a **separate workspace package** (`loadgen/`) that talks to the router
  over HTTP only, so it can benchmark any OpenAI-compatible endpoint, including a replica
  directly (needed for the router-overhead A/B).

## Alternatives considered

- **A flat module layout (a single `router.py` and friends).** Faster to start, but policies end
  up importing httpx, and unit tests need servers. Rejected: experiments and auto-tuning need
  pure, fast policy evaluation.
- **`import-linter` for layer contracts.** It's a good tool, but it would be a new dependency for a
  check that 60 lines of `ast` already do. Revisit if the rules get more complex.
- **A DI framework (dependency-injector, punq).** Constructor injection in one composition root is
  enough at this size; a framework adds indirection without a second real need.
- **Fat `Backend` interface (proxy + metrics + health).** Rejected for interface segregation:
  metrics scraping and health probing vary independently of proxying (e.g. stale-metrics fault
  injection wraps only `MetricsSource`).

## Consequences

- More files and protocols than a prototype would have. Mitigated by YAGNI: each port lands with
  its first use case, not before.
- Policy code is synchronous and pure; the async proxy calls it. Hot-path work therefore stays
  cheap and can't block the event loop on I/O.
- The domain can be benchmarked and property-tested in isolation, which the auto-tuner (M5)
  relies on.
