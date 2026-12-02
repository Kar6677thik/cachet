# ADR-0004: Run the benchmark stack natively on Windows, develop in WSL2

- Status: accepted
- Date: 2026-12-02

## Context

ADR-0003 put the replicas on the laptop as native Windows `llama-server` processes so they can
be pinned to P-cores, E-cores and the iGPU. It left open where the router and load generator
run during benchmarks (design.md, Q1). Development happens in WSL2 Debian (owner's choice).

Two facts settled it:

1. **Networking.** This WSL2 install uses NAT networking. A process in WSL2 cannot reach a server
   bound to Windows `127.0.0.1` without either mirrored networking (a change to the owner's
   `.wslconfig` and a WSL restart) or binding replicas to all interfaces and opening the
   Windows firewall.
2. **Pinning.** WSL2 vCPUs are threads of one VM that Windows schedules on any core, so a
   router in WSL2 cannot be kept off the replicas' cores. A native process can be pinned with
   a processor-affinity mask, like the replicas.

## Decision

- Benchmarks run **entirely on Windows**: replicas (`deploy/local/replicas.ps1`), the router
  (`.venv-win\Scripts\cachet.exe`, started per run by `loadgen bench`) and the load generator
  (`.venv-win\Scripts\loadgen.exe`). The Windows environment is a second uv environment
  (`.venv-win`, `make win-sync`) built from the same `uv.lock`.
- Development, linting, type-checking and tests stay in **WSL2** (`make check`), and in CI on Linux.
- Make targets that drive the Windows side (`make replicas-up`, `make bench`, `make summarize`)
  call Windows executables through WSL interop, so the owner can run everything from one shell.

## Alternatives considered

- **Mirrored networking in WSL2.** It would let the router run in WSL2, but changes the owner's
  global WSL configuration and still cannot pin the router's cores. Rejected.
- **Replicas inside WSL2 too.** Loses P/E-core pinning and the iGPU (ADR-0003). Rejected.
- **Docker Desktop containers.** Same VM scheduling problem as WSL2, plus extra network hops on
  every request. Rejected for benchmarks; containers remain the deployment artifact (M6).

## Consequences

- Windows runs asyncio on the Proactor event loop without uvloop, so router overhead on Windows
  may be higher than on Linux. The overhead experiment measures it on the platform that is
  benchmarked; the README must not quote it as a Linux number.
- Two virtual environments exist (`.venv` for WSL2, `.venv-win` for Windows); both come from
  `uv.lock`, so the package versions are identical.
