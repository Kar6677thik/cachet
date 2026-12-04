# ADR-0006: ShareGPT as the dataset for the multi-turn chat workload

- Status: accepted (2026-12-04)
- Date: 2026-12-04

## Context

Workload (a) replays real multi-turn conversations (design.md, section 11.1). The design left
the dataset open between LMSYS-Chat-1M and ShareGPT, to be decided in M2.

- **LMSYS-Chat-1M** is gated on Hugging Face. Downloading it means accepting its licence terms
  with the owner's account, and putting an access token on the benchmark VM.
- **ShareGPT** (`anon8231489123/ShareGPT_Vicuna_unfiltered`) is not gated, and its dataset card
  declares Apache-2.0. Its file `ShareGPT_V3_unfiltered_cleaned_split.json` is the trace vLLM's
  own serving benchmark replays. It has about 94k conversations, with long ones split into
  chunks of at most 2,048 LLaMA tokens.

## Decision

- **Use ShareGPT** for workload (a), pinned to revision
  `192ab2185289094fc556ec8ce5ce1e8e587154ca`.
- **Verify before use.** The file's SHA-256
  (`35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4`, 672,837,942 bytes) is
  checked by `deploy/kaggle/runner/run.py`, which refuses to run on a mismatch.
- **Never redistribute it.** The file is downloaded on the benchmark VM and never committed.
  Only the loader, the revision and the checksum are in the repository.
- **Settings** (`experiments/kaggle/generate.py`):
  - at most 6 turns per conversation;
  - prompts capped at 6,000 characters, so every turn fits vLLM's 4,096-token context with
    the answer;
  - 64 output tokens;
  - think time exponential with a 5 s mean.

  Assistant turns come from the dataset, not from the served model, so every policy sees the
  same prompts.

## Alternatives

- **LMSYS-Chat-1M.** Rejected: it needs the owner to accept licence terms and to place an
  access token on a shared VM, for no benefit to routing measurements.
- **Synthetic multi-turn conversations.** Rejected: the point of workload (a) is a real
  distribution of conversation lengths and turn counts.

## Consequences

- **Provenance.** ShareGPT consists of conversations that users shared from ChatGPT. The
  Apache-2.0 tag is the uploader's. It is used here only as benchmark traffic, never to train
  anything.
- **Repeatability.** Results are reproducible from the pinned revision and the seeds in each
  experiment file.
