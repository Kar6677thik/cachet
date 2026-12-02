"""Domain exception hierarchy.

Entry points translate these into transport errors (HTTP status codes, CLI exit codes);
adapters translate library exceptions into these, so no layer leaks another's errors.
"""


class CachetError(Exception):
    """Root of every error Cachet raises on purpose, so callers can catch ours and only ours."""


class NoReplicaAvailableError(CachetError):
    """No replica is healthy and eligible for this request; the client should retry later."""


class AdmissionRejectedError(CachetError):
    """Admission control shed the request instead of queueing it past its deadline.

    Carries a retry hint so the front door can emit ``Retry-After`` without knowing
    anything about queue internals.
    """

    def __init__(self, reason: str, retry_after_s: float) -> None:
        if retry_after_s < 0:
            msg = f"retry_after_s must be >= 0, got {retry_after_s}"
            raise ValueError(msg)
        super().__init__(reason)
        self.reason = reason
        self.retry_after_s = retry_after_s


class UpstreamError(CachetError):
    """A replica failed before the first response byte, so the request may be retried."""

    def __init__(
        self, replica_id: str, reason: str, *, timeout: bool = False, connect: bool = False
    ) -> None:
        super().__init__(f"replica {replica_id}: {reason}")
        self.replica_id = replica_id
        self.reason = reason
        self.timeout = timeout
        self.connect = connect


class TokenizationError(CachetError):
    """A request's prompt could not be rendered or tokenized; it is routed without prefix info."""


class DiscoveryError(CachetError):
    """The replica list could not be fetched; the router keeps its previous list."""


class MetricsUnavailableError(CachetError):
    """A replica's metrics could not be fetched or parsed; the sample is treated as missing."""
