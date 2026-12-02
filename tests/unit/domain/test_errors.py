import pytest

from cachet.domain.errors import (
    AdmissionRejectedError,
    CachetError,
    NoReplicaAvailableError,
    UpstreamError,
)


@pytest.mark.parametrize(
    "error",
    [
        NoReplicaAvailableError("pool empty"),
        AdmissionRejectedError("queue full", retry_after_s=1.0),
        UpstreamError("r0", "connect timeout"),
    ],
)
def test_every_domain_error_is_a_cachet_error(error: CachetError) -> None:
    assert isinstance(error, CachetError)


def test_admission_rejection_carries_retry_hint() -> None:
    error = AdmissionRejectedError("queue full", retry_after_s=2.5)
    assert error.reason == "queue full"
    assert error.retry_after_s == 2.5


def test_admission_rejection_rejects_negative_retry_hint() -> None:
    with pytest.raises(ValueError, match="retry_after_s"):
        AdmissionRejectedError("queue full", retry_after_s=-1)


def test_upstream_error_names_the_replica() -> None:
    error = UpstreamError("r1", "reset before first byte")
    assert error.replica_id == "r1"
    assert str(error) == "replica r1: reset before first byte"
