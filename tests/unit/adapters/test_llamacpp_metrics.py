import pytest

from cachet.adapters.llamacpp_metrics import parse_llamacpp_metrics
from cachet.domain.errors import MetricsUnavailableError

COLON = """
# HELP llamacpp:requests_processing Number of requests processing.
# TYPE llamacpp:requests_processing gauge
llamacpp:requests_processing 2
# TYPE llamacpp:requests_deferred gauge
llamacpp:requests_deferred 5
# TYPE llamacpp:kv_cache_usage_ratio gauge
llamacpp:kv_cache_usage_ratio 0.42
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 1234
"""


def test_parses_llamacpp_colon_names() -> None:
    sample = parse_llamacpp_metrics(COLON, scraped_at=3.0)
    assert (sample.running, sample.waiting, sample.kv_usage, sample.scraped_at) == (2, 5, 0.42, 3.0)


def test_parses_underscore_names_and_tolerates_missing_kv_gauge() -> None:
    text = "llamacpp_requests_processing 1\nllamacpp_requests_deferred 0\n"
    sample = parse_llamacpp_metrics(text, scraped_at=0.0)
    assert (sample.running, sample.waiting, sample.kv_usage) == (1, 0, None)


def test_out_of_range_kv_is_dropped_not_trusted() -> None:
    text = (
        "llamacpp:requests_processing 1\n"
        "llamacpp:requests_deferred 0\n"
        "llamacpp:kv_cache_usage_ratio 7\n"
    )
    assert parse_llamacpp_metrics(text, 0.0).kv_usage is None


@pytest.mark.parametrize(
    "text",
    [
        "",
        "llamacpp:requests_processing 1\n",
        "llamacpp:requests_processing -1\nllamacpp:requests_deferred 0\n",
        "llamacpp:requests_processing NaN\nllamacpp:requests_deferred 0\n",
        "this is { not prometheus\n",
    ],
)
def test_garbage_is_unavailable(text: str) -> None:
    with pytest.raises(MetricsUnavailableError):
        parse_llamacpp_metrics(text, 0.0)


def test_parses_vllm_metric_names_with_labels() -> None:
    text = "\n".join(  # noqa: FLY002 - one metric line per element reads best
        [
            "# TYPE vllm:num_requests_running gauge",
            'vllm:num_requests_running{model_name="q"} 3.0',
            "# TYPE vllm:num_requests_waiting gauge",
            'vllm:num_requests_waiting{model_name="q"} 1.0',
            "# TYPE vllm:kv_cache_usage_perc gauge",
            'vllm:kv_cache_usage_perc{model_name="q"} 0.25',
            "",
        ]
    )
    sample = parse_llamacpp_metrics(text, 0.0)
    assert (sample.running, sample.waiting, sample.kv_usage) == (3, 1, 0.25)


@pytest.mark.parametrize("value", ["+Inf", "-Inf", "NaN", "-1"])
def test_non_finite_or_negative_load_is_unavailable(value: str) -> None:
    text = f"llamacpp:requests_processing {value}\nllamacpp:requests_deferred 0\n"
    with pytest.raises(MetricsUnavailableError):
        parse_llamacpp_metrics(text, 0.0)
