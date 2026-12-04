from cachet.adapters.httpx_backend import end_to_end


def test_fixed_hop_by_hop_headers_are_dropped() -> None:
    headers = {"Transfer-Encoding": "chunked", "Keep-Alive": "5", "content-type": "text/plain"}
    assert end_to_end(headers) == {"content-type": "text/plain"}


def test_fields_named_by_connection_are_dropped_too() -> None:
    headers = {
        "Connection": "X-Hop, keep-alive ,x-other",
        "x-hop": "local",
        "X-Other": "1",
        "x-request-id": "abc",
    }
    assert end_to_end(headers) == {"x-request-id": "abc"}
