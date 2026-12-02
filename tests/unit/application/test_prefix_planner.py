from cachet.adapters.tokenizers import CharTokenizer
from cachet.application.monitoring import ReplicaMonitor
from cachet.application.prefix import PrefixPlanner
from cachet.application.registry import ReplicaRegistry
from cachet.domain.prefix import PrefixIndex
from cachet.domain.replica import Replica
from tests.fakes import FakeClock, FakeProbe, RecordingTelemetry

CHAT = "/v1/chat/completions"


def planner() -> tuple[PrefixPlanner, RecordingTelemetry]:
    telemetry = RecordingTelemetry()
    p = PrefixPlanner(
        tokenizer=CharTokenizer(chars_per_token=1),
        index=PrefixIndex(),
        block_size=4,
        clock=FakeClock(),
        telemetry=telemetry,
    )
    p.set_capacities({"a": 400, "b": 400})
    return p, telemetry


def chat(system: str, user: str) -> dict[str, object]:
    return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}


def test_plan_finds_the_replica_that_served_a_shared_prefix() -> None:
    p, telemetry = planner()
    first = p.plan(CHAT, chat("shared system prompt " * 4, "q1"))
    assert first.matches == {}
    p.record("a", first)
    second = p.plan(CHAT, chat("shared system prompt " * 4, "a different question"))
    assert set(second.matches) == {"a"}
    assert 0 < second.matches["a"] < len(second.blocks)
    assert telemetry.planned == [len(first.blocks), len(second.blocks)]


def test_untokenizable_requests_route_without_prefix_info() -> None:
    p, _ = planner()
    ctx = p.plan(CHAT, {"messages": "not a list"})
    assert ctx.blocks == ()
    assert p.plan("/v1/completions", {"prompt": 42}).blocks == ()


def test_forget_clears_a_restarted_replica() -> None:
    p, _ = planner()
    ctx = p.plan(CHAT, chat("x" * 64, "y"))
    p.record("a", ctx)
    p.forget("a")
    assert p.plan(CHAT, chat("x" * 64, "y")).matches == {}


async def test_monitor_reports_recovered_replicas() -> None:
    clock = FakeClock()
    registry = ReplicaRegistry(clock, staleness_s=1)
    registry.set_replicas([Replica("a", "http://a")])
    probe = FakeProbe({"a": False})
    recovered: list[str] = []
    monitor = ReplicaMonitor(
        registry=registry, probe=probe, metrics=None, clock=clock,
        telemetry=RecordingTelemetry(), probe_timeout_s=1, scrape_timeout_s=1,
        on_recovered=recovered.append,
    )  # fmt: skip
    await monitor.probe_all()
    probe.healthy["a"] = True
    await monitor.probe_all()
    await monitor.probe_all()
    assert recovered == ["a"]
