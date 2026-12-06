"""OpenTelemetry setup. No endpoint configured means a no-op tracer: zero cost, no globals."""

from collections.abc import MutableMapping

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

PROPAGATOR = TraceContextTextMapPropagator()


def build_tracer_provider(service_name: str, otlp_endpoint: str | None) -> TracerProvider | None:
    """A provider exporting over OTLP/HTTP, or None when tracing is off."""
    if otlp_endpoint is None:
        return None
    provider = TracerProvider(resource=Resource.create({SERVICE_NAME: service_name}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint)))
    return provider


def tracer_from(provider: TracerProvider | None) -> trace.Tracer:
    """The router's tracer; a no-op tracer when tracing is off."""
    if provider is None:
        return trace.NoOpTracer()
    return provider.get_tracer("cachet")


def extract_context(headers: MutableMapping[str, str]) -> Context:
    """Continue the caller's trace from its ``traceparent`` header, if any."""
    return PROPAGATOR.extract(carrier=headers)


def inject_context(headers: MutableMapping[str, str]) -> None:
    """Write the current span's ``traceparent`` into outgoing headers."""
    PROPAGATOR.inject(carrier=headers)
