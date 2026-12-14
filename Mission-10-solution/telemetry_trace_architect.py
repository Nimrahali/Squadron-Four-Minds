"""AURA agent DAG tracer. Python 3.10+; optional opentelemetry-api integration."""
from dataclasses import dataclass, field
from math import isfinite
from uuid import uuid4
import json


@dataclass
class AgentSpan:
    name: str
    start_ms: float
    end_ms: float
    span_id: str = field(default_factory=lambda: uuid4().hex[:16])
    parent_ids: tuple[str, ...] = ()
    model: str = 'unknown'
    input_tokens: int = 0
    output_tokens: int = 0
    input_price_per_million: float = 0.0
    output_price_per_million: float = 0.0
    safety: str = 'OK'
    operation: str = 'invoke_agent'

    def __post_init__(self):
        self.parent_ids = tuple(self.parent_ids)
        self.safety = self.safety.upper()
        if not self.name or not self.span_id:
            raise ValueError('Name and span ID are required')
        if not all(isfinite(x) for x in (self.start_ms, self.end_ms)) or self.end_ms < self.start_ms:
            raise ValueError('Invalid timestamps')
        for n in (self.input_tokens, self.output_tokens):
            if type(n) is not int or n < 0:
                raise ValueError('Token counts must be nonnegative integers')
        for p in (self.input_price_per_million, self.output_price_per_million):
            if not isfinite(p) or p < 0:
                raise ValueError('Invalid token price')
        if self.safety not in ('OK', 'WARNING', 'BLOCK'):
            raise ValueError('Invalid safety level')
        if len(set(self.parent_ids)) != len(self.parent_ids):
            raise ValueError('Duplicate dependency')

    @property
    def latency_ms(self):
        return self.end_ms - self.start_ms

    @property
    def cost_usd(self):
        return (self.input_tokens * self.input_price_per_million + self.output_tokens * self.output_price_per_million) / 1_000_000

    def attributes(self):
        return {'gen_ai.operation.name': self.operation, 'gen_ai.request.model': self.model,
                'gen_ai.usage.input_tokens': self.input_tokens, 'gen_ai.usage.output_tokens': self.output_tokens,
                'aura.span.id': self.span_id, 'aura.cost.usd': self.cost_usd,
                'aura.latency.ms': self.latency_ms, 'aura.safety.level': self.safety}


class AgentTraceCollector:
    def __init__(self, latency_warning_ms=5000, cost_warning_usd=1.0, token_warning=100000):
        self.spans = {}
        self.trace_id = uuid4().hex
        self.latency_warning_ms = latency_warning_ms
        self.cost_warning_usd = cost_warning_usd
        self.token_warning = token_warning

    def add_span(self, span: AgentSpan):
        if span.span_id in self.spans:
            raise ValueError('Duplicate span ID')
        self.spans[span.span_id] = span

    def validate(self):
        # Kahn topological sort: detects missing dependencies and cycles.
        indegree = {sid: 0 for sid in self.spans}
        children = {sid: [] for sid in self.spans}
        for sid, span in self.spans.items():
            for parent in span.parent_ids:
                if parent not in self.spans:
                    raise ValueError(f'Missing dependency: {parent}')
                indegree[sid] += 1
                children[parent].append(sid)
        queue = [sid for sid, n in indegree.items() if n == 0]
        order = []
        while queue:
            sid = queue.pop(0)
            order.append(sid)
            for child in children[sid]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)
        if len(order) != len(self.spans):
            raise ValueError('Cycle detected in agent DAG')
        return order

    def rollup(self):
        order = self.validate()
        spans = list(self.spans.values())
        inputs = sum(s.input_tokens for s in spans)
        outputs = sum(s.output_tokens for s in spans)
        cost = sum(s.cost_usd for s in spans)
        elapsed = max(s.end_ms for s in spans) - min(s.start_ms for s in spans) if spans else 0
        anomalies = []
        critical = {}
        for sid in order:
            s = self.spans[sid]
            critical[sid] = s.latency_ms + max((critical[p] for p in s.parent_ids), default=0)
            if s.safety != 'OK':
                anomalies.append({'span_id': sid, 'level': s.safety, 'reason': 'Safety anomaly'})
            if s.latency_ms > self.latency_warning_ms:
                anomalies.append({'span_id': sid, 'level': 'WARNING', 'reason': 'Span latency threshold exceeded'})
        for value, threshold, reason in ((cost, self.cost_warning_usd, 'Cost'), (inputs + outputs, self.token_warning, 'Token usage'), (elapsed, self.latency_warning_ms, 'Trace latency')):
            if value > threshold:
                anomalies.append({'level': 'WARNING', 'reason': reason + ' threshold exceeded'})
        rank = {'OK': 0, 'WARNING': 1, 'BLOCK': 2}
        status = max((a['level'] for a in anomalies), key=rank.get, default='OK')
        return {'trace_id': self.trace_id, 'valid_dag': True, 'span_count': len(spans), 'topological_order': order,
                'input_tokens': inputs, 'output_tokens': outputs, 'total_tokens': inputs + outputs,
                'total_cost_usd': cost, 'wall_latency_ms': elapsed, 'sum_latency_ms': sum(s.latency_ms for s in spans),
                'critical_path_work_ms': max(critical.values(), default=0), 'status': status, 'anomalies': anomalies}

    def export_otel(self, tracer):
        """Export recorded spans; first dependency is parent, others are OTel links.
        Timestamps must be Unix epoch milliseconds for meaningful SDK export.
        Configure an SDK span processor/exporter before calling this method.
        """
        from opentelemetry import trace
        contexts = {}
        for sid in self.validate():
            s = self.spans[sid]
            parents = s.parent_ids
            context = trace.set_span_in_context(contexts[parents[0]]) if parents else trace.set_span_in_context(trace.INVALID_SPAN)
            links = [trace.Link(contexts[p].get_span_context()) for p in parents[1:]]
            span = tracer.start_span(s.name, context=context, links=links, attributes={**s.attributes(), 'aura.trace.id': self.trace_id}, start_time=int(s.start_ms * 1_000_000))
            contexts[sid] = span
            if s.safety == 'BLOCK':
                span.set_status(trace.Status(trace.StatusCode.ERROR, 'Safety block'))
            if s.safety != 'OK':
                span.add_event('aura.safety.anomaly', {'level': s.safety})
            span.end(end_time=int(s.end_ms * 1_000_000))


def demo():
    c = AgentTraceCollector()
    c.add_span(AgentSpan('Planner', 0, 100, 'plan', input_tokens=1000, output_tokens=200, input_price_per_million=2, output_price_per_million=8))
    c.add_span(AgentSpan('Tool', 100, 300, 'tool', ('plan',)))
    c.add_span(AgentSpan('Safety check', 100, 250, 'check', ('plan',), safety='WARNING'))
    c.add_span(AgentSpan('Final response', 300, 400, 'final', ('tool', 'check'), safety='BLOCK'))
    result = c.rollup()
    assert result['status'] == 'BLOCK' and result['total_tokens'] == 1200
    assert abs(result['total_cost_usd'] - 0.0036) < 1e-10
    assert result['wall_latency_ms'] == 400
    for parents in [('missing',), ('bad',)]:
        bad = AgentTraceCollector()
        bad.add_span(AgentSpan('Invalid', 0, 1, 'bad', parents))
        try:
            bad.validate()
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid graph accepted')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    demo()
