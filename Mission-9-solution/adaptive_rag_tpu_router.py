"""Mission 09, Part 1: adaptive RAG routing and hardware dispatch.
Run with --self-test or pass a query as a command-line argument.
Latency budgets are configurable planning estimates, not benchmarks.
"""
import argparse
import importlib
import json
import re
from dataclasses import dataclass, asdict


def get_compute_device():
    """Return a verified torch device: TPU first, then CUDA/MPS, then CPU."""
    try:
        import torch
    except ImportError:
        return 'cpu'
    try:
        importlib.import_module('torch_tpu')
        for name in ('tpu:0', 'tpu'):
            try:
                device = torch.device(name)
                torch.ones(1, device=device).cpu()
                return device
            except Exception:
                continue
    except Exception:
        pass
    # Alternative TPU runtime for environments using PyTorch/XLA.
    try:
        import torch_xla.runtime as xr
        if xr.device_type() == 'TPU':
            import torch_xla.core.xla_model as xm
            device = xm.xla_device()
            torch.ones(1, device=device).cpu()
            return device
    except Exception:
        pass
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


@dataclass
class RoutingDecision:
    route: str
    device: str
    subqueries: list
    latency_budget_ms: int
    strategy: str


class AdaptiveRAGRouter:
    """A: direct response; B: single retrieval; C: decomposed multi-hop RAG."""
    BASE_MS = {'A': 300, 'B': 1200, 'C': 2500}
    FACTORS = {'tpu': 0.6, 'xla': 0.6, 'cuda': 0.7, 'mps': 0.85, 'cpu': 1.0}
    STRATEGIES = {'A': 'direct_generation', 'B': 'single_retrieval',
                  'C': 'multi_hop_retrieval_and_synthesis'}

    def __init__(self, device=None):
        self.device = get_compute_device() if device is None else device

    def classify_query(self, query):
        q = query.strip().lower()
        if not q:
            raise ValueError('Query must not be empty')
        if (re.search(r'\b(compare|contrast|versus|vs\.?|multi-hop|relationship between|pros and cons|synthesize)\b', q)
                or len(re.findall(r'\?', q)) > 1
                or re.search(r'\b(?:and|then)\s+(?:what|why|how|when|where|who|which|explain|evaluate|calculate)\b', q)
                or len(q.split()) > 35):
            return 'C'
        if (re.fullmatch(r'(hi|hello|hey|thanks|thank you|good morning)[!. ]*', q)
                or re.fullmatch(r'(?:what is\s+)?\d+\s*[+*/-]\s*\d+\s*\??', q)
                or re.match(r'^(write|rewrite|translate|summarize this text)\b', q)):
            return 'A'
        return 'B'

    def decompose_query(self, query):
        q = query.strip().rstrip('?')
        match = re.match(r'^(?:compare|contrast)\s+(.+?)\s+(?:and|with|versus|vs\.?)\s+(.+)$', q, re.I)
        if match:
            a, b = match.groups()
            return [f'What are the relevant characteristics of {a}?',
                    f'What are the relevant characteristics of {b}?',
                    f'What evidence supports a comparison of {a} and {b}?']
        parts = re.split(r'\?\s*|;\s*|\b(?:and|then)\s+(?=(?:what|why|how|when|where|who|which|explain|evaluate|calculate)\b)', q, flags=re.I)
        parts = [p.strip(' ,') for p in parts if p.strip(' ,')]
        if len(parts) > 1:
            return [p.rstrip('?') + '?' for p in parts]
        return [f'What background facts are needed to answer: {q}?',
                f'What evidence and relationships directly address: {q}?',
                f'What conclusions and limitations follow from the evidence for: {q}?']

    def compute_latency_budget(self, route, num_subqueries=1):
        if route not in self.BASE_MS or num_subqueries < 1:
            raise ValueError('Invalid route or subquery count')
        kind = str(self.device).split(':')[0].lower()
        # Retrieval/network overhead is not accelerated by the compute device.
        overhead = {'A': 0, 'B': 400, 'C': 700}[route]
        compute = self.BASE_MS[route] - overhead
        if route == 'C':
            overhead += 250 * (num_subqueries - 1)
            compute += 350 * (num_subqueries - 1)
        return round(overhead + compute * self.FACTORS.get(kind, 1.0))

    def route(self, query):
        route = self.classify_query(query)
        subqueries = self.decompose_query(query) if route == 'C' else ([query.strip()] if route == 'B' else [])
        return RoutingDecision(route, str(self.device), subqueries,
                               self.compute_latency_budget(route, max(1, len(subqueries))),
                               self.STRATEGIES[route])


def self_test():
    router = AdaptiveRAGRouter('cpu')
    assert router.route('Hello').route == 'A'
    assert router.route('What is retrieval augmented generation?').route == 'B'
    result = router.route('Compare BM25 and dense retrieval')
    assert result.route == 'C' and len(result.subqueries) == 3
    assert AdaptiveRAGRouter('tpu:0').compute_latency_budget('C', 3) < result.latency_budget_ms
    assert router.compute_latency_budget('C', 3) > router.compute_latency_budget('C', 1)
    try:
        router.route(' ')
    except ValueError:
        pass
    else:
        raise AssertionError('Empty query accepted')
    print('All routing and latency tests passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('query', nargs='*')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        router = AdaptiveRAGRouter()
        queries = [' '.join(args.query)] if args.query else ['Hello', 'What is RAG?', 'Compare BM25 and dense retrieval']
        for query in queries:
            print(json.dumps({'query': query, **asdict(router.route(query))}, indent=2))
