"""Part 3: MemGPT Virtual Context Manager & Tri-Factor Scorer.
Standalone Python 3.10+ implementation; no external dependencies.
Token counting and embeddings can be replaced with model-specific functions.
"""
from collections import deque, Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
import re
from typing import Callable


def utcnow():
    return datetime.now(timezone.utc)


def estimate_tokens(text):
    # Approximation, not a model-specific tokenizer.
    return math.ceil(len(text.encode('utf-8')) / 4)


def lexical_similarity(a, b):
    """Cosine similarity over word-frequency vectors (offline fallback)."""
    x, y = (Counter(re.findall(r'\w+', t.lower())) for t in (a, b))
    denominator = math.sqrt(sum(v*v for v in x.values()) * sum(v*v for v in y.values()))
    return sum(v*y[k] for k, v in x.items()) / denominator if denominator else 0.0


@dataclass
class Memory:
    text: str
    importance: float = 5.0
    role: str = 'memory'
    created_at: datetime = field(default_factory=utcnow)
    last_accessed: datetime = field(default_factory=utcnow)

    def __post_init__(self):
        if not 1 <= self.importance <= 10:
            raise ValueError('Importance must be between 1 and 10.')


class MemGPTVirtualPager:
    """Pinned system/core memory plus a pageable FIFO conversation queue."""

    def __init__(self, max_tokens=4096, system='', core_memory='',
                 token_counter: Callable = estimate_tokens,
                 similarity: Callable = lexical_similarity,
                 weights=(1.0, 1.0, 1.0), decay=0.995):
        if max_tokens <= 0 or not 0 < decay <= 1:
            raise ValueError('Invalid token budget or recency decay.')
        if len(weights) != 3 or any(not math.isfinite(w) or w < 0 for w in weights) or not sum(weights):
            raise ValueError('Provide three nonnegative weights with positive sum.')
        self.max_tokens = max_tokens
        self.system = system
        self.core_memory = core_memory
        self.fifo_queue = deque()
        self.recall_storage = []
        self.archival_storage = []
        self.interrupts = []
        self.token_counter = token_counter
        self.similarity = similarity
        self.weights = weights
        self.decay = decay
        self._warned = False
        if self.token_usage >= max_tokens:
            raise ValueError('Pinned context must leave room in the token budget.')
        self.handle_pressure()

    @property
    def main_context(self):
        return '\n'.join([self.system, self.core_memory] + [f'{m.role}: {m.text}' for m in self.fifo_queue])

    @property
    def token_usage(self):
        return self.token_counter(self.main_context)

    @property
    def pressure(self):
        return self.token_usage / self.max_tokens

    def _interrupt(self, kind):
        self.interrupts.append({'type': kind, 'tokens': self.token_usage,
                                'pressure': self.pressure})

    def handle_pressure(self):
        """Warn at 70%; at 100%, page oldest messages out toward 70%."""
        if self.pressure >= .7 and not self._warned:
            self._interrupt('WARNING_70')
            self._warned = True
        if self.pressure >= 1:
            self._interrupt('OVERFLOW_100')
            while self.fifo_queue and self.pressure >= .7:
                self.archival_storage.append(self.fifo_queue.popleft())
        if self.pressure < .7:
            self._warned = False

    def add_message(self, text, role='user', importance=5.0):
        memory = Memory(text=text, role=role, importance=importance)
        # Recall retains the full conversation, even after eviction.
        self.recall_storage.append(memory)
        self.fifo_queue.append(memory)
        self.handle_pressure()
        return memory

    def update_core_memory(self, text):
        if self.token_counter(self.system + '\n' + text) >= self.max_tokens:
            raise ValueError('Core memory would exhaust pinned context budget.')
        self.core_memory = text
        self.handle_pressure()

    def archive_memory(self, text, importance=5.0):
        memory = Memory(text=text, importance=importance)
        self.archival_storage.append(memory)
        return memory

    def search_recall(self, query, limit=5):
        if limit < 0:
            raise ValueError('Limit must be nonnegative.')
        return [m for m in reversed(self.recall_storage) if query.casefold() in m.text.casefold()][:limit]

    def score_components(self, memory, query, now=None):
        now = now or utcnow()
        hours = max(0.0, (now - memory.last_accessed).total_seconds() / 3600)
        return (self.decay ** hours, memory.importance,
                float(self.similarity(memory.text, query)))

    @staticmethod
    def _normalize(values):
        low, high = min(values), max(values)
        return [(v-low)/(high-low) for v in values] if high > low else [0.0]*len(values)

    def rank_archival(self, query, top_k=5, touch=True):
        """Park-style weighted sum of candidate-wise min-max normalized factors.
        Constant factors contribute zero because they cannot distinguish candidates.
        Returns dictionaries containing the memory, score and normalized factors.
        """
        if top_k < 0:
            raise ValueError('top_k must be nonnegative.')
        if not self.archival_storage or top_k == 0:
            return []
        now = utcnow()
        raw = [self.score_components(m, query, now) for m in self.archival_storage]
        normalized = [self._normalize(column) for column in zip(*raw)]
        results = []
        for i, memory in enumerate(self.archival_storage):
            factors = tuple(column[i] for column in normalized)
            score = sum(w*f for w, f in zip(self.weights, factors))
            results.append(dict(memory=memory, score=score, recency=factors[0],
                                importance=factors[1], relevance=factors[2]))
        results.sort(key=lambda r: r['score'], reverse=True)
        selected = results[:top_k]
        if touch:
            for result in selected:
                result['memory'].last_accessed = now
        return selected

    def page_in(self, memory):
        """Load an external memory into main context if it fits after eviction."""
        if self.token_counter('\n'.join([self.system, self.core_memory, f'{memory.role}: {memory.text}'])) >= self.max_tokens:
            return False
        if any(m is memory for m in self.fifo_queue):
            return True
        self.fifo_queue.append(memory)
        self.handle_pressure()
        retained = any(m is memory for m in self.fifo_queue)
        if retained:
            memory.last_accessed = utcnow()
        return retained


def run_tests():
    from datetime import timedelta
    # Character counter makes threshold tests deterministic.
    p = MemGPTVirtualPager(100, token_counter=len)
    p.add_message('x'*62)  # 71 characters including separators and role.
    assert any(e['type']=='WARNING_70' for e in p.interrupts)
    first = p.fifo_queue[0]
    p.add_message('y'*30)
    assert any(e['type']=='OVERFLOW_100' for e in p.interrupts)
    assert p.archival_storage[0] is first
    assert p.pressure < 1 and len(p.recall_storage)==2
    q = MemGPTVirtualPager()
    old = q.archive_memory('weather forecast', 1)
    old.last_accessed -= timedelta(hours=100)
    best = q.archive_memory('Python programming language', 10)
    assert q.rank_archival('Python programming', 1)[0]['memory'] is best
    assert q.page_in(best)
    assert 'Python programming' in q.main_context
    assert q.rank_archival('test', 0)==[]
    print('All built-in tests passed.')


def demo():
    pager = MemGPTVirtualPager(max_tokens=100, system='You are a helpful assistant.', core_memory='User studies AI.')
    for i in range(8):
        pager.add_message(f'Message {i}: learning about virtual context and memory paging.', importance=6)
    pager.archive_memory('MemGPT uses external archival memory for long-term retrieval.', 10)
    print('Interrupts:', pager.interrupts)
    print('Main context:', pager.main_context)
    print('Recall entries:', len(pager.recall_storage))
    print('Archival entries:', len(pager.archival_storage))
    for result in pager.rank_archival('MemGPT archival memory', 3):
        print(f"Score {result['score']:.4f}: {result['memory'].text}")


if __name__ == '__main__':
    run_tests()
    demo()
