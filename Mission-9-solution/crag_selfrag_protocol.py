"""Mission 09, Part 2: CRAG and Self-RAG protocol.
Offline baseline; inject a learned relevance evaluator for production use.
"""
import re
import math
from collections import Counter

STOP = set('a an the is are was were of to in on for and or with by what which how does do did please explain tell me about'.split())

def tokens(text):
    return [w for w in re.findall(r'\b\w+\b', text.lower()) if w not in STOP]

def relevance(query, document):
    q, d = set(tokens(query)), set(tokens(document))
    return len(q & d) / len(q) if q else 0.0

class CRAGEvaluator:
    def __init__(self, theta_high=0.7, theta_low=0.3, strip_threshold=0.3, scorer=None):
        if not 0 <= theta_low < theta_high <= 1 or not 0 <= strip_threshold <= 1:
            raise ValueError('Invalid thresholds')
        self.theta_high, self.theta_low = theta_high, theta_low
        self.strip_threshold = strip_threshold
        self.scorer = scorer or relevance

    def score(self, query, document):
        value = float(self.scorer(query, document))
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('Relevance must be in [0, 1]')
        return value

    def classify(self, score):
        if score >= self.theta_high:
            return 'CORRECT'
        if score <= self.theta_low:
            return 'INCORRECT'
        return 'AMBIGUOUS'

    def filter_strips(self, query, documents):
        strips, seen = [], set()
        for document in documents:
            for sentence in re.split(r'(?<=[.!?])\s+|\n+', document.strip()):
                sentence = sentence.strip()
                key = sentence.casefold()
                if sentence and key not in seen and self.score(query, sentence) >= self.strip_threshold:
                    strips.append(sentence)
                    seen.add(key)
        return strips

    def reformulate_query(self, query):
        keywords = list(dict.fromkeys(tokens(query)))
        return ' '.join(keywords) or query.strip()

    def evaluate(self, query, documents, relay=None):
        """Relay is an optional callable accepting a query and returning text documents."""
        documents = list(documents)
        scores = [self.score(query, doc) for doc in documents]
        confidence = max(scores, default=0.0)
        decision = self.classify(confidence)
        local = [doc for doc, score in zip(documents, scores) if score > self.theta_low] if decision != 'INCORRECT' else []
        relay_query = self.reformulate_query(query) if decision != 'CORRECT' else None
        external = list(relay(relay_query)) if relay_query is not None and relay is not None else []
        strips = self.filter_strips(query, local + external)
        return {'decision': decision, 'confidence': confidence, 'document_scores': scores,
                'strips': strips, 'context': '\n'.join(strips), 'relay_query': relay_query,
                'relay_required': relay_query is not None, 'relay_called': relay_query is not None and relay is not None}

class SelfRAGCritiqueScorer:
    """Rank beams using normalized reflection-token probabilities or hard labels."""
    VALUES = {'[ISREL]': {'relevant': 1, 'irrelevant': 0},
              '[ISSUP]': {'fully supported': 1, 'partially supported': 0.5, 'no support': 0},
              '[ISUSE]': {str(i): (i-1)/4 for i in range(1, 6)}}

    def __init__(self, weights=(1.0, 1.0, 0.5), generation_weight=0.0):
        if len(weights) != 3 or any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0 or not math.isfinite(generation_weight) or generation_weight < 0:
            raise ValueError('Invalid weights')
        self.weights = weights
        self.generation_weight = generation_weight

    def token_score(self, token, prediction):
        values = self.VALUES[token]
        if not isinstance(prediction, dict):
            return values[str(prediction).lower()]
        total = weighted = 0.0
        for label, probability in prediction.items():
            p = float(probability)
            if not math.isfinite(p) or p < 0 or p > 1:
                raise ValueError('Invalid probability')
            weighted += values[str(label).lower()] * p
            total += p
        if total <= 0:
            raise ValueError('Empty probability mass')
        return weighted / total

    def score(self, candidate):
        scores = [self.token_score(token, candidate[token]) for token in self.VALUES]
        reflection = sum(w*s for w,s in zip(self.weights, scores)) / sum(self.weights)
        generation = float(candidate.get('generation_logprob', 0.0))
        if not math.isfinite(generation) or generation > 0:
            raise ValueError('Expected finite nonpositive generation log probability')
        return reflection + self.generation_weight * generation

    def rank_candidates(self, candidates, beam_width=None):
        if beam_width is not None and (not isinstance(beam_width, int) or beam_width < 1):
            raise ValueError('beam_width must be positive')
        ranked = sorted((dict(c, score=self.score(c)) for c in candidates), key=lambda c: c['score'], reverse=True)
        return ranked if beam_width is None else ranked[:beam_width]


def self_test():
    crag = CRAGEvaluator()
    q = 'Mars relay frequency'
    assert crag.evaluate(q, ['Mars relay frequency is 8 GHz. Cats sleep.'])['strips'] == ['Mars relay frequency is 8 GHz.']
    assert crag.evaluate(q, ['Mars relay exists.'])['decision'] == 'AMBIGUOUS'
    result = crag.evaluate(q, ['Cats sleep.'], relay=lambda query: ['Mars relay frequency is 8 GHz.'])
    assert result['decision'] == 'INCORRECT' and result['relay_called'] and result['strips']
    assert crag.evaluate(q, [])['relay_required']
    scorer = SelfRAGCritiqueScorer()
    good = {'text': 'Supported answer', '[ISREL]': {'relevant': .9, 'irrelevant': .1}, '[ISSUP]': 'fully supported', '[ISUSE]': 5}
    bad = {'text': 'Unsupported answer', '[ISREL]': 'irrelevant', '[ISSUP]': 'no support', '[ISUSE]': 1}
    assert scorer.rank_candidates([bad, good], 1)[0]['text'] == good['text']
    print('All CRAG and Self-RAG self-tests passed.')

if __name__ == '__main__':
    self_test()
