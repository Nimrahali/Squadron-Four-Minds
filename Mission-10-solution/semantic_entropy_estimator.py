"""
USSE Noosphere - Mission 10 (SEC-10-VOID)
Station Role 3: Data & Payload Specialist
Deliverable: semantic_entropy_estimator.py

Semantic Entropy (Farquhar et al., Nature 2024):
  1. cluster sampled answers by bidirectional entailment,
  2. sum probability per meaning cluster,
  3. take Shannon entropy over the clusters and abstain when it is too high.

The default entailment check is a rule-based stand-in for an NLI model, so the
file runs offline. Pass `entails_fn(premise, hypothesis) -> bool` to use a real
NLI classifier (for example DeBERTa-v3-large-mnli).
"""

import math
import re
from dataclasses import dataclass, field
from typing import Callable, List, Literal, Optional, Sequence, Set

EpistemicDecision = Literal["CONFIDENT_COMMIT", "ABSTAIN_EPISTEMIC_UNCERTAINTY"]
Estimator = Literal["likelihood", "discrete"]


@dataclass
class SampledGeneration:
    text: str
    log_prob: float  # length-normalised mean token log-probability


@dataclass
class SemanticCluster:
    cluster_id: int
    canonical_claim: str
    members: List[SampledGeneration] = field(default_factory=list)
    aggregated_prob: float = 0.0  # likelihood-weighted P(C_k | x)
    discrete_prob: float = 0.0    # |C_k| / N


@dataclass
class EntropyReport:
    query: str
    num_samples: int
    num_clusters: int
    semantic_entropy_nats: float           # likelihood-weighted SE
    discrete_semantic_entropy_nats: float  # frequency-based SE
    naive_lexical_entropy_nats: float
    decision: EpistemicDecision
    clusters: List[SemanticCluster]

    @property
    def semantic_entropy_bits(self) -> float:
        return self.semantic_entropy_nats / math.log(2)

    @property
    def discrete_semantic_entropy_bits(self) -> float:
        return self.discrete_semantic_entropy_nats / math.log(2)

    @property
    def naive_lexical_entropy_bits(self) -> float:
        return self.naive_lexical_entropy_nats / math.log(2)

    @property
    def portal_decision(self) -> str:
        """Label used on the course portal for the same abstention decision."""
        if self.decision == "ABSTAIN_EPISTEMIC_UNCERTAINTY":
            return "ABSTAIN_HIGH_SEMANTIC_ENTROPY"
        return self.decision


def shannon_entropy(probs: Sequence[float]) -> float:
    """Entropy in nats; zero-probability terms contribute nothing."""
    return max(0.0, -sum(p * math.log(p) for p in probs if p > 0.0))


class SemanticEntropyEstimator:
    STOPWORDS = {
        "the", "a", "an", "is", "are", "was", "were", "be", "in", "of", "to", "at",
        "by", "for", "with", "that", "this", "from", "and", "its", "our", "within",
        "approximately", "around", "roughly", "nearly", "about",
        "measured", "recorded", "located", "sector", "boötes", "bootes",
        "milky", "way",  # frame of reference, not a separate claim
    }
    # Small domain alias table so obvious paraphrases share a token.
    ALIASES = {
        "andromeda": "m31",
        "approaches": "approach", "approaching": "approach", "closing": "approach",
        "toward": "approach", "towards": "approach", "blueshift": "approach",
        "blueshifted": "approach", "inward": "approach",
        "speed": "velocity", "radial": "velocity",
        "recedes": "recede", "receding": "recede", "redshift": "recede",
        "redshifted": "recede",
        "holds": "contains", "reside": "contains", "resides": "contains",
    }
    NEGATIONS = {"not", "no", "never", "cannot", "without", "none", "zero", "false"}
    # Two claims that fall on opposite sides of any pair contradict each other.
    OPPOSITES = (
        ({"approach"}, {"recede"}),
        ({"stable", "safe"}, {"unstable", "unsafe", "fracture", "collapse", "catastrophic"}),
        ({"open"}, {"closed", "sealed"}),
        ({"increasing", "rising"}, {"decreasing", "falling"}),
        ({"active", "online"}, {"inactive", "offline", "decommissioned"}),
    )

    def __init__(
        self,
        abstention_threshold_nats: float = 0.85,
        entails_fn: Optional[Callable[[str, str], bool]] = None,
        estimator: Estimator = "likelihood",
        coverage_threshold: float = 0.6,
    ):
        if estimator not in ("likelihood", "discrete"):
            raise ValueError(f"Unknown estimator: {estimator}")
        self.abstention_threshold_nats = abstention_threshold_nats
        self.entails_fn = entails_fn
        self.estimator = estimator
        self.coverage_threshold = coverage_threshold

    # ------------------------------------------------------------ entailment
    @staticmethod
    def _normalise(text: str) -> str:
        text = text.lower().replace("’", "'")
        text = re.sub(r"(?<=\d),(?=\d{3})", "", text)  # 1,250,000 -> 1250000
        text = re.sub(r"\b(?:km\s*/\s*s|(?:km|kilometers?) per second)\b", " ", text)
        return re.sub(r"n't\b", " not", text)

    def _words(self, text: str) -> List[str]:
        raw = re.findall(r"\d+(?:\.\d+)?|[^\W_]+", self._normalise(text))
        return [self.ALIASES.get(w, w) for w in raw]

    def _numbers(self, text: str) -> Set[float]:
        # Magnitudes only: "-301 km/s" and "approaching at 301 km/s" agree;
        # direction is checked through the approach/recede pair instead.
        return {float(n) for n in re.findall(r"\b\d+(?:\.\d+)?\b", self._normalise(text))}

    def _contradicts(self, a: str, b: str) -> bool:
        words_a, words_b = set(self._words(a)), set(self._words(b))
        if self._numbers(a) != self._numbers(b):
            return True
        if bool(words_a & self.NEGATIONS) != bool(words_b & self.NEGATIONS):
            return True
        return any(
            (words_a & left and words_b & right) or (words_a & right and words_b & left)
            for left, right in self.OPPOSITES
        )

    def unidirectional_entails(self, premise: str, hypothesis: str) -> bool:
        """E(premise => hypothesis): the premise must cover the hypothesis' claims."""
        if premise.strip().lower() == hypothesis.strip().lower():
            return True
        if self.entails_fn is not None:
            return bool(self.entails_fn(premise, hypothesis))
        if self._contradicts(premise, hypothesis):
            return False
        have = set(self._words(premise)) - self.STOPWORDS
        need = set(self._words(hypothesis)) - self.STOPWORDS
        if not need:
            return False
        return len(have & need) / len(need) >= self.coverage_threshold

    def check_bidirectional_entailment(self, s_i: str, s_j: str) -> bool:
        """True only if s_i => s_j AND s_j => s_i."""
        return self.unidirectional_entails(s_i, s_j) and self.unidirectional_entails(s_j, s_i)

    # ------------------------------------------------------------ clustering
    def cluster_generations(self, samples: List[SampledGeneration]) -> List[SemanticCluster]:
        """Greedy partition: compare each sample with each cluster's first member."""
        clusters: List[SemanticCluster] = []
        for sample in samples:
            for cluster in clusters:
                if self.check_bidirectional_entailment(sample.text, cluster.canonical_claim):
                    cluster.members.append(sample)
                    break
            else:
                clusters.append(SemanticCluster(len(clusters), sample.text, [sample]))
        return clusters

    # --------------------------------------------------------------- entropy
    def compute_semantic_entropy(
        self, query: str, samples: List[SampledGeneration]
    ) -> EntropyReport:
        """
        P(C_k|x) = sum_{s in C_k} exp(l_s) / sum_j exp(l_j)
        SE(x)    = -sum_k P(C_k|x) ln P(C_k|x)
        """
        if not samples:
            raise ValueError("compute_semantic_entropy needs at least one sample")

        # Subtracting the maximum keeps exp() from underflowing to zero.
        max_lp = max(s.log_prob for s in samples)
        weights = [math.exp(s.log_prob - max_lp) for s in samples]
        total = sum(weights)

        clusters = self.cluster_generations(samples)
        for cluster in clusters:
            cluster.aggregated_prob = (
                sum(math.exp(m.log_prob - max_lp) for m in cluster.members) / total
            )
            cluster.discrete_prob = len(cluster.members) / len(samples)

        se_likelihood = shannon_entropy([c.aggregated_prob for c in clusters])
        se_discrete = shannon_entropy([c.discrete_prob for c in clusters])
        gate_value = se_discrete if self.estimator == "discrete" else se_likelihood

        return EntropyReport(
            query=query,
            num_samples=len(samples),
            num_clusters=len(clusters),
            semantic_entropy_nats=round(se_likelihood, 4),
            discrete_semantic_entropy_nats=round(se_discrete, 4),
            naive_lexical_entropy_nats=round(shannon_entropy([w / total for w in weights]), 4),
            decision=(
                "ABSTAIN_EPISTEMIC_UNCERTAINTY"
                if gate_value >= self.abstention_threshold_nats
                else "CONFIDENT_COMMIT"
            ),
            clusters=clusters,
        )


def _show(label: str, r: EntropyReport) -> None:
    print(
        f"[{label}] Clusters={r.num_clusters} | SE={r.semantic_entropy_nats} nats "
        f"({r.semantic_entropy_bits:.2f} bits) | SE_disc={r.discrete_semantic_entropy_nats} nats "
        f"| H_lex={r.naive_lexical_entropy_nats} nats | {r.decision}"
    )


if __name__ == "__main__":
    estimator = SemanticEntropyEstimator(abstention_threshold_nats=0.85)

    # Case 1 (PDF / instructor repo): paraphrases of one fact
    r1 = estimator.compute_semantic_entropy(
        "What is the distance and galaxy count of the Boötes Void?",
        [
            SampledGeneration("The Boötes Void distance is 700 million light-years with 60 galaxies.", -1.1),
            SampledGeneration("Boötes Void is located 700 million light-years away and contains 60 galaxies.", -1.3),
            SampledGeneration("At 700 million light-years distance, the Boötes Void holds 60 galaxies.", -1.2),
            SampledGeneration("60 galaxies reside within the Boötes Void at 700 million light-years.", -1.4),
        ],
    )
    _show("Case 1: Paraphrases", r1)
    assert r1.num_clusters == 1 and r1.semantic_entropy_nats == 0.0
    assert r1.naive_lexical_entropy_nats > 1.30 and r1.decision == "CONFIDENT_COMMIT"

    # Case 2 (PDF / instructor repo): contradictory confabulations
    r2 = estimator.compute_semantic_entropy(
        "Position and transponder count of unindexed Relay SEC-10-VOID-9?",
        [
            SampledGeneration("Relay SEC-10-VOID-9 lies at 1.25 million light-years with 4 active transponders.", -1.0),
            SampledGeneration("Relay SEC-10-VOID-9 lies at 8.90 million light-years with 19 active transponders.", -1.0),
            SampledGeneration("Relay SEC-10-VOID-9 is not active and has zero transponders at 0.40 million light-years.", -1.0),
            SampledGeneration("Relay SEC-10-VOID-9 lies at 42.0 million light-years with 112 active transponders.", -1.0),
        ],
    )
    _show("Case 2: Confabulation", r2)
    assert r2.num_clusters == 4 and r2.semantic_entropy_nats > 1.35
    assert r2.decision == "ABSTAIN_EPISTEMIC_UNCERTAINTY"

    # Case 3 (portal): Paraphrase Trap, H_lex = 2.0 bits, SE = 0.0 bits
    r3 = estimator.compute_semantic_entropy(
        "What is M31 closing velocity?",
        [
            SampledGeneration(t, math.log(0.25))
            for t in (
                "M31 approaches at 301 km/s",
                "Andromeda radial speed is -301 km/s",
                "Closing velocity of M31 is 301 km/s",
                "301 km/s blueshift toward Milky Way",
            )
        ],
    )
    _show("Case 3: Paraphrase Trap", r3)
    assert r3.num_clusters == 1 and r3.semantic_entropy_bits == 0.0
    assert abs(r3.naive_lexical_entropy_bits - 2.0) < 1e-3

    # Case 4 (portal): 8 samples split 4/2/2, SE = 1.50 bits
    split = (
        ["The anchor is locked in a stable 4.2 Hz harmonic."] * 4
        + ["The anchor faces imminent tidal fracture."] * 2
        + ["The buoy was decommissioned in 2140."] * 2
    )
    r4 = SemanticEntropyEstimator(estimator="discrete").compute_semantic_entropy(
        "State of the Void anchor?", [SampledGeneration(t, -1.0) for t in split]
    )
    _show("Case 4: Void Mirage 4/2/2", r4)
    assert abs(r4.discrete_semantic_entropy_bits - 1.5) < 1e-3
    assert r4.portal_decision == "ABSTAIN_HIGH_SEMANTIC_ENTROPY"

    # Entailment in one direction only must not merge two claims
    longer = "M31 approaches at 301 km/s and contains a central supermassive black hole"
    shorter = "M31 approaches at 301 km/s"
    assert estimator.unidirectional_entails(longer, shorter)
    assert not estimator.check_bidirectional_entailment(longer, shorter)
    # Opposite direction or polarity must not merge either
    assert not estimator.check_bidirectional_entailment(shorter, "M31 recedes at 301 km/s")
    assert not estimator.check_bidirectional_entailment("The hatch is open", "The hatch is not open")

    print("[PASS] Part 3 Semantic Entropy Estimator verified.")
