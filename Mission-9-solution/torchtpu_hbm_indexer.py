"""
USSE Noosphere — Mission 09 (SEC-09-LMC: Large Magellanic Cloud / Tarantula Nebula)
Station Role 3: Data & Payload Specialist
Deliverable: torchtpu_hbm_indexer.py

TorchTPU bfloat16 HBM ColBERT MaxSim Reranker & Epistemic Contradiction Resolver:
  1. Pin normalized query and document token embeddings in HBM using `torch.bfloat16` on TPU
     (with automatic CUDA / CPU fallback).
  2. Compute batched ColBERT Late-Interaction MaxSim via `torch.matmul` and
     `torch.einsum("id,mjd->mij", q_tokens, doc_tokens)` with optional padding masks.
  3. Resolve conflicting cross-era claims (e.g. Sanduleak -69° 202 vs. SN 1987A) using
     Epistemic Authority Tier and exponential Temporal Recency weighting.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import math
import torch
import torch.nn.functional as F

try:
    import torch_tpu  # type: ignore
    HAS_TORCHTPU = True
except ImportError:
    HAS_TORCHTPU = False


def get_compute_device() -> torch.device:
    if HAS_TORCHTPU and hasattr(torch, "tpu") and torch.tpu.is_available():
        return torch.device("tpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class EpistemicClaim:
    doc_id: str
    entity: str
    attribute: str
    value: str
    timestamp_year: int
    authority_tier: float  # in [0.0, 1.0], e.g. 1.0 = Primary Observatory Telemetry, 0.4 = Legacy Archive


@dataclass
class ContradictionResolution:
    entity: str
    attribute: str
    winning_doc_id: str
    winning_value: str
    winning_weight: float
    superseded_claims: List[Tuple[str, str, int]]
    audit_explanation: str


def _reduce_masked_maxsim(
    sim_matrix: torch.Tensor,
    query_mask: Optional[torch.Tensor] = None,
    doc_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply optional doc/query padding masks to `[B, Q_len, D_len]` similarities and reduce via MaxSim."""
    if doc_mask is not None:
        d_valid = doc_mask.to(device=sim_matrix.device, dtype=torch.bool)
        sim_matrix = sim_matrix.masked_fill(~d_valid.unsqueeze(1), float("-inf"))
        max_per_q = sim_matrix.max(dim=-1).values
        # Guard documents that have zero valid tokens so they score 0 instead of -inf
        has_valid_doc_tok = d_valid.any(dim=-1, keepdim=True)
        max_per_q = torch.where(has_valid_doc_tok, max_per_q, torch.zeros_like(max_per_q))
    else:
        max_per_q = sim_matrix.max(dim=-1).values

    max_per_q_f32 = max_per_q.to(torch.float32)

    if query_mask is not None:
        q_valid = query_mask.to(device=max_per_q_f32.device, dtype=torch.float32)
        if q_valid.dim() == 1:
            q_valid = q_valid.unsqueeze(0)
        max_per_q_f32 = max_per_q_f32 * q_valid

    return max_per_q_f32.sum(dim=-1)


def colbert_maxsim_bfloat16(
    query_Interaction: torch.Tensor,
    doc_Interaction: torch.Tensor,
    query_mask: Optional[torch.Tensor] = None,
    doc_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute batched ColBERT Late-Interaction MaxSim scores in `torch.bfloat16`
    on TorchTPU / CUDA / CPU.

    Args:
        query_Interaction: shape `[B, Q_len, D]` (token embeddings)
        doc_Interaction:   shape `[B, D_len, D]` (token embeddings)
        query_mask:        optional `[B, Q_len]` boolean/0-1 mask (1 = valid token)
        doc_mask:          optional `[B, D_len]` boolean/0-1 mask (1 = valid token)
    Returns:
        scores: shape `[B]` in `torch.float32`

    Formula:
        MaxSim(Q, D) = sum_{i=1}^{Q_len} max_{j=1}^{D_len} (q_i^T d_j)
    Steps:
    1. Cast both tensors to `torch.bfloat16` and L2-normalize along `dim=-1`.
    2. Compute batched token-by-token similarity matrix `[B, Q_len, D_len]` via `torch.matmul`.
    3. Take `max(dim=-1).values`, cast to `torch.float32`, and sum over `dim=-1`.
    """
    if query_Interaction.dim() != 3 or doc_Interaction.dim() != 3:
        raise ValueError(
            f"Expected 3D tensors [B, L, D], got {tuple(query_Interaction.shape)} and {tuple(doc_Interaction.shape)}."
        )

    q_norm = F.normalize(query_Interaction.to(torch.bfloat16), p=2, dim=-1)
    d_norm = F.normalize(doc_Interaction.to(torch.bfloat16), p=2, dim=-1)

    # [B, Q_len, D] @ [B, D, D_len] -> [B, Q_len, D_len]
    sim_matrix = torch.matmul(q_norm, d_norm.transpose(-1, -2))
    return _reduce_masked_maxsim(sim_matrix, query_mask=query_mask, doc_mask=doc_mask)


class EpistemicContradictionResolver:
    """
    Reconciles conflicting cross-era claims (e.g., Sanduleak -69° 202 vs. SN 1987A)
    using Epistemic Authority Tier and exponential Temporal Recency decay.
    """

    @staticmethod
    def score_claim(
        claim: EpistemicClaim,
        current_year: int = 2026,
        alpha: float = 0.55,
        decay_lambda: float = 0.04,
    ) -> float:
        age = max(0, current_year - claim.timestamp_year)
        recency = math.exp(-decay_lambda * age)
        return alpha * claim.authority_tier + (1.0 - alpha) * recency

    def resolve(
        self,
        claims: List[EpistemicClaim],
        current_year: int = 2026,
        alpha: float = 0.55,
        decay_lambda: float = 0.04,
    ) -> ContradictionResolution:
        if not claims:
            raise ValueError("claims must contain at least one EpistemicClaim.")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}.")

        scored = [
            (claim, self.score_claim(claim, current_year=current_year, alpha=alpha, decay_lambda=decay_lambda))
            for claim in claims
        ]
        # Sort descending by epistemic weight, breaking ties by authority_tier then timestamp_year
        scored.sort(
            key=lambda item: (item[1], item[0].authority_tier, item[0].timestamp_year),
            reverse=True,
        )

        winner, winner_weight = scored[0]
        superseded = [
            (claim.doc_id, claim.value, claim.timestamp_year)
            for claim, _ in scored[1:]
        ]

        superseded_summary = ", ".join(f"{doc_id} ({year})" for doc_id, _, year in superseded) or "none"
        audit_explanation = (
            f"Resolved ({winner.entity}, {winner.attribute}): selected '{winner.doc_id}' "
            f"[{winner.timestamp_year}, authority={winner.authority_tier:.2f}, weight={winner_weight:.3f}] "
            f"-> '{winner.value}'; superseded {len(superseded)} claim(s): {superseded_summary}."
        )

        return ContradictionResolution(
            entity=winner.entity,
            attribute=winner.attribute,
            winning_doc_id=winner.doc_id,
            winning_value=winner.value,
            winning_weight=round(float(winner_weight), 6),
            superseded_claims=superseded,
            audit_explanation=audit_explanation,
        )

    resolve_contradictions = resolve


class TorchTpuHbmIndexer:
    """
    Hardware-accelerated bfloat16 Late-Interaction Indexer & Epistemic Contradiction Resolver.
    Supports optional torch.compile(backend='tpu') when running on Google Cloud TPU / Colab TPU v5e-1.
    """

    def __init__(self, use_torch_compile: bool = False):
        self.device = get_compute_device()
        self.scorer_fn = colbert_maxsim_bfloat16
        self.resolver = EpistemicContradictionResolver()
        self._pinned_docs: Optional[torch.Tensor] = None
        self._pinned_doc_masks: Optional[torch.Tensor] = None
        self._pinned_doc_ids: List[str] = []
        if use_torch_compile and self.device.type == "tpu":
            self.scorer_fn = torch.compile(colbert_maxsim_bfloat16, backend="tpu")

    def pin_to_hbm(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        Pin and L2-normalize token embeddings in `torch.bfloat16` on the active TPU/GPU/CPU HBM device.
        """
        return F.normalize(tensor.to(device=self.device, dtype=torch.bfloat16), p=2, dim=-1).contiguous()

    def index_documents(
        self,
        doc_tokens: torch.Tensor,
        doc_ids: List[str],
        doc_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Pin normalized document token tensors `[M, D_len, D]` in `torch.bfloat16` HBM.
        """
        if doc_tokens.dim() != 3:
            raise ValueError(f"Expected doc_tokens shape [M, D_len, D], got {tuple(doc_tokens.shape)}.")
        if doc_tokens.size(0) != len(doc_ids):
            raise ValueError("Number of documents must match len(doc_ids).")
        self._pinned_docs = self.pin_to_hbm(doc_tokens)
        self._pinned_doc_ids = list(doc_ids)
        self._pinned_doc_masks = (
            doc_mask.to(device=self.device, dtype=torch.bool).contiguous()
            if doc_mask is not None
            else None
        )

    def compute_maxsim(
        self,
        q_tokens: torch.Tensor,
        doc_tokens: Optional[torch.Tensor] = None,
        q_mask: Optional[torch.Tensor] = None,
        doc_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute vectorized bfloat16 ColBERT MaxSim over `[Q_len, D]` query tokens and
        `[M, D_len, D]` document tokens via `torch.einsum("id,mjd->mij", q_tokens, doc_tokens)`
        with optional query and document padding masks.
        """
        if q_tokens.dim() == 3 and q_tokens.size(0) == 1:
            q_tokens = q_tokens.squeeze(0)
        if doc_tokens is None:
            if self._pinned_docs is None:
                raise ValueError("No document tokens provided or pinned via index_documents().")
            d_hbm = self._pinned_docs
            if doc_mask is None:
                doc_mask = self._pinned_doc_masks
        else:
            if doc_tokens.dim() != 3:
                raise ValueError(f"Expected doc_tokens [M, D_len, D], got {tuple(doc_tokens.shape)}.")
            d_hbm = self.pin_to_hbm(doc_tokens)

        if q_tokens.dim() != 2:
            raise ValueError(f"Expected q_tokens [Q_len, D], got {tuple(q_tokens.shape)}.")

        q_hbm = self.pin_to_hbm(q_tokens)

        with torch.no_grad():
            sim = torch.einsum("id,mjd->mij", q_hbm, d_hbm)
            return _reduce_masked_maxsim(sim, query_mask=q_mask, doc_mask=doc_mask)

    def rank_documents_maxsim(
        self,
        query_emb: torch.Tensor,
        doc_embs: torch.Tensor,
        doc_ids: List[str],
        query_mask: Optional[torch.Tensor] = None,
        doc_mask: Optional[torch.Tensor] = None,
    ) -> List[Tuple[str, float]]:
        """
        Ranks N candidate documents against a query tensor on active compute device.
        query_emb: [1, Q_len, D] or [Q_len, D]
        doc_embs:  [N, D_len, D]
        """
        if query_emb.dim() == 2:
            query_emb = query_emb.unsqueeze(0)
        n_docs = doc_embs.size(0)
        q_expanded = query_emb.expand(n_docs, -1, -1).to(self.device)
        d_tensor = doc_embs.to(self.device)

        with torch.no_grad():
            if query_mask is None and doc_mask is None:
                scores = self.scorer_fn(q_expanded, d_tensor).cpu().tolist()
            else:
                q_mask_exp = None
                if query_mask is not None:
                    q_m = query_mask.unsqueeze(0) if query_mask.dim() == 1 else query_mask
                    q_mask_exp = q_m.expand(n_docs, -1).to(self.device)
                d_mask_dev = doc_mask.to(self.device) if doc_mask is not None else None
                scores = colbert_maxsim_bfloat16(
                    q_expanded, d_tensor, query_mask=q_mask_exp, doc_mask=d_mask_dev
                ).cpu().tolist()

        paired = list(zip(doc_ids, [round(float(s), 4) for s in scores]))
        return sorted(paired, key=lambda x: x[1], reverse=True)

    def resolve_contradictions(
        self,
        claims: List[EpistemicClaim],
        current_year: int = 2026,
        alpha: float = 0.55,
        decay_lambda: float = 0.04,
    ) -> ContradictionResolution:
        """
        Resolve conflicting multi-hop claims about the same `(entity, attribute)` using
        Epistemic Authority Tier and exponential Temporal Recency decay:

            age = max(0, current_year - claim.timestamp_year)
            recency = exp(-decay_lambda * age)
            weight = alpha * claim.authority_tier + (1 - alpha) * recency

        Sort claims descending by `weight`, select the highest-weight claim as winner,
        record all remaining claims in `superseded_claims` as `(doc_id, value, timestamp_year)`,
        and return a `ContradictionResolution`.
        """
        return self.resolver.resolve(
            claims,
            current_year=current_year,
            alpha=alpha,
            decay_lambda=decay_lambda,
        )


# Convenient alias matching Mission 09 briefing / documentation naming
TorchTPUHBMIndexer = TorchTpuHbmIndexer


# ==============================================================================
# VERIFICATION HARNESS (DO NOT MODIFY)
# ==============================================================================
if __name__ == "__main__":
    torch.manual_seed(42)
    indexer = TorchTpuHbmIndexer(use_torch_compile=False)
    print(f"[Data Specialist] Running bfloat16 ColBERT MaxSim on device: {indexer.device}")

    q_vec = torch.randn(1, 8, 64)
    # Create 3 docs where doc_1 is strongly aligned with q_vec
    d0 = torch.randn(8, 64)
    d1 = q_vec.squeeze(0) + 0.05 * torch.randn(8, 64)
    d2 = torch.randn(8, 64)
    docs_tensor = torch.stack([d0, d1, d2], dim=0)

    ranked = indexer.rank_documents_maxsim(q_vec, docs_tensor, ["DOC_NOISE_0", "DOC_R136_TELEMETRY", "DOC_NOISE_2"])
    print("MaxSim Ranking:", ranked)
    assert ranked[0][0] == "DOC_R136_TELEMETRY"

    # Test SN 1987A vs Sanduleak -69 202 contradiction resolution
    conflicting_claims = [
        EpistemicClaim(
            doc_id="EARTH_CATALOG_1978",
            entity="Sanduleak -69 202",
            attribute="stellar_state",
            value="Intact Luminous Blue Supergiant (LMC)",
            timestamp_year=1978,
            authority_tier=0.60,
        ),
        EpistemicClaim(
            doc_id="NOOSPHERE_LMC_TELEMETRY_2026",
            entity="Sanduleak -69 202",
            attribute="stellar_state",
            value="Collapsed Core-Collapse Supernova Remnant SN 1987A with Equatorial Ring",
            timestamp_year=2026,
            authority_tier=0.98,
        ),
    ]
    res = indexer.resolve_contradictions(conflicting_claims)
    print("[Contradiction Resolver]", res.audit_explanation)
    assert res.winning_doc_id == "NOOSPHERE_LMC_TELEMETRY_2026"
    print("[PASS] Part 3 TorchTPU bfloat16 MaxSim Indexer & Contradiction Resolver verified!")
