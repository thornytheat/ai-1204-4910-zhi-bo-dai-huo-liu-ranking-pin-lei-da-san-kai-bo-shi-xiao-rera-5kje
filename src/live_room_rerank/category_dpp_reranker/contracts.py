"""Public data contracts for M5 category sliding-window DPP reranking."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


# Decision reason vocabulary for newcomer-slot vs. category-scatter trade-offs.
TRADEOFF_HOLD_SCATTER = "hold_scatter_defer_slot"
TRADEOFF_HARD_PROTECT_SLOT = "hard_protect_newcomer_slot"
TRADEOFF_RELAXED_WINDOW = "relaxed_category_window"
TRADEOFF_NO_CONFLICT = "no_conflict"


@dataclass(frozen=True)
class DiversityConstraint:
    """Sliding-window category scatter and DPP similarity parameters."""

    slate_size: int = 8
    category_window_size: int = 4
    max_per_category_in_window: int = 2
    allow_consecutive_same_category: bool = False
    dpp_similarity_penalty: float = 0.36
    subcategory_similarity_weight: float = 0.55

    def validate(self) -> None:
        if self.slate_size <= 0:
            raise ValueError("slate_size must be > 0")
        if self.category_window_size <= 0:
            raise ValueError("category_window_size must be > 0")
        if self.max_per_category_in_window <= 0:
            raise ValueError("max_per_category_in_window must be > 0")
        if self.dpp_similarity_penalty < 0.0:
            raise ValueError("dpp_similarity_penalty must be >= 0")


@dataclass(frozen=True)
class SlateSlotEntry:
    """One positioned live room entry inside the final reranked slate."""

    slot_index: int
    room_id: str
    host_id: str
    category: str
    subcategory: str
    channel: str
    base_boosted_score: float
    diversity_penalty: float
    marginal_gain: float
    is_newcomer: bool
    newcomer_tier: str
    quota_bucket: str
    filled_reserved_slot: bool
    relevance_label: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SlateQualityMetrics:
    """Ranking quality and diversity diagnostics safe on empty positive labels."""

    slate_size: int
    positive_count: int
    total_pool_positives: int
    has_positive_labels: bool
    ndcg_at_k: float
    recall_at_k: float
    precision_at_k: float
    mrr: float
    average_precision: float
    category_entropy: float
    unique_categories: int
    max_window_category_count: int
    consecutive_category_repeats: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SlateTradeoffDecision:
    """Audit record explaining a newcomer-slot vs. category-scatter trade-off."""

    slot_index: int
    decision: str
    room_id: str
    quota_bucket: str
    category: str
    backfill_opportunity: bool
    detail: str
    relaxed_rule: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NewcomerSlotGap:
    """Unfulfilled reserved-slot gap for one newcomer quota bucket."""

    quota_bucket: str
    reserved_slots: int
    filled_slots: int
    gap_slots: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RerankedLiveSlate:
    """Final reranked livestream feed slate produced by M5."""

    entries: tuple[SlateSlotEntry, ...]
    metrics: SlateQualityMetrics
    category_counts: dict[str, int]
    newcomer_slots_filled: int
    newcomer_usage_by_bucket: dict[str, int]
    dropped_room_ids: tuple[str, ...]
    constraint_satisfied: bool
    reserved_slots_by_bucket: dict[str, int] = field(default_factory=dict)
    newcomer_slot_gaps: tuple[NewcomerSlotGap, ...] = field(default_factory=tuple)
    relaxed_constraints: tuple[str, ...] = field(default_factory=tuple)
    tradeoff_decisions: tuple[SlateTradeoffDecision, ...] = field(default_factory=tuple)
    backfill_opportunities_remaining: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "entries": [e.to_dict() for e in self.entries],
            "metrics": self.metrics.to_dict(),
            "category_counts": dict(self.category_counts),
            "newcomer_slots_filled": self.newcomer_slots_filled,
            "newcomer_usage_by_bucket": dict(self.newcomer_usage_by_bucket),
            "dropped_room_ids": list(self.dropped_room_ids),
            "constraint_satisfied": self.constraint_satisfied,
            "reserved_slots_by_bucket": dict(self.reserved_slots_by_bucket),
            "newcomer_slot_gaps": [g.to_dict() for g in self.newcomer_slot_gaps],
            "relaxed_constraints": list(self.relaxed_constraints),
            "tradeoff_decisions": [d.to_dict() for d in self.tradeoff_decisions],
            "backfill_opportunities_remaining": self.backfill_opportunities_remaining,
        }
