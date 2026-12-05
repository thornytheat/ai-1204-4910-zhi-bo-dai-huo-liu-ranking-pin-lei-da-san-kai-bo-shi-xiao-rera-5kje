"""Greedy DPP-like category sliding-window scatter optimizer and zero-positive-safe metrics."""

from __future__ import annotations

import math
from collections import Counter

from live_room_rerank.newcomer_slot_booster.contracts import BoostedRoomCandidate

from .contracts import (
    DiversityConstraint,
    NewcomerSlotGap,
    RerankedLiveSlate,
    SlateQualityMetrics,
    SlateSlotEntry,
    SlateTradeoffDecision,
    TRADEOFF_HARD_PROTECT_SLOT,
    TRADEOFF_HOLD_SCATTER,
    TRADEOFF_NO_CONFLICT,
    TRADEOFF_RELAXED_WINDOW,
)


def compute_room_similarity(
    left: BoostedRoomCandidate,
    right: SlateSlotEntry,
    subcategory_similarity_weight: float,
) -> float:
    """Compute bounded pairwise kernel similarity in [0, 1] between a candidate and selected room."""
    if left.host_id == right.host_id:
        return 1.0
    if left.category == right.category:
        if left.subcategory == right.subcategory:
            return 1.0
        return max(0.0, min(1.0, subcategory_similarity_weight))
    if left.channel == right.channel:
        return 0.12
    return 0.0


def violates_category_window(
    selected: list[SlateSlotEntry],
    candidate_category: str,
    constraint: DiversityConstraint,
) -> bool:
    """Check sliding-window category cap and consecutive-same-category prohibition."""
    if not selected:
        return False
    if not constraint.allow_consecutive_same_category and selected[-1].category == candidate_category:
        return True
    lookback = max(0, constraint.category_window_size - 1)
    recent_slice = selected[-lookback:] if lookback > 0 else []
    recent_same = sum(1 for item in recent_slice if item.category == candidate_category)
    return recent_same >= constraint.max_per_category_in_window


def compute_dpp_marginal_gain(
    candidate: BoostedRoomCandidate,
    selected: list[SlateSlotEntry],
    constraint: DiversityConstraint,
) -> tuple[float, float]:
    """Compute greedy DPP-inspired marginal gain with recency-weighted kernel similarity penalty."""
    if not selected:
        return 0.0, candidate.boosted_score
    weighted_sim = 0.0
    n_sel = len(selected)
    for idx, chosen in enumerate(selected):
        distance = n_sel - idx
        recency = 1.0 / (1.0 + 0.35 * (distance - 1))
        sim = compute_room_similarity(
            candidate, chosen, constraint.subcategory_similarity_weight
        )
        weighted_sim += sim * recency
    penalty = constraint.dpp_similarity_penalty * math.log1p(weighted_sim)
    return penalty, candidate.boosted_score - penalty


def evaluate_slate_ranking_metrics(
    entries: list[SlateSlotEntry],
    all_pool_labels: list[int],
    window_size: int,
) -> SlateQualityMetrics:
    """Compute NDCG@K, Recall@K, Precision@K, MRR, MAP safely on all-zero positives."""
    k = len(entries)
    pool_positives = sum(1 for lbl in all_pool_labels if lbl > 0)
    slate_positives = sum(1 for e in entries if e.relevance_label > 0)

    # Diversity metrics remain well-defined even when there are zero positive labels.
    cat_counts = Counter(e.category for e in entries)
    if k > 0:
        entropy = -sum(
            (cnt / k) * math.log2(cnt / k) for cnt in cat_counts.values() if cnt > 0
        )
    else:
        entropy = 0.0

    max_win_cat = 0
    if k > 0 and window_size > 0:
        eff_win = min(window_size, k)
        for start in range(0, k - eff_win + 1):
            sub_counts = Counter(e.category for e in entries[start : start + eff_win])
            max_win_cat = max(max_win_cat, max(sub_counts.values(), default=0))
    consec_repeats = sum(
        1 for idx in range(1, k) if entries[idx].category == entries[idx - 1].category
    )

    if k == 0 or pool_positives == 0:
        return SlateQualityMetrics(
            slate_size=k,
            positive_count=slate_positives,
            total_pool_positives=pool_positives,
            has_positive_labels=False,
            ndcg_at_k=0.0,
            recall_at_k=0.0,
            precision_at_k=0.0,
            mrr=0.0,
            average_precision=0.0,
            category_entropy=round(entropy, 6),
            unique_categories=len(cat_counts),
            max_window_category_count=max_win_cat,
            consecutive_category_repeats=consec_repeats,
        )

    dcg = 0.0
    mrr = 0.0
    ap_sum = 0.0
    hits = 0
    for rank_idx, entry in enumerate(entries, start=1):
        rel = max(0, entry.relevance_label)
        if rel > 0:
            dcg += (math.pow(2.0, rel) - 1.0) / math.log2(rank_idx + 1.0)
            hits += 1
            if mrr == 0.0:
                mrr = 1.0 / rank_idx
            ap_sum += hits / rank_idx

    ideal_rels = sorted((max(0, lbl) for lbl in all_pool_labels if lbl > 0), reverse=True)[:k]
    idcg = sum(
        (math.pow(2.0, rel) - 1.0) / math.log2(rank_idx + 1.0)
        for rank_idx, rel in enumerate(ideal_rels, start=1)
    )
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0
    recall = hits / pool_positives if pool_positives > 0 else 0.0
    precision = hits / k if k > 0 else 0.0
    avg_precision = ap_sum / min(pool_positives, k) if pool_positives > 0 else 0.0

    return SlateQualityMetrics(
        slate_size=k,
        positive_count=slate_positives,
        total_pool_positives=pool_positives,
        has_positive_labels=True,
        ndcg_at_k=round(ndcg, 6),
        recall_at_k=round(recall, 6),
        precision_at_k=round(precision, 6),
        mrr=round(mrr, 6),
        average_precision=round(avg_precision, 6),
        category_entropy=round(entropy, 6),
        unique_categories=len(cat_counts),
        max_window_category_count=max_win_cat,
        consecutive_category_repeats=consec_repeats,
    )


def _relaxed_rule_name(constraint: DiversityConstraint) -> str:
    """Describe which scatter rule is being relaxed on a fallback slot."""
    parts: list[str] = []
    if not constraint.allow_consecutive_same_category:
        parts.append("no_consecutive_same_category")
    parts.append(f"max_{constraint.max_per_category_in_window}_per_window_{constraint.category_window_size}")
    return "+".join(parts)


def _entry_from_candidate(candidate: BoostedRoomCandidate, slot_index: int) -> SlateSlotEntry:
    """Build a lightweight slate entry used for look-ahead window simulation."""
    return SlateSlotEntry(
        slot_index=slot_index,
        room_id=candidate.room_id,
        host_id=candidate.host_id,
        category=candidate.category,
        subcategory=candidate.subcategory,
        channel=candidate.channel,
        base_boosted_score=candidate.boosted_score,
        diversity_penalty=0.0,
        marginal_gain=candidate.boosted_score,
        is_newcomer=candidate.is_newcomer,
        newcomer_tier=candidate.newcomer_tier,
        quota_bucket=candidate.quota_bucket,
        filled_reserved_slot=False,
        relevance_label=candidate.relevance_label,
    )


def _backfill_opportunity_exists(
    selected: list[SlateSlotEntry],
    probe: BoostedRoomCandidate,
    probe_slot: int,
    slots_left_after: int,
    due_newcomers: list[BoostedRoomCandidate],
    other_feasible: list[BoostedRoomCandidate],
    constraint: DiversityConstraint,
) -> bool:
    """Look ahead across every remaining slot of THIS screen.

    After placing a scatter-compatible ``probe`` in the current slot, simulate
    filling the remaining slots with scatter-compatible fillers and check whether
    at least one currently-due newcomer can enter a later slot without violating
    the category window. This decides whether scatter can be held now (deferring
    the reserved seat) or the seat must be hard-protected at this slot.
    """
    if slots_left_after <= 0 or not due_newcomers:
        return False
    simulated = list(selected) + [_entry_from_candidate(probe, probe_slot)]
    used = {probe.room_id}
    used_hosts = {probe.host_id}
    fillers = list(other_feasible)
    for _ in range(slots_left_after):
        # Can any still-due newcomer enter the next simulated slot cleanly?
        for newcomer in due_newcomers:
            if newcomer.room_id in used or newcomer.host_id in used_hosts:
                continue
            if not violates_category_window(simulated, newcomer.category, constraint):
                return True
        # Otherwise advance the window using a scatter-compatible filler.
        next_filler = next(
            (c for c in fillers
             if c.room_id not in used and c.host_id not in used_hosts
             and not violates_category_window(simulated, c.category, constraint)),
            None,
        )
        if next_filler is None:
            return False
        simulated.append(_entry_from_candidate(next_filler, len(simulated)))
        used.add(next_filler.room_id)
        used_hosts.add(next_filler.host_id)
    return False


def optimize_diverse_live_slate(
    candidates: list[BoostedRoomCandidate],
    constraint: DiversityConstraint,
    remaining_newcomer_by_bucket: dict[str, int] | None = None,
) -> RerankedLiveSlate:
    """Greedily construct a category-scattered live slate honoring newcomer bucket quotas.

    Every conflict between a reserved newcomer seat and the adjacent/sliding-window
    category scatter rule is resolved with an explicit decision and an audit trail:

    * when the reserved newcomer can be backfilled in a later slot of this same
      screen, scatter is held now and the seat is deferred (no category collision);
    * when no later backfill opportunity exists, the seat is hard-protected and the
      scatter rule is relaxed for this slot, with the relaxed rule recorded;
    * unfulfilled reserved seats never count as consumed: the per-bucket gap is
      reported together with the reason instead of silently dropping the quota.
    """
    constraint.validate()
    pool = list(candidates)
    all_labels = [c.relevance_label for c in pool]
    if not pool:
        empty_metrics = evaluate_slate_ranking_metrics([], [], constraint.category_window_size)
        return RerankedLiveSlate(
            entries=(),
            metrics=empty_metrics,
            category_counts={},
            newcomer_slots_filled=0,
            newcomer_usage_by_bucket={},
            dropped_room_ids=(),
            constraint_satisfied=True,
        )

    reserved_by_bucket = {
        k: max(0, int(v)) for k, v in (remaining_newcomer_by_bucket or {}).items()
    }
    rem_buckets = dict(reserved_by_bucket)
    target_newcomers = sum(rem_buckets.values())
    selected: list[SlateSlotEntry] = []
    used_room_ids: set[str] = set()
    used_host_ids: set[str] = set()
    newcomer_usage: dict[str, int] = {}
    newcomer_filled = 0
    tradeoffs: list[SlateTradeoffDecision] = []
    relaxed_descriptions: list[str] = []
    backfill_remaining = False

    target_k = min(constraint.slate_size, len(pool))
    for slot_idx in range(target_k):
        slots_left_after = target_k - slot_idx - 1
        available = [
            c for c in pool if c.room_id not in used_room_ids and c.host_id not in used_host_ids
        ]
        if not available:
            break

        quota_eligible_newcomers = [
            c
            for c in available
            if c.reserved_slot_eligible and rem_buckets.get(c.quota_bucket, 0) > 0
        ]
        need_newcomers_now = (
            target_newcomers - newcomer_filled >= (target_k - slot_idx)
            and bool(quota_eligible_newcomers)
        )

        feasible_all = [
            c for c in available if not violates_category_window(selected, c.category, constraint)
        ]
        feasible_newcomers = [c for c in quota_eligible_newcomers if c in feasible_all]

        chosen_subset = available
        decision_kind = TRADEOFF_NO_CONFLICT
        detail = "regular highest marginal-gain slot"
        relaxed_rule = ""

        if need_newcomers_now:
            # A reserved seat is due at this slot. Prefer a scatter-compatible newcomer.
            if feasible_newcomers:
                chosen_subset = feasible_newcomers
                detail = "reserved newcomer seat filled without breaking scatter"
            elif feasible_all:
                # Every due newcomer collides with the category window right now.
                # Look ahead across ALL remaining slots of this screen: if placing
                # a scatter-compatible probe now still leaves a later slot where a
                # due newcomer can enter cleanly, hold scatter and defer the seat.
                can_backfill_later = any(
                    _backfill_opportunity_exists(
                        selected=selected,
                        probe=probe,
                        probe_slot=slot_idx,
                        slots_left_after=slots_left_after,
                        due_newcomers=quota_eligible_newcomers,
                        other_feasible=feasible_all,
                        constraint=constraint,
                    )
                    for probe in feasible_all
                )
                if can_backfill_later:
                    # Hold the scatter line now; defer the reserved seat to a later slot.
                    chosen_subset = feasible_all
                    decision_kind = TRADEOFF_HOLD_SCATTER
                    backfill_remaining = True
                    detail = (
                        "scatter held: due newcomer collides with category window; "
                        "a scatter-compatible probe keeps a later slot open for backfill"
                    )
                else:
                    # No backfill opportunity: hard-protect the reserved seat, relax
                    # the scatter rule for this slot and record exactly what was relaxed.
                    chosen_subset = quota_eligible_newcomers
                    decision_kind = TRADEOFF_HARD_PROTECT_SLOT
                    relaxed_rule = _relaxed_rule_name(constraint)
                    detail = (
                        "newcomer seat hard-protected: no later backfill opportunity, "
                        f"category window relaxed ({relaxed_rule})"
                    )
            else:
                # Nothing in the whole remaining pool satisfies the scatter rule.
                # A reserved seat is still due: hard-protect it and record the
                # relaxed rule; otherwise this is a generic narrow-pool relaxation.
                chosen_subset = quota_eligible_newcomers
                relaxed_rule = _relaxed_rule_name(constraint)
                if quota_eligible_newcomers:
                    decision_kind = TRADEOFF_HARD_PROTECT_SLOT
                    detail = (
                        "newcomer seat hard-protected: no scatter-compatible candidate and "
                        f"no later backfill opportunity; category window relaxed ({relaxed_rule})"
                    )
                else:
                    decision_kind = TRADEOFF_RELAXED_WINDOW
                    detail = (
                        f"narrow candidate pool forced category window relaxation ({relaxed_rule})"
                    )

        feasible = [c for c in chosen_subset if not violates_category_window(selected, c.category, constraint)]
        if not feasible:
            feasible = chosen_subset
            if decision_kind == TRADEOFF_NO_CONFLICT:
                decision_kind = TRADEOFF_RELAXED_WINDOW
                relaxed_rule = _relaxed_rule_name(constraint)
                detail = f"narrow candidate pool forced category window relaxation ({relaxed_rule})"
        if relaxed_rule and relaxed_rule not in relaxed_descriptions:
            relaxed_descriptions.append(relaxed_rule)

        best_cand: BoostedRoomCandidate | None = None
        best_penalty = 0.0
        best_gain = -math.inf
        for cand in feasible:
            pen, gain = compute_dpp_marginal_gain(cand, selected, constraint)
            if (
                best_cand is None
                or gain > best_gain + 1e-12
                or (abs(gain - best_gain) <= 1e-12 and cand.room_id < best_cand.room_id)
            ):
                best_cand = cand
                best_penalty = pen
                best_gain = gain

        if best_cand is None:
            break

        filled_reserved = False
        if best_cand.reserved_slot_eligible and rem_buckets.get(best_cand.quota_bucket, 0) > 0:
            rem_buckets[best_cand.quota_bucket] -= 1
            newcomer_usage[best_cand.quota_bucket] = (
                newcomer_usage.get(best_cand.quota_bucket, 0) + 1
            )
            newcomer_filled += 1
            filled_reserved = True

        tradeoffs.append(
            SlateTradeoffDecision(
                slot_index=slot_idx,
                decision=decision_kind,
                room_id=best_cand.room_id,
                quota_bucket=best_cand.quota_bucket if filled_reserved else "none",
                category=best_cand.category,
                backfill_opportunity=(decision_kind == TRADEOFF_HOLD_SCATTER),
                detail=detail,
                relaxed_rule=relaxed_rule,
            )
        )

        entry = SlateSlotEntry(
            slot_index=slot_idx,
            room_id=best_cand.room_id,
            host_id=best_cand.host_id,
            category=best_cand.category,
            subcategory=best_cand.subcategory,
            channel=best_cand.channel,
            base_boosted_score=best_cand.boosted_score,
            diversity_penalty=round(best_penalty, 6),
            marginal_gain=round(best_gain, 6),
            is_newcomer=best_cand.is_newcomer,
            newcomer_tier=best_cand.newcomer_tier,
            quota_bucket=best_cand.quota_bucket,
            filled_reserved_slot=filled_reserved,
            relevance_label=best_cand.relevance_label,
        )
        selected.append(entry)
        used_room_ids.add(best_cand.room_id)
        used_host_ids.add(best_cand.host_id)

    metrics = evaluate_slate_ranking_metrics(
        selected, all_labels, constraint.category_window_size
    )
    cat_counts = dict(sorted(Counter(e.category for e in selected).items()))
    dropped = tuple(c.room_id for c in pool if c.room_id not in used_room_ids)

    # Account for unfulfilled reserved seats explicitly; they stay unconsumed.
    gaps: list[NewcomerSlotGap] = []
    for bucket in sorted(reserved_by_bucket):
        reserved = reserved_by_bucket[bucket]
        filled = newcomer_usage.get(bucket, 0)
        gap = reserved - filled
        if gap > 0:
            still_eligible = any(
                c.room_id not in used_room_ids
                and c.reserved_slot_eligible
                and c.quota_bucket == bucket
                for c in pool
            )
            reason = (
                "no eligible newcomer survived host-window/score filters"
                if not still_eligible
                else "screen exhausted before reserved seat could be backfilled"
            )
            gaps.append(
                NewcomerSlotGap(
                    quota_bucket=bucket,
                    reserved_slots=reserved,
                    filled_slots=filled,
                    gap_slots=gap,
                    reason=reason,
                )
            )

    window_ok = (
        not relaxed_descriptions
        and metrics.max_window_category_count <= constraint.max_per_category_in_window
        and (
            constraint.allow_consecutive_same_category
            or metrics.consecutive_category_repeats == 0
        )
    )
    return RerankedLiveSlate(
        entries=tuple(selected),
        metrics=metrics,
        category_counts=cat_counts,
        newcomer_slots_filled=newcomer_filled,
        newcomer_usage_by_bucket=dict(sorted(newcomer_usage.items())),
        dropped_room_ids=dropped,
        constraint_satisfied=window_ok,
        reserved_slots_by_bucket=dict(sorted(reserved_by_bucket.items())),
        newcomer_slot_gaps=tuple(gaps),
        relaxed_constraints=tuple(relaxed_descriptions),
        tradeoff_decisions=tuple(tradeoffs),
        backfill_opportunities_remaining=backfill_remaining,
    )
