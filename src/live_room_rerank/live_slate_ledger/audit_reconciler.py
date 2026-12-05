"""Cross-module live slate reconciliation, conservation audit, and replay verification."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from live_room_rerank.category_dpp_reranker.contracts import RerankedLiveSlate
from live_room_rerank.category_dpp_reranker.service import CategoryDppRerankerService
from live_room_rerank.core.slate_store_db import LiveSlateDatabase
from live_room_rerank.gmv_watch_ranker.service import GmvWatchRankerService
from live_room_rerank.host_window_limiter.contracts import HostExposureEvent
from live_room_rerank.host_window_limiter.service import HostWindowLimiterService
from live_room_rerank.newcomer_slot_booster.contracts import (
    NewcomerQuotaBucket,
    QuotaDecrementReceipt,
)
from live_room_rerank.newcomer_slot_booster.service import NewcomerSlotBoosterService
from live_room_rerank.position_ips_debiaser.service import PositionIpsDebiasService
from live_room_rerank.stream_freshness_decay.service import StreamFreshnessDecayService

from .contracts import (
    ConservationAudit,
    ReplayAuditReport,
    SlateCommitRecord,
    SlatePipelineInput,
    UnreconciledSlateError,
)


def compute_canonical_digest(payload: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 digest over canonical JSON representation."""
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def build_slate_id(request_id: str, viewer_id: str, request_ts: int) -> str:
    """Construct a deterministic human-readable slate identifier."""
    suffix = hashlib.sha256(f"{request_id}|{viewer_id}|{request_ts}".encode("utf-8")).hexdigest()[:8]
    return f"slate-{request_id}-{suffix}"


def reconcile_slate_conservation(
    slate: RerankedLiveSlate,
    quota_receipt: QuotaDecrementReceipt,
    leaked_count: int,
    host_blocked_count: int,
    diversity_ok: bool,
) -> ConservationAudit:
    """Check slot conservation, host uniqueness, and exact newcomer quota reconciliation.

    The publish gate is intentionally stricter than ``all_passed``: any mismatch
    between the reserved seats, the filled seats, the quota ledger, or an
    unexplained scatter relaxation blocks publication via ``publishable=False``.
    Unfulfilled newcomer seats are reported as gaps, not consumption.
    """
    notes: list[str] = []
    block_reasons: list[str] = []
    sum_cats = sum(slate.category_counts.values())
    slot_count_match = len(slate.entries) == sum_cats
    if not slot_count_match:
        notes.append(f"Slate length {len(slate.entries)} != category sum {sum_cats}")
        block_reasons.append("slot count does not match category count sum")

    hosts = [e.host_id for e in slate.entries]
    unique_hosts = len(hosts) == len(set(hosts))
    if not unique_hosts:
        notes.append("Duplicate host_id detected inside single committed slate")
        block_reasons.append("duplicate host inside one slate")

    quota_usage_matches = (
        quota_receipt.consumed_delta_by_bucket == slate.newcomer_usage_by_bucket
        and sum(slate.newcomer_usage_by_bucket.values()) == slate.newcomer_slots_filled
    )
    if not quota_usage_matches:
        notes.append("Committed newcomer quota decrement diverges from slate filled buckets")
        block_reasons.append("quota decrement diverges from slate newcomer usage")

    if not quota_receipt.conservation_ok:
        notes.append("Quota ledger conservation check failed (allocated != consumed + remaining)")
        block_reasons.append("quota ledger conservation failed")

    if not diversity_ok:
        notes.append("Category sliding window had to relax due to narrow candidate pool")

    # Verify reserved-vs-filled gap accounting is internally consistent: unfulfilled
    # reserved seats must remain unconsumed and every gap must be explicitly reported.
    gap_total = sum(g.gap_slots for g in slate.newcomer_slot_gaps)
    for bucket, reserved in slate.reserved_slots_by_bucket.items():
        filled = slate.newcomer_usage_by_bucket.get(bucket, 0)
        reported_gap = next(
            (g.gap_slots for g in slate.newcomer_slot_gaps if g.quota_bucket == bucket), 0
        )
        if filled + reported_gap != reserved:
            block_reasons.append(
                f"bucket {bucket} gap accounting mismatch: reserved={reserved}, "
                f"filled={filled}, reported_gap={reported_gap}"
            )
    ledger_remaining = sum(quota_receipt.ledger_snapshot.get(b, {}).get("remaining_slots", 0)
                           for b in slate.reserved_slots_by_bucket)
    if quota_receipt.conservation_ok and ledger_remaining != gap_total:
        block_reasons.append(
            f"ledger remaining ({ledger_remaining}) != unfulfilled reserved gaps ({gap_total})"
        )

    # Every relaxed scatter rule must be traceable to a hard-protect / narrow-pool decision.
    explained_relax = {
        d.relaxed_rule for d in slate.tradeoff_decisions if d.relaxed_rule
    }
    unexplained = set(slate.relaxed_constraints) - explained_relax
    if unexplained:
        block_reasons.append(f"relaxed scatter rules without trade-off record: {sorted(unexplained)}")

    all_passed = (
        slot_count_match
        and unique_hosts
        and quota_receipt.conservation_ok
        and quota_usage_matches
    )
    publishable = all_passed and not block_reasons
    if not publishable and not block_reasons:
        block_reasons.append("unknown reconciliation failure")
    return ConservationAudit(
        slot_count_match=slot_count_match,
        unique_hosts_in_slate=unique_hosts,
        quota_conservation_ok=quota_receipt.conservation_ok,
        quota_usage_matches_slate=quota_usage_matches,
        diversity_ok=diversity_ok,
        temporal_leak_blocked_count=leaked_count,
        host_window_blocked_count=host_blocked_count,
        all_passed=all_passed,
        publishable=publishable,
        publish_block_reasons=tuple(block_reasons),
        newcomer_gap_total=gap_total,
        notes=tuple(notes),
    )


def _hydrate_commit_record(stored_row: dict[str, Any]) -> SlateCommitRecord:
    """Reconstruct a typed SlateCommitRecord from a persisted commit row (idempotent replay)."""
    from live_room_rerank.category_dpp_reranker.contracts import (
        NewcomerSlotGap,
        RerankedLiveSlate,
        SlateQualityMetrics,
        SlateSlotEntry,
        SlateTradeoffDecision,
    )
    from live_room_rerank.newcomer_slot_booster.contracts import QuotaDecrementReceipt
    from .contracts import ConservationAudit

    payload = stored_row["payload"]
    slate_raw = payload["slate"]
    entries = tuple(SlateSlotEntry(**e) for e in slate_raw["entries"])
    metrics = SlateQualityMetrics(**slate_raw["metrics"])
    gaps = tuple(NewcomerSlotGap(**g) for g in slate_raw.get("newcomer_slot_gaps", []))
    tradeoffs = tuple(
        SlateTradeoffDecision(**d) for d in slate_raw.get("tradeoff_decisions", [])
    )
    slate = RerankedLiveSlate(
        entries=entries,
        metrics=metrics,
        category_counts=dict(slate_raw["category_counts"]),
        newcomer_slots_filled=slate_raw["newcomer_slots_filled"],
        newcomer_usage_by_bucket=dict(slate_raw["newcomer_usage_by_bucket"]),
        dropped_room_ids=tuple(slate_raw["dropped_room_ids"]),
        constraint_satisfied=slate_raw["constraint_satisfied"],
        reserved_slots_by_bucket=dict(slate_raw.get("reserved_slots_by_bucket", {})),
        newcomer_slot_gaps=gaps,
        relaxed_constraints=tuple(slate_raw.get("relaxed_constraints", [])),
        tradeoff_decisions=tradeoffs,
        backfill_opportunities_remaining=slate_raw.get("backfill_opportunities_remaining", False),
    )
    cons_raw = dict(payload["conservation"])
    conservation = ConservationAudit(
        slot_count_match=cons_raw["slot_count_match"],
        unique_hosts_in_slate=cons_raw["unique_hosts_in_slate"],
        quota_conservation_ok=cons_raw["quota_conservation_ok"],
        quota_usage_matches_slate=cons_raw["quota_usage_matches_slate"],
        diversity_ok=cons_raw["diversity_ok"],
        temporal_leak_blocked_count=cons_raw["temporal_leak_blocked_count"],
        host_window_blocked_count=cons_raw["host_window_blocked_count"],
        all_passed=cons_raw["all_passed"],
        publishable=cons_raw.get("publishable", True),
        publish_block_reasons=tuple(cons_raw.get("publish_block_reasons", [])),
        newcomer_gap_total=cons_raw.get("newcomer_gap_total", 0),
        notes=tuple(cons_raw.get("notes", [])),
    )
    qr = payload["quota_receipt"]
    quota_receipt = QuotaDecrementReceipt(
        plan_id=qr["plan_id"],
        quota_version=qr["quota_version"],
        consumed_delta_by_bucket=dict(qr["consumed_delta_by_bucket"]),
        ledger_snapshot={k: dict(v) for k, v in qr["ledger_snapshot"].items()},
        total_allocated=qr["total_allocated"],
        total_consumed=qr["total_consumed"],
        total_remaining=qr["total_remaining"],
        conservation_ok=qr["conservation_ok"],
    )
    return SlateCommitRecord(
        slate_id=payload["slate_id"],
        request_id=payload["request_id"],
        viewer_id=payload["viewer_id"],
        request_ts=payload["request_ts"],
        plan_id=payload["plan_id"],
        freshness_epoch_max=payload["freshness_epoch_max"],
        host_window_version=payload["host_window_version"],
        quota_version=payload["quota_version"],
        slate=slate,
        conservation=conservation,
        quota_receipt=quota_receipt,
        ips_diagnostics={},
        batch_feature_stats=(),
        leaked_event_ids=tuple(payload.get("leaked_event_ids", [])),
        digest_sha256=str(stored_row["digest_sha256"]),
        idempotent_replayed=True,
        stale_skipped_room_ids=tuple(payload.get("stale_skipped_room_ids", [])),
    )


def preflight_publish_gate(
    slate: RerankedLiveSlate,
    remaining_before_commit: dict[str, int],
) -> list[str]:
    """Pure pre-write publish gate evaluated before any quota/exposure mutation.

    Returns the list of blocking reasons (empty == publishable). Running this
    before any SQLite write guarantees an unreconciled slate never deducts
    newcomer quota, never records host exposures, and never gets published.
    """
    reasons: list[str] = []
    if sum(slate.category_counts.values()) != len(slate.entries):
        reasons.append("slot count does not match category count sum")
    host_ids = [e.host_id for e in slate.entries]
    if len(host_ids) != len(set(host_ids)):
        reasons.append("duplicate host inside one slate")

    for bucket, usage in slate.newcomer_usage_by_bucket.items():
        if usage < 0:
            reasons.append(f"negative newcomer usage for bucket {bucket}")
        if usage > remaining_before_commit.get(bucket, 0):
            reasons.append(
                f"newcomer quota overrun on {bucket}: usage={usage}, "
                f"remaining={remaining_before_commit.get(bucket, 0)}"
            )

    # Unfulfilled reserved seats stay unconsumed: filled + gap == reserved.
    for bucket, reserved in slate.reserved_slots_by_bucket.items():
        filled = slate.newcomer_usage_by_bucket.get(bucket, 0)
        gap = next(
            (g.gap_slots for g in slate.newcomer_slot_gaps if g.quota_bucket == bucket), 0
        )
        if filled + gap != reserved:
            reasons.append(
                f"bucket {bucket} gap accounting mismatch: reserved={reserved}, "
                f"filled={filled}, gap={gap}"
            )

    explained = {d.relaxed_rule for d in slate.tradeoff_decisions if d.relaxed_rule}
    unexplained = set(slate.relaxed_constraints) - explained
    if unexplained:
        reasons.append(f"relaxed scatter rules without trade-off record: {sorted(unexplained)}")

    # Every hard-protect decision must name the relaxed rule and the colliding category.
    for decision in slate.tradeoff_decisions:
        if decision.decision == "hard_protect_newcomer_slot" and not decision.relaxed_rule:
            reasons.append(
                f"hard-protect decision at slot {decision.slot_index} missing relaxed rule"
            )
    return reasons


def execute_rerank_pipeline_and_commit(
    pipeline_input: SlatePipelineInput,
    db: LiveSlateDatabase,
    ips_service: PositionIpsDebiasService,
    ranker_service: GmvWatchRankerService,
    freshness_service: StreamFreshnessDecayService,
    limiter_service: HostWindowLimiterService,
    booster_service: NewcomerSlotBoosterService,
    reranker_service: CategoryDppRerankerService,
) -> SlateCommitRecord:
    """Execute full M1 -> M2 -> M3 -> M4 -> M6 -> M5 -> M7 stateful propagation and commit."""
    # Idempotency guard: a retried request_id replays the original commit without
    # double-deducting newcomer quota or double-recording host exposures.
    existing = db.fetch_slate_commit_by_request(pipeline_input.request_id)
    if existing is not None:
        return _hydrate_commit_record(existing)

    # M1: Position bias IPS debiasing & multi-channel calibration
    ips_report = ips_service.debias_candidates(
        list(pipeline_input.candidates),
        use_channel_batch_calibration=pipeline_input.use_channel_batch_calibration,
    )
    ips_diag = ips_service.diagnose_position_bias(list(ips_report.signals))

    # M2: Multi-objective click/watch/GMV ranking
    ranking_res = ranker_service.score_candidates(list(ips_report.signals))

    # M3: Broadcast freshness half-life decay + future leakage guard (persists freshness_epochs)
    freshness_res = freshness_service.apply_freshness_decay(
        ranked_candidates=list(ranking_res.candidates),
        feedback_events=list(pipeline_input.feedback_events),
        request_ts=pipeline_input.request_ts,
    )

    # M4: Host sliding exposure window & cooldown eligibility filter
    window_summary = limiter_service.filter_eligible_rooms(
        candidates=list(freshness_res.candidates),
        viewer_id=pipeline_input.viewer_id,
        request_ts=pipeline_input.request_ts,
        external_history=list(pipeline_input.external_host_exposures),
    )
    host_blocked_count = (
        window_summary.blocked_by_cap_count + window_summary.blocked_by_cooldown_count
    )

    # M6: Cold-start newcomer quota apportionment & candidate boost
    buckets = list(pipeline_input.quota_buckets)
    if not buckets:
        tiers = sorted({d.newcomer_tier for d in window_summary.decisions if d.is_newcomer})
        if tiers:
            buckets = [NewcomerQuotaBucket(bucket_key=t, weight=1.0) for t in tiers]

    quota_plan = booster_service.allocate_and_boost(
        plan_id=pipeline_input.plan_id,
        decisions=list(window_summary.decisions),
        buckets=buckets,
        request_ts=pipeline_input.request_ts,
        total_reserved_slots=pipeline_input.total_reserved_slots,
    )

    # M5: Category sliding-window DPP diversity rerank respecting newcomer quotas.
    # M6 quota and M5 scatter are reconciled on the SAME screen: the optimizer
    # emits an explicit trade-off decision for every reserved-seat vs. scatter conflict.
    remaining_before_commit = dict(quota_plan.remaining_by_bucket)
    reranked_slate = reranker_service.rerank_slate(
        candidates=list(quota_plan.candidates),
        remaining_newcomer_by_bucket=remaining_before_commit,
        slate_size_override=pipeline_input.slate_size,
    )
    diversity_audit = reranker_service.verify_window_diversity(list(reranked_slate.entries))

    # Publish gate BEFORE any state mutation: an unreconciled slate must never be
    # published and must not deduct quota or record host exposures.
    block_reasons = preflight_publish_gate(reranked_slate, remaining_before_commit)
    if block_reasons:
        raise UnreconciledSlateError(
            reasons=block_reasons,
            slate_id=build_slate_id(
                pipeline_input.request_id, pipeline_input.viewer_id, pipeline_input.request_ts
            ),
        )

    # Feedback 1: Decrement only the newcomer slots actually filled in this slate.
    # Unfulfilled reserved seats are reported as gaps, never consumed.
    quota_receipt = booster_service.commit_quota_usage(
        plan_id=pipeline_input.plan_id,
        usage_by_bucket=reranked_slate.newcomer_usage_by_bucket,
        request_ts=pipeline_input.request_ts,
    )

    # Feedback 2: Persist committed slate exposures (idempotent on slate_id retries).
    slate_id = build_slate_id(
        pipeline_input.request_id, pipeline_input.viewer_id, pipeline_input.request_ts
    )
    new_exposures = [
        HostExposureEvent(
            host_id=entry.host_id,
            viewer_id=pipeline_input.viewer_id,
            room_id=entry.room_id,
            exposed_ts=pipeline_input.request_ts,
            slate_id=slate_id,
        )
        for entry in reranked_slate.entries
    ]
    new_window_version = limiter_service.record_host_exposures(new_exposures)

    # Reconcile conservation & persist commit record
    conservation = reconcile_slate_conservation(
        slate=reranked_slate,
        quota_receipt=quota_receipt,
        leaked_count=freshness_res.total_leaked_future_events,
        host_blocked_count=host_blocked_count,
        diversity_ok=bool(diversity_audit["diversity_ok"]),
    )
    if not conservation.publishable:
        # Defensive: preflight should have caught this before any write.
        raise UnreconciledSlateError(
            reasons=list(conservation.publish_block_reasons), slate_id=slate_id
        )

    canonical_payload = {
        "slate_id": slate_id,
        "request_id": pipeline_input.request_id,
        "viewer_id": pipeline_input.viewer_id,
        "request_ts": pipeline_input.request_ts,
        "plan_id": pipeline_input.plan_id,
        "freshness_epoch_max": freshness_res.max_epoch_version,
        "host_window_version": new_window_version,
        "quota_version": quota_receipt.quota_version,
        "slate": reranked_slate.to_dict(),
        "conservation": conservation.to_dict(),
        "quota_receipt": quota_receipt.to_dict(),
        "leaked_event_ids": list(freshness_res.leaked_event_ids),
        "stale_skipped_room_ids": list(freshness_res.stale_skipped_room_ids),
        "newcomer_slot_gaps": [g.to_dict() for g in reranked_slate.newcomer_slot_gaps],
        "relaxed_constraints": list(reranked_slate.relaxed_constraints),
        "tradeoff_decisions": [d.to_dict() for d in reranked_slate.tradeoff_decisions],
    }
    digest = compute_canonical_digest(canonical_payload)

    db.insert_slate_commit(
        {
            "slate_id": slate_id,
            "request_id": pipeline_input.request_id,
            "viewer_id": pipeline_input.viewer_id,
            "request_ts": pipeline_input.request_ts,
            "plan_id": pipeline_input.plan_id,
            "freshness_epoch_max": freshness_res.max_epoch_version,
            "host_window_version": new_window_version,
            "quota_version": quota_receipt.quota_version,
            "slate_size": len(reranked_slate.entries),
            "newcomer_slots_filled": reranked_slate.newcomer_slots_filled,
            "conservation_passed": conservation.all_passed,
            "digest_sha256": digest,
            "payload": canonical_payload,
            "created_at": pipeline_input.request_ts,
        }
    )

    return SlateCommitRecord(
        slate_id=slate_id,
        request_id=pipeline_input.request_id,
        viewer_id=pipeline_input.viewer_id,
        request_ts=pipeline_input.request_ts,
        plan_id=pipeline_input.plan_id,
        freshness_epoch_max=freshness_res.max_epoch_version,
        host_window_version=new_window_version,
        quota_version=quota_receipt.quota_version,
        slate=reranked_slate,
        conservation=conservation,
        quota_receipt=quota_receipt,
        ips_diagnostics=ips_diag,
        batch_feature_stats=ranking_res.feature_stats,
        leaked_event_ids=freshness_res.leaked_event_ids,
        digest_sha256=digest,
        idempotent_replayed=False,
        stale_skipped_room_ids=freshness_res.stale_skipped_room_ids,
    )


def verify_persisted_slate_replay(
    slate_id: str,
    db: LiveSlateDatabase,
    booster_service: NewcomerSlotBoosterService,
) -> ReplayAuditReport:
    """Reload a committed slate from SQLite WAL and verify its SHA-256 digest and conservation."""
    stored = db.fetch_slate_commit(slate_id)
    if stored is None:
        return ReplayAuditReport(
            slate_id=slate_id,
            found=False,
            stored_digest="",
            recomputed_digest="",
            digest_match=False,
            conservation_passed=False,
            stored_quota_version=0,
            current_quota_snapshot={},
        )
    recomputed = compute_canonical_digest(stored["payload"])
    quota_snap = booster_service.get_quota_snapshot(str(stored["plan_id"]))
    return ReplayAuditReport(
        slate_id=slate_id,
        found=True,
        stored_digest=str(stored["digest_sha256"]),
        recomputed_digest=recomputed,
        digest_match=(recomputed == str(stored["digest_sha256"])),
        conservation_passed=bool(stored["conservation_passed"]),
        stored_quota_version=int(stored["quota_version"]),
        current_quota_snapshot=quota_snap,
    )
