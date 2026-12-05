"""Regression tests for the five feed-governance rules.

Covers:
1. ranking + newcomer reserved seats produce one same-screen final slate with an
   explicit trade-off receipt;
2. reserved-seat vs. category-scatter conflicts are resolved by looking at whether
   a later in-screen backfill opportunity exists (hold scatter) vs. hard-protecting
   the seat and recording the relaxed rule;
3. late-arriving older requests never regress newer broadcast heat;
4. retried request_ids are idempotent: no double quota deduction, no double exposure;
5. unfulfilled reserved seats stay unconsumed (gap reported) and unreconciled slates
   are blocked before any state is written or published.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from live_room_rerank.category_dpp_reranker.contracts import (
    DiversityConstraint,
    NewcomerSlotGap,
    SlateQualityMetrics,
    RerankedLiveSlate,
)
from live_room_rerank.category_dpp_reranker.service import CategoryDppRerankerService
from live_room_rerank.core.slate_store_db import LiveSlateDatabase
from live_room_rerank.live_slate_ledger.audit_reconciler import preflight_publish_gate
from live_room_rerank.live_slate_ledger.contracts import SlatePipelineInput
from live_room_rerank.live_slate_ledger.service import LiveSlateLedgerService
from live_room_rerank.newcomer_slot_booster.contracts import BoostedRoomCandidate
from live_room_rerank.stream_freshness_decay.service import StreamFreshnessDecayService

from tests.test_live_slate_ledger import _build_sample_input


def _make_boosted(
    room_id: str,
    category: str,
    score: float,
    *,
    is_newcomer: bool = False,
    tier: str = "standard",
    reserved_ok: bool = False,
) -> BoostedRoomCandidate:
    boost = 0.18 if reserved_ok else 0.0
    return BoostedRoomCandidate(
        room_id=room_id,
        host_id=f"host_{room_id}",
        category=category,
        subcategory="sub_a",
        channel="live_tab",
        decayed_score=score,
        newcomer_boost=boost,
        boosted_score=score + boost,
        is_newcomer=is_newcomer,
        newcomer_tier=tier,
        quota_bucket=tier if is_newcomer else "none",
        reserved_slot_eligible=reserved_ok,
        relevance_label=1,
        freshness_epoch_version=1,
    )


class TestSameScreenTradeoffReceipt(unittest.TestCase):
    def setUp(self) -> None:
        # window=3, max 1 per window, no consecutive same category.
        self.service = CategoryDppRerankerService(
            DiversityConstraint(
                slate_size=5,
                category_window_size=3,
                max_per_category_in_window=1,
                allow_consecutive_same_category=False,
            )
        )

    def _conflict_candidates(self):
        """Hold-scatter fixture.

        ``tier_seed`` keeps a reserved seat but has NO eligible newcomer in the
        pool (its seat must surface as a gap). The only quota-eligible newcomer
        is ``n_app`` (tier_growth, apparel), which collides with the category
        window mid-screen but can be backfilled in a later slot, so the
        optimizer must hold scatter and defer rather than relax the window.
        """
        return [
            _make_boosted("n_app", "apparel", 0.45, is_newcomer=True,
                          tier="tier_growth", reserved_ok=True),
            # A newcomer whose bucket carries no remaining budget in this screen.
            _make_boosted("n_unfunded", "beauty", 0.44, is_newcomer=True,
                          tier="tier_unfunded", reserved_ok=False),
            _make_boosted("v_beauty", "beauty", 0.95),
            _make_boosted("v_app", "apparel", 0.90),
            _make_boosted("v_snack", "snacks", 0.85),
            _make_boosted("v_home", "home_living", 0.80),
            _make_boosted("v_sport", "sports", 0.78),
        ]

    def _hold_remaining(self):
        # tier_seed reserved but unfillable; tier_growth has the one fillable seat.
        return {"tier_seed": 1, "tier_growth": 1}

    def test_every_slot_emits_a_tradeoff_decision_on_one_slate(self) -> None:
        slate = self.service.rerank_slate(
            self._conflict_candidates(),
            remaining_newcomer_by_bucket=self._hold_remaining(),
        )
        # One decision audit row per emitted slot, all on the same screen.
        self.assertEqual(len(slate.tradeoff_decisions), len(slate.entries))
        self.assertEqual(
            {d.slot_index for d in slate.tradeoff_decisions},
            {e.slot_index for e in slate.entries},
        )
        self.assertTrue(slate.constraint_satisfied)

    def test_hold_scatter_when_later_backfill_opportunity_exists(self) -> None:
        slate = self.service.rerank_slate(
            self._conflict_candidates(),
            remaining_newcomer_by_bucket=self._hold_remaining(),
        )
        hold = [d for d in slate.tradeoff_decisions
                if d.decision == "hold_scatter_defer_slot"]
        self.assertTrue(hold, "expected a hold-scatter deferral decision")
        self.assertTrue(all(d.backfill_opportunity for d in hold))
        # Scatter line was held: no window was relaxed and no category collided.
        self.assertEqual(slate.relaxed_constraints, ())
        self.assertTrue(slate.constraint_satisfied)
        # The deferred newcomer was actually backfilled in a later slot.
        self.assertEqual(slate.newcomer_usage_by_bucket.get("tier_growth"), 1)

    def test_hard_protect_seat_and_record_relaxed_rule_when_no_backfill(self) -> None:
        # Single-category 4-room pool, 3 reserved seats: no later slot can ever
        # satisfy the scatter rule, so reserved seats are hard-protected.
        hard_service = CategoryDppRerankerService(
            DiversityConstraint(
                slate_size=4, category_window_size=3,
                max_per_category_in_window=1,
                allow_consecutive_same_category=False,
            )
        )
        cands = [
            _make_boosted("n1", "beauty", 0.50, is_newcomer=True,
                          tier="tier_seed", reserved_ok=True),
            _make_boosted("n2", "beauty", 0.48, is_newcomer=True,
                          tier="tier_growth", reserved_ok=True),
            _make_boosted("n3", "beauty", 0.46, is_newcomer=True,
                          tier="tier_local", reserved_ok=True),
            _make_boosted("v1", "beauty", 0.95),
        ]
        slate = hard_service.rerank_slate(
            cands,
            remaining_newcomer_by_bucket={
                "tier_seed": 1, "tier_growth": 1, "tier_local": 1
            },
        )
        hard = [d for d in slate.tradeoff_decisions
                if d.decision == "hard_protect_newcomer_slot"]
        self.assertTrue(hard, "expected hard-protected reserved seats")
        # Every hard-protect decision must name the relaxed scatter rule.
        self.assertTrue(all(d.relaxed_rule for d in hard))
        self.assertEqual(
            set(slate.relaxed_constraints),
            {d.relaxed_rule for d in hard},
        )
        self.assertFalse(slate.constraint_satisfied)
        # All fillable reserved seats were filled; no false gap.
        self.assertEqual(slate.newcomer_slots_filled, 3)
        self.assertEqual(slate.newcomer_slot_gaps, ())


class TestUnfulfilledReservedSeatGap(unittest.TestCase):
    def test_unfilled_reserved_seat_is_reported_as_gap_not_consumed(self) -> None:
        service = CategoryDppRerankerService(
            DiversityConstraint(slate_size=5, category_window_size=3,
                                max_per_category_in_window=1,
                                allow_consecutive_same_category=False)
        )
        # Same hold fixture: tier_seed is reserved but has no eligible newcomer,
        # so its seat must remain unconsumed and be reported as an explicit gap.
        holder = TestSameScreenTradeoffReceipt()
        cands = holder._conflict_candidates()
        remaining = holder._hold_remaining()
        slate = service.rerank_slate(cands, remaining_newcomer_by_bucket=remaining)
        # tier_seed seat never filled -> explicit gap, and not counted as used.
        self.assertEqual(slate.newcomer_usage_by_bucket.get("tier_seed", 0), 0)
        gap_buckets = {g.quota_bucket: g for g in slate.newcomer_slot_gaps}
        self.assertIn("tier_seed", gap_buckets)
        self.assertEqual(gap_buckets["tier_seed"].gap_slots, 1)
        # Conservation identity: filled + gap == reserved for every bucket.
        for bucket, reserved in slate.reserved_slots_by_bucket.items():
            filled = slate.newcomer_usage_by_bucket.get(bucket, 0)
            gap = gap_buckets.get(bucket)
            gap_n = gap.gap_slots if gap else 0
            self.assertEqual(filled + gap_n, reserved)


class TestMonotonicFreshnessWatermark(unittest.TestCase):
    def setUp(self) -> None:
        self.db = LiveSlateDatabase(":memory:")
        self.service = StreamFreshnessDecayService(db=self.db)

    def tearDown(self) -> None:
        self.db.close()

    def _ranked(self, room_id: str, start_ts: int):
        from live_room_rerank.gmv_watch_ranker.contracts import RankedRoomCandidate

        return RankedRoomCandidate(
            room_id=room_id, host_id=f"host_{room_id}", category="snacks",
            subcategory="nuts", channel="live_tab", click_prob=0.7,
            watch_score=0.75, gmv_score=0.85, stabilized_logit=0.5,
            fused_score=0.8, batch_softmax_share=0.5, z_features={},
            is_newcomer=False, newcomer_tier="standard",
            stream_start_ts=start_ts, relevance_label=1,
        )

    def test_late_old_request_does_not_regress_newer_heat(self) -> None:
        t_new = 1764840000
        room = self._ranked("rm_mono", t_new - 1800)
        self.service.apply_freshness_decay([room], [], t_new)
        before = self.db.fetch_freshness_epochs(["rm_mono"])[0]

        stale_batch = self.service.apply_freshness_decay(
            [room], [], t_new - 600
        )
        after = self.db.fetch_freshness_epochs(["rm_mono"])[0]

        self.assertIn("rm_mono", stale_batch.stale_skipped_room_ids)
        self.assertEqual(after["last_request_ts"], t_new)
        self.assertEqual(after["epoch_version"], before["epoch_version"])
        self.assertEqual(after["freshness_factor"], before["freshness_factor"])

    def test_equal_timestamp_reevaluation_is_allowed(self) -> None:
        t = 1764840000
        room = self._ranked("rm_eq", t - 1800)
        self.service.apply_freshness_decay([room], [], t)
        self.service.apply_freshness_decay([room], [], t)
        row = self.db.fetch_freshness_epochs(["rm_eq"])[0]
        self.assertEqual(row["epoch_version"], 2)


class TestIdempotentRetry(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "idempotent.sqlite3"
        self.ledger = LiveSlateLedgerService.from_db_path(db_path=self.db_path)

    def tearDown(self) -> None:
        self.ledger.db.close()
        self.tmp_dir.cleanup()

    def test_retry_same_request_does_not_double_deduct_or_double_expose(self) -> None:
        pipeline_input = _build_sample_input("req_idem", 1764840000)
        first = self.ledger.execute_and_commit_slate(pipeline_input)
        self.assertFalse(first.idempotent_replayed)

        quota_after_first = self.ledger.booster_service.get_quota_snapshot(
            pipeline_input.plan_id
        )
        exposures_after_first = self.ledger.db.query_host_exposures(
            pipeline_input.viewer_id
        )
        commits_after_first = len(self.ledger.list_recent_commits(limit=50))

        # Same request_id retried verbatim.
        second = self.ledger.execute_and_commit_slate(pipeline_input)
        self.assertTrue(second.idempotent_replayed)
        self.assertEqual(second.slate_id, first.slate_id)
        self.assertEqual(second.digest_sha256, first.digest_sha256)

        quota_after_retry = self.ledger.booster_service.get_quota_snapshot(
            pipeline_input.plan_id
        )
        exposures_after_retry = self.ledger.db.query_host_exposures(
            pipeline_input.viewer_id
        )
        commits_after_retry = len(self.ledger.list_recent_commits(limit=50))

        # No double quota deduction.
        self.assertEqual(
            quota_after_first["total_consumed"],
            quota_after_retry["total_consumed"],
        )
        # No duplicate host exposure records.
        self.assertEqual(len(exposures_after_first), len(exposures_after_retry))
        # No duplicate commit row.
        self.assertEqual(commits_after_first, commits_after_retry)


class TestPublishGate(unittest.TestCase):
    def _empty_metrics(self) -> SlateQualityMetrics:
        return SlateQualityMetrics(
            slate_size=0, positive_count=0, total_pool_positives=0,
            has_positive_labels=False, ndcg_at_k=0.0, recall_at_k=0.0,
            precision_at_k=0.0, mrr=0.0, average_precision=0.0,
            category_entropy=0.0, unique_categories=0,
            max_window_category_count=0, consecutive_category_repeats=0,
        )

    def test_quota_overrun_blocks_before_any_write(self) -> None:
        slate = RerankedLiveSlate(
            entries=(), metrics=self._empty_metrics(), category_counts={},
            newcomer_slots_filled=3,
            newcomer_usage_by_bucket={"tier_seed": 3},
            dropped_room_ids=(), constraint_satisfied=True,
            reserved_slots_by_bucket={"tier_seed": 3},
            newcomer_slot_gaps=(), relaxed_constraints=(),
            tradeoff_decisions=(),
        )
        reasons = preflight_publish_gate(
            slate, remaining_before_commit={"tier_seed": 1}
        )
        self.assertTrue(any("overrun" in r for r in reasons))

    def test_gap_accounting_mismatch_blocks_publication(self) -> None:
        slate = RerankedLiveSlate(
            entries=(), metrics=self._empty_metrics(), category_counts={},
            newcomer_slots_filled=2,
            newcomer_usage_by_bucket={"tier_seed": 2},
            dropped_room_ids=(), constraint_satisfied=True,
            reserved_slots_by_bucket={"tier_seed": 2},
            newcomer_slot_gaps=(
                NewcomerSlotGap("tier_seed", 2, 0, 2, "inconsistent"),
            ),
            relaxed_constraints=(), tradeoff_decisions=(),
        )
        reasons = preflight_publish_gate(
            slate, remaining_before_commit={"tier_seed": 2}
        )
        self.assertTrue(any("gap accounting mismatch" in r for r in reasons))

    def test_clean_slate_passes_gate(self) -> None:
        slate = RerankedLiveSlate(
            entries=(), metrics=self._empty_metrics(), category_counts={},
            newcomer_slots_filled=1,
            newcomer_usage_by_bucket={"tier_seed": 1},
            dropped_room_ids=(), constraint_satisfied=True,
            reserved_slots_by_bucket={"tier_seed": 2},
            newcomer_slot_gaps=(
                NewcomerSlotGap("tier_seed", 2, 1, 1, "screen exhausted"),
            ),
            relaxed_constraints=(), tradeoff_decisions=(),
        )
        self.assertEqual(
            preflight_publish_gate(slate, {"tier_seed": 2}), []
        )

    def test_end_to_end_publishable_commit_carries_gap_and_tradeoff_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "gate.sqlite3"
            ledger = LiveSlateLedgerService.from_db_path(db_path=db_path)
            commit = ledger.execute_and_commit_slate(
                _build_sample_input("req_gate", 1764840000)
            )
            self.assertTrue(commit.conservation.publishable)
            self.assertEqual(commit.conservation.publish_block_reasons, ())
            # Receipt carries the same-screen trade-off audit.
            self.assertGreaterEqual(len(commit.slate.tradeoff_decisions), 1)
            ledger.db.close()


if __name__ == "__main__":
    unittest.main()
