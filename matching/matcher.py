"""
matching/matcher.py

Hierarchical event → market matching with three-tier thresholding.

Pipeline:
  1. Group markets by event_id (per platform)
  2. Embed all event titles (batch)
  3. Compute event similarity matrix (dot product of L2-normalised vectors)
  4. Three-tier thresholding:
       - Auto-accept  ≥ _EVENT_AUTO_ACCEPT  → proceed to market matching
       - Review zone  ≥ _EVENT_REVIEW       → log to CSV for human inspection
       - Reject       < _EVENT_REVIEW       → discard
  5. For auto-accepted event pairs, embed individual markets
  6. Greedy one-to-one market matching within each event pair
  7. Run validators + outcome alignment inference
  8. Return List[MatchGroup]

Design:
  - Many-to-many at event level (one event can match multiple events)
  - One-to-one at market level (each market used only once per event pair)
"""

import csv
import hashlib
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from config import settings
from matching.embedder import Embedder
from matching.validators import CompositeValidator
from models.market import MatchGroup, Platform, UnifiedMarket

logger = logging.getLogger(__name__)

# ── Three-tier thresholds ─────────────────────────────────────────────────────
_EVENT_AUTO_ACCEPT = 0.88       # ≥ this → auto-accept event pair
_EVENT_REVIEW = 0.70            # ≥ this but < auto → review zone (logged to CSV)
# < _EVENT_REVIEW → reject

_REVIEW_CSV_PATH = Path("cache") / "event_matches_review.csv"

# Negation keywords used for outcome alignment heuristic
_NEG_KEYWORDS = frozenset({
    "not", "no", "won't", "will not", "never", "fail", "deny",
    "against", "under", "below", "less", "fewer", "decline", "drop",
    "miss", "lose", "defeat",
})


class Matcher:
    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._validator = CompositeValidator()

    def match(
        self,
        poly_markets: List[UnifiedMarket],
        kalshi_markets: List[UnifiedMarket],
    ) -> List[MatchGroup]:
        """
        Run the full hierarchical matching pipeline.
        Returns a list of MatchGroup objects.
        """
        t0 = time.time()
        if not poly_markets or not kalshi_markets:
            logger.info("Matcher: one or both market lists are empty.")
            return []

        # ── Stage 1: Group by event ───────────────────────────────
        poly_events = self._group_by_event(poly_markets)
        kalshi_events = self._group_by_event(kalshi_markets)

        logger.info(
            "Matcher: %d Poly events (%d markets), %d Kalshi events (%d markets)",
            len(poly_events), len(poly_markets),
            len(kalshi_events), len(kalshi_markets),
        )

        # ── Stage 2: Embed event titles ───────────────────────────
        poly_event_titles = {eid: mkts[0].event_title or mkts[0].title for eid, mkts in poly_events.items()}
        kalshi_event_titles = {eid: mkts[0].event_title or mkts[0].title for eid, mkts in kalshi_events.items()}

        all_event_titles = list(set(poly_event_titles.values()) | set(kalshi_event_titles.values()))
        self._embedder.embed_strings(all_event_titles)

        # ── Stage 3: Event similarity matrix ──────────────────────
        poly_eids = list(poly_events.keys())
        kalshi_eids = list(kalshi_events.keys())

        poly_vecs: List[np.ndarray] = []
        for eid in poly_eids:
            title = poly_event_titles[eid]
            vec = self._embedder._vec_cache.get(title)
            if vec is not None:
                poly_vecs.append(vec)
            else:
                poly_vecs.append(np.zeros(1024, dtype=np.float32))

        kalshi_vecs: List[np.ndarray] = []
        for eid in kalshi_eids:
            title = kalshi_event_titles[eid]
            vec = self._embedder._vec_cache.get(title)
            if vec is not None:
                kalshi_vecs.append(vec)
            else:
                kalshi_vecs.append(np.zeros(1024, dtype=np.float32))

        if not poly_vecs or not kalshi_vecs:
            return []

        poly_matrix = np.stack(poly_vecs)   # (P, D)
        kalshi_matrix = np.stack(kalshi_vecs)  # (K, D)

        # Cosine similarity (vectors are L2-normalised, so dot product = cosine)
        sim_matrix = poly_matrix @ kalshi_matrix.T  # (P, K)

        logger.info(
            "Matcher: event similarity matrix %d × %d computed in %.2fs",
            len(poly_eids), len(kalshi_eids), time.time() - t0,
        )

        # ── Stage 4: Three-tier thresholding ──────────────────────
        auto_pairs: List[Tuple[str, str, float]] = []  # (poly_eid, kalshi_eid, sim)
        review_pairs: List[Tuple[str, str, float]] = []

        for i, peid in enumerate(poly_eids):
            for j, keid in enumerate(kalshi_eids):
                sim = float(sim_matrix[i, j])
                if sim >= _EVENT_AUTO_ACCEPT:
                    auto_pairs.append((peid, keid, sim))
                elif sim >= _EVENT_REVIEW:
                    review_pairs.append((peid, keid, sim))
                # else: rejected

        logger.info(
            "Matcher: %d auto-accept event pairs, %d review-zone pairs, "
            "%d total comparisons",
            len(auto_pairs), len(review_pairs),
            len(poly_eids) * len(kalshi_eids),
        )

        # Save review-zone to CSV
        if review_pairs:
            self._save_review_csv(
                review_pairs, poly_event_titles, kalshi_event_titles,
            )

        # ── Stage 5: Market-level matching for auto-accepted ──────
        # Collect all markets that need embedding
        markets_to_embed: List[UnifiedMarket] = []
        needed_poly_eids: Set[str] = set()
        needed_kalshi_eids: Set[str] = set()
        for peid, keid, _ in auto_pairs:
            needed_poly_eids.add(peid)
            needed_kalshi_eids.add(keid)

        for eid in needed_poly_eids:
            markets_to_embed.extend(poly_events[eid])
        for eid in needed_kalshi_eids:
            markets_to_embed.extend(kalshi_events[eid])

        if markets_to_embed:
            self._embedder.embed_markets(markets_to_embed)

        # ── Stage 6: One-to-one market matching ───────────────────
        match_groups: List[MatchGroup] = []
        used_poly: Set[str] = set()
        used_kalshi: Set[str] = set()

        # Sort auto_pairs by similarity desc for best-first assignment
        auto_pairs.sort(key=lambda x: x[2], reverse=True)

        for peid, keid, event_sim in auto_pairs:
            p_markets = poly_events[peid]
            k_markets = kalshi_events[keid]

            pairs = self._match_markets_within_events(
                p_markets, k_markets, used_poly, used_kalshi,
            )
            for pm, km, market_sim in pairs:
                # Run validators
                ok, reason, meta = self._validator.validate(pm, km)
                if not ok:
                    logger.debug(
                        "Validator rejected: %s vs %s — %s",
                        pm.title[:40], km.title[:40], reason,
                    )
                    continue

                # Outcome alignment
                entity_reversed = meta.get("entity_reversed", False)
                aligned = self._infer_outcome_alignment(
                    pm, km, entity_reversed=entity_reversed,
                )

                group_id = self._make_group_id(pm.market_id, km.market_id)
                match_groups.append(
                    MatchGroup(
                        group_id=group_id,
                        poly_market=pm,
                        kalshi_market=km,
                        similarity_score=market_sim,
                        outcomes_aligned=aligned,
                    )
                )
                used_poly.add(pm.market_id)
                used_kalshi.add(km.market_id)

        elapsed = time.time() - t0
        logger.info(
            "Matcher: %d match groups found in %.2fs",
            len(match_groups), elapsed,
        )

        self._embedder.flush_cache()
        return match_groups

    # ── Market matching within an event pair ─────────────────────

    def _match_markets_within_events(
        self,
        poly_markets: List[UnifiedMarket],
        kalshi_markets: List[UnifiedMarket],
        used_poly: Set[str],
        used_kalshi: Set[str],
    ) -> List[Tuple[UnifiedMarket, UnifiedMarket, float]]:
        """
        Greedy one-to-one matching of markets within an event pair.
        Returns list of (poly_market, kalshi_market, similarity_score).
        """
        # Filter out already-used markets
        avail_poly = [m for m in poly_markets if m.market_id not in used_poly]
        avail_kalshi = [m for m in kalshi_markets if m.market_id not in used_kalshi]

        if not avail_poly or not avail_kalshi:
            return []

        # Get vectors
        candidates: List[Tuple[UnifiedMarket, UnifiedMarket, float]] = []

        for pm in avail_poly:
            pvec = self._embedder.get_vector(pm.market_id)
            if pvec is None:
                continue
            for km in avail_kalshi:
                kvec = self._embedder.get_vector(km.market_id)
                if kvec is None:
                    continue
                sim = float(pvec @ kvec)
                if sim >= settings.min_similarity:
                    candidates.append((pm, km, sim))

        # Greedy assignment (highest similarity first, one-to-one)
        candidates.sort(key=lambda x: x[2], reverse=True)
        matched: List[Tuple[UnifiedMarket, UnifiedMarket, float]] = []
        local_used_p: Set[str] = set()
        local_used_k: Set[str] = set()

        for pm, km, sim in candidates:
            if pm.market_id in local_used_p or km.market_id in local_used_k:
                continue
            matched.append((pm, km, sim))
            local_used_p.add(pm.market_id)
            local_used_k.add(km.market_id)

        return matched

    # ── Outcome alignment heuristic ──────────────────────────────

    @staticmethod
    def _infer_outcome_alignment(
        poly: UnifiedMarket,
        kalshi: UnifiedMarket,
        *,
        entity_reversed: bool = False,
    ) -> bool:
        """
        Determine if YES on both platforms resolves on the same real-world
        outcome.

        Heuristic:
          1. If entity order is reversed (e.g. "A vs B" / "B vs A"), invert.
          2. Count negation keywords in each title. If the parity differs, invert.
          3. Default to aligned (conservative — missing an opportunity is safe,
             trading backwards is catastrophic).

        Returns True if aligned, False if inverted.
        """
        aligned = True

        if entity_reversed:
            aligned = not aligned

        # Negation parity check
        poly_words = set(poly.title.lower().split())
        kalshi_words = set(kalshi.title.lower().split())
        poly_neg = len(poly_words & _NEG_KEYWORDS)
        kalshi_neg = len(kalshi_words & _NEG_KEYWORDS)

        if (poly_neg % 2) != (kalshi_neg % 2):
            aligned = not aligned

        return aligned

    # ── Helpers ───────────────────────────────────────────────────

    @staticmethod
    def _group_by_event(
        markets: List[UnifiedMarket],
    ) -> Dict[str, List[UnifiedMarket]]:
        """Group markets by their event_id. Markets without event_id get their own group."""
        groups: Dict[str, List[UnifiedMarket]] = defaultdict(list)
        for m in markets:
            key = m.event_id if m.event_id else f"_single_{m.market_id}"
            groups[key].append(m)
        return dict(groups)

    @staticmethod
    def _make_group_id(poly_id: str, kalshi_id: str) -> str:
        raw = f"{poly_id}:{kalshi_id}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    @staticmethod
    def _save_review_csv(
        pairs: List[Tuple[str, str, float]],
        poly_titles: Dict[str, str],
        kalshi_titles: Dict[str, str],
    ) -> None:
        try:
            _REVIEW_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(_REVIEW_CSV_PATH, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "poly_event_id", "kalshi_event_id", "similarity",
                    "poly_title", "kalshi_title",
                ])
                for peid, keid, sim in sorted(pairs, key=lambda x: x[2], reverse=True):
                    writer.writerow([
                        peid, keid, f"{sim:.4f}",
                        poly_titles.get(peid, "?"),
                        kalshi_titles.get(keid, "?"),
                    ])
            logger.info(
                "Saved %d review-zone event pairs to %s",
                len(pairs), _REVIEW_CSV_PATH,
            )
        except Exception as exc:
            logger.warning("Failed to save review CSV: %s", exc)
