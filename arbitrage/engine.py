"""
arbitrage/engine.py

Pure maths layer — no I/O, no side effects.

Takes MatchGroup objects and determines if a real arbitrage opportunity exists.

Mathematics:
  For a binary market, YES resolves to $1 if the event happens, $0 otherwise.

  Given two platforms with comparable prices:
    Buy YES on the cheap platform, buy NO on the expensive platform.
    Total cost     = buy_price + hedge_cost
    Guaranteed pay = $1.00
    Gross profit   = 1 - cost = gross_spread
    Net spread     = gross_spread - total_fees

  This module evaluates BOTH directions:
    Direction 1: Buy Poly side + Kalshi hedge
    Direction 2: Buy Kalshi side + Poly hedge
  And picks whichever has the lowest total cost.
"""

import logging
from typing import Dict, List, Optional, Tuple

from config import settings
from models.market import ArbOpportunity, MatchGroup, Platform

logger = logging.getLogger(__name__)


class ArbEngine:
    def __init__(self) -> None:
        self._poly_fee = settings.polymarket_fee_rate
        self._kalshi_fee = settings.kalshi_fee_rate
        self._total_fees = self._poly_fee + self._kalshi_fee
        self._min_spread = settings.min_net_spread
        logger.info(
            "ArbEngine: poly_fee=%.1f%%  kalshi_fee=%.1f%%  "
            "total_fees=%.1f%%  min_spread=%.1f%%",
            self._poly_fee * 100, self._kalshi_fee * 100,
            self._total_fees * 100, self._min_spread * 100,
        )

    def find_opportunities(
        self,
        groups: List[MatchGroup],
        min_spread: Optional[float] = None,
    ) -> List[ArbOpportunity]:
        """
        Scan match groups and return profitable arbitrage opportunities.
        Sorted by net_spread descending.
        """
        _min = min_spread if min_spread is not None else self._min_spread
        opps: List[ArbOpportunity] = []

        # Diagnostic counters — dict avoids Pyre2 type-tracking bug in if/elif branches
        reject_counts: Dict[str, int] = {"no_price": 0, "price_range": 0, "low_spread": 0}
        rejected_samples: List[str] = []

        for group in groups:
            opp, reason = self._evaluate(group, _min)
            if opp is not None:
                opps.append(opp)
            elif reason:
                if len(rejected_samples) < 5:
                    rejected_samples.append(reason)
                for key in reject_counts:
                    if key in reason:
                        reject_counts[key] = reject_counts[key] + 1
                        break

        opps.sort(key=lambda o: o.net_spread, reverse=True)

        if opps:
            logger.info(
                "ArbEngine: %d / %d groups profitable (best: %.2f%%)",
                len(opps), len(groups), opps[0].net_spread_pct,
            )
        else:
            logger.warning("ArbEngine: no opportunities in %d groups.", len(groups))
            logger.warning(
                "Rejections: no_price=%d price_range=%d low_spread=%d",
                reject_counts["no_price"],
                reject_counts["price_range"],
                reject_counts["low_spread"],
            )
            for i, sample in enumerate(rejected_samples, 1):
                logger.warning("  Sample %d: %s", i, sample)

        return opps


    def _evaluate(
        self, group: MatchGroup, min_spread: float,
    ) -> Tuple[Optional[ArbOpportunity], Optional[str]]:
        """Evaluate a single MatchGroup. Returns (opportunity, rejection_reason)."""
        poly = group.poly_market
        kalshi = group.kalshi_market

        # ── Price validation ──────────────────────────────────────
        if not poly.has_price or not kalshi.has_price:
            return None, (
                f"no_price: poly({poly.yes_price:.4f},{poly.no_price:.4f}) "
                f"kalshi({kalshi.yes_price:.4f},{kalshi.no_price:.4f}) | "
                f"'{poly.title[:40]}' vs '{kalshi.title[:40]}'"
            )

        for label, m in [("poly", poly), ("kalshi", kalshi)]:
            if not (0.01 < m.yes_price < 0.99 and 0.01 < m.no_price < 0.99):
                return None, (
                    f"price_range: {label}({m.yes_price:.4f},{m.no_price:.4f}) | "
                    f"'{poly.title[:40]}' vs '{kalshi.title[:40]}'"
                )

        # ── Direction 1: Buy Poly YES + Kalshi hedge ─────────────
        poly_yes_cost = poly.yes_ask if poly.yes_ask > 0 else poly.yes_price

        if group.outcomes_aligned:
            kalshi_hedge_cost_1 = kalshi.no_ask if kalshi.no_ask > 0 else kalshi.no_price
            kalshi_hedge_side_1 = "NO"
        else:
            kalshi_hedge_cost_1 = kalshi.yes_ask if kalshi.yes_ask > 0 else kalshi.yes_price
            kalshi_hedge_side_1 = "YES"

        total_cost_1 = poly_yes_cost + kalshi_hedge_cost_1

        # ── Direction 2: Buy Poly NO + Kalshi hedge ──────────────
        poly_no_cost = poly.no_ask if poly.no_ask > 0 else poly.no_price

        if group.outcomes_aligned:
            kalshi_hedge_cost_2 = kalshi.yes_ask if kalshi.yes_ask > 0 else kalshi.yes_price
            kalshi_hedge_side_2 = "YES"
        else:
            kalshi_hedge_cost_2 = kalshi.no_ask if kalshi.no_ask > 0 else kalshi.no_price
            kalshi_hedge_side_2 = "NO"

        total_cost_2 = poly_no_cost + kalshi_hedge_cost_2

        # ── Direction 3: Buy Kalshi YES + Poly hedge ─────────────
        kalshi_yes_cost = kalshi.yes_ask if kalshi.yes_ask > 0 else kalshi.yes_price

        if group.outcomes_aligned:
            poly_hedge_cost_3 = poly.no_ask if poly.no_ask > 0 else poly.no_price
            poly_hedge_side_3 = "NO"
        else:
            poly_hedge_cost_3 = poly.yes_ask if poly.yes_ask > 0 else poly.yes_price
            poly_hedge_side_3 = "YES"

        total_cost_3 = kalshi_yes_cost + poly_hedge_cost_3

        # ── Direction 4: Buy Kalshi NO + Poly hedge ──────────────
        kalshi_no_cost = kalshi.no_ask if kalshi.no_ask > 0 else kalshi.no_price

        if group.outcomes_aligned:
            poly_hedge_cost_4 = poly.yes_ask if poly.yes_ask > 0 else poly.yes_price
            poly_hedge_side_4 = "YES"
        else:
            poly_hedge_cost_4 = poly.no_ask if poly.no_ask > 0 else poly.no_price
            poly_hedge_side_4 = "NO"

        total_cost_4 = kalshi_no_cost + poly_hedge_cost_4

        # ── Pick best direction ──────────────────────────────────
        directions = [
            (total_cost_1, Platform.POLYMARKET, "YES", poly_yes_cost, Platform.KALSHI, kalshi_hedge_side_1, kalshi_hedge_cost_1),
            (total_cost_2, Platform.POLYMARKET, "NO", poly_no_cost, Platform.KALSHI, kalshi_hedge_side_2, kalshi_hedge_cost_2),
            (total_cost_3, Platform.KALSHI, "YES", kalshi_yes_cost, Platform.POLYMARKET, poly_hedge_side_3, poly_hedge_cost_3),
            (total_cost_4, Platform.KALSHI, "NO", kalshi_no_cost, Platform.POLYMARKET, poly_hedge_side_4, poly_hedge_cost_4),
        ]

        best = min(directions, key=lambda x: x[0])
        best_cost, buy_plat, buy_side, buy_price, sell_plat, hedge_side, hedge_cost = best

        gross_spread = 1.0 - best_cost
        net_spread = gross_spread - self._total_fees

        if net_spread < min_spread:
            return None, (
                f"low_spread: gross={gross_spread:.4f} net={net_spread:.4f} "
                f"(need {min_spread:.4f}) | costs=[{total_cost_1:.4f},{total_cost_2:.4f},"
                f"{total_cost_3:.4f},{total_cost_4:.4f}] | "
                f"'{poly.title[:40]}' vs '{kalshi.title[:40]}'"
            )

        opp = ArbOpportunity(
            group_id=group.group_id,
            poly_market=poly,
            kalshi_market=kalshi,
            buy_platform=buy_plat,
            buy_side=buy_side,
            buy_price=buy_price,
            sell_platform=sell_plat,
            hedge_side=hedge_side,
            hedge_cost=hedge_cost,
            gross_spread=gross_spread,
            total_fees=self._total_fees,
            net_spread=net_spread,
            similarity_score=group.similarity_score,
        )
        return opp, None
