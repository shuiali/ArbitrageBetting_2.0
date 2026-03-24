"""
models/market.py
Shared data types that flow through every layer of the system.
All prices are stored as floats in [0.0, 1.0] (probability space).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Platform(str, Enum):
    POLYMARKET = "polymarket"
    KALSHI = "kalshi"


@dataclass
class UnifiedMarket:
    """
    Normalised view of a prediction market from any platform.
    YES/NO prices are in [0, 1] probability space.
    """

    platform: Platform
    market_id: str              # Native ID (condition_id / ticker)
    title: str                  # Question text used for semantic matching
    yes_price: float            # Mid-price for YES outcome [0, 1]
    no_price: float             # Mid-price for NO outcome  [0, 1]
    volume_usd: float           # Total traded volume
    url: str                    # Direct link to market page

    # Orderbook best-level prices
    yes_bid: float = 0.0
    yes_ask: float = 0.0
    no_bid: float = 0.0
    no_ask: float = 0.0

    # Orderbook depth at best level (USD)
    yes_bid_size: float = 0.0
    yes_ask_size: float = 0.0
    no_bid_size: float = 0.0
    no_ask_size: float = 0.0

    outcome_count: int = 2          # Number of outcomes (2 = binary)
    event_id: str = ""              # Parent event ID
    event_title: str = ""           # Parent event title
    outcomes: Optional[list[str]] = None
    clobTokenIds: Optional[list[str]] = None  # CLOB token IDs (Polymarket)
    fetched_at: float = field(default_factory=time.time)

    def is_valid(self) -> bool:
        """Accept any market that has an ID, title, and at least one price."""
        return (
            bool(self.market_id)
            and bool(self.title.strip())
            and self.has_price
        )

    @property
    def has_price(self) -> bool:
        """True if this market has meaningful price data."""
        return self.yes_price > 0.001 or self.no_price > 0.001

    @property
    def has_liquidity(self) -> bool:
        """True if this market has orderbook liquidity data."""
        return (
            self.yes_bid_size > 0
            or self.yes_ask_size > 0
            or self.no_bid_size > 0
            or self.no_ask_size > 0
        )

    @property
    def total_liquidity_usd(self) -> float:
        """Total available liquidity across all sides (USD)."""
        return (
            self.yes_bid_size
            + self.yes_ask_size
            + self.no_bid_size
            + self.no_ask_size
        )

    @property
    def implied_sum(self) -> float:
        """Should be ~1.0 in an efficient market; >1 means overround."""
        return self.yes_price + self.no_price

    def yes_outcome_text(self) -> str:
        """Best-effort human label for what YES means on this market."""
        title = (self.title or "").strip()
        if not title:
            return "YES outcome"
        if "—" in title:
            _, rhs = title.split("—", 1)
            rhs = rhs.strip()
            if rhs:
                return rhs.rstrip(" ?")
        return title.rstrip(" ?")

    def no_outcome_text(self) -> str:
        """Best-effort human label for what NO means on this market."""
        return f"NOT ({self.yes_outcome_text()})"


@dataclass
class MatchGroup:
    """
    Two markets from different platforms judged to be the same real-world event.
    outcomes_aligned: True = YES↔YES, False = YES↔NO (inverted).
    """

    group_id: str                       # Stable hash of (poly_id, kalshi_id)
    poly_market: UnifiedMarket
    kalshi_market: UnifiedMarket
    similarity_score: float             # BGE-M3 cosine similarity
    outcomes_aligned: bool              # True = YES↔YES, False = YES↔NO
    matched_at: float = field(default_factory=time.time)

    def get_comparable_prices(self) -> tuple[float, float]:
        """
        Return (poly_yes_equivalent, kalshi_yes_equivalent) — both referring
        to the same real-world outcome for direct comparison.
        """
        kalshi_equiv = (
            self.kalshi_market.yes_price
            if self.outcomes_aligned
            else self.kalshi_market.no_price
        )
        return self.poly_market.yes_price, kalshi_equiv


@dataclass
class ArbOpportunity:
    """
    A detected arbitrage: buy one side on the cheap platform,
    buy the opposite side on the expensive platform.
    """

    group_id: str
    poly_market: UnifiedMarket
    kalshi_market: UnifiedMarket

    buy_platform: Platform
    buy_side: str               # "YES" or "NO" on buy_platform
    buy_price: float            # Cost of cheap leg

    sell_platform: Platform
    hedge_side: str             # "YES" or "NO" on sell_platform
    hedge_cost: float           # Cost of hedge leg

    gross_spread: float         # Before fees
    total_fees: float           # Sum of both platform fee rates
    net_spread: float           # gross_spread - total_fees

    similarity_score: float
    detected_at: float = field(default_factory=time.time)

    # Added by liquidity validation
    original_net_spread: float = 0.0
    buy_ask_liq: float = 0.0
    hedge_ask_liq: float = 0.0

    @property
    def net_spread_pct(self) -> float:
        return float(round(float(self.net_spread * 100), 3))

    @property
    def gross_spread_pct(self) -> float:
        return float(round(float(self.gross_spread * 100), 3))

    @property
    def slippage_pct(self) -> float:
        if self.original_net_spread == 0.0:
            return 0.0
        return float(round((self.original_net_spread - self.net_spread) * 100, 3))

    @property
    def dedup_key(self) -> str:
        return f"{self.group_id}:{self.buy_platform.value}"

    @property
    def hedge_price(self) -> float:
        """The implied YES price on the sell platform (1 - hedge_cost)."""
        return float(round(float(1.0 - self.hedge_cost), 4))

    def outcome_text_for(self, platform: Platform, side: str) -> str:
        market = (
            self.poly_market
            if platform == Platform.POLYMARKET
            else self.kalshi_market
        )
        if side.upper() == "YES":
            return market.yes_outcome_text()
        return market.no_outcome_text()
