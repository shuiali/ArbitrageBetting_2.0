"""
arbitrage/liquidity.py

Orderbook validation and slippage calculation.

After detecting an arbitrage opportunity with mid-prices:
1. Fetches real orderbooks for both legs
2. Calculates actual execution price given position size (walking the book)
3. Re-validates arbitrage still exists at real prices
4. Enriches opportunity with liquidity data
"""

import logging
from dataclasses import replace
from typing import List, Optional, Tuple

from config import settings
from models.market import ArbOpportunity, Platform, UnifiedMarket

logger = logging.getLogger(__name__)


def calculate_execution_price(
    orderbook_side: List[Tuple[float, float]],
    position_size_usd: float,
) -> Tuple[float, float, bool]:
    """
    Calculate weighted-average execution price for a given position size.

    Args:
        orderbook_side: List of (price, size_usd) sorted best first
        position_size_usd: Amount in USD to fill

    Returns:
        (avg_price, total_liquidity, fully_filled)
    """
    if not orderbook_side or position_size_usd <= 0:
        return 0.0, 0.0, False

    total_liquidity = sum(size for _, size in orderbook_side)

    if total_liquidity < position_size_usd:
        weighted_sum = sum(price * size for price, size in orderbook_side)
        avg_price = weighted_sum / total_liquidity if total_liquidity > 0 else 0.0
        return avg_price, total_liquidity, False

    remaining = position_size_usd
    weighted_sum = 0.0
    for price, size in orderbook_side:
        if remaining <= 0:
            break
        filled = min(remaining, size)
        weighted_sum += price * filled
        remaining -= filled

    avg_price = weighted_sum / position_size_usd
    return avg_price, total_liquidity, True


async def validate_opportunity_with_orderbook(
    opp: ArbOpportunity,
    poly_conn,
    kalshi_conn,
) -> Optional[ArbOpportunity]:
    """
    Validate an opportunity with real orderbook data.

    Fetches orderbooks, calculates slippage, re-validates profitability.
    Returns updated opportunity or None if no longer profitable.
    """
    position_size = settings.orderbook_check_position_size_usd

    # Fetch orderbooks
    try:
        poly_book = await poly_conn.fetch_orderbook_for_market(opp.poly_market)
        kalshi_book = await kalshi_conn.fetch_orderbook_for_market(opp.kalshi_market)
    except Exception as e:
        logger.warning("Failed to fetch orderbooks for %s: %s", opp.group_id, e)
        return None

    # Determine which orderbook side we need for the buy leg
    if opp.buy_platform == Platform.POLYMARKET:
        buy_book = poly_book
        hedge_book = kalshi_book
        buy_book_market = opp.poly_market
        hedge_book_market = opp.kalshi_market
    else:
        buy_book = kalshi_book
        hedge_book = poly_book
        buy_book_market = opp.kalshi_market
        hedge_book_market = opp.poly_market

    # We BUY → we take from asks
    buy_side = buy_book[opp.buy_side.lower()]["asks"]
    hedge_side = hedge_book[opp.hedge_side.lower()]["asks"]

    # Calculate execution prices
    buy_price_real, buy_liq, buy_filled = calculate_execution_price(
        buy_side, position_size,
    )
    hedge_price_real, hedge_liq, hedge_filled = calculate_execution_price(
        hedge_side, position_size,
    )

    if not buy_filled or not hedge_filled:
        logger.debug(
            "Insufficient liquidity for %s: buy=$%.0f hedge=$%.0f (need $%.0f each)",
            opp.group_id, buy_liq, hedge_liq, position_size,
        )
        return None

    # Re-validate spread with real prices
    total_cost_real = buy_price_real + hedge_price_real
    gross_spread_real = 1.0 - total_cost_real
    net_spread_real = gross_spread_real - opp.total_fees

    if net_spread_real < settings.min_net_spread:
        logger.debug(
            "Arb disappeared after slippage for %s: was %.2f%%, now %.2f%%",
            opp.group_id, opp.net_spread_pct, net_spread_real * 100,
        )
        return None

    # Enrich with real prices
    buy_mkt = replace(
        buy_book_market,
        yes_bid_size=buy_book["yes"]["bids"][0][1] if buy_book["yes"]["bids"] else 0.0,
        yes_ask_size=buy_book["yes"]["asks"][0][1] if buy_book["yes"]["asks"] else 0.0,
        no_bid_size=buy_book["no"]["bids"][0][1] if buy_book["no"]["bids"] else 0.0,
        no_ask_size=buy_book["no"]["asks"][0][1] if buy_book["no"]["asks"] else 0.0,
    )
    hedge_mkt = replace(
        hedge_book_market,
        yes_bid_size=hedge_book["yes"]["bids"][0][1] if hedge_book["yes"]["bids"] else 0.0,
        yes_ask_size=hedge_book["yes"]["asks"][0][1] if hedge_book["yes"]["asks"] else 0.0,
        no_bid_size=hedge_book["no"]["bids"][0][1] if hedge_book["no"]["bids"] else 0.0,
        no_ask_size=hedge_book["no"]["asks"][0][1] if hedge_book["no"]["asks"] else 0.0,
    )

    updated_opp = replace(
        opp,
        buy_price=buy_price_real,
        hedge_cost=hedge_price_real,
        gross_spread=gross_spread_real,
        net_spread=net_spread_real,
        poly_market=buy_mkt if opp.buy_platform == Platform.POLYMARKET else hedge_mkt,
        kalshi_market=buy_mkt if opp.buy_platform == Platform.KALSHI else hedge_mkt,
        original_net_spread=opp.net_spread,
        buy_ask_liq=buy_liq,
        hedge_ask_liq=hedge_liq,
    )

    logger.info(
        "Validated %s: %.2f%% → %.2f%% after $%.0f slippage (liq: buy=$%.0f hedge=$%.0f)",
        opp.group_id, opp.net_spread_pct, net_spread_real * 100,
        position_size, buy_liq, hedge_liq,
    )

    return updated_opp
