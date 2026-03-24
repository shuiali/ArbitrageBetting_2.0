"""
main.py — Entry point for the Polymarket-Kalshi arbitrage bot.

Cycle:
  1. Fetch markets from both platforms (concurrent)
  2. Re-match if due (semantic matching via BGE-M3)
  3. Find arbitrage opportunities
  4. Optionally validate with orderbook data
  5. Alert via Telegram (respecting cooldown)
"""

import asyncio
import logging
import sys
import time
from typing import Optional

from config import settings
from connectors.polymarket import PolymarketConnector
from connectors.kalshi import KalshiConnector
from matching.embedder import Embedder
from matching.matcher import Matcher
from models.market import ArbOpportunity
from arbitrage.engine import ArbEngine
from arbitrage.liquidity import validate_opportunity_with_orderbook
from storage.state import StateManager
from alerts.telegram_bot import TelegramBot

logger = logging.getLogger("main")


async def run() -> None:
    """Main async run loop."""
    logger.info("=" * 60)
    logger.info("Arbitrage Bot starting")
    logger.info("=" * 60)
    logger.info(
        "Thresholds: min_spread=%.1f%%, min_similarity=%.2f",
        settings.min_net_spread * 100, settings.min_similarity,
    )
    logger.info(
        "Polling: every %ds, rematch every %ds",
        settings.poll_interval_seconds, settings.rematch_interval_seconds,
    )

    # ── Component init ────────────────────────────────────────────
    poly_conn = PolymarketConnector()
    kalshi_conn = KalshiConnector()
    embedder = Embedder()
    matcher = Matcher(embedder)
    engine = ArbEngine()
    state = StateManager()
    bot = TelegramBot() if settings.telegram_enabled else None

    cycle = 0

    try:
        while True:
            cycle += 1
            cycle_start = time.time()
            logger.info("── Cycle %d ──────────────────────────────────", cycle)

            # ── 1. Fetch markets ──────────────────────────────────
            try:
                (poly_markets, poly_events), (kalshi_markets, kalshi_events) = (
                    await asyncio.gather(
                        poly_conn.fetch_all_with_counts(),
                        kalshi_conn.fetch_all_with_counts(),
                    )
                )
            except Exception as exc:
                logger.error("Fetch failed: %s", exc)
                await asyncio.sleep(settings.poll_interval_seconds)
                continue

            state.record_fetch_counts(len(poly_markets), len(kalshi_markets))
            logger.info(
                "Fetched: %d Polymarket markets (%d events), "
                "%d Kalshi markets (%d events)",
                len(poly_markets), poly_events,
                len(kalshi_markets), kalshi_events,
            )

            # Send startup message on first cycle
            if cycle == 1 and bot:
                await bot.send_startup_message(len(poly_markets), len(kalshi_markets))

            if not poly_markets or not kalshi_markets:
                logger.warning("One or both market lists empty. Skipping cycle.")
                await asyncio.sleep(settings.poll_interval_seconds)
                continue

            # ── 2. Re-match if due ────────────────────────────────
            if state.needs_rematch():
                logger.info("Running semantic matching…")
                try:
                    groups = matcher.match(poly_markets, kalshi_markets)
                    state.update_match_groups(groups)
                except Exception as exc:
                    logger.error("Matching failed: %s", exc)
                    if not state.get_match_groups():
                        await asyncio.sleep(settings.poll_interval_seconds)
                        continue

            groups = state.get_match_groups()
            if not groups:
                logger.info("No match groups. Waiting for next rematch window.")
                await asyncio.sleep(settings.poll_interval_seconds)
                continue

            # ── 3. Update prices in existing groups ───────────────
            poly_by_id = {m.market_id: m for m in poly_markets}
            kalshi_by_id = {m.market_id: m for m in kalshi_markets}
            for g in groups:
                fresh_poly = poly_by_id.get(g.poly_market.market_id)
                if fresh_poly:
                    g.poly_market = fresh_poly
                fresh_kalshi = kalshi_by_id.get(g.kalshi_market.market_id)
                if fresh_kalshi:
                    g.kalshi_market = fresh_kalshi

            # ── 4. Find arbitrage opportunities ───────────────────
            opps = engine.find_opportunities(groups)

            # ── 5. Orderbook validation ───────────────────────────
            if opps and settings.fetch_orderbook_for_opportunities:
                # Limit concurrent orderbook fetches to avoid proxy/SSL timeouts
                sem = asyncio.Semaphore(10)

                async def _validate(opp_item: ArbOpportunity) -> Optional[ArbOpportunity]:
                    async with sem:
                        try:
                            return await validate_opportunity_with_orderbook(
                                opp_item, poly_conn, kalshi_conn,
                            )
                        except Exception as exc:
                            logger.warning(
                                "Orderbook validation error for %s: %s",
                                opp_item.group_id, exc,
                            )
                            return None

                # Use as_completed to avoid Pyre2 asyncio.gather(*args) varargs type inference issues
                tasks = [_validate(o) for o in opps]
                validated_opps: list[ArbOpportunity] = []
                for task in asyncio.as_completed(tasks):
                    v = await task
                    if v is not None:
                        validated_opps.append(v)
                opps = validated_opps

            # ── 6. Alert ──────────────────────────────────────────
            alerted = 0
            for opp in opps:
                if state.should_alert(opp):
                    if bot:
                        success = await bot.send_alert(opp)
                        if success:
                            state.mark_alerted(opp)
                            alerted += 1
                    else:
                        # Console-only mode
                        logger.info(
                            "🔔 OPPORTUNITY: net +%.2f%% | %s vs %s | buy %s on %s @ %.4f",
                            opp.net_spread_pct,
                            opp.poly_market.title[:40],
                            opp.kalshi_market.title[:40],
                            opp.buy_side,
                            opp.buy_platform.value,
                            opp.buy_price,
                        )
                        state.mark_alerted(opp)
                        alerted += 1

            # Periodic heartbeat
            if bot and cycle % 10 == 0:
                await bot.send_cycle_summary(len(groups), len(opps), cycle)

            # Housekeeping
            state.purge_stale_alerts()

            elapsed = time.time() - cycle_start
            logger.info(
                "Cycle %d done in %.1fs — %d groups, %d opps, %d alerted | %s",
                cycle, elapsed, len(groups), len(opps), alerted, state.summary(),
            )

            # Sleep until next poll
            sleep_time = max(1, settings.poll_interval_seconds - elapsed)
            await asyncio.sleep(sleep_time)

    except KeyboardInterrupt:
        logger.info("Shutting down (KeyboardInterrupt).")
    except Exception as exc:
        logger.error("Fatal error in main loop: %s", exc, exc_info=True)
    finally:
        if bot:
            await bot.close()
        logger.info("Bot stopped.")


def main() -> None:
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
