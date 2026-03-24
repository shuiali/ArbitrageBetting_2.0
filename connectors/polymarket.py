"""
connectors/polymarket.py

Polymarket Gamma API connector (events/markets) + CLOB API (orderbooks).

Fetches events from the Gamma API, which provides richer event metadata
than the CLOB API and is fully public (no auth required).

Key facts:
  - Gamma API:  https://gamma-api.polymarket.com/events
  - CLOB API:   https://clob.polymarket.com
  - Prices:     floats in [0, 1] (probability space)
  - Volume:     USD amount as a float string
  - Pagination: offset-based; stop when response list is empty
  - Orderbook:  /book endpoint per token_id, returns bids and asks
"""

import asyncio
import json
import logging
import time
from collections import OrderedDict, deque
from typing import Any, Dict, List, Optional, Set, Tuple

from config import settings
from connectors.base import BaseConnector
from models.market import Platform, UnifiedMarket
from storage.market_cache import load_markets_with_status, save_markets
from utils.http import fetch_json, get_session

logger = logging.getLogger(__name__)

_GAMMA_URL = "https://gamma-api.polymarket.com/events"
_CLOB_URL = "https://clob.polymarket.com"


# ── Rate limiter ──────────────────────────────────────────────────────────────


class _AsyncWindowRateLimiter:
    """Sliding-window rate limiter for async request bursts."""

    def __init__(self, limit: int, window_seconds: float) -> None:
        self._limit = max(1, limit)
        self._window = max(0.1, window_seconds)
        self._hits: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        while True:
            async with self._lock:
                now = time.monotonic()
                while self._hits and (now - self._hits[0]) >= self._window:
                    self._hits.popleft()
                if len(self._hits) < self._limit:
                    self._hits.append(now)
                    return
                wait_for = self._window - (now - self._hits[0]) + 0.001
            await asyncio.sleep(wait_for)


# ── Connector ─────────────────────────────────────────────────────────────────


class PolymarketConnector(BaseConnector):
    def platform_name(self) -> str:
        return "polymarket"

    # ── Public API ────────────────────────────────────────────────

    async def fetch_all_with_counts(self) -> Tuple[List[UnifiedMarket], int]:
        """
        Fetch all open markets via Gamma events API.
        Returns (markets, event_count).
        Uses strict cache policy and near-limit concurrent pagination.
        """
        # Check cache first
        cache = load_markets_with_status(Platform.POLYMARKET, allow_stale=False)
        if cache.markets is not None:
            age_min = (cache.age_seconds or 0.0) / 60.0
            logger.info(
                "Using %s Polymarket cache (%d markets, %.1fm old)",
                cache.status, len(cache.markets), age_min,
            )
            return cache.markets, self._event_count(cache.markets)

        logger.info("Polymarket cache status=%s — fetching live.", cache.status)

        proxy = settings.polymarket_proxy or None
        verify_ssl = proxy is None

        page_size = max(10, min(500, settings.polymarket_events_page_size))
        workers = max(1, settings.polymarket_events_parallel_pages)
        request_budget = max(1, settings.polymarket_events_rate_limit_per_10s)

        limiter = _AsyncWindowRateLimiter(request_budget, 10.0)
        stride = workers * page_size

        event_count = 0
        stop_offset: Optional[int] = None
        seen_event_ids: Set[str] = set()
        parsed_markets: List[UnifiedMarket] = []
        fetch_errors = 0
        state_lock = asyncio.Lock()

        async with get_session(verify_ssl=verify_ssl) as session:
            async def _worker(start_offset: int) -> None:
                nonlocal stop_offset, fetch_errors, event_count
                offset = start_offset
                while True:
                    if stop_offset is not None and offset >= stop_offset:
                        return

                    await limiter.acquire()
                    params = {
                        "active": "true",
                        "closed": "false",
                        "limit": str(page_size),
                        "offset": str(offset),
                        "order": "volume",
                        "ascending": "false",
                    }

                    events = await fetch_json(
                        session,
                        url=_GAMMA_URL,
                        params=params,
                        label="Polymarket Events",
                        proxy=proxy,
                        verify_ssl=verify_ssl,
                    )

                    if events is None:
                        fetch_errors += 1
                        async with state_lock:
                            if stop_offset is None:
                                stop_offset = offset
                        return

                    if not isinstance(events, list):
                        fetch_errors += 1
                        logger.warning(
                            "Polymarket returned non-list at offset=%d", offset,
                        )
                        return

                    if not events:
                        async with state_lock:
                            if stop_offset is None or offset < stop_offset:
                                stop_offset = offset
                        return

                    local_event_ids: Set[str] = set()
                    local_markets: List[UnifiedMarket] = []

                    for event in events:
                        event_id = str(event.get("id") or "")
                        if event_id:
                            local_event_ids.add(event_id)

                        event_mkts: List[Dict] = event.get("markets", [])
                        event_market_count = len(event_mkts)
                        for market in event_mkts:
                            parsed = self._parse_market(
                                event, market, event_market_count,
                            )
                            if parsed and parsed.is_valid():
                                local_markets.append(parsed)

                    async with state_lock:
                        new_ids = local_event_ids - seen_event_ids
                        seen_event_ids.update(local_event_ids)
                        event_count += len(new_ids)
                        parsed_markets.extend(local_markets)

                    if len(events) < page_size:
                        edge = offset + len(events)
                        async with state_lock:
                            if stop_offset is None or edge < stop_offset:
                                stop_offset = edge
                        return

                    offset += stride

            tasks = [_worker(i * page_size) for i in range(workers)]
            await asyncio.gather(*tasks)

        # Deduplicate
        deduped: OrderedDict[str, UnifiedMarket] = OrderedDict()
        for market in parsed_markets:
            if market.market_id not in deduped:
                deduped[market.market_id] = market
        markets_list = list(deduped.values())

        # Cache if clean
        if fetch_errors == 0:
            save_markets(
                Platform.POLYMARKET, markets_list, source_ok=True, note="live_fetch",
            )
        else:
            logger.warning(
                "Polymarket fetch had %d page errors; skipping cache write.",
                fetch_errors,
            )

        # Stale fallback if empty
        if not markets_list:
            stale = load_markets_with_status(Platform.POLYMARKET, allow_stale=True)
            if stale.markets is not None and stale.status == "stale_fallback":
                age_min = (stale.age_seconds or 0.0) / 60.0
                logger.warning(
                    "Polymarket live fetch empty; using stale cache (%d markets, %.1fm).",
                    len(stale.markets), age_min,
                )
                return stale.markets, self._event_count(stale.markets)

        if fetch_errors > 0 and markets_list:
            logger.warning(
                "Polymarket partial snapshot (%d markets) due to %d page errors.",
                len(markets_list), fetch_errors,
            )

        logger.info(
            "Polymarket: fetched %d events → %d valid markets (workers=%d)",
            event_count, len(markets_list), workers,
        )
        return markets_list, event_count

    async def fetch_all(self) -> List[UnifiedMarket]:
        markets, _ = await self.fetch_all_with_counts()
        return markets

    async def fetch_orderbook_for_market(
        self, market: UnifiedMarket,
    ) -> Dict[str, Any]:
        """
        Fetch orderbook for a Polymarket market via CLOB API.
        Returns bids and asks for both YES and NO tokens.
        """
        result: Dict[str, Any] = {
            "yes": {"bids": [], "asks": []},
            "no": {"bids": [], "asks": []},
        }

        if not market.clobTokenIds or len(market.clobTokenIds) < 2:
            logger.debug(
                "No clobTokenIds for market %s", market.market_id,
            )
            return result

        yes_token_id = market.clobTokenIds[0]
        no_token_id = market.clobTokenIds[1]

        proxy = settings.polymarket_proxy or None
        verify_ssl = proxy is None

        async with get_session(verify_ssl=verify_ssl) as session:
            # Fetch YES orderbook
            try:
                yes_book = await fetch_json(
                    session,
                    url=f"{_CLOB_URL}/book",
                    params={"token_id": yes_token_id},
                    label=f"Polymarket YES book ({market.market_id[:12]})",
                    proxy=proxy,
                    verify_ssl=verify_ssl,
                )
                if isinstance(yes_book, dict):
                    for bid in yes_book.get("bids", []):
                        price = float(bid.get("price", 0))
                        size = float(bid.get("size", 0))
                        if price > 0 and size > 0:
                            result["yes"]["bids"].append((price, size))
                    for ask in yes_book.get("asks", []):
                        price = float(ask.get("price", 0))
                        size = float(ask.get("size", 0))
                        if price > 0 and size > 0:
                            result["yes"]["asks"].append((price, size))
            except Exception as e:
                logger.warning(
                    "Failed to fetch YES book for %s: %s", market.market_id, e,
                )

            # Fetch NO orderbook
            try:
                no_book = await fetch_json(
                    session,
                    url=f"{_CLOB_URL}/book",
                    params={"token_id": no_token_id},
                    label=f"Polymarket NO book ({market.market_id[:12]})",
                    proxy=proxy,
                    verify_ssl=verify_ssl,
                )
                if isinstance(no_book, dict):
                    for bid in no_book.get("bids", []):
                        price = float(bid.get("price", 0))
                        size = float(bid.get("size", 0))
                        if price > 0 and size > 0:
                            result["no"]["bids"].append((price, size))
                    for ask in no_book.get("asks", []):
                        price = float(ask.get("price", 0))
                        size = float(ask.get("size", 0))
                        if price > 0 and size > 0:
                            result["no"]["asks"].append((price, size))
            except Exception as e:
                logger.warning(
                    "Failed to fetch NO book for %s: %s", market.market_id, e,
                )

        # Sort — bids descending, asks ascending
        result["yes"]["bids"].sort(key=lambda x: x[0], reverse=True)
        result["yes"]["asks"].sort(key=lambda x: x[0])
        result["no"]["bids"].sort(key=lambda x: x[0], reverse=True)
        result["no"]["asks"].sort(key=lambda x: x[0])

        return result

    # ── Helpers ────────────────────────────────────────────────────

    @staticmethod
    def _event_count(markets: List[UnifiedMarket]) -> int:
        return len({m.event_id for m in markets if m.event_id})

    @staticmethod
    def _parse_json_list(value: Any) -> List:
        if isinstance(value, list):
            return value
        if isinstance(value, str):
            try:
                return json.loads(value)
            except (json.JSONDecodeError, ValueError):
                pass
        return []

    def _parse_market(
        self,
        event: Dict[str, Any],
        market: Dict[str, Any],
        event_market_count: int = 1,
    ) -> Optional[UnifiedMarket]:
        try:
            if market.get("closed"):
                return None
            if market.get("active") is False:
                return None
            if market.get("enableOrderBook") is False:
                return None

            clob_token_ids_raw = market.get("clobTokenIds")
            if clob_token_ids_raw is None:
                return None
            clobTokenIds = self._parse_json_list(clob_token_ids_raw)

            market_id: str = (
                market.get("conditionId") or market.get("id") or ""
            )
            if not market_id:
                return None

            # ── Title ──────────────────────────────────────────────
            event_title: str = (event.get("title") or "").strip()
            market_question: str = (market.get("question") or "").strip()

            if (
                market_question
                and market_question.lower() != event_title.lower()
                and event_market_count > 1
            ):
                title = f"{event_title} — {market_question}"
            else:
                title = event_title or market_question

            if not title:
                return None

            # ── Prices ─────────────────────────────────────────────
            yes_price, no_price = self._extract_prices(market)

            # ── Volume ─────────────────────────────────────────────
            volume_usd = float(market.get("volume") or 0)

            # ── URL ────────────────────────────────────────────────
            slug = event.get("slug") or market.get("slug") or ""
            url = (
                f"https://polymarket.com/event/{slug}"
                if slug
                else "https://polymarket.com/"
            )

            # ── Outcome count ──────────────────────────────────────
            outcomes_raw = market.get("outcomes", "[]")
            outcomes = self._parse_json_list(outcomes_raw)
            outcome_count = (
                event_market_count
                if event_market_count > 1
                else max(2, len(outcomes))
            )

            return UnifiedMarket(
                platform=Platform.POLYMARKET,
                market_id=market_id,
                title=title,
                yes_price=yes_price,
                no_price=no_price,
                yes_bid=yes_price,
                yes_ask=yes_price,
                no_bid=no_price,
                no_ask=no_price,
                volume_usd=volume_usd,
                url=url,
                outcomes=outcomes,
                clobTokenIds=clobTokenIds,
                outcome_count=outcome_count,
                event_id=str(event.get("id", "")),
                event_title=event_title,
            )
        except Exception as exc:
            logger.debug(
                "Failed to parse Polymarket market id=%s: %s",
                market.get("conditionId", "?"),
                exc,
            )
            return None

    def _extract_prices(
        self, market: Dict[str, Any],
    ) -> Tuple[float, float]:
        """
        Extract YES and NO prices from Polymarket market data.
        Prices are already in [0, 1] probability space.
        """
        prices_raw = self._parse_json_list(market.get("outcomePrices", "[]"))
        outcomes_raw = self._parse_json_list(market.get("outcomes", "[]"))

        yes_price = 0.0
        no_price = 0.0

        if outcomes_raw and prices_raw:
            for i, outcome in enumerate(outcomes_raw):
                if i >= len(prices_raw):
                    break
                label = str(outcome).strip().upper()
                try:
                    price = float(prices_raw[i])
                except (ValueError, TypeError):
                    continue
                if "YES" in label:
                    yes_price = price
                elif "NO" in label:
                    no_price = price

        # Fallback: use first two prices if no YES/NO labels
        if yes_price == 0.0 and no_price == 0.0 and len(prices_raw) >= 2:
            try:
                yes_price = float(prices_raw[0])
                no_price = float(prices_raw[1])
            except (ValueError, TypeError):
                pass

        # Infer missing leg
        if yes_price > 0 and no_price == 0:
            no_price = max(0.001, 1.0 - yes_price)
        elif no_price > 0 and yes_price == 0:
            yes_price = max(0.001, 1.0 - no_price)

        # Clamp to valid range
        if yes_price > 0 or no_price > 0:
            yes_price = max(0.001, min(0.999, yes_price))
            no_price = max(0.001, min(0.999, no_price))

        return yes_price, no_price
