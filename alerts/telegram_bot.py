"""
alerts/telegram_bot.py

Sends arbitrage alerts to a Telegram chat via the Bot API.
Uses raw HTTP (aiohttp) — no python-telegram-bot dependency.
Reuses a single session per TelegramBot instance.
"""

import logging
import time

import aiohttp

from config import settings
from models.market import ArbOpportunity, Platform

logger = logging.getLogger(__name__)

_BASE = "https://api.telegram.org"
_TIMEOUT = aiohttp.ClientTimeout(total=10)


def _esc(text: str) -> str:
    """Escape special chars for Telegram MarkdownV2."""
    special = r"\_*[]()~`>#+-=|{}.!"
    return "".join(f"\\{c}" if c in special else c for c in str(text))


def _platform_emoji(platform: Platform) -> str:
    return "🟣" if platform == Platform.POLYMARKET else "🔵"


def _format_opportunity(opp: ArbOpportunity) -> str:
    buy_name = opp.buy_platform.value.capitalize()
    sell_name = opp.sell_platform.value.capitalize()

    def trunc(s: str, n: int = 80) -> str:
        return s if len(s) <= n else s[: n - 1] + "…"

    poly_title = trunc(opp.poly_market.title)
    kalshi_title = trunc(opp.kalshi_market.title)

    buy_outcome = opp.outcome_text_for(opp.buy_platform, opp.buy_side)
    hedge_outcome = opp.outcome_text_for(opp.sell_platform, opp.hedge_side)

    def fmt_vol(v: float) -> str:
        return f"${v:,.0f}" if v >= 1000 else f"${v:.0f}"

    poly_vol = fmt_vol(opp.poly_market.volume_usd)
    kalshi_vol = fmt_vol(opp.kalshi_market.volume_usd)
    
    original_spread_str = f"{opp.original_net_spread * 100:.2f}%" if opp.original_net_spread > 0 else f"{opp.net_spread_pct:.2f}%"
    slippage_str = f"{opp.slippage_pct:.2f}%" if opp.original_net_spread > 0 else "0.00%"

    lines = [
        f"🔔 *ARBITRAGE — net \\+{_esc(f'{opp.net_spread_pct:.2f}')}%*",
        "─" * 40,
        f"🟣 *Polymarket:* {_esc(poly_title)} _\\(vol: {_esc(poly_vol)}\\)_",
        f"🔵 *Kalshi:*     {_esc(kalshi_title)} _\\(vol: {_esc(kalshi_vol)}\\)_",
        f"_Match: {_esc(f'{opp.similarity_score:.3f}')}_",
        "",
        f"✅ *BUY {_esc(opp.buy_side)}* on {_esc(buy_name)} @ {_esc(str(round(opp.buy_price, 4)))} avg",
        f"   ↳ {_esc(buy_outcome[:120])}",
        f"   📊 Liquidity \\(asks\\): {_esc(fmt_vol(opp.buy_ask_liq))}",
        "",
        f"🔴 *BUY {_esc(opp.hedge_side)}* on {_esc(sell_name)} @ {_esc(str(round(opp.hedge_cost, 4)))} avg",
        f"   ↳ {_esc(hedge_outcome[:120])}",
        f"   📊 Liquidity \\(asks\\): {_esc(fmt_vol(opp.hedge_ask_liq))}",
        "",
        f"*Est\\. Spread:*    *\\+{_esc(original_spread_str)}*",
        f"*Slippage:*      *\\-{_esc(slippage_str)}*",
        f"Fees:            {_esc(f'{opp.total_fees * 100:.1f}')}% "
        f"_\\(poly {_esc(f'{settings.polymarket_fee_rate * 100:.0f}')}% "
        f"\\+ kalshi {_esc(f'{settings.kalshi_fee_rate * 100:.0f}')}%\\)_",
        f"*Net Spread:*    *\\+{_esc(f'{opp.net_spread_pct:.2f}')}%*",
        "",
        f"[Polymarket ↗]({_esc(opp.poly_market.url)})  \\|  [Kalshi ↗]({_esc(opp.kalshi_market.url)})",
    ]
    return "\n".join(lines)


class TelegramBot:
    def __init__(self) -> None:
        self._token = settings.telegram_bot_token
        self._chat_id = settings.telegram_chat_id
        self._base_url = f"{_BASE}/bot{self._token}"
        self._session: aiohttp.ClientSession | None = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=_TIMEOUT)
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    async def send_alert(self, opp: ArbOpportunity) -> bool:
        """Send a formatted arbitrage alert."""
        text = _format_opportunity(opp)
        return await self._send_message(text)

    async def send_text(self, message: str) -> bool:
        """Send a plain text message."""
        return await self._send_message(_esc(message))

    async def send_startup_message(
        self, poly_count: int, kalshi_count: int,
    ) -> None:
        msg = (
            f"🤖 *Arb bot started*\n"
            f"Polymarket: {_esc(str(poly_count))} markets\n"
            f"Kalshi: {_esc(str(kalshi_count))} markets\n"
            f"Min spread threshold: {_esc(f'{settings.min_net_spread * 100:.1f}')}%\n"
            f"Similarity threshold: {_esc(str(settings.min_similarity))}"
        )
        await self._send_message(msg)

    async def send_cycle_summary(
        self, groups: int, opps: int, cycle: int,
    ) -> None:
        """Periodic heartbeat."""
        ts = time.strftime("%H:%M:%S")
        msg = (
            f"💓 *Heartbeat* \\[{_esc(ts)}\\]\n"
            f"Cycle: {_esc(str(cycle))} \\| "
            f"Groups: {_esc(str(groups))} \\| "
            f"Opps found: {_esc(str(opps))}"
        )
        await self._send_message(msg)

    async def _send_message(
        self,
        text: str,
        parse_mode: str = "MarkdownV2",
        disable_preview: bool = True,
    ) -> bool:
        url = f"{self._base_url}/sendMessage"
        payload = {
            "chat_id": self._chat_id,
            "text": text,
            "parse_mode": parse_mode,
            "disable_web_page_preview": disable_preview,
        }
        try:
            session = await self._get_session()
            async with session.post(url, json=payload) as resp:
                data = await resp.json()
                if not data.get("ok"):
                    logger.warning(
                        "Telegram send failed: %s", data.get("description"),
                    )
                    return False
                return True
        except Exception as exc:
            logger.warning("Telegram error: %s", exc)
            return False
