"""
connectors/base.py

Base interface for market data connectors.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List

from models.market import UnifiedMarket


class BaseConnector(ABC):
    @abstractmethod
    def platform_name(self) -> str:
        """Name of the platform (e.g. 'polymarket', 'kalshi')."""

    @abstractmethod
    async def fetch_all(self) -> List[UnifiedMarket]:
        """Fetch all currently open, valid markets from the platform."""

    @abstractmethod
    async def fetch_orderbook_for_market(
        self, market: UnifiedMarket,
    ) -> Dict[str, Any]:
        """
        Fetch orderbook for a single market.

        Returns dict with 'yes' and 'no' keys, each containing:
          - bids: List of (price, size_usd) sorted best (highest) first
          - asks: List of (price, size_usd) sorted best (lowest) first
        """
