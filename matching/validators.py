"""
matching/validators.py

Validators that check structural compatibility between two market titles.

Each validator receives two UnifiedMarket objects and returns
(is_valid, reason_if_invalid, metadata_dict).

The CompositeValidator orchestrates them and short-circuits on first failure.
"""

import logging
from dataclasses import dataclass
from dataclasses import field
from typing import Any, Dict, List, Optional, Tuple

from config import settings
from matching.market_parser import (
    DateTimeInfo,
    EntityInfo,
    RangeInfo,
    parse_datetime,
    parse_entities,
    parse_range,
)
from models.market import UnifiedMarket

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    passed: bool
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


# ── Individual Validators ─────────────────────────────────────────────────────


class DateTimeValidator:
    """
    Reject if both markets mention a date/time and they differ.
    Configurable via settings.require_exact_date_match.
    """

    def validate(self, a: UnifiedMarket, b: UnifiedMarket) -> ValidationResult:
        if not settings.require_exact_date_match:
            return ValidationResult(passed=True)

        dt_a = parse_datetime(a.title)
        dt_b = parse_datetime(b.title)

        # If neither has a date or time, pass
        if dt_a is None or dt_b is None:
            return ValidationResult(passed=True)

        # Both have date info — compare
        if dt_a.has_date and dt_b.has_date:
            if not dt_a.matches(dt_b):
                return ValidationResult(
                    passed=False,
                    reason=f"Date mismatch: {dt_a} vs {dt_b}",
                )
        return ValidationResult(passed=True)


class EntityOrderValidator:
    """
    Detect reversed entity order (e.g. "A vs B" vs "B vs A").
    If detected, flag for outcome inversion.
    """

    def validate(self, a: UnifiedMarket, b: UnifiedMarket) -> ValidationResult:
        if not settings.detect_entity_order_reversal:
            return ValidationResult(passed=True)

        ent_a = parse_entities(a.title)
        ent_b = parse_entities(b.title)

        if ent_a is None or ent_b is None:
            return ValidationResult(passed=True)

        if ent_a.is_reversed(ent_b):
            return ValidationResult(
                passed=True,
                metadata={"entity_reversed": True},
            )

        return ValidationResult(passed=True)


class RangeTypeValidator:
    """
    For markets mentioning numerical ranges, check they are compatible.
    Two ranges are compatible if they are complementary ("above X" / "below X").
    Identical range types are also accepted.
    """

    def validate(self, a: UnifiedMarket, b: UnifiedMarket) -> ValidationResult:
        if not settings.reject_non_complementary_ranges:
            return ValidationResult(passed=True)

        range_a = parse_range(a.title)
        range_b = parse_range(b.title)

        if range_a is None or range_b is None:
            return ValidationResult(passed=True)

        # Same range type → OK
        if range_a.range_type == range_b.range_type:
            return ValidationResult(passed=True)

        # Complementary → OK (flag for outcome inversion)
        if range_a.is_complementary_with(range_b):
            return ValidationResult(
                passed=True,
                metadata={"complementary_ranges": True},
            )

        return ValidationResult(
            passed=False,
            reason=(
                f"Non-complementary ranges: {range_a.range_type} vs "
                f"{range_b.range_type}"
            ),
        )


# ── Composite ─────────────────────────────────────────────────────────────────


class CompositeValidator:
    """
    Run all validators in order, short-circuit on first failure.
    Merges metadata from all validators.
    """

    def __init__(self) -> None:
        self._validators = [
            DateTimeValidator(),
            EntityOrderValidator(),
            RangeTypeValidator(),
        ]

    def validate(
        self, a: UnifiedMarket, b: UnifiedMarket,
    ) -> Tuple[bool, str, Dict]:
        """
        Returns (passed, failure_reason, merged_metadata).
        """
        merged_meta: Dict = {}
        for validator in self._validators:
            result = validator.validate(a, b)
            merged_meta.update(result.metadata or {})
            if not result.passed:
                return False, result.reason, merged_meta
        return True, "", merged_meta
