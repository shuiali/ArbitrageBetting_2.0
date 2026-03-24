"""
matching/market_parser.py

Extracts structured metadata from market titles:
  - DateTimeInfo:  dates, times, timezones
  - EntityInfo:    teams, candidates, ordered entity detection (e.g. "A vs B")
  - RangeInfo:     numerical thresholds, ranges, exact values

Used by the validators to ensure compatibility between matched market pairs.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


# ── Date/Time Parsing ─────────────────────────────────────────────────────────

# Month names
_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7,
    "july": 7, "aug": 8, "august": 8, "sep": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12,
    "december": 12,
}

# e.g. "January 15, 2024", "Jan 15 2024", "15 January 2024"
_DATE_PATTERNS = [
    re.compile(
        r"\b(\d{1,2})\s+(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
        r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|"
        r"nov(?:ember)?|dec(?:ember)?)\s*,?\s*(\d{4})\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|"
        r"dec(?:ember)?)\s+(\d{1,2})\s*,?\s*(\d{4})\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"),  # ISO format
]

# e.g. "3 PM", "3:30 PM EST", "15:00"
_TIME_PATTERN = re.compile(
    r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm|AM|PM)?\s*"
    r"(EST|EDT|CST|CDT|MST|MDT|PST|PDT|ET|CT|MT|PT|UTC|GMT)?\b",
)


@dataclass
class DateTimeInfo:
    year: Optional[int] = None
    month: Optional[int] = None
    day: Optional[int] = None
    hour: Optional[int] = None
    minute: Optional[int] = None
    timezone: Optional[str] = None

    @property
    def has_date(self) -> bool:
        return self.month is not None and self.day is not None

    @property
    def has_time(self) -> bool:
        return self.hour is not None

    def matches(self, other: "DateTimeInfo") -> bool:
        """True if the two are identical on all populated fields."""
        if self.has_date and other.has_date:
            if (self.month, self.day) != (other.month, other.day):
                return False
            if self.year and other.year and self.year != other.year:
                return False
        if self.has_time and other.has_time:
            if self.hour != other.hour:
                return False
            if self.minute is not None and other.minute is not None:
                if self.minute != other.minute:
                    return False
        return True


def parse_datetime(title: str) -> Optional[DateTimeInfo]:
    """Extract the first recognisable date and/or time from a title."""
    info = DateTimeInfo()
    lower = title.lower()

    # Try date patterns
    for pat in _DATE_PATTERNS:
        m = pat.search(lower)
        if m:
            groups = m.groups()
            if len(groups) == 3:
                if groups[0].isdigit() and len(groups[0]) == 4:
                    # ISO: YYYY-MM-DD
                    info.year = int(groups[0])
                    info.month = int(groups[1])
                    info.day = int(groups[2])
                elif groups[0].isdigit():
                    # DD Month YYYY
                    info.day = int(groups[0])
                    info.month = _MONTHS.get(groups[1][:3].lower())
                    info.year = int(groups[2])
                else:
                    # Month DD, YYYY
                    info.month = _MONTHS.get(groups[0][:3].lower())
                    info.day = int(groups[1])
                    info.year = int(groups[2])
            break

    # Try time
    tm = _TIME_PATTERN.search(title)
    if tm:
        hour = int(tm.group(1))
        minute = int(tm.group(2)) if tm.group(2) else None
        ampm = (tm.group(3) or "").upper()
        if ampm == "PM" and hour < 12:
            hour += 12
        elif ampm == "AM" and hour == 12:
            hour = 0
        info.hour = hour
        info.minute = minute
        info.timezone = tm.group(4) or None

    if info.has_date or info.has_time:
        return info
    return None


# ── Entity Extraction ─────────────────────────────────────────────────────────

_VERSUS_PATTERNS = [
    re.compile(r"\bvs\.?\b", re.IGNORECASE),
    re.compile(r"\bversus\b", re.IGNORECASE),
    re.compile(r"\bv\.?\b"),
    re.compile(r"\bagainst\b", re.IGNORECASE),
]


@dataclass
class EntityInfo:
    entities: List[str] = field(default_factory=list)
    ordered: bool = False  # True if entity order is meaningful (e.g. "A vs B")
    separator: Optional[str] = None

    @property
    def has_entities(self) -> bool:
        return len(self.entities) >= 2

    def is_reversed(self, other: "EntityInfo") -> bool:
        """True if the same entities appear in opposite order."""
        if not self.has_entities or not other.has_entities:
            return False
        if len(self.entities) != len(other.entities):
            return False
        # Check if entities match but in reverse order
        a = [e.lower().strip() for e in self.entities]
        b = [e.lower().strip() for e in other.entities]
        if a == b:
            return False  # Same order
        return set(a) == set(b)


def parse_entities(title: str) -> Optional[EntityInfo]:
    """
    Extract entities separated by "vs", "versus", "v", "against".
    Returns None if no recognisable entity pattern is found.
    """
    for pat in _VERSUS_PATTERNS:
        m = pat.search(title)
        if m:
            parts = pat.split(title, maxsplit=1)
            if len(parts) >= 2:
                left = parts[0].strip().rstrip(" —-–")
                right = parts[1].strip().lstrip(" —-–")
                # Take last 2-3 words from left as entity
                left_words = left.split()
                left_entity = " ".join(left_words[-3:]) if left_words else left
                # Take first 2-3 words from right as entity
                right_words = right.split()
                right_entity = " ".join(right_words[:3]) if right_words else right
                if left_entity and right_entity:
                    return EntityInfo(
                        entities=[left_entity, right_entity],
                        ordered=True,
                        separator=m.group(),
                    )
    return None


# ── Range / Threshold Parsing ─────────────────────────────────────────────────

_SUFFIXES = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}


def _parse_number(s: str) -> Optional[float]:
    """Parse a number string, handling suffixes like 'k', 'm', 'b'."""
    s = s.strip().replace(",", "").replace("$", "")
    if not s:
        return None
    suffix = s[-1].lower()
    multiplier = _SUFFIXES.get(suffix, 1)
    if suffix in _SUFFIXES:
        s = s[:-1]
    try:
        return float(s) * multiplier
    except ValueError:
        return None


@dataclass
class RangeInfo:
    """Represents a numerical range or threshold parsed from a market title."""

    range_type: str  # "above", "below", "between", "exact", "at_least", "at_most"
    low: Optional[float] = None
    high: Optional[float] = None

    def is_complementary_with(self, other: "RangeInfo") -> bool:
        """
        Check if two ranges are complementary (opposite sides of same threshold).
        e.g. "above 100" and "below 100" → complementary.
        """
        complement_pairs = {
            ("above", "below"), ("below", "above"),
            ("at_least", "at_most"), ("at_most", "at_least"),
            ("above", "at_most"), ("at_most", "above"),
            ("below", "at_least"), ("at_least", "below"),
        }
        if (self.range_type, other.range_type) not in complement_pairs:
            return False

        # Check they share a boundary value
        if self.low is not None and other.low is not None:
            return abs(self.low - other.low) < 0.01
        if self.low is not None and other.high is not None:
            return abs(self.low - other.high) < 0.01
        if self.high is not None and other.low is not None:
            return abs(self.high - other.low) < 0.01
        return False


# Common patterns: "above X", "below X", "between X and Y", "over X", "under X"
_RANGE_PATTERNS = [
    (re.compile(r"\b(?:above|over|more\s+than|greater\s+than|exceeds?)\s+([\d,.]+[kmb]?)", re.I), "above"),
    (re.compile(r"\b(?:below|under|less\s+than|fewer\s+than)\s+([\d,.]+[kmb]?)", re.I), "below"),
    (re.compile(r"\b(?:at\s+least|minimum|min)\s+([\d,.]+[kmb]?)", re.I), "at_least"),
    (re.compile(r"\b(?:at\s+most|maximum|max)\s+([\d,.]+[kmb]?)", re.I), "at_most"),
    (re.compile(r"\b(?:between)\s+([\d,.]+[kmb]?)\s+(?:and|to|-)\s+([\d,.]+[kmb]?)", re.I), "between"),
    (re.compile(r"\b(?:exactly|at)\s+([\d,.]+[kmb]?)\b", re.I), "exact"),
]


def parse_range(title: str) -> Optional[RangeInfo]:
    """Extract a numerical range or threshold from a title."""
    for pattern, rtype in _RANGE_PATTERNS:
        m = pattern.search(title)
        if m:
            if rtype == "between":
                low = _parse_number(m.group(1))
                high = _parse_number(m.group(2))
                if low is not None and high is not None:
                    return RangeInfo(range_type=rtype, low=low, high=high)
            else:
                val = _parse_number(m.group(1))
                if val is not None:
                    if rtype in ("above", "at_least"):
                        return RangeInfo(range_type=rtype, low=val)
                    elif rtype in ("below", "at_most"):
                        return RangeInfo(range_type=rtype, high=val)
                    elif rtype == "exact":
                        return RangeInfo(range_type=rtype, low=val, high=val)
    return None
