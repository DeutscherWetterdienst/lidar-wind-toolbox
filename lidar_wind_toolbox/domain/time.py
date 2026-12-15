"""UTC conversion for timezone-aware processing bounds."""

from datetime import UTC, datetime


def normalize_utc(value: datetime) -> datetime:
    """Convert an aware datetime to UTC, rejecting nonexistent local times."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware")
    normalized = value.astimezone(UTC)
    roundtrip = normalized.astimezone(value.tzinfo)
    if roundtrip.replace(tzinfo=None) != value.replace(tzinfo=None):
        raise ValueError("datetime is a nonexistent local time")
    return normalized
