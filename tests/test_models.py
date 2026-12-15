from datetime import datetime, timezone

import pytest

from lidar_wind_toolbox.models import (
    ProcessingWindow,
    WindCubeLevel1ReaderSettings,
    WindRetrievalSettings,
)


def test_processing_window_rejects_naive_timestamps() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        ProcessingWindow(
            start=datetime(2026, 1, 1),
            end=datetime(2026, 1, 2),
        )


def test_processing_window_rejects_reversed_interval() -> None:
    with pytest.raises(ValueError, match="after start"):
        ProcessingWindow(
            start=datetime(2026, 1, 2, tzinfo=timezone.utc),
            end=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )


def test_processing_window_normalizes_non_utc_times() -> None:
    from datetime import timedelta

    offset = timezone(timedelta(hours=2))
    window = ProcessingWindow(
        start=datetime(2024, 1, 1, tzinfo=offset),
        end=datetime(2024, 1, 1, 0, 10, tzinfo=offset),
    )
    assert window.start == datetime(2023, 12, 31, 22, 0, tzinfo=timezone.utc)
    assert window.end == datetime(2023, 12, 31, 22, 10, tzinfo=timezone.utc)
    assert window.start.tzinfo is timezone.utc
    assert window.end.tzinfo is timezone.utc


def test_processing_window_handles_fall_back_as_elapsed_time() -> None:
    from zoneinfo import ZoneInfo

    london = ZoneInfo("Europe/London")
    window = ProcessingWindow(
        start=datetime(2024, 10, 27, 1, 30, tzinfo=london, fold=0),
        end=datetime(2024, 10, 27, 1, 30, tzinfo=london, fold=1),
    )
    assert window.start == datetime(2024, 10, 27, 0, 30, tzinfo=timezone.utc)
    assert window.end == datetime(2024, 10, 27, 1, 30, tzinfo=timezone.utc)


def test_processing_window_rejects_reversed_fall_back_instants() -> None:
    from zoneinfo import ZoneInfo

    london = ZoneInfo("Europe/London")
    with pytest.raises(ValueError, match="after start"):
        ProcessingWindow(
            start=datetime(2024, 10, 27, 1, 30, tzinfo=london, fold=1),
            end=datetime(2024, 10, 27, 1, 30, tzinfo=london, fold=0),
        )


def test_processing_window_rejects_nonexistent_local_time() -> None:
    from zoneinfo import ZoneInfo

    london = ZoneInfo("Europe/London")
    with pytest.raises(ValueError, match="nonexistent local time"):
        ProcessingWindow(
            start=datetime(2024, 3, 31, 1, 30, tzinfo=london),
            end=datetime(2024, 3, 31, 3, 0, tzinfo=london),
        )


def test_retrieval_settings_require_three_directions() -> None:
    with pytest.raises(ValueError, match="at least 3"):
        WindRetrievalSettings(
            number_of_directions=2,
            averaging_minutes=30,
            consensus_range_mps=3,
            consensus_percentage=60,
            snr_threshold_db=0,
            minimum_radial_velocities=3,
            condition_number_threshold=10.0,
            r2_threshold=0.95,
        )


def test_windcube_level1_reader_settings_require_positive_values() -> None:
    with pytest.raises(ValueError, match="pulse_duration_s must be positive"):
        WindCubeLevel1ReaderSettings(
            pulse_duration_s=0.0,
            points_per_gate=10,
            pulses_per_direction=3000,
            pulse_repetition_frequency_hz=10000.0,
            fft_points=1024,
        )
