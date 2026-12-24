import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_kpl_selected_theme_stocks import (
    filter_picks_by_signal_dates,
    first_calendar_signal_index,
    is_rebalance_session,
    select_rebalance_signal_indices,
)


def test_rebalance_uses_calendar_index_when_signals_are_filtered():
    first = 0
    # Selected signals occur at calendar sessions 0, 10, and 18. Only the
    # first is on a 9-session cadence; ordinal positions would incorrectly
    # mark the third signal as a rebalance.
    assert is_rebalance_session(0, first, 9)
    assert not is_rebalance_session(10, first, 9)
    assert is_rebalance_session(18, first, 9)


def test_filtered_signals_keep_anchor_from_unfiltered_schedule():
    calendar_index = {"20250101": 0, "20250102": 1, "20250103": 2,
                      "20250104": 3, "20250105": 4, "20250106": 5,
                      "20250107": 6, "20250108": 7, "20250109": 8,
                      "20250110": 9, "20250111": 10}
    requested_dates = ["20250101", "20250111"]
    selected_dates = ["20250111"]
    anchor = first_calendar_signal_index(requested_dates, calendar_index)
    selected_anchor = first_calendar_signal_index(selected_dates, calendar_index)
    assert anchor == 0
    assert selected_anchor == 10
    assert not is_rebalance_session(10, anchor, 9)


def test_signal_date_filter_reads_explicit_selected_column(tmp_path):
    import pandas as pd

    picks = pd.DataFrame({"date": ["20250101", "20250102", "20250103"]})
    gate = tmp_path / "gate.csv"
    pd.DataFrame({
        "date": picks.date,
        "selected": [False, True, "true"],
    }).to_csv(gate, index=False)
    filtered, selected_days = filter_picks_by_signal_dates(picks, gate)
    assert filtered.date.tolist() == ["20250102", "20250103"]
    assert selected_days == 2


def test_rebalance_rejects_even_cadence():
    try:
        is_rebalance_session(0, 0, 2)
    except ValueError as error:
        assert "odd" in str(error)
    else:
        raise AssertionError("even cadence must be rejected")


def test_next_eligible_schedule_waits_for_full_odd_cadence():
    selected = select_rebalance_signal_indices(
        [4, 8, 12, 13, 21, 22], cadence=9,
        mode="next_eligible_after_cadence", first_signal_idx=0)
    assert selected == {4, 13, 22}


def test_fixed_calendar_schedule_remains_anchored_to_first_raw_signal():
    selected = select_rebalance_signal_indices(
        [0, 10, 18, 27], cadence=9,
        mode="fixed_calendar", first_signal_idx=0)
    assert selected == {0, 18, 27}
