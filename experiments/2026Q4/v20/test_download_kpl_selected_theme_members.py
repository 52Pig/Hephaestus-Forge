import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import download_kpl_selected_theme_members as downloader


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.responses.pop(0)


def _page(rows, day="2025-01-02"):
    return FakeResponse({"errcode": "0", "Day": [day], "list": rows})


def test_select_daily_themes_keeps_one_best_theme_per_date(tmp_path):
    scores = tmp_path / "scores.csv"
    pd.DataFrame({
        "date": [20250102, 20250102, 20250103],
        "theme_code": ["801001", "801807", "801829"],
        "model_probability": [0.6, 0.9, 0.7],
        "horizon": [5, 5, 3],
    }).to_csv(scores, index=False)

    picks = downloader.select_daily_themes(scores, horizon=5)

    assert picks["date"].tolist() == ["20250102"]
    assert picks["theme_code"].tolist() == ["801807"]


def test_run_applies_optional_date_window_to_selected_themes(tmp_path, monkeypatch):
    scores = tmp_path / "scores.csv"
    pd.DataFrame({
        "date": [20250102, 20250103],
        "theme_code": ["801001", "801807"],
        "model_probability": [0.9, 0.8], "horizon": [5, 5],
    }).to_csv(scores, index=False)
    calls = []

    def fake_fetch(session, date, theme_code, **kwargs):
        calls.append(date)
        return [["000001", "A"]], 1

    monkeypatch.setattr(downloader, "fetch_theme_members", fake_fetch)
    monkeypatch.setattr(downloader.time, "sleep", lambda _: None)
    from types import SimpleNamespace
    args = SimpleNamespace(
        scores=scores, output=tmp_path / "date_window", horizon=5,
        start_date="20250103", end_date="20250103", page_size=30,
        max_pages=2, retries=1, delay_seconds=0, date_delay_seconds=0,
        progress_every=2,
    )

    result = downloader.run(args)

    assert calls == ["2025-01-03"]
    assert result["picked_dates"] == 1


def test_fetch_theme_members_pages_and_deduplicates_in_api_order(monkeypatch):
    monkeypatch.setattr(downloader.time, "sleep", lambda _: None)
    session = FakeSession([
        _page([["000001", "A"], ["000002", "B"]]),
        _page([["000002", "B"], ["000003", "C"]]),
        _page([]),
    ])

    members, calls = downloader.fetch_theme_members(
        session, "2025-01-02", "801807", page_size=2,
        retries=1, delay_seconds=0, max_pages=3)

    assert [row[0] for row in members] == ["000001", "000002", "000003"]
    assert calls == 3
    assert [call[1]["data"]["Index"] for call in session.calls] == [0, 2, 4]
    assert session.calls[0][1]["data"]["PlateID"] == "801807"


def test_fetch_theme_members_rejects_mismatched_date():
    session = FakeSession([_page([["000001", "A"]], "2025-01-03")])
    with pytest.raises(RuntimeError, match="date mismatch"):
        downloader.fetch_theme_members(
            session, "2025-01-02", "801807", retries=1,
            delay_seconds=0)


def test_run_resumes_existing_member_download(tmp_path, monkeypatch):
    scores = tmp_path / "scores.csv"
    pd.DataFrame({
        "date": [20250102, 20250103],
        "theme_code": ["801001", "801807"],
        "model_probability": [0.9, 0.8],
        "horizon": [5, 5],
    }).to_csv(scores, index=False)
    output = tmp_path / "member_data"
    day_dir = output / "days"
    day_dir.mkdir(parents=True)
    (day_dir / "20250102.json").write_text(
        json.dumps({"members": [["000001"]]}), encoding="utf-8")
    pd.DataFrame([{
        "date": "20250102", "theme_code": "801001", "status": "ok",
        "member_count": 1, "request_count": 1, "error": "",
    }]).to_csv(output / "manifest.csv", index=False)
    called = []

    def fake_fetch(session, date, theme_code, **kwargs):
        called.append((date, theme_code))
        return [["000002", "B"]], 1

    monkeypatch.setattr(downloader, "fetch_theme_members", fake_fetch)
    monkeypatch.setattr(downloader.time, "sleep", lambda _: None)
    from types import SimpleNamespace
    args = SimpleNamespace(
        scores=scores, output=output, horizon=5, page_size=30,
        max_pages=20, retries=2, delay_seconds=0, date_delay_seconds=0,
        progress_every=10,
    )

    result = downloader.run(args)

    assert called == [("2025-01-03", "801807")]
    assert result["downloaded_days"] == 2
