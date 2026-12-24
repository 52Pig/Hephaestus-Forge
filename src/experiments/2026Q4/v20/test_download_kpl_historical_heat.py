import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import download_kpl_historical_heat as downloader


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
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _payload(rows, day="2024-03-28"):
    return {"errcode": "0", "Day": [day], "list": rows}


def test_fetch_day_reads_all_pages_and_preserves_order(monkeypatch):
    monkeypatch.setattr(downloader.time, "sleep", lambda _: None)
    session = FakeSession([
        FakeResponse(_payload([["T1", "one"], ["T2", "two"]])),
        FakeResponse(_payload([["T3", "three"]])),
    ])

    rows, calls = downloader.fetch_day(
        session, "2024-03-28", page_size=2, retries=1,
        delay_seconds=0, max_pages=4)

    assert rows == [["T1", "one"], ["T2", "two"], ["T3", "three"]]
    assert calls == 2
    assert [call[1]["data"]["Index"] for call in session.calls] == [0, 2]


def test_fetch_day_retries_transient_failure_and_counts_each_attempt(monkeypatch):
    monkeypatch.setattr(downloader.time, "sleep", lambda _: None)
    session = FakeSession([
        requests_error(),
        FakeResponse(_payload([["T1", "one"]])),
    ])

    rows, calls = downloader.fetch_day(
        session, "2024-03-28", page_size=60, retries=2,
        delay_seconds=0, max_pages=2)

    assert rows == [["T1", "one"]]
    assert calls == 2


def requests_error():
    import requests
    return requests.ConnectionError("temporary")


def test_fetch_day_returns_empty_snapshot_for_empty_date():
    session = FakeSession([FakeResponse(_payload([]))])
    rows, calls = downloader.fetch_day(
        session, "2024-03-28", retries=1, delay_seconds=0)
    assert rows == []
    assert calls == 1


def test_fetch_day_rejects_mismatched_response_date():
    session = FakeSession([FakeResponse(_payload([["T1", "one"]], "2024-03-29"))])
    with pytest.raises(RuntimeError, match="date mismatch"):
        downloader.fetch_day(
            session, "2024-03-28", retries=1, delay_seconds=0)


def test_fetch_day_classifies_api_no_snapshot_without_retries():
    session = FakeSession([FakeResponse({
        "errcode": "1020", "errmsg": "invalid date", "list": [],
    })])
    with pytest.raises(downloader.NoDataDay) as error:
        downloader.fetch_day(
            session, "2024-04-04", retries=5, delay_seconds=0)
    assert error.value.calls == 1
    assert len(session.calls) == 1


def test_run_resumes_completed_days_and_reports_distinct_theme_codes(
        tmp_path, monkeypatch):
    calendar = tmp_path / "calendar.csv"
    pd.DataFrame({"date": ["2024-03-28", "2024-03-29"]}).to_csv(
        calendar, index=False)
    output = tmp_path / "historical_heat"
    day_dir = output / "days"
    day_dir.mkdir(parents=True)
    (day_dir / "20240328.json").write_text(json.dumps({
        "records": [["T1", "old"]],
    }), encoding="utf-8")
    pd.DataFrame([{
        "date": "20240328", "status": "ok", "record_count": 1,
        "request_count": 1, "error": "",
    }]).to_csv(output / "manifest.csv", index=False)

    fetched = []

    def fake_fetch(session, day, **kwargs):
        fetched.append(day)
        return [["T1", "new"], ["T2", "two"]], 1

    monkeypatch.setattr(downloader, "fetch_day", fake_fetch)
    monkeypatch.setattr(downloader.time, "sleep", lambda _: None)
    args = SimpleNamespace(
        output=output, calendar=calendar, start="2024-03-28", end="2024-03-29",
        page_size=60, retries=2, delay_seconds=0, max_pages=3,
        progress_every=10, date_delay_seconds=0, include_weekdays=False)

    result = downloader.run(args)

    assert fetched == ["2024-03-29"]
    assert result["downloaded_days"] == 2
    assert result["unique_theme_codes"] == 2
    assert result["theme_day_records"] == 3


def test_run_can_query_weekdays_missing_from_calendar(tmp_path, monkeypatch):
    calendar = tmp_path / "calendar.csv"
    pd.DataFrame({"date": ["2024-03-28"]}).to_csv(calendar, index=False)
    fetched = []

    def fake_fetch(session, day, **kwargs):
        fetched.append(day)
        return [], 1

    monkeypatch.setattr(downloader, "fetch_day", fake_fetch)
    monkeypatch.setattr(downloader.time, "sleep", lambda _: None)
    args = SimpleNamespace(
        output=tmp_path / "weekdays", calendar=calendar,
        start="2024-03-28", end="2024-04-01", page_size=60,
        retries=2, delay_seconds=0, max_pages=3,
        progress_every=10, date_delay_seconds=0, include_weekdays=True)

    result = downloader.run(args)

    assert fetched == ["2024-03-28", "2024-03-29", "2024-04-01"]
    assert result["calendar_days"] == 3
    assert result["no_data_days"] == 3
