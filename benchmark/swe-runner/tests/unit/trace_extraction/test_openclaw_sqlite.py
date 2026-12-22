# Copyright 2026 Alibaba Cloud
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for token accounting read from OpenClaw's SQLite transcript store.

The fixtures reproduce the schema observed in an OpenClaw 2026.8.2 run: per-turn
usage under ``transcript_events.event_json.message.usage``, and a session
aggregate under ``trajectory_runtime_events.event_json.data.usage`` where the sum
is spelled ``total`` rather than ``totalTokens``.
"""

import json
import logging
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from swe_runner.trace_extraction import openclaw_sqlite
from swe_runner.trace_extraction.openclaw_sqlite import (
    SqliteUsageError,
    build_usage_report,
    find_agent_stores,
    read_profiles_usage,
    read_store_usage,
)


def _turn_event(*, input_tokens: int, output_tokens: int, cache_read: int, cache_write: int = 0) -> str:
    return json.dumps(
        {
            "message": {
                "role": "assistant",
                "model": "qwen3-coder-plus",
                "usage": {
                    "input": input_tokens,
                    "output": output_tokens,
                    "cacheRead": cache_read,
                    "cacheWrite": cache_write,
                    "totalTokens": input_tokens + output_tokens + cache_read + cache_write,
                },
            }
        }
    )


def _write_store(
    store_path: Path,
    *,
    turns: list[dict[str, int]],
    aggregate: dict[str, int] | None,
    session_id: str = "session-1",
) -> Path:
    store_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(store_path)
    with connection:
        connection.execute(
            "CREATE TABLE transcript_events (session_id TEXT, seq INTEGER, event_json TEXT, created_at TEXT)"
        )
        connection.execute("CREATE TABLE trajectory_runtime_events (event_json TEXT)")
        for seq, turn in enumerate(turns, start=1):
            connection.execute(
                "INSERT INTO transcript_events VALUES (?, ?, ?, ?)",
                (
                    session_id,
                    seq,
                    _turn_event(
                        input_tokens=turn["input"],
                        output_tokens=turn["output"],
                        cache_read=turn["cacheRead"],
                        cache_write=turn.get("cacheWrite", 0),
                    ),
                    "2026-07-28T00:00:00Z",
                ),
            )
        # A user message carries no usage record and must not count as a request.
        connection.execute(
            "INSERT INTO transcript_events VALUES (?, ?, ?, ?)",
            (session_id, 0, json.dumps({"message": {"role": "user", "content": "fix it"}}), "2026-07-28T00:00:00Z"),
        )
        if aggregate is not None:
            connection.execute(
                "INSERT INTO trajectory_runtime_events VALUES (?)",
                (json.dumps({"type": "model.completed", "data": {"usage": aggregate}}),),
            )
    connection.close()
    return store_path


def _profile_store(profiles_root: Path, instance_id: str) -> Path:
    return profiles_root / instance_id / "agents" / instance_id / "agent" / "openclaw-agent.sqlite"


def test_read_store_usage_sums_turns_and_defines_prompt_tokens_as_input_plus_cache_read(tmp_path: Path) -> None:
    store = _write_store(
        tmp_path / "openclaw-agent.sqlite",
        turns=[
            {"input": 100, "output": 10, "cacheRead": 1000, "cacheWrite": 5},
            {"input": 200, "output": 20, "cacheRead": 3000},
        ],
        aggregate={"input": 300, "output": 30, "cacheRead": 4000, "total": 4330},
    )

    usage = read_store_usage(store)

    assert usage.requests == 2
    assert usage.input_tokens == 300
    assert usage.output_tokens == 30
    assert usage.cache_read_tokens == 4000
    assert usage.cache_write_tokens == 5
    assert usage.prompt_tokens == 4300
    assert usage.session_id == "session-1"
    assert usage.aggregate_agrees is True


@pytest.mark.parametrize("missing_table", [False, True])
def test_read_store_usage_closes_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing_table: bool
) -> None:
    store = _write_store(
        tmp_path / "store.sqlite",
        turns=[{"input": 11, "output": 2, "cacheRead": 3}],
        aggregate=None,
    )
    # Keep a reference so garbage collection cannot hide a leaked handle.
    with closing(sqlite3.connect(store)) as connection:
        if missing_table:
            connection.execute("DROP TABLE trajectory_runtime_events")
        monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: connection)
        if missing_table:
            with pytest.raises(SqliteUsageError, match="cannot read OpenClaw agent store"):
                read_store_usage(store)
        else:
            assert read_store_usage(store).prompt_tokens == 14

        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")


@pytest.mark.parametrize(("before", "after", "agrees"), [(11, 23, True), (23, 11, False)])
def test_read_store_usage_compares_one_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, before: int, after: int, agrees: bool
) -> None:
    """A commit between queries must neither invent nor hide a disagreement."""
    store = _write_store(
        tmp_path / "store.sqlite",
        turns=[{"input": 11, "output": 2, "cacheRead": 3}],
        aggregate={"input": before, "output": 2, "cacheRead": 3, "total": before + 5},
    )
    read_turns = openclaw_sqlite._read_turns
    with closing(sqlite3.connect(store)) as writer, monkeypatch.context() as patch:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"

        def commit_after_turns(
            connection: sqlite3.Connection, store_path: Path
        ) -> tuple[str, list[openclaw_sqlite.TurnUsage]]:
            result = read_turns(connection, store_path)
            turn = _turn_event(input_tokens=23, output_tokens=2, cache_read=3)
            aggregate = {"input": after, "output": 2, "cacheRead": 3, "total": after + 5}
            event = json.dumps({"type": "model.completed", "data": {"usage": aggregate}})
            with writer:
                writer.execute("UPDATE transcript_events SET event_json = ? WHERE seq = 1", (turn,))
                writer.execute("UPDATE trajectory_runtime_events SET event_json = ?", (event,))
            return result

        patch.setattr(openclaw_sqlite, "_read_turns", commit_after_turns)
        usage = read_store_usage(store)

    assert usage.input_tokens == 11
    assert usage.aggregate_agrees is agrees
    assert usage.reported is not None and usage.reported["input"] == before
    latest = read_store_usage(store)
    assert latest.input_tokens == 23
    assert latest.aggregate_agrees is agrees
    assert latest.reported is not None and latest.reported["input"] == after


def test_read_store_usage_flags_a_disagreeing_aggregate_loudly(tmp_path: Path, caplog) -> None:
    """A schema drift must surface as a disagreement, not as a plausible total."""
    store = _write_store(
        tmp_path / "openclaw-agent.sqlite",
        turns=[{"input": 100, "output": 10, "cacheRead": 1000}],
        aggregate={"input": 999, "output": 10, "cacheRead": 1000, "total": 2009},
    )

    with caplog.at_level(logging.ERROR):
        usage = read_store_usage(store)

    assert usage.aggregate_agrees is False
    assert usage.input_tokens == 100, "the per-turn reading stays reportable despite the mismatch"
    assert "OPENCLAW_SQLITE_USAGE_MISMATCH" in caplog.text


def test_read_store_usage_reports_a_missing_aggregate_as_uncorroborated_not_wrong(tmp_path: Path) -> None:
    """An aborted run has no aggregate event; that is absent corroboration."""
    store = _write_store(
        tmp_path / "openclaw-agent.sqlite",
        turns=[{"input": 100, "output": 10, "cacheRead": 1000}],
        aggregate=None,
    )

    usage = read_store_usage(store)

    assert usage.reported is None
    assert usage.aggregate_agrees is None
    assert usage.prompt_tokens == 1100


def test_read_store_usage_rejects_a_file_without_a_transcript_table(tmp_path: Path) -> None:
    store = tmp_path / "not-openclaw.sqlite"
    connection = sqlite3.connect(store)
    with connection:
        connection.execute("CREATE TABLE unrelated (x INTEGER)")
    connection.close()

    with pytest.raises(SqliteUsageError, match="cannot read OpenClaw agent store"):
        read_store_usage(store)


def test_find_agent_stores_matches_the_observed_profile_layout(tmp_path: Path) -> None:
    store = _write_store(
        _profile_store(tmp_path, "astropy__astropy-12907"),
        turns=[{"input": 1, "output": 1, "cacheRead": 1}],
        aggregate=None,
    )

    assert find_agent_stores(tmp_path / "astropy__astropy-12907") == [store]


def test_read_profiles_usage_keys_instances_by_profile_directory_name(tmp_path: Path) -> None:
    _write_store(
        _profile_store(tmp_path, "instance-a"),
        turns=[{"input": 10, "output": 1, "cacheRead": 100}],
        aggregate={"input": 10, "output": 1, "cacheRead": 100, "total": 111},
    )
    _write_store(
        _profile_store(tmp_path, "instance-b"),
        turns=[{"input": 20, "output": 2, "cacheRead": 200}],
        aggregate={"input": 20, "output": 2, "cacheRead": 200, "total": 222},
    )

    usages = read_profiles_usage(tmp_path)

    assert sorted(usages) == ["instance-a", "instance-b"]
    assert usages["instance-b"].prompt_tokens == 220


def test_read_profiles_usage_fails_when_the_profiles_root_is_absent(tmp_path: Path) -> None:
    with pytest.raises(SqliteUsageError, match="profiles root not found"):
        read_profiles_usage(tmp_path / "never-ran")


def test_read_profiles_usage_fails_on_a_profile_holding_no_store(tmp_path: Path) -> None:
    """An empty profile means unreadable, not zero tokens spent."""
    (tmp_path / "instance-a" / "state").mkdir(parents=True)

    with pytest.raises(SqliteUsageError, match="no agent SQLite store"):
        read_profiles_usage(tmp_path)


def test_read_profiles_usage_fails_when_a_profile_holds_several_stores(tmp_path: Path) -> None:
    """Two agents in one profile make per-instance attribution ambiguous."""
    profile = tmp_path / "instance-a"
    for agent_id in ("agent-1", "agent-2"):
        _write_store(
            profile / "agents" / agent_id / "agent" / "openclaw-agent.sqlite",
            turns=[{"input": 1, "output": 1, "cacheRead": 1}],
            aggregate=None,
        )

    with pytest.raises(SqliteUsageError, match="holds 2 agent stores"):
        read_profiles_usage(tmp_path)


@pytest.mark.parametrize("requested", ["run%20A", "run#A"])
def test_build_usage_report_reads_the_literal_profile_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, requested: str
) -> None:
    monkeypatch.chdir(tmp_path)
    for root, input_tokens in [(Path(requested), 100), (Path("run A"), 9000)]:
        usage = {"input": input_tokens, "output": 1, "cacheRead": 0}
        _write_store(
            _profile_store(root, "case"),
            session_id=root.name,
            turns=[usage],
            aggregate=usage,
        )

    report = build_usage_report(arm="a", profiles_root=Path(requested))
    assert report["instances"]["case"]["session_id"] == requested
    assert report["totals"]["input_tokens"] == 100
    assert report["instances"]["case"]["aggregate_agrees"] is True


def test_build_usage_report_ships_the_metric_definition_with_the_totals(tmp_path: Path) -> None:
    """Prompt volume alone supports opposite readings; requests must ride along."""
    _write_store(
        _profile_store(tmp_path, "instance-a"),
        turns=[
            {"input": 100, "output": 10, "cacheRead": 1000},
            {"input": 100, "output": 10, "cacheRead": 2000},
        ],
        aggregate={"input": 200, "output": 20, "cacheRead": 3000, "total": 3220},
    )

    report = build_usage_report(arm="c-headroom", profiles_root=tmp_path)

    assert report["arm"] == "c-headroom"
    assert report["totals"]["requests"] == 2
    assert report["totals"]["prompt_tokens"] == 3200
    assert report["totals"]["instances"] == 1
    assert report["totals"]["instances_with_disagreeing_aggregate"] == []
    assert report["totals"]["instances_without_aggregate"] == []
    assert "requests" in report["metric_definition"]["note"]
    assert report["instances"]["instance-a"]["turns"][1]["prompt_tokens"] == 2100


def test_build_usage_report_names_the_instances_whose_readings_did_not_corroborate(tmp_path: Path) -> None:
    _write_store(
        _profile_store(tmp_path, "instance-mismatch"),
        turns=[{"input": 100, "output": 10, "cacheRead": 1000}],
        aggregate={"input": 7, "output": 10, "cacheRead": 1000, "total": 1117},
    )
    _write_store(
        _profile_store(tmp_path, "instance-no-aggregate"),
        turns=[{"input": 100, "output": 10, "cacheRead": 1000}],
        aggregate=None,
    )

    report = build_usage_report(arm="c-headroom", profiles_root=tmp_path)

    assert report["totals"]["instances_with_disagreeing_aggregate"] == ["instance-mismatch"]
    assert report["totals"]["instances_without_aggregate"] == ["instance-no-aggregate"]


@pytest.mark.parametrize("field", ["input", "cacheRead", "output"])
@pytest.mark.parametrize("value", [None, "missing", "10", -1, True])
@pytest.mark.parametrize("table", ["transcript_events", "trajectory_runtime_events"])
def test_required_billing_fields_never_become_fabricated_zeroes(
    tmp_path: Path,
    field: str,
    value: object,
    table: str,
) -> None:
    store = _write_store(
        tmp_path / "agent.sqlite",
        turns=[{"input": 1, "output": 1, "cacheRead": 1}],
        aggregate={"input": 1, "output": 1, "cacheRead": 1},
    )
    with sqlite3.connect(store) as connection:
        event = json.loads(
            connection.execute(f"SELECT event_json FROM {table} WHERE event_json LIKE '%usage%'").fetchone()[0]
        )
        usage = event["message"]["usage"] if table == "transcript_events" else event["data"]["usage"]
        if value == "missing":
            usage.pop(field)
        else:
            usage[field] = value
        connection.execute(f"UPDATE {table} SET event_json = ? WHERE event_json LIKE '%usage%'", (json.dumps(event),))
    with pytest.raises(SqliteUsageError, match="billing field"):
        read_store_usage(store)


@pytest.mark.parametrize(("role", "session"), [("user", "session-1"), ("toolResult", "other")])
def test_non_assistant_usage_is_not_a_billed_turn(tmp_path: Path, role: str, session: str) -> None:
    store = _write_store(
        tmp_path / "openclaw-agent.sqlite",
        turns=[{"input": 10, "output": 2, "cacheRead": 3}],
        aggregate={"input": 10, "output": 2, "cacheRead": 3, "total": 15},
    )
    message = {"role": role, "usage": {"input": 90, "output": 8, "cacheRead": 7}}
    with sqlite3.connect(store) as connection:
        connection.execute(
            "INSERT INTO transcript_events VALUES (?, ?, ?, ?)",
            (session, 2, json.dumps({"message": message}), "2026-07-28T00:00:02Z"),
        )

    usage = read_store_usage(store)
    assert usage.requests == 1
    assert usage.prompt_tokens == 13
    assert usage.aggregate_agrees is True


def _write_store_with_session_column(
    store_path: Path,
    *,
    turns: list[dict[str, int]],
    aggregates: list[tuple[object, dict[str, object]]],
    session_id: str = "session-1",
    session_col_name: str = "session_id",
) -> Path:
    store_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(store_path)) as connection, connection:
        connection.execute(
            "CREATE TABLE transcript_events (session_id TEXT, seq INTEGER, event_json TEXT, created_at TEXT)"
        )
        connection.execute(f'CREATE TABLE trajectory_runtime_events ("{session_col_name}" TEXT, event_json TEXT)')
        for seq, turn in enumerate(turns, start=1):
            connection.execute(
                "INSERT INTO transcript_events VALUES (?, ?, ?, ?)",
                (
                    session_id,
                    seq,
                    _turn_event(
                        input_tokens=turn["input"],
                        output_tokens=turn["output"],
                        cache_read=turn["cacheRead"],
                        cache_write=turn.get("cacheWrite", 0),
                    ),
                    "2026-07-28T00:00:00Z",
                ),
            )
        for row_session_id, event in aggregates:
            connection.execute(
                "INSERT INTO trajectory_runtime_events VALUES (?, ?)",
                (row_session_id, json.dumps(event)),
            )
    return store_path


def _agg_event(
    usage: Mapping[str, object], *, event_type: str = "model.completed", **extra: object
) -> dict[str, object]:
    event: dict[str, object] = {"type": event_type, "data": {"usage": dict(usage)}}
    event.update(extra)
    return event


@pytest.mark.parametrize("location", ["column", "top_snake", "top_camel", "data_snake", "data_camel"])
def test_read_store_usage_ignores_foreign_session_mismatch_aggregate(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, location: str
) -> None:
    """A foreign session's aggregate must not trigger OPENCLAW_SQLITE_USAGE_MISMATCH."""
    matching = {"input": 100, "output": 10, "cacheRead": 1000, "total": 1110}
    foreign_usage = {"input": 999, "output": 99, "cacheRead": 9999, "total": 11097}

    if location == "column":
        store = _write_store_with_session_column(
            tmp_path / "openclaw-agent.sqlite",
            turns=[{"input": 100, "output": 10, "cacheRead": 1000}],
            aggregates=[
                ("other-session", _agg_event(foreign_usage)),
                ("session-1", _agg_event(matching)),
            ],
            session_col_name="Session_ID",
        )
    else:
        foreign_event: dict[str, object]
        matching_event: dict[str, object]
        if location == "top_snake":
            foreign_event = _agg_event(foreign_usage, session_id="other-session")
            matching_event = _agg_event(matching, session_id="session-1")
        elif location == "top_camel":
            foreign_event = _agg_event(foreign_usage, sessionId="other-session")
            matching_event = _agg_event(matching, sessionId="session-1")
        elif location == "data_snake":
            foreign_event = {"type": "model.completed", "data": {"session_id": "other-session", "usage": foreign_usage}}
            matching_event = {"type": "model.completed", "data": {"session_id": "session-1", "usage": matching}}
        else:
            foreign_event = {"type": "trace.artifacts", "data": {"sessionId": "other-session", "usage": foreign_usage}}
            matching_event = {"type": "trace.artifacts", "data": {"sessionId": "session-1", "usage": matching}}

        store = _write_store(
            tmp_path / "openclaw-agent.sqlite",
            turns=[{"input": 100, "output": 10, "cacheRead": 1000}],
            aggregate=None,
        )
        with closing(sqlite3.connect(store)) as connection, connection:
            connection.execute("INSERT INTO trajectory_runtime_events VALUES (?)", (json.dumps(foreign_event),))
            connection.execute("INSERT INTO trajectory_runtime_events VALUES (?)", (json.dumps(matching_event),))

    with caplog.at_level(logging.ERROR):
        usage = read_store_usage(store)

    assert usage.aggregate_agrees is True
    assert usage.reported == matching
    assert "OPENCLAW_SQLITE_USAGE_MISMATCH" not in caplog.text


def test_read_store_usage_ignores_foreign_session_false_corroboration(tmp_path: Path) -> None:
    """Matching totals from another session must not corroborate an aborted session."""
    matching = {"input": 100, "output": 10, "cacheRead": 1000, "total": 1110}
    store = _write_store_with_session_column(
        tmp_path / "openclaw-agent.sqlite",
        turns=[{"input": 100, "output": 10, "cacheRead": 1000}],
        aggregates=[("probe-session", _agg_event(matching))],
    )

    usage = read_store_usage(store)

    assert usage.reported is None
    assert usage.aggregate_agrees is None


def test_read_store_usage_skips_malformed_foreign_aggregate_but_validates_target(tmp_path: Path) -> None:
    """An incomplete foreign aggregate must not crash the billed session report."""
    matching = {"input": 100, "output": 10, "cacheRead": 1000, "total": 1110}
    _write_store_with_session_column(
        _profile_store(tmp_path, "instance-a"),
        turns=[{"input": 100, "output": 10, "cacheRead": 1000}],
        aggregates=[
            ("other-session", _agg_event({"input": 50, "output": 5})),
            ("session-1", _agg_event(matching)),
        ],
    )

    report = build_usage_report(arm="local", profiles_root=tmp_path)
    instances = report["instances"]
    assert isinstance(instances, dict)
    assert instances["instance-a"]["aggregate_agrees"] is True

    bad_target = _write_store_with_session_column(
        tmp_path / "bad-target.sqlite",
        turns=[{"input": 100, "output": 10, "cacheRead": 1000}],
        aggregates=[("session-1", _agg_event({"input": 100, "output": 10}))],
    )
    with pytest.raises(SqliteUsageError, match="billing field: cacheRead"):
        read_store_usage(bad_target)


def test_read_store_usage_zero_turns_ignores_attributed_foreign_aggregate(tmp_path: Path) -> None:
    """Zero billed turns with only a foreign session aggregate is uncorroborated, not a mismatch."""
    foreign_store = _write_store_with_session_column(
        tmp_path / "foreign.sqlite",
        turns=[],
        aggregates=[
            ("other-session", _agg_event({"input": 50, "output": 5, "cacheRead": 100, "total": 155})),
            (None, _agg_event({"input": 50, "output": 5, "cacheRead": 100}, sessionId="other-json")),
        ],
    )
    usage = read_store_usage(foreign_store)
    assert usage.session_id == ""
    assert usage.requests == 0
    assert usage.reported is None
    assert usage.aggregate_agrees is None

    legacy_store = _write_store(
        tmp_path / "legacy.sqlite",
        turns=[],
        aggregate={"input": 50, "output": 5, "cacheRead": 100, "total": 155},
    )
    legacy_usage = read_store_usage(legacy_store)
    assert legacy_usage.session_id == ""
    assert legacy_usage.reported is not None
    assert legacy_usage.aggregate_agrees is False


@pytest.mark.parametrize(
    ("row_session_id", "event_extra", "data_extra", "expected_agrees"),
    [
        ("session-1", {"session_id": "other-session"}, {}, None),
        ("session-1", {}, {"sessionId": "other-session"}, None),
        ("session-1", {"session_id": "session-1", "sessionId": "other-session"}, {}, None),
        (None, {"session_id": 123}, {}, None),
        (None, {"session_id": None}, {"sessionId": "session-1"}, True),
        (None, {"session_id": None}, {"sessionId": "other-session"}, None),
        ("", {}, {}, True),
        ("   ", {}, {}, True),
        (None, {}, {}, True),
    ],
)
def test_read_store_usage_handles_conflicting_and_unattributed_aggregate_ids(
    tmp_path: Path,
    row_session_id: object,
    event_extra: dict[str, object],
    data_extra: dict[str, object],
    expected_agrees: bool | None,
) -> None:
    matching = {"input": 10, "output": 1, "cacheRead": 20, "total": 31}
    event: dict[str, object] = {"type": "model.completed", "data": {"usage": matching, **data_extra}, **event_extra}
    store = _write_store_with_session_column(
        tmp_path / "agent.sqlite",
        turns=[{"input": 10, "output": 1, "cacheRead": 20}],
        aggregates=[(row_session_id, event)],
    )

    usage = read_store_usage(store)
    assert usage.aggregate_agrees is expected_agrees


def test_read_store_usage_matches_padded_session_id_consistently(tmp_path: Path) -> None:
    matching = {"input": 10, "output": 1, "cacheRead": 20, "total": 31}
    mismatching = {"input": 999, "output": 1, "cacheRead": 20, "total": 1020}
    ok_store = _write_store_with_session_column(
        tmp_path / "padded_ok.sqlite",
        turns=[{"input": 10, "output": 1, "cacheRead": 20}],
        session_id=" session-1 ",
        aggregates=[(" session-1 ", {"type": "model.completed", "data": {"usage": matching}})],
    )
    bad_store = _write_store_with_session_column(
        tmp_path / "padded_bad.sqlite",
        turns=[{"input": 10, "output": 1, "cacheRead": 20}],
        session_id=" session-1 ",
        aggregates=[(" session-1 ", {"type": "model.completed", "data": {"usage": mismatching}})],
    )

    ok_usage = read_store_usage(ok_store)
    assert ok_usage.session_id == " session-1 "
    assert ok_usage.aggregate_agrees is True

    bad_usage = read_store_usage(bad_store)
    assert bad_usage.session_id == " session-1 "
    assert bad_usage.aggregate_agrees is False


def test_read_store_usage_skips_deeply_nested_json_recursion_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel = '"__trigger_recursion__"'
    store = _write_store(
        tmp_path / "deep.sqlite",
        turns=[{"input": 10, "output": 1, "cacheRead": 20}],
        aggregate={"input": 10, "output": 1, "cacheRead": 20, "total": 31},
    )
    with closing(sqlite3.connect(store)) as connection, connection:
        connection.execute(
            "INSERT INTO transcript_events VALUES (?, ?, ?, ?)",
            ("session-1", 2, sentinel, "2026-07-28T00:00:01Z"),
        )
        connection.execute(
            "INSERT INTO trajectory_runtime_events VALUES (?)",
            (sentinel,),
        )

    real_loads = json.loads

    def flaky_loads(payload: str, *args: object, **kwargs: object) -> object:
        if payload == sentinel:
            raise RecursionError("maximum recursion depth exceeded")
        return real_loads(payload, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(json, "loads", flaky_loads)

    usage = read_store_usage(store)
    assert usage.requests == 1
    assert usage.prompt_tokens == 30
    assert usage.aggregate_agrees is True


def test_read_store_usage_orders_tied_and_null_seq_by_rowid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = tmp_path / "tied-seq.sqlite"
    with closing(sqlite3.connect(store)) as connection, connection:
        connection.execute(
            "CREATE TABLE transcript_events (session_id TEXT, seq INTEGER, event_json TEXT, created_at TEXT)"
        )
        connection.execute("CREATE TABLE trajectory_runtime_events (event_json TEXT)")
        rows: list[tuple[str, int | None, int]] = [
            ("session-1", None, 1),
            ("session-1", None, 2),
            ("session-1", 5, 3),
            ("session-1", 5, 4),
            ("session-1", 5, 5),
        ]
        for session_id, seq, input_tokens in rows:
            connection.execute(
                "INSERT INTO transcript_events VALUES (?, ?, ?, ?)",
                (
                    session_id,
                    seq,
                    _turn_event(input_tokens=input_tokens, output_tokens=0, cache_read=0),
                    "2026-07-28T00:00:00Z",
                ),
            )

    real_connect = sqlite3.connect
    executed_queries: list[str] = []

    class _RecordingConnection:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def execute(self, sql: str, parameters: Any = ()) -> sqlite3.Cursor:
            executed_queries.append(sql)
            return self._inner.execute(sql, parameters)

        def __enter__(self) -> "_RecordingConnection":
            self._inner.__enter__()
            return self

        def __exit__(self, *args: Any) -> object:
            return self._inner.__exit__(*args)

        def close(self) -> None:
            self._inner.close()

        @property
        def in_transaction(self) -> bool:
            return self._inner.in_transaction

    def recording_connect(*args: Any, **kwargs: Any) -> _RecordingConnection:
        return _RecordingConnection(real_connect(*args, **kwargs))

    monkeypatch.setattr(sqlite3, "connect", recording_connect)

    usage = read_store_usage(store)
    assert [turn.input_tokens for turn in usage.turns] == [1, 2, 3, 4, 5]
    assert any("ORDER BY seq, rowid" in query for query in executed_queries)
