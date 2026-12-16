"""Tests for the Scribe history source (observers/scribe_backfill.py).

Pure row → StateEvent conversion and restart windows are tested
directly; the full backfill runs against a real hass with fake
``scribe.query`` / ``scribe.flush`` services and a patched recorder.
"""
from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import patch

import pytest
from homeassistant.core import HomeAssistant, ServiceCall, SupportsResponse
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.ha_insights.config_flow import (
    CONF_HISTORY_SOURCE,
    CONF_LLM_MODE,
    CONF_LOOKBACK_DAYS,
    DEFAULT_HISTORY_SOURCE,
    HISTORY_SOURCE_SCRIBE,
    LlmMode,
    get_history_source,
)
from custom_components.ha_insights.const import DOMAIN
from custom_components.ha_insights.observers import scribe_backfill
from custom_components.ha_insights.observers.scribe_backfill import (
    BOOT_LEAD_WITHOUT_STOP,
    BOOTSTRAP_TAIL,
    backfill_from_scribe,
    events_from_rows,
    restart_windows_from_events,
)
from custom_components.ha_insights.observers.state_event_buffer import (
    StateEvent,
    StateEventBuffer,
)

T0 = datetime(2026, 12, 10, 8, 0, tzinfo=UTC)


def _row(minutes: float, state: Any = None, value: Any = None, **extra: Any) -> dict:
    return {"time": T0 + timedelta(minutes=minutes), "state": state, "value": value, **extra}


# ------------------------------------------------------------ row conversion


def test_rows_become_live_shaped_events() -> None:
    rows = [
        _row(0, "off", context_id="c0"),
        _row(5, "on", context_id="c1", context_user_id="u1"),
        _row(6, "on", context_id="c2"),  # attribute-only update
        _row(9, "off", context_id="c3", context_parent_id="p3"),
    ]
    events = events_from_rows("light.kitchen", rows, area_id="kitchen", boot_windows=[])

    assert [(e.old_state, e.new_state) for e in events] == [
        (None, "off"),
        ("off", "on"),
        ("on", "on"),
        ("on", "off"),
    ]
    # Attribute-only row keeps the last_changed of the change before it,
    # as HA (and so live capture) stamps it.
    assert [e.timestamp for e in events] == [
        T0,
        T0 + timedelta(minutes=5),
        T0 + timedelta(minutes=5),
        T0 + timedelta(minutes=9),
    ]
    assert events[1].context_user_id == "u1"
    assert events[3].context_parent_id == "p3"
    assert {e.source for e in events} == {"scribe"}
    assert {e.area_id for e in events} == {"kitchen"}
    assert not any(e.from_bootstrap for e in events)


def test_numeric_states_come_from_value_column() -> None:
    rows = [_row(0, None, 21.0), _row(1, None, 21.5), _row(2, "unavailable")]
    events = events_from_rows("input_number.target", rows, area_id=None, boot_windows=[])
    assert [e.new_state for e in events] == ["21.0", "21.5", "unavailable"]
    assert events[1].old_state == "21.0"


def test_event_type_only_for_event_domain() -> None:
    press = [_row(0, "2026-12-10T08:00:00.000+00:00", event_type="single_press")]
    pressed = events_from_rows("event.button", press, area_id=None, boot_windows=[])
    assert pressed[0].event_type == "single_press"
    light = [_row(0, "on", event_type="single_press")]
    assert events_from_rows("light.x", light, area_id=None, boot_windows=[])[0].event_type is None


def test_missing_context_is_none() -> None:
    events = events_from_rows("light.x", [_row(0, "on")], area_id=None, boot_windows=[])
    assert events[0].context_id is None
    assert events[0].context_user_id is None
    assert events[0].context_parent_id is None


def test_first_row_in_restart_window_is_boot_write() -> None:
    window = (T0 + timedelta(minutes=10), T0 + timedelta(minutes=12))
    rows = [
        _row(0, "on"),
        _row(11, "on"),  # boot write, same value as before the restart
        _row(11.5, "on"),  # attribute-only, still inside the window
        _row(20, "off"),
    ]
    events = events_from_rows("light.x", rows, area_id=None, boot_windows=[window])

    boot = events[1]
    assert boot.from_bootstrap is True
    assert boot.old_state is None
    # HA resets last_changed at a restart even when the value is unchanged.
    assert boot.timestamp == T0 + timedelta(minutes=11)
    # Later rows in the window are ordinary, as they are live.
    assert events[2].from_bootstrap is False
    assert events[2].timestamp == T0 + timedelta(minutes=11)
    assert events[3].old_state == "on"
    assert not events[0].from_bootstrap and not events[3].from_bootstrap


# ------------------------------------------------------------ restart windows


def test_restart_window_from_stop_to_started() -> None:
    stop, start, started = T0, T0 + timedelta(minutes=1), T0 + timedelta(minutes=3)
    windows = restart_windows_from_events(
        [
            (started, "homeassistant_started"),
            (stop, "homeassistant_stop"),
            (start, "homeassistant_start"),
        ],
        end=T0 + timedelta(days=1),
    )
    assert windows == [(stop, started + BOOTSTRAP_TAIL)]


def test_restart_window_after_crash_has_no_stop() -> None:
    start, started = T0, T0 + timedelta(minutes=2)
    windows = restart_windows_from_events(
        [(start, "homeassistant_start"), (started, "homeassistant_started")],
        end=T0 + timedelta(days=1),
    )
    assert windows == [(start - BOOT_LEAD_WITHOUT_STOP, started + BOOTSTRAP_TAIL)]


def test_restart_in_progress_runs_to_end() -> None:
    end = T0 + timedelta(minutes=5)
    windows = restart_windows_from_events([(T0, "homeassistant_stop")], end=end)
    assert windows == [(T0, end)]


# ------------------------------------------------------------ full backfill


class FakeScribe:
    """scribe.query / scribe.flush backed by in-memory rows."""

    def __init__(
        self,
        states: dict[str, list[dict]],
        *,
        context_columns: tuple[str, ...] = ("context_id", "context_user_id", "context_parent_id"),
        restart_events: list[dict] | None = None,
        fail_states: bool = False,
    ) -> None:
        self.states = states
        self.context_columns = context_columns
        self.restart_events = restart_events or []
        self.fail_states = fail_states
        self.sql: list[str] = []
        self.flushed = 0

    def register(self, hass: HomeAssistant) -> None:
        async def _query(call: ServiceCall) -> dict:
            sql = call.data["sql"]
            self.sql.append(sql)
            if "information_schema.columns" in sql:
                return {"result": [{"column_name": c} for c in self.context_columns]}
            if "FROM events" in sql:
                return {"result": self.restart_events}
            if self.fail_states:
                raise RuntimeError("database is down")
            return {"result": self._page(sql)}

        async def _flush(call: ServiceCall) -> None:
            self.flushed += 1

        hass.services.async_register(
            "scribe", "query", _query, supports_response=SupportsResponse.ONLY
        )
        hass.services.async_register("scribe", "flush", _flush)

    def _page(self, sql: str) -> list[dict]:
        ids = re.search(r"entity_id IN \(([^)]*)\)", sql).group(1)
        wanted = {s.strip().strip("'") for s in ids.split(",")}
        lo, hi = (datetime.fromisoformat(t) for t in re.findall(r"s\.time [<>]=? '([^']+)'", sql))
        rows = sorted(
            (
                {"entity_id": eid, **r}
                for eid, rs in self.states.items()
                if eid in wanted
                for r in rs
                if lo <= r["time"] < hi
            ),
            key=lambda r: (r["entity_id"], r["time"]),
        )
        after = re.search(r"> \('([^']+)', '([^']+)'::timestamptz\)", sql)
        if after:
            key = (after.group(1), datetime.fromisoformat(after.group(2)))
            rows = [r for r in rows if (r["entity_id"], r["time"]) > key]
        limit = int(re.search(r"LIMIT (\d+)", sql).group(1))
        return rows[:limit]


def _recorder_events(events: list[StateEvent]):
    """Patch target for the recorder backfill: adds these events."""

    async def _fake(hass, buffer_, *, lookback_days, allowed_domains=None):
        for ev in events:
            buffer_.add(ev)
        return {"events_added": len(events), "entities_seen": 0, "events_skipped": 0,
                "duration_seconds": 0.0, "lookback_days": lookback_days,
                "started_at": ""}

    return _fake


def _rec(entity_id: str, when: datetime, state: str) -> StateEvent:
    return StateEvent(timestamp=when, entity_id=entity_id, domain=entity_id.split(".")[0],
                      area_id=None, old_state=None, new_state=state, source="recorder")


async def test_backfill_uses_scribe_and_recorder_for_the_rest(hass: HomeAssistant) -> None:
    now = datetime.now(tz=UTC).replace(microsecond=0)
    scribe_start = now - timedelta(days=3)
    hass.states.async_set("light.kitchen", "on")
    hass.states.async_set("switch.fan", "off")
    fake = FakeScribe({
        "light.kitchen": [
            {"time": scribe_start, "state": "off", "value": None, "context_id": "a",
             "context_user_id": "u", "context_parent_id": None, "event_type": None},
            {"time": scribe_start + timedelta(hours=1), "state": "on", "value": None,
             "context_id": "b", "context_user_id": None, "context_parent_id": None,
             "event_type": None},
        ],
        # Outside the window: after live capture started.
        "switch.fan": [{"time": now + timedelta(minutes=1), "state": "on", "value": None,
                        "context_id": "z", "context_user_id": None, "context_parent_id": None,
                        "event_type": None}],
    })
    fake.register(hass)
    recorder = [
        _rec("light.kitchen", now - timedelta(days=5), "on"),  # before Scribe: kept
        _rec("light.kitchen", scribe_start + timedelta(hours=1), "on"),  # Scribe has it: cut
        _rec("switch.fan", now - timedelta(days=2), "on"),  # not in Scribe: kept
    ]
    buf = StateEventBuffer(max_age=timedelta(days=30))
    with patch.object(scribe_backfill, "recorder_backfill", new=_recorder_events(recorder)):
        summary = await backfill_from_scribe(hass, buf, lookback_days=14, until=now)

    assert summary["source"] == "scribe"
    assert summary["scribe_events"] == 2
    assert summary["scribe_entities"] == 1
    assert summary["recorder_events"] == 2
    assert fake.flushed == 1
    got = sorted((e.entity_id, e.source, e.timestamp) for e in buf.snapshot())
    assert got == sorted([
        ("light.kitchen", "recorder", now - timedelta(days=5)),
        ("light.kitchen", "scribe", scribe_start),
        ("light.kitchen", "scribe", scribe_start + timedelta(hours=1)),
        ("switch.fan", "recorder", now - timedelta(days=2)),
    ])
    kitchen_on = next(
        e for e in buf.snapshot() if e.source == "scribe" and e.new_state == "on"
    )
    assert kitchen_on.old_state == "off"
    assert kitchen_on.context_id == "b"


async def test_recorder_fills_what_scribe_missed(hass: HomeAssistant) -> None:
    """After an entity's first Scribe row, the recorder still fills gaps:
    an outage, or an entity Scribe stopped recording. Changes Scribe has
    are dropped, and so is anything after live capture started."""
    now = datetime.now(tz=UTC).replace(microsecond=0)
    t0 = now - timedelta(days=6)
    hass.states.async_set("light.kitchen", "on")

    def _row(when: datetime, state: str) -> dict:
        return {"time": when, "state": state, "value": None, "context_id": None,
                "context_user_id": None, "context_parent_id": None, "event_type": None}

    # Scribe has day 0 and day 1, nothing on day 2 (outage), day 3 again,
    # then stops recording the light after day 3.
    fake = FakeScribe({"light.kitchen": [
        _row(t0, "on"),
        _row(t0 + timedelta(days=1), "off"),
        _row(t0 + timedelta(days=3), "on"),
    ]})
    fake.register(hass)
    recorder = [
        # Same change as Scribe's day-1 row, timestamps a hair apart
        # (float rounding): dropped.
        _rec("light.kitchen", t0 + timedelta(days=1, microseconds=3), "off"),
        _rec("light.kitchen", t0 + timedelta(days=2), "on"),  # outage: kept
        _rec("light.kitchen", t0 + timedelta(days=4), "off"),  # after Scribe stopped: kept
        _rec("light.kitchen", now + timedelta(seconds=5), "on"),  # live has it: dropped
    ]
    buf = StateEventBuffer(max_age=timedelta(days=30))
    with patch.object(scribe_backfill, "recorder_backfill", new=_recorder_events(recorder)):
        summary = await backfill_from_scribe(hass, buf, lookback_days=14, until=now)

    assert summary["scribe_events"] == 3
    assert summary["recorder_events"] == 2
    assert summary["recorder_in_scribe"] == 1
    got = sorted((e.timestamp, e.source) for e in buf.snapshot())
    assert got == [
        (t0, "scribe"),
        (t0 + timedelta(days=1), "scribe"),
        (t0 + timedelta(days=2), "recorder"),
        (t0 + timedelta(days=3), "scribe"),
        (t0 + timedelta(days=4), "recorder"),
    ]


async def test_backfill_pages_through_results(hass: HomeAssistant) -> None:
    now = datetime.now(tz=UTC).replace(microsecond=0)
    hass.states.async_set("light.a", "on")
    rows = [
        {"time": now - timedelta(hours=10 - i), "state": "on" if i % 2 else "off",
         "value": None, "context_id": str(i), "context_user_id": None,
         "context_parent_id": None, "event_type": None}
        for i in range(7)
    ]
    fake = FakeScribe({"light.a": rows})
    fake.register(hass)
    buf = StateEventBuffer(max_age=timedelta(days=30))
    with patch.object(scribe_backfill, "PAGE_SIZE", 3), patch.object(
        scribe_backfill, "recorder_backfill", new=_recorder_events([])
    ):
        summary = await backfill_from_scribe(hass, buf, lookback_days=14, until=now)

    assert summary["scribe_events"] == 7
    assert [e.context_id for e in buf.snapshot()] == [str(i) for i in range(7)]
    state_queries = [s for s in fake.sql if "FROM states_raw" in s]
    assert len(state_queries) == 3  # 3 + 3 + 1


async def test_backfill_without_context_columns_selects_nulls(hass: HomeAssistant) -> None:
    now = datetime.now(tz=UTC).replace(microsecond=0)
    hass.states.async_set("light.a", "on")
    fake = FakeScribe(
        {"light.a": [{"time": now - timedelta(hours=1), "state": "on", "value": None,
                      "context_id": None, "context_user_id": None, "context_parent_id": None,
                      "event_type": None}]},
        context_columns=(),
    )
    fake.register(hass)
    buf = StateEventBuffer(max_age=timedelta(days=30))
    with patch.object(scribe_backfill, "recorder_backfill", new=_recorder_events([])):
        await backfill_from_scribe(hass, buf, lookback_days=14, until=now)
    state_sql = next(s for s in fake.sql if "FROM states_raw" in s)
    assert "NULL::text AS context_id" in state_sql
    assert "s.context_id" not in state_sql


async def test_backfill_marks_restart_rows(hass: HomeAssistant) -> None:
    now = datetime.now(tz=UTC).replace(microsecond=0)
    stop = now - timedelta(days=1)
    started = stop + timedelta(minutes=2)
    hass.states.async_set("light.a", "on")
    fake = FakeScribe(
        {"light.a": [
            {"time": stop - timedelta(hours=1), "state": "on", "value": None, "context_id": "1",
             "context_user_id": None, "context_parent_id": None, "event_type": None},
            {"time": stop + timedelta(minutes=1), "state": "on", "value": None, "context_id": "2",
             "context_user_id": None, "context_parent_id": None, "event_type": None},
        ]},
        restart_events=[
            {"time": stop, "event_type": "homeassistant_stop"},
            {"time": started, "event_type": "homeassistant_started"},
        ],
    )
    fake.register(hass)
    buf = StateEventBuffer(max_age=timedelta(days=30))
    with patch.object(scribe_backfill, "recorder_backfill", new=_recorder_events([])):
        await backfill_from_scribe(hass, buf, lookback_days=14, until=now)
    events = sorted(buf.snapshot(), key=lambda e: e.context_id)
    assert events[0].from_bootstrap is False
    assert events[1].from_bootstrap is True
    assert events[1].old_state is None
    # Boot rows are hidden from detectors by default, as they are live.
    assert [e.context_id for e in buf.query()] == ["1"]


async def test_scribe_failure_falls_back_to_recorder(hass: HomeAssistant) -> None:
    now = datetime.now(tz=UTC).replace(microsecond=0)
    hass.states.async_set("light.a", "on")
    fake = FakeScribe({"light.a": []}, fail_states=True)
    fake.register(hass)
    recorder = [_rec("light.a", now - timedelta(days=1), "on")]
    buf = StateEventBuffer(max_age=timedelta(days=30))
    with patch.object(scribe_backfill, "recorder_backfill", new=_recorder_events(recorder)):
        summary = await backfill_from_scribe(hass, buf, lookback_days=14, until=now)
    assert summary["source"] == "recorder"
    assert "database is down" in summary["fallback_reason"]
    assert [e.source for e in buf.snapshot()] == ["recorder"]


async def test_no_scribe_service_falls_back_to_recorder(hass: HomeAssistant) -> None:
    now = datetime.now(tz=UTC)
    buf = StateEventBuffer(max_age=timedelta(days=30))
    with patch.object(scribe_backfill, "recorder_backfill", new=_recorder_events([])):
        summary = await backfill_from_scribe(hass, buf, lookback_days=14, until=now)
    assert summary["source"] == "recorder"
    assert "scribe.query" in summary["fallback_reason"]


async def test_malformed_entity_ids_never_reach_sql(hass: HomeAssistant) -> None:
    now = datetime.now(tz=UTC)
    hass.states.async_set("light.good", "on")
    fake = FakeScribe({})
    fake.register(hass)
    with patch(
        "homeassistant.core.StateMachine.async_entity_ids",
        return_value=["light.good", "light.x');DROP TABLE states_raw;--"],
    ), patch.object(scribe_backfill, "recorder_backfill", new=_recorder_events([])):
        await backfill_from_scribe(hass, StateEventBuffer(), lookback_days=14, until=now)
    state_sql = next(s for s in fake.sql if "FROM states_raw" in s)
    assert "'light.good'" in state_sql
    assert "DROP" not in state_sql


# ------------------------------------------------------------ option


def test_history_source_defaults_to_recorder() -> None:
    entry = MockConfigEntry(domain=DOMAIN, data={CONF_LLM_MODE: LlmMode.OFF.value})
    assert get_history_source(entry) == DEFAULT_HISTORY_SOURCE == "recorder"


def test_history_source_unknown_value_falls_back() -> None:
    entry = MockConfigEntry(domain=DOMAIN, data={}, options={CONF_HISTORY_SOURCE: "influx"})
    assert get_history_source(entry) == "recorder"


async def test_options_flow_saves_history_source(hass: HomeAssistant) -> None:
    from homeassistant.data_entry_flow import FlowResultType

    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_LLM_MODE: LlmMode.OFF.value, CONF_LOOKBACK_DAYS: 14},
        unique_id=DOMAIN,
        title="HA Insights",
    )
    entry.add_to_hass(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], user_input={"next_step_id": "advanced"}
    )
    assert CONF_HISTORY_SOURCE in {str(k) for k in result["data_schema"].schema}
    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input={CONF_LLM_MODE: LlmMode.OFF.value, CONF_HISTORY_SOURCE: HISTORY_SOURCE_SCRIBE},
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"][CONF_HISTORY_SOURCE] == HISTORY_SOURCE_SCRIBE


@pytest.mark.parametrize("source", ["recorder", "scribe"])
async def test_backfill_dispatch_follows_option(hass: HomeAssistant, source: str) -> None:
    from custom_components.ha_insights import _backfill_from_source

    entry = MockConfigEntry(domain=DOMAIN, data={CONF_LLM_MODE: LlmMode.OFF.value},
                            options={CONF_HISTORY_SOURCE: source})
    entry.add_to_hass(hass)
    since = datetime.now(tz=UTC)
    hass.data.setdefault(DOMAIN, {})[entry.entry_id] = {"live_capture_since": since}
    calls: list[tuple[str, Any]] = []

    async def _scribe(hass, buffer_, *, lookback_days, until=None):
        calls.append(("scribe", until))
        return {}

    async def _recorder(hass, buffer_, *, lookback_days):
        calls.append(("recorder", None))
        return {}

    with patch("custom_components.ha_insights.backfill_from_scribe", new=_scribe), patch(
        "custom_components.ha_insights.backfill_history", new=_recorder
    ):
        await _backfill_from_source(hass, entry.entry_id, StateEventBuffer(), 14)
    assert calls == [("scribe", since)] if source == "scribe" else [("recorder", None)]
