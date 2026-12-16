"""Scribe-based backfill: refill StateEventBuffer from a Scribe database.

Opt-in alternative to the recorder backfill (``history_backfill``), for
installs running the Scribe integration (TimescaleDB long-term store,
https://github.com/jonathan-gtd/scribe). The buffer is lost on every
restart; the recorder can refill it, but only as far back as its purge
window and without context (who or what caused a change). Scribe keeps
every ``state_changed`` row and, from Scribe 4.7 with
``record_state_context: true``, the change's context too. Rows come back
shaped like live capture, so after a restart the buffer looks as if HA
had never restarted:

- every state_changed row, including attribute-only updates, which live
  capture also keeps (old_state == new_state);
- ``timestamp`` is the state's last_changed, like live capture; Scribe
  stores last_updated, so last_changed is rebuilt in SQL;
- context_id / context_user_id / context_parent_id when Scribe recorded
  them (None otherwise, as for the recorder);
- the first row of each entity during a restart is flagged
  ``from_bootstrap`` with ``old_state=None``, like the live listener
  does during the boot fan-out (Gotcha 5). Restarts are found from
  homeassistant_stop / _start / _started rows in Scribe's events table;
- ``source="scribe"``: detectors only treat ``"recorder"`` specially
  (significance-filtered rows), and Scribe rows are complete, like live.

Whatever Scribe doesn't have still comes from the recorder: entities
Scribe has no rows for, the part of the window before an entity's first
Scribe row, and changes Scribe missed later (an outage, or an entity
Scribe stopped recording). A recorder change is dropped only when Scribe
has the same entity changing at the same moment. If anything on
the Scribe side fails, nothing from Scribe is kept and the whole window
comes from the recorder, as if this option were off.

Reads go through Scribe's own ``scribe.query`` service (read-only
transaction, row cap, timeout), so no database credentials or extra
packages are needed here. Local only: no outbound network, no LLM.
"""
from __future__ import annotations

import asyncio
import logging
import time
from bisect import bisect_left
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from .history_backfill import DEFAULT_DOMAINS
from .history_backfill import backfill as recorder_backfill
from .state_event_buffer import StateEvent, StateEventBuffer

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

_LOGGER = logging.getLogger(__name__)

SCRIBE_DOMAIN = "scribe"

#: Rows per scribe.query call. Well under Scribe's default query_max_rows
#: (20 000), which refuses a result rather than truncating it.
PAGE_SIZE = 5_000

#: Entities per query. Keeps the inlined IN (...) list short.
ENTITY_BATCH = 200

#: Matches the live listener's bootstrap window (``_BOOTSTRAP_WINDOW_SEC``
#: in __init__): rows up to this long after homeassistant_started count
#: as boot fan-out.
BOOTSTRAP_TAIL = timedelta(seconds=10)

#: A recorder change within this many seconds of a Scribe row for the same
#: entity is the same change. Both store the State's own timestamp, so
#: they agree to the microsecond; the slack only absorbs float rounding.
SAME_CHANGE_TOLERANCE_S = 1.0

#: When a restart has no homeassistant_stop row (crash, power cut), the
#: boot window starts this long before homeassistant_start instead.
BOOT_LEAD_WITHOUT_STOP = timedelta(minutes=15)

_RESTART_EVENTS = ("homeassistant_stop", "homeassistant_start", "homeassistant_started")
_CONTEXT_COLUMNS = ("context_id", "context_user_id", "context_parent_id")


class ScribeUnavailable(Exception):
    """Scribe can't serve the backfill; fall back to the recorder."""


async def backfill_from_scribe(
    hass: HomeAssistant,
    buffer_: StateEventBuffer,
    *,
    lookback_days: int,
    until: datetime | None = None,
    allowed_domains: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Backfill the buffer from Scribe, filling gaps from the recorder.

    ``until`` is when live capture started: Scribe rows from then on are
    left out, since the live listener already has them. Defaults to now.

    Returns the recorder backfill's summary keys (events_added,
    entities_seen, events_skipped, duration_seconds, lookback_days,
    started_at) plus ``source`` ("scribe" or "recorder"),
    ``scribe_events``, ``scribe_entities``, ``recorder_events`` and,
    after a fallback, ``fallback_reason``.
    """
    if lookback_days <= 0:
        return await recorder_backfill(
            hass, buffer_, lookback_days=lookback_days, allowed_domains=allowed_domains
        )

    started = time.monotonic()
    domains = allowed_domains if allowed_domains is not None else DEFAULT_DOMAINS

    try:
        await _wait_until_started(hass)
        started = time.monotonic()  # time the read, not the wait for startup
        if not hass.services.has_service(SCRIBE_DOMAIN, "query"):
            raise ScribeUnavailable("the scribe.query service isn't available")
        end = until or datetime.now(tz=UTC)
        end = end.astimezone(UTC)
        start = end - timedelta(days=lookback_days)
        await _flush(hass)
        candidates = _candidate_entity_ids(hass, domains)
        boot_windows = await _restart_windows(hass, start, end)
        scribe_events = await _fetch_scribe_events(
            hass, candidates, start, end, boot_windows
        )
    except Exception as err:  # any Scribe failure → recorder
        reason = str(err) or type(err).__name__
        _LOGGER.warning(
            "HA Insights: Scribe backfill unavailable (%s); using the recorder instead",
            reason,
        )
        summary = await recorder_backfill(
            hass, buffer_, lookback_days=lookback_days, allowed_domains=allowed_domains
        )
        return {
            **summary,
            "source": "recorder",
            "fallback_reason": reason,
            "scribe_events": 0,
            "scribe_entities": 0,
            "recorder_events": summary.get("events_added", 0),
        }

    # Scribe rows are all in hand. Now the recorder, for whatever Scribe
    # doesn't have. It goes into a scratch buffer first so changes Scribe
    # already holds, and anything live capture already has, can be cut.
    scribe_times: dict[str, list[float]] = {}
    for i, (eid, events) in enumerate(scribe_events.items()):
        if i and i % 50 == 0:
            await asyncio.sleep(0)
        if events:
            scribe_times[eid] = sorted(ev.timestamp.timestamp() for ev in events)
    scratch = StateEventBuffer(max_age=buffer_.max_age)
    recorder_summary = await recorder_backfill(
        hass, scratch, lookback_days=lookback_days, allowed_domains=allowed_domains
    )

    added = 0
    skipped = recorder_summary.get("events_skipped", 0)
    recorder_added = 0
    recorder_in_scribe = 0
    recorder_entities: set[str] = set()
    for i, ev in enumerate(scratch.snapshot()):
        if i and i % 2_000 == 0:
            await asyncio.sleep(0)
        if ev.timestamp >= end:  # live capture has it
            skipped += 1
            continue
        times = scribe_times.get(ev.entity_id)
        if times and _has_time_near(times, ev.timestamp.timestamp()):
            skipped += 1
            recorder_in_scribe += 1
            continue
        if buffer_.add(ev):
            added += 1
            recorder_added += 1
            recorder_entities.add(ev.entity_id)
        else:
            skipped += 1

    scribe_added = 0
    for i, events in enumerate(scribe_events.values()):
        if i and i % 50 == 0:
            await asyncio.sleep(0)
        for ev in events:
            if buffer_.add(ev):
                added += 1
                scribe_added += 1
            else:
                skipped += 1

    entities = recorder_entities | set(scribe_times)
    summary = {
        "events_added": added,
        "entities_seen": len(entities),
        "events_skipped": skipped,
        "duration_seconds": round(time.monotonic() - started, 2),
        "lookback_days": lookback_days,
        "started_at": start.isoformat(),
        "source": "scribe",
        "scribe_events": scribe_added,
        "scribe_entities": len(scribe_times),
        "recorder_events": recorder_added,
        "recorder_in_scribe": recorder_in_scribe,
    }
    _LOGGER.info(
        "HA Insights: backfilled %d events from Scribe (%d entities) and %d "
        "from the recorder (%d more already in Scribe); %d restart(s) marked "
        "as boot",
        scribe_added,
        len(scribe_times),
        recorder_added,
        recorder_in_scribe,
        len(boot_windows),
    )
    return summary


def _has_time_near(times: list[float], t: float) -> bool:
    """True when the sorted ``times`` has a value within the tolerance of t."""
    i = bisect_left(times, t - SAME_CHANGE_TOLERANCE_S)
    return i < len(times) and times[i] <= t + SAME_CHANGE_TOLERANCE_S


# ---------------------------------------------------------------- helpers


async def _wait_until_started(hass: HomeAssistant) -> None:
    """Wait for homeassistant_started, so Scribe is set up and its
    startup snapshot is queued before we flush and read."""
    from homeassistant.core import callback
    from homeassistant.helpers.start import async_at_started

    started: asyncio.Future[None] = hass.loop.create_future()

    @callback
    def _on_started(_hass: HomeAssistant) -> None:
        if not started.done():
            started.set_result(None)

    cancel = async_at_started(hass, _on_started)
    try:
        await started
    finally:
        cancel()


async def _flush(hass: HomeAssistant) -> None:
    """Ask Scribe to write what it has queued, so this boot's rows are
    in the database. Best effort: without it we may just miss a few
    seconds of boot rows, which live capture has anyway."""
    if not hass.services.has_service(SCRIBE_DOMAIN, "flush"):
        return
    try:
        await hass.services.async_call(SCRIBE_DOMAIN, "flush", {}, blocking=True)
    except Exception as err:
        _LOGGER.debug("HA Insights: scribe.flush failed (%s); continuing", err)


async def _query(hass: HomeAssistant, sql: str) -> list[dict[str, Any]]:
    """Run one read-only query through scribe.query."""
    response = await hass.services.async_call(
        SCRIBE_DOMAIN,
        "query",
        {"sql": sql},
        blocking=True,
        return_response=True,
    )
    rows = (response or {}).get("result")
    if not isinstance(rows, list):
        raise ScribeUnavailable("scribe.query returned no result list")
    return rows


def _candidate_entity_ids(hass: HomeAssistant, domains: frozenset[str]) -> list[str]:
    """Same entity set the recorder backfill reads: registry entries plus
    YAML-only states in the allowed domains. Only well-formed entity IDs,
    because they are written into the SQL (scribe.query takes no
    parameters)."""
    from homeassistant.core import valid_entity_id
    from homeassistant.helpers import entity_registry as er

    entity_reg = er.async_get(hass)
    seen: set[str] = set()
    for entity_id in [*entity_reg.entities.keys(), *hass.states.async_entity_ids()]:
        if entity_id.split(".", 1)[0] in domains and valid_entity_id(entity_id):
            seen.add(entity_id)
    return sorted(seen)


def _sql_ts(when: datetime) -> str:
    """A timestamp literal. isoformat() of an aware datetime holds only
    digits, '-', ':', '.', '+' and 'T', so it is safe to inline."""
    return f"'{when.astimezone(UTC).isoformat()}'::timestamptz"


def _as_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    parsed = datetime.fromisoformat(str(value))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


async def _restart_windows(
    hass: HomeAssistant, start: datetime, end: datetime
) -> list[tuple[datetime, datetime]]:
    """Time ranges covering each HA restart in the window.

    A range runs from homeassistant_stop (or, after a crash with no stop
    row, BOOT_LEAD_WITHOUT_STOP before homeassistant_start) to
    BOOTSTRAP_TAIL after homeassistant_started. The restart in progress
    when live capture began has no started row before ``end``; its range
    runs to ``end``.

    Needs Scribe's record_events. Without the events (or if the query
    fails) no rows are flagged as boot, which is what the recorder
    backfill does today.
    """
    names = ", ".join(f"'{n}'" for n in _RESTART_EVENTS)
    sql = (
        "SELECT time, event_type FROM events "
        f"WHERE event_type IN ({names}) "
        f"AND time >= {_sql_ts(start - timedelta(days=1))} "
        f"AND time < {_sql_ts(end)} "
        "ORDER BY time"
    )
    try:
        rows = await _query(hass, sql)
    except Exception as err:
        _LOGGER.debug("HA Insights: no restart markers from Scribe (%s)", err)
        return []
    return restart_windows_from_events(
        ((_as_datetime(r["time"]), str(r["event_type"])) for r in rows), end
    )


def restart_windows_from_events(
    events: Iterable[tuple[datetime, str]], end: datetime
) -> list[tuple[datetime, datetime]]:
    """Pure part of _restart_windows, for tests."""
    windows: list[tuple[datetime, datetime]] = []
    stop: datetime | None = None
    boot_start: datetime | None = None
    for when, kind in sorted(events):
        if kind == "homeassistant_stop":
            stop = when
        elif kind == "homeassistant_start":
            boot_start = when
        elif kind == "homeassistant_started":
            lower = stop or (
                (boot_start or when) - BOOT_LEAD_WITHOUT_STOP
            )
            windows.append((lower, when + BOOTSTRAP_TAIL))
            stop = None
            boot_start = None
    if stop is not None or boot_start is not None:
        lower = stop or (boot_start - BOOT_LEAD_WITHOUT_STOP)  # type: ignore[operator]
        windows.append((lower, end))
    return windows


async def _context_columns(hass: HomeAssistant) -> set[str]:
    """Which context columns states_raw has (Scribe 4.7+ with
    record_state_context adds them). current_schema() is Scribe's
    schema: scribe.query runs on Scribe's own connections, whose
    search_path starts with it."""
    names = ", ".join(f"'{c}'" for c in _CONTEXT_COLUMNS)
    rows = await _query(
        hass,
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_schema = current_schema() AND table_name = 'states_raw' "
        f"AND column_name IN ({names})",
    )
    return {str(r["column_name"]) for r in rows}


def _states_sql(
    entity_ids: list[str],
    start: datetime,
    end: datetime,
    context_columns: set[str],
    after: tuple[str, datetime] | None,
) -> str:
    """One page of an entity batch, ordered by (entity_id, time), paged
    by keyset. Previous state and last_changed are worked out in Python
    (``events_from_rows``), where a restart can reset them."""
    ctx = ", ".join(
        f"s.{c}" if c in context_columns else f"NULL::text AS {c}"
        for c in _CONTEXT_COLUMNS
    )
    ids = ", ".join(f"'{eid}'" for eid in entity_ids)
    keyset = (
        f"AND (e.entity_id, s.time) > ('{after[0]}', {_sql_ts(after[1])}) "
        if after
        else ""
    )
    return (
        "SELECT e.entity_id, s.time, s.state, s.value, "
        f"{ctx}, s.attributes ->> 'event_type' AS event_type "
        "FROM states_raw s JOIN entities e ON e.id = s.metadata_id "
        f"WHERE e.entity_id IN ({ids}) "
        f"AND s.time >= {_sql_ts(start)} AND s.time < {_sql_ts(end)} "
        f"{keyset}"
        f"ORDER BY e.entity_id, s.time LIMIT {PAGE_SIZE}"
    )


def _state_text(state: Any, value: Any) -> str | None:
    """HA's state string. Scribe stores numeric states in ``value``:
    str(float) gives "21.0", which is how HA writes input_number states."""
    if state is not None:
        return str(state)
    if value is None:
        return None
    return str(float(value))


async def _fetch_scribe_events(
    hass: HomeAssistant,
    entity_ids: list[str],
    start: datetime,
    end: datetime,
    boot_windows: list[tuple[datetime, datetime]],
) -> dict[str, list[StateEvent]]:
    """Every Scribe row for these entities in [start, end), as StateEvents,
    grouped by entity in time order. Raises on any query failure."""
    from homeassistant.helpers import entity_registry as er

    if not entity_ids:
        return {}
    context_columns = await _context_columns(hass)
    entity_reg = er.async_get(hass)
    rows_by_entity: dict[str, list[dict[str, Any]]] = {}

    for b in range(0, len(entity_ids), ENTITY_BATCH):
        batch = entity_ids[b : b + ENTITY_BATCH]
        after: tuple[str, datetime] | None = None
        while True:
            rows = await _query(
                hass, _states_sql(batch, start, end, context_columns, after)
            )
            for row in rows:
                rows_by_entity.setdefault(str(row["entity_id"]), []).append(row)
            await asyncio.sleep(0)
            if len(rows) < PAGE_SIZE:
                break
            last = rows[-1]
            after = (str(last["entity_id"]), _as_datetime(last["time"]))

    out: dict[str, list[StateEvent]] = {}
    for i, (entity_id, rows) in enumerate(rows_by_entity.items()):
        if i and i % 50 == 0:
            await asyncio.sleep(0)
        registry_entry = entity_reg.async_get(entity_id)
        out[entity_id] = events_from_rows(
            entity_id,
            rows,
            area_id=registry_entry.area_id if registry_entry else None,
            boot_windows=boot_windows,
        )
    return out


def events_from_rows(
    entity_id: str,
    rows: list[dict[str, Any]],
    *,
    area_id: str | None,
    boot_windows: list[tuple[datetime, datetime]],
) -> list[StateEvent]:
    """One entity's Scribe rows (time order) as live-capture StateEvents.

    Scribe writes a row per state_changed, stamped with last_updated.
    Live capture stamps an event with last_changed and records the
    previous state, so both are rebuilt here:

    - old_state is the previous row's state (None for the first row);
    - last_changed moves to a row's time when its state differs from the
      previous row's, and stays put for attribute-only updates;
    - the entity's first row inside a restart window is the boot write:
      old_state None, from_bootstrap True and last_changed reset to that
      row's time, as HA does on a restart. Later rows in the window (an
      integration connecting, say) are ordinary, as they are live.
    """
    domain = entity_id.split(".", 1)[0]
    events: list[StateEvent] = []
    prev_text: str | None = None
    last_changed: datetime | None = None
    used_windows: set[int] = set()
    for row in rows:
        written = _as_datetime(row["time"])
        text = _state_text(row.get("state"), row.get("value"))

        boot = False
        for w, (lo, hi) in enumerate(boot_windows):
            if w not in used_windows and lo <= written < hi:
                used_windows.add(w)
                boot = True
                break

        if boot:
            old_state = None
            last_changed = written
        else:
            old_state = prev_text if events else None
            if not events or text != prev_text or last_changed is None:
                last_changed = written

        event_type = row.get("event_type") if domain == "event" else None
        events.append(
            StateEvent(
                timestamp=last_changed,
                entity_id=entity_id,
                domain=domain,
                area_id=area_id,
                old_state=old_state,
                new_state=text,
                context_user_id=row.get("context_user_id"),
                from_bootstrap=boot,
                context_id=row.get("context_id"),
                context_parent_id=row.get("context_parent_id"),
                event_type=str(event_type) if event_type is not None else None,
                source="scribe",
            )
        )
        prev_text = text
    return events
