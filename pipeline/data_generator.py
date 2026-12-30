"""
Synthetic 12-hour PV telemetry generator for the solar analytics demonstration.

Produces, cycle-by-cycle (1-minute cadence, 06:00-18:00 UTC for demo
purposes), exactly the inputs UnifiedPVEngine.ingest_cycle() expects:
    raw_readings    : {string_id: {"voltage": V, "current": I}}   Analog only
    status_readings : {string_id: bool}                            Status only
    irradiance_wm2, t_module_c

This is NOT part of the analytics pipeline itself -- it stands in for the
real plant telemetry; this portfolio demo uses synthetic input only.
Injected scenarios give every downstream module (Phase 6/7/8/9) something
real to detect:

  STR-003  gradual fault   -- loose connector, Rs rises 09:30-14:00, never recovers
  STR-006  catastrophic    -- sudden ~85% power loss at 13:10, recovers 13:45
  STR-007/008 (INV-05)     -- inverter trip 11:00-11:20 (both strings + Status twin off)
  fleet-wide               -- cloud transient 08:40-08:55 (simultaneous dip + irradiance dip)
  fleet-wide               -- grid disturbance 15:30-15:38 (power dips, irradiance steady,
                              Status strings drop out => grid-origin signature)
  STR-005                  -- comms data gap 10:10-10:25 (no readings at all)
"""
from __future__ import annotations

import datetime as dt
import math
import random
from typing import Dict, Iterator, Tuple

NOMINAL_V = 380.0  # volts, held roughly constant; power varies via current

ANALOG_STRINGS = {
    "STR-001": 5000.0, "STR-002": 5000.0, "STR-006": 5000.0,
    "STR-003": 5000.0, "STR-004": 5000.0,
    "STR-005": 5000.0,
    "STR-007": 6000.0, "STR-008": 6000.0,
}
STATUS_STRINGS = ["STR-D01", "STR-D02"]

DAY_START = dt.time(6, 0)
DAY_END = dt.time(18, 0)
CYCLE_MIN = 1


def _irradiance(minutes_since_start: float, total_minutes: float, cloud_dip: bool) -> float:
    """Bell-shaped clear-sky irradiance curve, 0 at sunrise/sunset, ~950 W/m2 peak."""
    frac = minutes_since_start / total_minutes
    base = max(0.0, math.sin(math.pi * frac)) ** 1.1 * 950.0
    if cloud_dip:
        base *= 0.35
    return max(0.0, base)


def _t_module(irradiance: float, ambient_c: float = 33.0) -> float:
    return ambient_c + irradiance * (45.0 - 20.0) / 800.0


def _at(t: dt.datetime, hhmm: str) -> dt.datetime:
    h, m = map(int, hhmm.split(":"))
    return t.replace(hour=h, minute=m, second=0, microsecond=0)


def _time_ge(t: dt.datetime, hhmm: str) -> bool:
    return t >= _at(t, hhmm)


def _in_window(t: dt.datetime, start_hhmm: str, end_hhmm: str) -> bool:
    return _at(t, start_hhmm) <= t <= _at(t, end_hhmm)


def generate_day(date: dt.date, seed: int = 42) -> Iterator[Tuple[dt.datetime, dict, dict, float, float]]:
    """
    Yields (timestamp, raw_readings, status_readings, irradiance_wm2, t_module_c)
    for every 1-minute cycle of the operating day.
    """
    rng = random.Random(seed)

    start_dt = dt.datetime.combine(date, DAY_START, tzinfo=dt.timezone.utc)
    end_dt = dt.datetime.combine(date, DAY_END, tzinfo=dt.timezone.utc)
    total_minutes = (end_dt - start_dt).total_seconds() / 60.0

    t = start_dt
    minute = 0.0
    while t <= end_dt:
        cloud_dip = _in_window(t, "08:40", "08:55")
        irr = _irradiance(minute, total_minutes, cloud_dip)
        irr *= (1.0 + rng.uniform(-0.015, 0.015))
        t_mod = _t_module(irr) + rng.uniform(-0.5, 0.5)

        raw: Dict[str, dict] = {}
        status: Dict[str, bool] = {}

        grid_event = _in_window(t, "15:30", "15:38")
        inv_trip = _in_window(t, "11:00", "11:20")
        gap_window = _in_window(t, "10:10", "10:25")
        catastrophic = _in_window(t, "13:10", "13:45")
        gradual_start = _time_ge(t, "09:30")
        gradual_end = _time_ge(t, "14:00")

        for sid, p_rated in ANALOG_STRINGS.items():
            if sid == "STR-005" and gap_window:
                continue  # comms dropout -- Watchdog must handle this

            p_norm = (irr / 950.0) if irr > 5 else 0.0
            p_norm *= (1.0 + rng.uniform(-0.01, 0.01))

            if sid == "STR-003" and gradual_start and not gradual_end and irr > 5:
                mins_into = (t - _at(t, "09:30")).total_seconds() / 60.0
                severity = min(0.55, mins_into / (4.5 * 60) * 0.55)
                p_norm *= (1.0 - severity)
            elif sid == "STR-003" and gradual_end and irr > 5:
                p_norm *= (1.0 - 0.55)

            if sid == "STR-006" and catastrophic and irr > 5:
                p_norm *= 0.15

            if sid in ("STR-007", "STR-008") and inv_trip:
                p_norm = 0.0

            if grid_event and irr > 5:
                p_norm *= 0.10

            p_norm = max(0.0, p_norm)
            power_w = p_norm * p_rated
            current = power_w / NOMINAL_V if NOMINAL_V else 0.0
            voltage = NOMINAL_V * (1.0 + rng.uniform(-0.004, 0.004))
            raw[sid] = {"voltage": round(voltage, 2), "current": round(current, 3)}

        for sid in STATUS_STRINGS:
            on = irr > 5
            if inv_trip and sid == "STR-D01":
                on = False
            if grid_event:
                on = False
            status[sid] = on

        yield t, raw, status, round(irr, 1), round(t_mod, 1)

        t += dt.timedelta(minutes=CYCLE_MIN)
        minute += CYCLE_MIN
