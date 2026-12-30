"""
pv_events — Phase 7: Event Analytics Engine
============================================
Detects and classifies five distinct plant-level events from the
Phase 6 fault detection output stream.

  Event 1 — STRING_FAULT      : single string underperforming
  Event 2 — MULTIPLE_STRING   : small group of strings affected
  Event 3 — INVERTER_TRIP     : full inverter goes offline
  Event 4 — GRID_FAILURE      : fleet-wide simultaneous drop
  Event 5 — RECONNECTION      : simultaneous multi-string recovery
"""
from .event_analytics import EventAnalyticsModule
from .event_schema import (EventRecord, EventType, CycleEventOutput,
                           EVENT_DESCRIPTION, EVENT_PRIORITY)
from .event_classifier import EventClassifier
from .event_tracker import EventTracker
from .config import EventConfig, DEFAULT_EVENT_CONFIG

__all__ = [
    "EventAnalyticsModule", "EventRecord", "EventType",
    "CycleEventOutput", "EVENT_DESCRIPTION", "EVENT_PRIORITY",
    "EventClassifier", "EventTracker",
    "EventConfig", "DEFAULT_EVENT_CONFIG",
]
