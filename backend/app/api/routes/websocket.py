"""
WebSocket realtime route — T8-05.

  WS /ws/v1/events — Subscribe to simulation domain events

Events published (docs/04_BACKEND_SCHEMA.docx §9):
  simulation_tick   — each step advance
  telemetry         — sensor/simulated state
  decision_change   — when irrigation decision changes
  valve_event       — when valve opens or closes
  feedback_event    — when prediction is resolved

Protocol:
  Client connects, receives all events until disconnect.
  Backend state is preserved across reconnects (lives in SimulationService).
  No business logic in this handler.

Each message JSON shape:
  {"type": "<event_type>", "version": "1", "payload": {...}}

Source of truth: docs/04_BACKEND_SCHEMA.docx §9
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.services.event_bus import event_bus

logger = logging.getLogger(__name__)

router = APIRouter(tags=["websocket"])

_WS_VERSION = "1"


@router.websocket("/ws/v1/events")
async def websocket_events(websocket: WebSocket) -> None:
    """
    Subscribe to all simulation domain events.

    Stays connected until the client disconnects.
    All events flow through the EventBus — no business logic here.
    """
    await websocket.accept()
    q = event_bus.subscribe()
    logger.info("WebSocket client connected. Active subscribers: %d",
                event_bus.subscriber_count())

    # Send a welcome ping
    try:
        await websocket.send_text(json.dumps({
            "type": "connected",
            "version": _WS_VERSION,
            "payload": {"message": "Connected to AquaSence AI event stream."},
        }))
    except Exception:
        event_bus.unsubscribe(q)
        return

    try:
        while True:
            # Wait for the next event from the bus with a heartbeat fallback
            try:
                event = await asyncio.wait_for(q.get(), timeout=30.0)
            except asyncio.TimeoutError:
                # Send a heartbeat to keep the connection alive
                await websocket.send_text(json.dumps({
                    "type": "heartbeat",
                    "version": _WS_VERSION,
                    "payload": {},
                }))
                continue

            # Wrap with version
            envelope = {
                "type": event["type"],
                "version": _WS_VERSION,
                "payload": event["payload"],
            }
            await websocket.send_text(json.dumps(envelope))

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected.")
    except Exception as exc:
        logger.warning("WebSocket error: %s", exc)
    finally:
        event_bus.unsubscribe(q)
        logger.info("WebSocket handler cleaned up. Active subscribers: %d",
                    event_bus.subscriber_count())
