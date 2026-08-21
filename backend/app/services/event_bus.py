"""
Event bus — simple in-memory broadcast channel for WebSocket events.

All domain events (simulation tick, decision, valve, feedback) are published
here. WebSocket handlers subscribe and relay to connected clients.

RULES:
  - No business logic here. Publish-only.
  - Reconnects do not corrupt backend state (state lives in SimulationService).
  - Each WebSocket handler registers a queue; events are delivered to all.

Source of truth: docs/04_BACKEND_SCHEMA.docx §9 (WebSocket contract)
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

logger = logging.getLogger(__name__)


class EventBus:
    """
    Broadcast channel for simulation domain events.

    Subscribers register async queues. The bus delivers to all queues.
    """

    def __init__(self) -> None:
        self._subscribers: list[asyncio.Queue] = []

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        self._subscribers.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        try:
            self._subscribers.remove(q)
        except ValueError:
            pass

    async def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        """Broadcast an event to all subscribers."""
        message = {"type": event_type, "payload": payload}
        dead = []
        for q in self._subscribers:
            try:
                q.put_nowait(message)
            except asyncio.QueueFull:
                logger.warning("EventBus: subscriber queue full, dropping event %s", event_type)
            except Exception as exc:
                logger.warning("EventBus: subscriber error: %s", exc)
                dead.append(q)
        for q in dead:
            self.unsubscribe(q)

    def subscriber_count(self) -> int:
        return len(self._subscribers)


# Global singleton
event_bus = EventBus()
