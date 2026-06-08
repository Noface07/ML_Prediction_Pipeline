"""
Prediction Service — MQTT Client.

Uses aiomqtt with reconnect loop and exponential backoff.
All publish calls are fire-and-forget from the async event loop.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Callable

import aiomqtt

from prediction_service.config import settings
from prediction_service.logger import get_logger, log

logger = get_logger(__name__)

TOPICS = [
    ("predict/req/#", 1),
    ("service/control", 1),
]


class MQTTClient:
    def __init__(self) -> None:
        self._client: aiomqtt.Client | None = None
        self._connected = asyncio.Event()
        self._publish_lock = asyncio.Lock()

    async def publish(self, topic: str, payload: dict | str | bytes, qos: int = 1) -> None:
        """Publish a JSON message. Non-blocking; silently drops if not connected."""
        if not self._connected.is_set():
            log(logger, "warning", f"Publish skipped (not connected): {topic}")
            return
        if isinstance(payload, (dict, list)):
            data = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        elif isinstance(payload, str):
            data = payload.encode("utf-8")
        else:
            data = payload
        try:
            if self._client:
                await self._client.publish(topic, data, qos=qos)
        except Exception as exc:
            log(logger, "error", f"Publish failed on {topic}: {exc}")

    async def run(
        self,
        message_handler: Callable[[str, bytes], Any],
        control_handler: Callable[[dict], Any],
        shutdown_event: asyncio.Event,
    ) -> None:
        """Main loop: connect with backoff, subscribe, dispatch messages."""
        backoff = 1
        max_backoff = 60

        while not shutdown_event.is_set():
            dispatch_task: asyncio.Task | None = None
            try:
                log(logger, "info", f"Connecting to MQTT broker at {settings.mqtt_host}:{settings.mqtt_port}")
                async with aiomqtt.Client(
                    hostname=settings.mqtt_host,
                    port=settings.mqtt_port,
                    username=settings.MQTT_USERNAME,
                    password=settings.MQTT_PASSWORD,
                    identifier=settings.MQTT_CLIENT_ID,
                    keepalive=settings.MQTT_KEEPALIVE,
                ) as client:
                    self._client = client
                    self._connected.set()
                    backoff = 1  # reset on successful connect
                    log(logger, "info", "MQTT connected")

                    # Subscribe
                    for topic, qos in TOPICS:
                        await client.subscribe(topic, qos=qos)
                        log(logger, "info", f"Subscribed to {topic} (QoS {qos})")

                    # Message dispatch loop — Python 3.10 compatible
                    async def _dispatch() -> None:
                        async for message in client.messages:
                            if shutdown_event.is_set():
                                break
                            topic_str = str(message.topic)
                            payload_bytes = bytes(message.payload)
                            if topic_str == "service/control":
                                asyncio.create_task(
                                    _handle_control(payload_bytes, control_handler)
                                )
                            elif topic_str.startswith("predict/req/"):
                                asyncio.create_task(
                                    message_handler(topic_str, payload_bytes)
                                )

                    dispatch_task = asyncio.create_task(_dispatch())
                    # Wait for shutdown signal or dispatch to finish
                    done, _ = await asyncio.wait(
                        [dispatch_task, asyncio.create_task(shutdown_event.wait())],
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if dispatch_task not in done:
                        dispatch_task.cancel()

            except asyncio.CancelledError:
                break
            except Exception as exc:
                self._connected.clear()
                self._client = None
                if dispatch_task and not dispatch_task.done():
                    dispatch_task.cancel()
                log(logger, "error", f"MQTT disconnected: {exc}. Retrying in {backoff}s")
                try:
                    await asyncio.wait_for(shutdown_event.wait(), timeout=backoff)
                    break  # shutdown requested during backoff
                except asyncio.TimeoutError:
                    pass
                backoff = min(backoff * 2, max_backoff)

        self._connected.clear()
        log(logger, "info", "MQTT client loop exited")


async def _handle_control(payload_bytes: bytes, control_handler: Callable) -> None:
    try:
        msg = json.loads(payload_bytes.decode("utf-8", errors="replace"))
        await control_handler(msg)
    except Exception as exc:
        log(logger, "error", f"Control handler error: {exc}", exc_info=True)


async def _watch_shutdown(shutdown_event: asyncio.Event) -> None:
    await shutdown_event.wait()
