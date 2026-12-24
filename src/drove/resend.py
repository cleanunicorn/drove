"""Send a request again, once, when the model dies before its reply is complete.

Nothing of a cut-off reply is kept and none of its tools have run, so the same messages
can be sent again: the server starts the model for them. Shared by every chat client.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

import httpx

from drove.startup_errors import OUT_OF_MEMORY

# A model that dies twice this close together would only die again.
DEATH_WINDOW_SECONDS = 600.0
# A server that is shutting down may still accept a request, so do not send it at once.
RESEND_DELAY_SECONDS = 1.0
_MAX_DELAY_SECONDS = 5.0
# How long a resend waits for a restarting server to accept connections.
RECONNECT_SECONDS = 60.0


class ModelLostError(RuntimeError):
    """The model died, or its connection dropped, before the reply was complete."""


# What a request ends with when its model, or the server in front of it, went away.
MODEL_LOST_ERRORS = (ModelLostError, httpx.NetworkError, httpx.RemoteProtocolError)

type Notify = Callable[[str, bool], Awaitable[None]]


def _notice(error: Exception) -> str:
    if not isinstance(error, ModelLostError):
        return "Lost the connection to the server. Reconnecting to send the request again."
    cause = " (out of memory)" if OUT_OF_MEMORY.reason in str(error) else ""
    return f"The model stopped{cause}. Restarting it and sending the request again."


class Resend:
    """The resends of one chat, which share a limit.

    *notify* receives a short notice, and whether output already shown is now void.
    """

    def __init__(self, notify: Notify) -> None:
        self._notify = notify
        self._deaths: list[float] = []
        self._announced: float | None = None  # the death the last notice was about
        self._reached = False

    async def run[T](
        self,
        request: Callable[[], Awaitable[T]],
        discard: Callable[[], Awaitable[bool]] | None = None,
    ) -> T:
        """Await *request*, and once more if its model dies before the reply is complete.

        *discard* drops the partial reply and returns whether any of it was shown.
        """
        started = time.monotonic()
        try:
            reply = await request()
        except Exception as error:
            if not self._may_resend(error, started):
                raise
            notice = _notice(error)
        else:
            self._reached = True
            return reply
        shown = discard is not None and await discard()
        if self._announced != self._deaths[-1]:
            self._announced = self._deaths[-1]
            await self._notify(notice, shown)
        deadline = time.monotonic() + RECONNECT_SECONDS
        delay = RESEND_DELAY_SECONDS
        while True:
            await asyncio.sleep(delay)
            started = time.monotonic()
            try:
                return await request()
            except httpx.ConnectError:
                # Refused: the server is still restarting, and nothing was sent.
                if time.monotonic() >= deadline:
                    raise
                if discard is not None:
                    await discard()
                delay = min(delay * 2, _MAX_DELAY_SECONDS)
            except Exception as error:
                self._may_resend(error, started)  # a second death counts toward the limit
                raise

    def _may_resend(self, error: Exception, started: float) -> bool:
        """Record a death and return whether it is the only recent one.

        A request *started* before the last death was lost in that same one: subagents
        can run side by side, and all of them lose the model together.

        Errors from a live server never count: rejected requests, failed starts, timeouts.
        """
        if not isinstance(error, MODEL_LOST_ERRORS):
            return False
        if isinstance(error, httpx.ConnectError) and not self._reached:
            return False  # never connected: more likely a wrong address than a restart
        self._reached = True
        now = time.monotonic()
        self._deaths = [at for at in self._deaths if now - at < DEATH_WINDOW_SECONDS]
        if not self._deaths or started >= self._deaths[-1]:
            self._deaths.append(now)
        return len(self._deaths) == 1
