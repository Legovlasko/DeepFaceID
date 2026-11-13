import asyncio


class WebOutput:
    """Bridge engine-thread result dictionaries to the server's asyncio loop.

    Hold one mutable WebSocket/loop pair shared across sessions, without locks
    or session identifiers. start, put_frame, and stop are output-protocol
    no-ops: no video is sent and stopping neither closes nor clears the socket.
    Queued sends consult the current connection, so replacement can redirect
    an earlier session's result.
    """
    def __init__(self):
        self.ws = None
        self.loop = None

    def set_connection(self, ws, loop):
        """Replace the shared socket/asyncio loop references; return None.

        The server passes (None, None) to detach. Do not close the old socket,
        cancel queued sends, or synchronize with the engine thread.
        """
        self.ws = ws
        self.loop = loop

    def start(self):
        pass

    def put_frame(self, frame, frame_count, action_message):
        pass

    def put_overlay(self, overlay_data):
        """Schedule a JSON-ready result dict from the engine thread; return None.

        Drop it if a socket/loop is missing; otherwise submit a coroutine to the
        server loop without copying data or retaining/waiting on its Future.
        Scheduling errors, including a closed loop, can propagate to the caller.
        """
        if self.ws and self.loop:
            asyncio.run_coroutine_threadsafe(self._send_overlay(overlay_data), self.loop)

    async def _send_overlay(self, overlay_data):
        """Send the dict as JSON on the server loop using the current socket.

        Return None and drop data when detached/closed; suppress send exceptions
        without retry or acknowledgement. The connection may have changed since
        put_overlay scheduled this coroutine.
        """
        if self.ws and not self.ws.closed:
            try:
                await self.ws.send_json(overlay_data)
            except Exception:
                pass

    def stop(self):
        pass
