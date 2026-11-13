import asyncio
import base64
import json
import ssl
import threading
import time
import webbrowser
import cv2
import numpy as np
from pathlib import Path
from aiohttp import web
import settings
from core.liveness_detection_engine import LivenessDetectionEngine


class WebServer:
    """Serve the browser UI and coordinate one shared live detection pipeline.

    The aiohttp loop runs in a server thread; model loading and engine execution
    use separate daemon threads. Input, output, models, engine references, and
    settings.config are shared across connections, without session isolation.
    """
    def __init__(self, stop_event, video_input, web_output):
        """Store the process stop event, WebSocketInput, and WebOutput; register routes.

        Initialize shared engine/model references and readiness state without
        starting threads. Construction returns None.
        """
        self.stop_event = stop_event
        self.video_input = video_input
        self.web_output = web_output
        self.static_dir = Path(__file__).parent / "static"
        self.sounds_dir = Path(__file__).parent / "sounds"

        self.app = web.Application()
        self._setup_routes()
        self.server_thread = None
        self.loop = None
        self.engine = None
        self.engine_thread = None

        self._modules = None
        self._modules_ready = threading.Event()

    def _setup_routes(self):
        self.app.router.add_get('/', self._serve_index)
        self.app.router.add_static('/static', self.static_dir)
        self.app.router.add_static('/sounds', self.sounds_dir)
        self.app.router.add_get('/ws', self._websocket_handler)

    async def _serve_index(self, request):
        return web.FileResponse(self.static_dir / 'index.html')

    async def _websocket_handler(self, request):
        """Upgrade an aiohttp request and return its WebSocketResponse on normal exit.

        Read session metadata from the query, replace the shared output connection,
        and synchronously start an engine on the server loop. TEXT messages carry
        base64 image frames plus dimensions, or a reset command that restarts the
        engine with the same metadata before sending reset_ack. Invalid images are
        ignored; JSON/dispatch errors propagate without the trailing cleanup.
        Normal loop exit stops the shared engine and clears the output connection.
        """
        session_name = self._read_session_name(request)
        deepfake_label = self._read_deepfake_label(request)
        ws = web.WebSocketResponse()
        await ws.prepare(request)

        self.web_output.set_connection(ws, self.loop)
        self._start_engine(session_name, deepfake_label)

        async for msg in ws:
            if msg.type == web.WSMsgType.TEXT:
                data = json.loads(msg.data)

                if data.get('type') == 'reset':
                    self._stop_engine()
                    self.video_input.reset()
                    self._start_engine(session_name, deepfake_label)
                    await ws.send_json({'type': 'reset_ack'})
                    continue

                if data.get('type') == 'frame':
                    frame = self._decode_frame(data.get('frame', ''))
                    if frame is not None:
                        self.video_input.put_frame(frame, data.get('width', 640), data.get('height', 480))

            elif msg.type == web.WSMsgType.ERROR:
                break

        self._stop_engine()
        self.web_output.set_connection(None, None)
        return ws

    def _start_engine(self, session_name, deepfake_label):
        """Configure output for a session name/label and start a daemon engine thread.

        Mutate global settings/output paths, block the calling server loop until
        models are ready, then reset and reuse those models in a fresh engine with
        its own stop event. Return None; startup errors propagate. A loader failure
        leaves the readiness wait blocked indefinitely. No prior engine is stopped
        here, and no readiness message is sent to the browser.
        """
        settings.set_live_session_output(session_name, deepfake_label)
        self._modules_ready.wait()
        for m in self._modules:
            m.reset()
        self.engine = LivenessDetectionEngine(
            video_input=self.video_input,
            output_modules=[self.web_output],
            stop_event=threading.Event(),
            web_output=self.web_output,
            modules=self._modules,
        )
        self.engine_thread = threading.Thread(target=self.engine.run, daemon=True)
        self.engine_thread.start()

    @staticmethod
    def _read_session_name(request):
        return request.rel_url.query.get("session_name", "")

    @staticmethod
    def _read_deepfake_label(request):
        label = request.rel_url.query.get("deepfake_label", "")
        return label if label in ('real', 'fake') else None

    def _stop_engine(self):
        """Request shared engine/input shutdown, then reset input for reuse; return None.

        Join the engine thread for at most two seconds on the caller's thread.
        A surviving thread can still use the input/models after reset; engine
        references are retained. This does not set the process stop event.
        """
        if self.engine:
            self.engine.stop_event.set()
        self.video_input.stop()
        if self.engine_thread and self.engine_thread.is_alive():
            self.engine_thread.join(timeout=2.0)
        self.video_input.reset()

    def _decode_frame(self, frame_b64):
        """Decode base64 image bytes into an OpenCV BGR array, or None on failure.

        Called on the server loop; decoding exceptions and unreadable images are
        discarded without an error response or shared-state changes.
        """
        try:
            img_data = base64.b64decode(frame_b64)
            nparr = np.frombuffer(img_data, np.uint8)
            return cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        except Exception:
            return None

    def _run_server(self):
        """Create the server thread's asyncio loop and serve configured HTTPS routes.

        Load src/cert.pem and src/key.pem, bind the configured host/port, then run
        until the loop is stopped. Return None on normal exit; setup errors escape
        the thread. AppRunner cleanup and loop closure are not performed here.
        """
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        runner = web.AppRunner(self.app)
        self.loop.run_until_complete(runner.setup())

        ssl_context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        cert_path = Path(__file__).resolve().parent.parent / "cert.pem"
        key_path = Path(__file__).resolve().parent.parent / "key.pem"
        ssl_context.load_cert_chain(str(cert_path), str(key_path))

        site = web.TCPSite(
            runner,
            settings.config.web_host,
            settings.config.web_port,
            ssl_context=ssl_context
        )

        self.loop.run_until_complete(site.start())
        self.loop.run_forever()

    def _init_modules(self):
        """Load shared models in a daemon thread and signal readiness; return None.

        Publish the module tuple only after loading succeeds. Exceptions escape
        the thread and leave _modules_ready unset; no browser error is sent.
        """
        self._modules = LivenessDetectionEngine.load_modules()
        self._modules_ready.set()
        print("All detection modules initialized")

    def start(self):
        """Launch model/server daemon threads and open the configured URL; return None.

        A third daemon thread opens the browser after one second, without waiting
        for HTTPS binding or model readiness. Startup failures in these threads
        are not reported to the caller.
        """
        threading.Thread(target=self._init_modules, daemon=True).start()

        self.server_thread = threading.Thread(target=self._run_server, daemon=True)
        self.server_thread.start()

        url = f"https://{settings.config.web_host}:{settings.config.web_port}"
        print(f"Web server started on URL: {url}")

        def open_browser():
            time.sleep(1)
            webbrowser.open(url)
        threading.Thread(target=open_browser, daemon=True).start()

    def stop(self):
        """Stop the shared engine, set the process event, and request loop stop.

        Return None without joining the server thread, cleaning up its AppRunner,
        closing sockets, or releasing the shared interactive detector. Loop stop
        is scheduled across threads and cannot interrupt a blocked readiness wait.
        The current src/run.py entry point does not call this method on shutdown.
        """
        self._stop_engine()
        self.stop_event.set()
        if self.loop:
            self.loop.call_soon_threadsafe(self.loop.stop)
        print("Web server stopped.")
