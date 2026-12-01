"""Starlette + Uvicorn web server for the JavaScript Two-Way Sign Language Translator UI."""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Optional

import cv2
import numpy as np
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect
import uvicorn

from gesture_engine import HAND_CONNECTIONS, GestureEngine
from signs_config import EXTRA_LANDMARK_SIGNS, GOOGLE_GESTURE_MAP, VOICE_TO_SIGN_GUIDE

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

_gesture_engine: Optional[GestureEngine] = None
_camera_lock = asyncio.Lock()
_server_cam_session = 0


@asynccontextmanager
async def lifespan(_app: Starlette) -> AsyncIterator[None]:
    """Initialize MediaPipe GestureEngine on startup and release on shutdown."""
    global _gesture_engine
    _gesture_engine = GestureEngine()
    try:
        yield
    finally:
        if _gesture_engine is not None:
            _gesture_engine.close()
            _gesture_engine = None


async def index(_request: Request) -> FileResponse:
    """Serve the main JavaScript frontend."""
    return FileResponse(STATIC_DIR / "index.html")


async def get_signs(_request: Request) -> JSONResponse:
    """Return all configured signs, voice guide, and hand bone connections."""
    google_signs = [
        {"name": name, **info} for name, info in GOOGLE_GESTURE_MAP.items()
    ]
    extra_signs = list(EXTRA_LANDMARK_SIGNS.values())
    return JSONResponse(
        {
            "google_signs": google_signs,
            "extra_signs": extra_signs,
            "voice_guide": VOICE_TO_SIGN_GUIDE,
            "hand_connections": [list(pair) for pair in HAND_CONNECTIONS],
        }
    )


async def gesture_ws(websocket: WebSocket) -> None:
    """Receive JPEG webcam frames over WebSocket and return MediaPipe detections."""
    await websocket.accept()
    try:
        while True:
            frame_bytes = await websocket.receive_bytes()
            if _gesture_engine is None:
                await websocket.send_json({"error": "Gesture engine not initialized."})
                continue

            np_buf = np.frombuffer(frame_bytes, dtype=np.uint8)
            frame_bgr = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
            if frame_bgr is None:
                continue

            result = await asyncio.to_thread(_gesture_engine.recognize_json, frame_bgr)
            await websocket.send_json(result)
    except WebSocketDisconnect:
        pass


async def server_camera_ws(websocket: WebSocket) -> None:
    """Fallback: stream OpenCV VideoCapture(0) frames + detections to browser."""
    global _server_cam_session
    await websocket.accept()
    _server_cam_session += 1
    my_session = _server_cam_session

    def _open_camera() -> cv2.VideoCapture:
        capture = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not capture.isOpened():
            capture.release()
            capture = cv2.VideoCapture(0)
        if capture.isOpened():
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        return capture

    async with _camera_lock:
        if my_session != _server_cam_session:
            await websocket.close()
            return

        cap = await asyncio.to_thread(_open_camera)
        if not cap.isOpened():
            await websocket.send_json(
                {"error": "Server camera (index 0) could not be opened."}
            )
            await websocket.close()
            return

        try:
            while my_session == _server_cam_session:
                ret, frame = await asyncio.to_thread(cap.read)
                if not ret or frame is None:
                    await asyncio.sleep(0.05)
                    continue

                flipped = cv2.flip(frame, 1)
                if _gesture_engine is not None:
                    annotated, category_name, score, sign_info = await asyncio.to_thread(
                        _gesture_engine.process_frame, flipped
                    )
                else:
                    annotated, category_name, score, sign_info = flipped, "None", 0.0, None

                ok, encoded = cv2.imencode(
                    ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 75]
                )
                if not ok:
                    continue

                b64_img = base64.b64encode(encoded.tobytes()).decode("ascii")
                await websocket.send_json(
                    {
                        "image": f"data:image/jpeg;base64,{b64_img}",
                        "category_name": category_name,
                        "confidence": round(float(score), 4),
                        "sign_info": sign_info,
                    }
                )
                await asyncio.sleep(0.03)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            await asyncio.to_thread(cap.release)


routes = [
    Route("/", index),
    Route("/api/signs", get_signs),
    WebSocketRoute("/ws/gesture", gesture_ws),
    WebSocketRoute("/ws/server_camera", server_camera_ws),
    Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"),
]

app = Starlette(routes=routes, lifespan=lifespan)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
