"""MediaPipe Gesture Recognizer engine with custom landmark fallback signs."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from model_downloader import ensure_model_exists
from signs_config import EXTRA_LANDMARK_SIGNS, GOOGLE_GESTURE_MAP, FingerPattern

# Standard 21-landmark hand bone connections for direct OpenCV rendering.
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
)

FINGERTIP_INDICES = {4, 8, 12, 16, 20}


def _distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Compute Euclidean distance between two 2D points."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


class GestureEngine:
    """Runs MediaPipe GestureRecognizer and maps outputs to sign metadata."""

    MIN_GESTURE_SCORE = 0.60

    def __init__(
        self,
        num_hands: int = 1,
        min_hand_detection_confidence: float = 0.65,
    ) -> None:
        model_path = ensure_model_exists()
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.GestureRecognizerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=min_hand_detection_confidence,
        )
        self._recognizer = vision.GestureRecognizer.create_from_options(options)

    def close(self) -> None:
        """Release underlying MediaPipe recognizer resources."""
        if self._recognizer is not None:
            self._recognizer.close()
            self._recognizer = None

    def __enter__(self) -> "GestureEngine":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @staticmethod
    def _to_pixel_points(
        landmarks: Sequence[Any], width: int, height: int
    ) -> list[Tuple[int, int]]:
        """Convert normalized landmarks to clamped pixel coordinates."""
        points: list[Tuple[int, int]] = []
        for lm in landmarks:
            x = max(0, min(width - 1, int(lm.x * width)))
            y = max(0, min(height - 1, int(lm.y * height)))
            points.append((x, y))
        return points

    @classmethod
    def _draw_hand_landmarks(
        cls, frame_bgr: Any, landmarks: Sequence[Any]
    ) -> None:
        """Draw 21 hand landmarks and bone connections directly onto frame_bgr."""
        height, width = frame_bgr.shape[:2]
        points = cls._to_pixel_points(landmarks, width, height)

        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(
                frame_bgr,
                points[start_idx],
                points[end_idx],
                (0, 230, 160),
                2,
                cv2.LINE_AA,
            )

        for idx, pt in enumerate(points):
            is_tip = idx in FINGERTIP_INDICES
            radius = 6 if is_tip else 4
            color = (255, 190, 0) if is_tip else (255, 255, 255)
            cv2.circle(frame_bgr, pt, radius, color, -1, cv2.LINE_AA)
            cv2.circle(frame_bgr, pt, radius, (30, 30, 30), 1, cv2.LINE_AA)

    @staticmethod
    def _extract_finger_pattern(
        landmarks: Sequence[Any], width: int, height: int
    ) -> FingerPattern:
        """Return (Thumb, Index, Middle, Ring, Pinky) extension tuple as 0/1 ints."""
        pts = [(lm.x * width, lm.y * height) for lm in landmarks]
        wrist = pts[0]

        # Thumb: extended when tip (4) sits clearly outside the palm compared to MCP (2)
        # relative to pinky MCP (17) and middle MCP (9). Works for left/right and mirrored frames.
        thumb_extended = (
            _distance(pts[4], pts[17]) > _distance(pts[2], pts[17]) * 1.15
            and _distance(pts[4], pts[5]) > _distance(pts[3], pts[5]) * 1.05
        )

        # Index (8 vs 6), Middle (12 vs 10), Ring (16 vs 14), Pinky (20 vs 18):
        # extended when fingertip is farther from wrist than its PIP joint.
        finger_pairs = ((8, 6), (12, 10), (16, 14), (20, 18))
        other_fingers = [
            1 if _distance(wrist, pts[tip]) > _distance(wrist, pts[pip]) * 1.05 else 0
            for tip, pip in finger_pairs
        ]

        return (1 if thumb_extended else 0, *other_fingers)  # type: ignore[return-value]

    def _recognize(
        self, frame_bgr: Any
    ) -> Tuple[Any, str, float, Optional[Dict[str, str]]]:
        """Run MediaPipe recognition and resolve either Google or custom landmark signs."""
        height, width = frame_bgr.shape[:2]
        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._recognizer.recognize(mp_image)

        category_name = "None"
        score = 0.0
        if result.gestures and result.gestures[0]:
            top_gesture = result.gestures[0][0]
            category_name = top_gesture.category_name
            score = float(top_gesture.score)

        if category_name != "None" and score >= self.MIN_GESTURE_SCORE:
            sign_info = GOOGLE_GESTURE_MAP.get(category_name)
            if sign_info is not None:
                return result, category_name, score, sign_info

        if category_name == "None" and result.hand_landmarks:
            finger_pattern = self._extract_finger_pattern(
                result.hand_landmarks[0], width, height
            )
            extra_sign = EXTRA_LANDMARK_SIGNS.get(finger_pattern)
            if extra_sign is not None:
                hand_score = 0.85
                if result.handedness and result.handedness[0]:
                    hand_score = float(result.handedness[0][0].score)
                return result, extra_sign["name"], hand_score, extra_sign

        return result, "None", 0.0, None

    def process_frame(
        self, frame_bgr: Any
    ) -> Tuple[Any, str, float, Optional[Dict[str, str]]]:
        """Process a BGR image frame and return annotated frame plus detected sign."""
        annotated_frame = frame_bgr.copy()
        result, category_name, score, sign_info = self._recognize(frame_bgr)

        if result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                self._draw_hand_landmarks(annotated_frame, hand_landmarks)

        return annotated_frame, category_name, score, sign_info

    def recognize_json(self, frame_bgr: Any) -> Dict[str, Any]:
        """Process a BGR image frame and return JSON-serializable detection data."""
        result, category_name, score, sign_info = self._recognize(frame_bgr)
        landmarks: list[list[float]] = []
        if result.hand_landmarks:
            landmarks = [
                [round(float(lm.x), 4), round(float(lm.y), 4)]
                for lm in result.hand_landmarks[0]
            ]

        return {
            "category_name": category_name,
            "confidence": round(score, 4),
            "sign_info": sign_info,
            "landmarks": landmarks,
        }
