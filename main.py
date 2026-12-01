"""Main CustomTkinter application for the Two-Way Sign Language Translator."""

from __future__ import annotations

from datetime import datetime
import time
from typing import Any, Dict, Optional

import customtkinter as ctk
import cv2
from PIL import Image

from audio_manager import listen_microphone_async, speak_text_async
from gesture_engine import GestureEngine
from signs_config import EXTRA_LANDMARK_SIGNS, GOOGLE_GESTURE_MAP

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class SignLanguageTranslatorApp(ctk.CTk):
    """Desktop GUI combining Sign-to-Voice (MediaPipe) and Voice-to-Sign."""

    VIDEO_WIDTH = 600
    VIDEO_HEIGHT = 420
    HOLD_DURATION_SECONDS = 1.2
    DETECTION_GRACE_SECONDS = 0.25
    FRAME_INTERVAL_MS = 15

    def __init__(self) -> None:
        super().__init__()

        self.title("Two-Way Sign Language Translator (Powered by Google MediaPipe AI)")
        self.geometry("1280x760")
        self.minsize(1160, 700)

        self._is_running = True
        self._after_id: Optional[str] = None
        self._current_ctk_image: Optional[ctk.CTkImage] = None

        # Hold-to-speak state tracking
        self._held_sign_name: Optional[str] = None
        self._hold_start_time: Optional[float] = None
        self._last_valid_sign_time: float = 0.0
        self._spoken_for_current_hold: bool = False
        self._last_spoken_sentence: str = ""

        # Initialize AI engine and webcam
        self.gesture_engine: Optional[GestureEngine] = None
        self._engine_error: Optional[str] = None
        try:
            self.gesture_engine = GestureEngine()
        except Exception as exc:
            self._engine_error = str(exc)

        self.cap = cv2.VideoCapture(0)
        if self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.VIDEO_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.VIDEO_HEIGHT)

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._schedule_next_frame()

    def _build_ui(self) -> None:
        """Build the two-column Track 1 (left) and Track 2 (right) layout."""
        self.grid_columnconfigure(0, weight=1, uniform="col")
        self.grid_columnconfigure(1, weight=1, uniform="col")
        self.grid_rowconfigure(0, weight=1)

        self._build_left_track()
        self._build_right_track()

    def _build_left_track(self) -> None:
        """Build Track 1: Sign-to-Voice panel."""
        left_frame = ctk.CTkFrame(self, corner_radius=12)
        left_frame.grid(row=0, column=0, padx=(14, 7), pady=14, sticky="nsew")
        left_frame.grid_columnconfigure(0, weight=1)
        left_frame.grid_rowconfigure(4, weight=1)

        header = ctk.CTkLabel(
            left_frame,
            text="TRACK 1: SIGN TO VOICE  (Deaf/Mute User → Speaker)",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color="#60A5FA",
        )
        header.grid(row=0, column=0, padx=14, pady=(10, 6), sticky="w")

        # Live webcam feed container
        video_container = ctk.CTkFrame(
            left_frame,
            width=self.VIDEO_WIDTH,
            height=self.VIDEO_HEIGHT,
            fg_color="#0F172A",
            corner_radius=10,
        )
        video_container.grid(row=1, column=0, padx=14, pady=(0, 8))
        video_container.grid_propagate(False)

        self.video_label = ctk.CTkLabel(
            video_container,
            text=self._initial_camera_message(),
            width=self.VIDEO_WIDTH,
            height=self.VIDEO_HEIGHT,
            font=ctk.CTkFont(size=14),
            text_color="#CBD5E1",
        )
        self.video_label.place(relx=0.5, rely=0.5, anchor="center")

        # Model badge + Hold progress bar
        status_frame = ctk.CTkFrame(left_frame, fg_color="transparent")
        status_frame.grid(row=2, column=0, padx=14, pady=(0, 8), sticky="ew")
        status_frame.grid_columnconfigure(0, weight=1)

        badge_row = ctk.CTkFrame(status_frame, fg_color="transparent")
        badge_row.grid(row=0, column=0, sticky="ew")
        badge_row.grid_columnconfigure(0, weight=1)

        self.model_badge_label = ctk.CTkLabel(
            badge_row,
            text="Google Gesture Recognizer | Confidence: 0%",
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#1E293B",
            text_color="#34D399",
            corner_radius=6,
            padx=10,
            pady=4,
        )
        self.model_badge_label.grid(row=0, column=0, sticky="w")

        self.hold_prompt_label = ctk.CTkLabel(
            badge_row,
            text="Hold Sign Steady (1.2s) to Speak",
            font=ctk.CTkFont(size=12),
            text_color="#94A3B8",
        )
        self.hold_prompt_label.grid(row=0, column=1, sticky="e")

        self.hold_progress = ctk.CTkProgressBar(
            status_frame,
            height=10,
            corner_radius=5,
            progress_color="#10B981",
        )
        self.hold_progress.set(0.0)
        self.hold_progress.grid(row=1, column=0, pady=(6, 0), sticky="ew")

        # High-contrast Spoken Output Card
        output_card = ctk.CTkFrame(
            left_frame,
            fg_color="#1E293B",
            border_width=2,
            border_color="#3B82F6",
            corner_radius=10,
        )
        output_card.grid(row=3, column=0, padx=14, pady=(0, 8), sticky="ew")
        output_card.grid_columnconfigure(1, weight=1)

        self.output_emoji_label = ctk.CTkLabel(
            output_card,
            text="🤟",
            font=ctk.CTkFont(size=40),
            width=64,
        )
        self.output_emoji_label.grid(row=0, column=0, padx=(14, 10), pady=10)

        self.output_sentence_label = ctk.CTkLabel(
            output_card,
            text="Show a sign to the camera to speak...",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color="#F8FAFC",
            anchor="w",
            justify="left",
            wraplength=360,
        )
        self.output_sentence_label.grid(row=0, column=1, padx=(0, 10), pady=10, sticky="ew")

        self.speak_again_btn = ctk.CTkButton(
            output_card,
            text="🔊 Speak Again",
            width=125,
            height=38,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#2563EB",
            hover_color="#1D4ED8",
            command=self._on_speak_again,
        )
        self.speak_again_btn.grid(row=0, column=2, padx=(0, 12), pady=10)

        # Scrollable Conversation History log
        history_container = ctk.CTkFrame(left_frame, fg_color="#0F172A", corner_radius=10)
        history_container.grid(row=4, column=0, padx=14, pady=(0, 12), sticky="nsew")
        history_container.grid_columnconfigure(0, weight=1)
        history_container.grid_rowconfigure(1, weight=1)

        history_title = ctk.CTkLabel(
            history_container,
            text="Conversation History",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#94A3B8",
        )
        history_title.grid(row=0, column=0, padx=10, pady=(6, 2), sticky="w")

        self.history_textbox = ctk.CTkTextbox(
            history_container,
            font=ctk.CTkFont(size=12),
            fg_color="#0F172A",
            text_color="#E2E8F0",
            wrap="word",
            height=80,
        )
        self.history_textbox.grid(row=1, column=0, padx=8, pady=(0, 8), sticky="nsew")
        self.history_textbox.configure(state="disabled")

    def _build_right_track(self) -> None:
        """Build Track 2: Voice-to-Sign panel and Supported Signs Cheat Sheet."""
        right_frame = ctk.CTkFrame(self, corner_radius=12)
        right_frame.grid(row=0, column=1, padx=(7, 14), pady=14, sticky="nsew")
        right_frame.grid_columnconfigure(0, weight=1)
        right_frame.grid_rowconfigure(5, weight=1)

        header = ctk.CTkLabel(
            right_frame,
            text="TRACK 2: VOICE TO SIGN  (Hearing User → Deaf User)",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color="#34D399",
        )
        header.grid(row=0, column=0, padx=14, pady=(10, 8), sticky="w")

        # Mic button + status
        mic_frame = ctk.CTkFrame(right_frame, fg_color="transparent")
        mic_frame.grid(row=1, column=0, padx=14, pady=(0, 8), sticky="ew")
        mic_frame.grid_columnconfigure(0, weight=1)

        self.mic_button = ctk.CTkButton(
            mic_frame,
            text="🎤 Tap to Speak (Hearing Person)",
            height=52,
            font=ctk.CTkFont(size=17, weight="bold"),
            fg_color="#059669",
            hover_color="#047857",
            corner_radius=10,
            command=self._on_tap_to_speak,
        )
        self.mic_button.grid(row=0, column=0, sticky="ew")

        self.stt_status_label = ctk.CTkLabel(
            mic_frame,
            text="Ready to listen",
            font=ctk.CTkFont(size=13),
            text_color="#94A3B8",
        )
        self.stt_status_label.grid(row=1, column=0, pady=(6, 0), sticky="w")

        # Spoken Text Box
        spoken_card = ctk.CTkFrame(
            right_frame,
            fg_color="#0F172A",
            border_width=1,
            border_color="#334155",
            corner_radius=10,
        )
        spoken_card.grid(row=2, column=0, padx=14, pady=(0, 8), sticky="ew")
        spoken_card.grid_columnconfigure(0, weight=1)

        spoken_title = ctk.CTkLabel(
            spoken_card,
            text="Spoken Text Box",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#94A3B8",
        )
        spoken_title.grid(row=0, column=0, padx=12, pady=(8, 2), sticky="w")

        self.spoken_text_label = ctk.CTkLabel(
            spoken_card,
            text="Tap the microphone button and speak...",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color="#F8FAFC",
            anchor="w",
            justify="left",
            wraplength=540,
        )
        self.spoken_text_label.grid(row=1, column=0, padx=12, pady=(2, 12), sticky="ew")

        # Visual Sign Card
        visual_card = ctk.CTkFrame(
            right_frame,
            fg_color="#1E293B",
            border_width=2,
            border_color="#10B981",
            corner_radius=10,
        )
        visual_card.grid(row=3, column=0, padx=14, pady=(0, 10), sticky="ew")
        visual_card.grid_columnconfigure(1, weight=1)

        self.guide_emoji_label = ctk.CTkLabel(
            visual_card,
            text="✋",
            font=ctk.CTkFont(size=58),
            width=96,
        )
        self.guide_emoji_label.grid(row=0, column=0, rowspan=2, padx=(16, 12), pady=12)

        self.guide_sign_name_label = ctk.CTkLabel(
            visual_card,
            text="Visual Sign Card",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color="#34D399",
            anchor="w",
        )
        self.guide_sign_name_label.grid(row=0, column=1, padx=(0, 14), pady=(14, 2), sticky="ew")

        self.guide_howto_label = ctk.CTkLabel(
            visual_card,
            text="Speak keywords like hello, yes, no, thank, wait, help, water, coffee, doctor, bill, or bye.",
            font=ctk.CTkFont(size=14),
            text_color="#E2E8F0",
            anchor="w",
            justify="left",
            wraplength=420,
        )
        self.guide_howto_label.grid(row=1, column=1, padx=(0, 14), pady=(0, 14), sticky="ew")

        # Supported Signs Cheat Sheet
        cheat_header = ctk.CTkLabel(
            right_frame,
            text="📖 Supported Signs Cheat Sheet (11 Signs)",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#CBD5E1",
        )
        cheat_header.grid(row=4, column=0, padx=14, pady=(0, 4), sticky="w")

        cheat_sheet = ctk.CTkScrollableFrame(
            right_frame,
            fg_color="#0F172A",
            corner_radius=10,
        )
        cheat_sheet.grid(row=5, column=0, padx=14, pady=(0, 12), sticky="nsew")
        cheat_sheet.grid_columnconfigure(0, weight=1)

        self._populate_cheat_sheet(cheat_sheet)

    def _populate_cheat_sheet(self, container: ctk.CTkScrollableFrame) -> None:
        """Render all 7 Google Pre-Trained Signs and 4 Cafe/Medical Signs."""
        row_idx = 0

        row_idx = self._add_cheat_section_title(
            container, "Google Pre-Trained Signs (7)", row_idx
        )
        for sign_name, info in GOOGLE_GESTURE_MAP.items():
            row_idx = self._add_cheat_item(container, sign_name, info, row_idx)

        row_idx = self._add_cheat_section_title(
            container, "Extra Cafe & Medical Signs (4)", row_idx
        )
        for info in EXTRA_LANDMARK_SIGNS.values():
            row_idx = self._add_cheat_item(container, info["name"], info, row_idx)

    @staticmethod
    def _add_cheat_section_title(
        container: ctk.CTkScrollableFrame, title: str, row_idx: int
    ) -> int:
        label = ctk.CTkLabel(
            container,
            text=title,
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#60A5FA",
        )
        label.grid(row=row_idx, column=0, padx=8, pady=(6, 4), sticky="w")
        return row_idx + 1

    @staticmethod
    def _add_cheat_item(
        container: ctk.CTkScrollableFrame,
        sign_name: str,
        info: Dict[str, str],
        row_idx: int,
    ) -> int:
        card = ctk.CTkFrame(container, fg_color="#1E293B", corner_radius=8)
        card.grid(row=row_idx, column=0, padx=6, pady=3, sticky="ew")
        card.grid_columnconfigure(1, weight=1)

        emoji_lbl = ctk.CTkLabel(
            card,
            text=info["emoji"],
            font=ctk.CTkFont(size=24),
            width=42,
        )
        emoji_lbl.grid(row=0, column=0, rowspan=2, padx=(8, 6), pady=6)

        title_lbl = ctk.CTkLabel(
            card,
            text=f"{sign_name} [{info['category']}] — \"{info['sentence']}\"",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#F8FAFC",
            anchor="w",
            justify="left",
            wraplength=460,
        )
        title_lbl.grid(row=0, column=1, padx=(0, 8), pady=(6, 0), sticky="ew")

        howto_lbl = ctk.CTkLabel(
            card,
            text=f"How to sign: {info['how_to']}",
            font=ctk.CTkFont(size=11),
            text_color="#CBD5E1",
            anchor="w",
            justify="left",
            wraplength=460,
        )
        howto_lbl.grid(row=1, column=1, padx=(0, 8), pady=(0, 6), sticky="ew")

        return row_idx + 1

    def _initial_camera_message(self) -> str:
        """Return diagnostic message when camera or model isn't ready."""
        if self._engine_error:
            return f"Gesture Engine Error:\n{self._engine_error}"
        if not self.cap.isOpened():
            return "Webcam not detected.\nCheck camera connection and restart."
        return "Starting webcam..."

    def _schedule_next_frame(self) -> None:
        if self._is_running:
            self._after_id = self.after(
                self.FRAME_INTERVAL_MS, self._update_camera_frame
            )

    def _update_camera_frame(self) -> None:
        """Read a webcam frame, run gesture recognition, update feed & hold progress."""
        if not self._is_running:
            return

        if self.cap.isOpened() and self.gesture_engine is not None:
            ret, frame = self.cap.read()
            if ret and frame is not None:
                flipped = cv2.flip(frame, 1)
                annotated_bgr, category_name, score, sign_info = (
                    self.gesture_engine.process_frame(flipped)
                )

                self._render_video_frame(annotated_bgr)
                self._update_gesture_state(category_name, score, sign_info)

        self._schedule_next_frame()

    def _render_video_frame(self, frame_bgr: Any) -> None:
        """Convert BGR frame to CTkImage and display inside video_label."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.VIDEO_WIDTH, self.VIDEO_HEIGHT))
        pil_img = Image.fromarray(resized)
        ctk_img = ctk.CTkImage(
            light_image=pil_img,
            dark_image=pil_img,
            size=(self.VIDEO_WIDTH, self.VIDEO_HEIGHT),
        )
        self._current_ctk_image = ctk_img
        self.video_label.configure(image=ctk_img, text="")

    def _update_gesture_state(
        self,
        category_name: str,
        score: float,
        sign_info: Optional[Dict[str, str]],
    ) -> None:
        """Update confidence badge, hold progress bar, and trigger speech at 1.2s."""
        now = time.monotonic()
        confidence_pct = int(round(score * 100)) if sign_info else 0
        self.model_badge_label.configure(
            text=f"Google Gesture Recognizer | Confidence: {confidence_pct}%"
        )

        if sign_info is None or category_name == "None":
            if (
                self._held_sign_name is not None
                and now - self._last_valid_sign_time > self.DETECTION_GRACE_SECONDS
            ):
                self._held_sign_name = None
                self._hold_start_time = None
                self._spoken_for_current_hold = False
                self.hold_progress.set(0.0)
                self.hold_prompt_label.configure(
                    text="Hold Sign Steady (1.2s) to Speak"
                )
            return

        self._last_valid_sign_time = now

        if category_name != self._held_sign_name:
            self._held_sign_name = category_name
            self._hold_start_time = now
            self._spoken_for_current_hold = False

        if self._hold_start_time is None:
            self._hold_start_time = now

        elapsed = now - self._hold_start_time
        progress = min(1.0, elapsed / self.HOLD_DURATION_SECONDS)
        self.hold_progress.set(progress)
        self.hold_prompt_label.configure(
            text=f"Holding {category_name} ({min(elapsed, self.HOLD_DURATION_SECONDS):.1f}s / 1.2s)"
        )

        if elapsed >= self.HOLD_DURATION_SECONDS and not self._spoken_for_current_hold:
            self._spoken_for_current_hold = True
            sentence = sign_info["sentence"]
            emoji = sign_info["emoji"]

            self._last_spoken_sentence = sentence
            self.output_emoji_label.configure(text=emoji)
            self.output_sentence_label.configure(text=sentence)
            self.hold_prompt_label.configure(text="Spoken!")

            speak_text_async(sentence)
            self._append_history(f"{emoji} [Sign] {sentence}")

    def _append_history(self, entry: str) -> None:
        """Append a timestamped line to the scrollable Conversation History."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.history_textbox.configure(state="normal")
        self.history_textbox.insert("end", f"[{timestamp}] {entry}\n")
        self.history_textbox.see("end")
        self.history_textbox.configure(state="disabled")

    def _on_speak_again(self) -> None:
        """Manually replay the last recognized spoken sentence."""
        if self._last_spoken_sentence:
            speak_text_async(self._last_spoken_sentence)

    def _on_tap_to_speak(self) -> None:
        """Start asynchronous microphone listening for Track 2."""
        listen_microphone_async(
            on_status_update=self._on_stt_status,
            on_result_callback=self._on_stt_result,
        )

    def _on_stt_status(self, status_text: str) -> None:
        """Thread-safe UI status update callback from audio_manager."""
        if self._is_running:
            self.after(0, lambda: self._apply_stt_status(status_text))

    def _apply_stt_status(self, status_text: str) -> None:
        if self._is_running:
            self.stt_status_label.configure(text=status_text)

    def _on_stt_result(
        self, transcribed_text: str, matched_guide: Optional[Dict[str, str]]
    ) -> None:
        """Thread-safe UI result update callback from audio_manager."""
        if self._is_running:
            self.after(
                0, lambda: self._apply_stt_result(transcribed_text, matched_guide)
            )

    def _apply_stt_result(
        self, transcribed_text: str, matched_guide: Optional[Dict[str, str]]
    ) -> None:
        if not self._is_running:
            return

        self.spoken_text_label.configure(text=f"\"{transcribed_text}\"")
        self._append_history(f"🎤 [Voice] {transcribed_text}")

        if matched_guide is not None:
            self.guide_emoji_label.configure(text=matched_guide["emoji"])
            self.guide_sign_name_label.configure(text=matched_guide["sign_name"])
            self.guide_howto_label.configure(text=matched_guide["how_to"])
        else:
            self.guide_emoji_label.configure(text="💬")
            self.guide_sign_name_label.configure(text="No Matching Sign Found")
            self.guide_howto_label.configure(
                text="Try keywords like: hello, hi, yes, no, thank, wait, help, pain, bye, water, coffee, doctor, bill."
            )

    def _on_close(self) -> None:
        """Cleanly stop camera loop, release VideoCapture and GestureEngine, and exit."""
        self._is_running = False
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

        if self.cap is not None and self.cap.isOpened():
            self.cap.release()

        if self.gesture_engine is not None:
            self.gesture_engine.close()

        self.destroy()


def main() -> None:
    app = SignLanguageTranslatorApp()
    app.mainloop()


if __name__ == "__main__":
    main()
