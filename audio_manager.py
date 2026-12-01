"""Asynchronous Text-to-Speech and Speech-to-Text audio management."""

from __future__ import annotations

import re
import threading
from typing import Callable, Dict, Optional

import pyttsx3
import speech_recognition as sr

from signs_config import VOICE_TO_SIGN_GUIDE

StatusCallback = Callable[[str], None]
ResultCallback = Callable[[str, Optional[Dict[str, str]]], None]

_tts_lock = threading.Lock()
_stt_lock = threading.Lock()


def _find_matching_sign_guide(text: str) -> Optional[Dict[str, str]]:
    """Return the first matching sign guide entry for keywords in transcribed text."""
    lower_text = text.lower()
    for keyword, guide in VOICE_TO_SIGN_GUIDE.items():
        if keyword == "bye":
            pattern = r"\b(?:good)?bye\b"
        elif len(keyword) <= 3:
            pattern = rf"\b{re.escape(keyword)}\b"
        else:
            pattern = rf"\b{re.escape(keyword)}"
        if re.search(pattern, lower_text):
            return guide
    return None


def speak_text_async(text: str) -> Optional[threading.Thread]:
    """Speak the given text asynchronously in a daemon thread without overlapping."""
    cleaned = text.strip()
    if not cleaned:
        return None

    def _worker() -> None:
        with _tts_lock:
            engine = None
            try:
                engine = pyttsx3.init()
                engine.setProperty("rate", 165)
                engine.say(cleaned)
                engine.runAndWait()
            except Exception as exc:
                print(f"[TTS Error] {exc}")
            finally:
                if engine is not None:
                    try:
                        engine.stop()
                    except Exception:
                        pass

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    return thread


def _record_with_sounddevice(
    duration_seconds: float = 4.5, sample_rate: int = 16000
) -> sr.AudioData:
    """Fallback microphone capture using sounddevice when PyAudio is unavailable."""
    import sounddevice as sd

    frames = int(duration_seconds * sample_rate)
    recording = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="int16")
    sd.wait()
    return sr.AudioData(recording.tobytes(), sample_rate, 2)


def listen_microphone_async(
    on_status_update: StatusCallback,
    on_result_callback: ResultCallback,
) -> threading.Thread:
    """Listen via microphone asynchronously, transcribe speech, and match sign guide."""

    def _worker() -> None:
        if not _stt_lock.acquire(blocking=False):
            on_status_update("Already listening... Please wait.")
            return

        try:
            recognizer = sr.Recognizer()
            try:
                with sr.Microphone() as source:
                    on_status_update("Listening... Speak now!")
                    recognizer.adjust_for_ambient_noise(source, duration=0.4)
                    audio = recognizer.listen(source, timeout=4, phrase_time_limit=5)
            except (AttributeError, ImportError, ModuleNotFoundError):
                on_status_update("Listening... Speak now!")
                audio = _record_with_sounddevice()

            on_status_update("Processing speech...")
            transcribed_text = recognizer.recognize_google(audio)
            matched_guide = _find_matching_sign_guide(transcribed_text)
            on_result_callback(transcribed_text, matched_guide)
            on_status_update("Speech recognized.")
        except sr.WaitTimeoutError:
            on_status_update("No speech detected. Please try speaking again.")
        except sr.UnknownValueError:
            on_status_update("Could not understand audio. Please speak clearly.")
        except sr.RequestError as exc:
            on_status_update(
                f"Speech service unavailable (check internet connection): {exc}"
            )
        except OSError as exc:
            on_status_update(f"Microphone error: {exc}")
        except Exception as exc:
            on_status_update(f"Unexpected audio error: {exc}")
        finally:
            _stt_lock.release()

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    return thread
