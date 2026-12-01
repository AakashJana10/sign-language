"""Sign language gesture mappings, custom landmark signs, and voice-to-sign guide."""

from typing import Dict, Tuple

FingerPattern = Tuple[int, int, int, int, int]

GOOGLE_GESTURE_MAP: Dict[str, Dict[str, str]] = {
    "Open_Palm": {
        "sentence": "Hello! How are you?",
        "emoji": "✋",
        "category": "Greeting",
        "how_to": "Show an open palm with all 5 fingers spread",
    },
    "Thumb_Up": {
        "sentence": "Yes, I agree.",
        "emoji": "👍",
        "category": "Everyday",
        "how_to": "Show a Thumbs Up",
    },
    "Thumb_Down": {
        "sentence": "No, thank you.",
        "emoji": "👎",
        "category": "Everyday",
        "how_to": "Show a Thumbs Down",
    },
    "ILoveYou": {
        "sentence": "Thank you very much!",
        "emoji": "🤟",
        "category": "Polite",
        "how_to": "Extend Thumb, Index, and Pinky (ASL ILY sign)",
    },
    "Pointing_Up": {
        "sentence": "Please wait a moment.",
        "emoji": "☝️",
        "category": "Everyday",
        "how_to": "Point only your Index finger straight up",
    },
    "Closed_Fist": {
        "sentence": "I am in pain. I need help!",
        "emoji": "✊",
        "category": "Medical",
        "how_to": "Make a tight closed fist",
    },
    "Victory": {
        "sentence": "Have a nice day!",
        "emoji": "✌️",
        "category": "Goodbye",
        "how_to": "Show a Peace / V-sign with Index and Middle fingers",
    },
}

# Finger pattern order: (Thumb, Index, Middle, Ring, Pinky) where 1 = extended, 0 = folded.
EXTRA_LANDMARK_SIGNS: Dict[FingerPattern, Dict[str, str]] = {
    (0, 1, 1, 1, 0): {
        "name": "Water_Sign",
        "sentence": "Can I have water, please?",
        "emoji": "💧",
        "category": "Cafe/Medical",
        "how_to": "Hold Index, Middle, and Ring fingers up in a 'W'",
    },
    (1, 1, 0, 0, 0): {
        "name": "korean_heart",
        "sentence": "i love you in korean",
        "emoji": "🫶",
        "category": "love",
        "how_to": "Make an 'L' shape with Thumb and Index finger",
    },
    (1, 0, 0, 0, 1): {
        "name": "Doctor_Sign",
        "sentence": "Please call a doctor.",
        "emoji": "🩺",
        "category": "Medical",
        "how_to": "Extend Thumb and Pinky like a phone (Shaka sign)",
    },
    (0, 1, 1, 1, 1): {
        "name": "Bill_Sign",
        "sentence": "Can I get the bill, please?",
        "emoji": "🧾",
        "category": "Cafe",
        "how_to": "Hold 4 fingers straight up with thumb tucked in",
    },
    (0, 0, 1, 0, 0): {
        "name": "fuck_off",
        "sentence": "fuck off",
        "emoji": "🖕",
        "category": "insult",
        "how_to": "Put your middle finger up and thumb rest on middle finger",
    },
}


def _build_voice_to_sign_guide() -> Dict[str, Dict[str, str]]:
    """Build keyword-to-sign visual guide from the configured sign maps."""
    signs_by_name: Dict[str, Dict[str, str]] = {
        name: info for name, info in GOOGLE_GESTURE_MAP.items()
    }
    for info in EXTRA_LANDMARK_SIGNS.values():
        signs_by_name[info["name"]] = info

    keyword_to_sign_name = {
        "hello": "Open_Palm",
        "hi": "Open_Palm",
        "yes": "Thumb_Up",
        "no": "Thumb_Down",
        "thank": "ILoveYou",
        "wait": "Pointing_Up",
        "help": "Closed_Fist",
        "pain": "Closed_Fist",
        "bye": "Victory",
        "water": "Water_Sign",
        "love": "korean_heart",
        "heart": "korean_heart",
        "doctor": "Doctor_Sign",
        "bill": "Bill_Sign",
        "fuck": "fuck_off",
    }

    return {
        keyword: {
            "emoji": signs_by_name[sign_name]["emoji"],
            "sign_name": sign_name,
            "how_to": signs_by_name[sign_name]["how_to"],
        }
        for keyword, sign_name in keyword_to_sign_name.items()
        if sign_name in signs_by_name
    }


VOICE_TO_SIGN_GUIDE: Dict[str, Dict[str, str]] = _build_voice_to_sign_guide()
