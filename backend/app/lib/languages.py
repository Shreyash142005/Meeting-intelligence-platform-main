"""Languages supported by Whisper (speech-to-text) and Gemini (summary translation)."""

from __future__ import annotations

# The 100 languages Whisper can transcribe (codes match faster-whisper).
LANGUAGES: dict[str, str] = {
    "en": "English", "zh": "Chinese", "de": "German", "es": "Spanish", "ru": "Russian",
    "ko": "Korean", "fr": "French", "ja": "Japanese", "pt": "Portuguese", "tr": "Turkish",
    "pl": "Polish", "ca": "Catalan", "nl": "Dutch", "ar": "Arabic", "sv": "Swedish",
    "it": "Italian", "id": "Indonesian", "hi": "Hindi", "fi": "Finnish", "vi": "Vietnamese",
    "he": "Hebrew", "uk": "Ukrainian", "el": "Greek", "ms": "Malay", "cs": "Czech",
    "ro": "Romanian", "da": "Danish", "hu": "Hungarian", "ta": "Tamil", "no": "Norwegian",
    "th": "Thai", "ur": "Urdu", "hr": "Croatian", "bg": "Bulgarian", "lt": "Lithuanian",
    "la": "Latin", "mi": "Maori", "ml": "Malayalam", "cy": "Welsh", "sk": "Slovak",
    "te": "Telugu", "fa": "Persian", "lv": "Latvian", "bn": "Bengali", "sr": "Serbian",
    "az": "Azerbaijani", "sl": "Slovenian", "kn": "Kannada", "et": "Estonian", "mk": "Macedonian",
    "br": "Breton", "eu": "Basque", "is": "Icelandic", "hy": "Armenian", "ne": "Nepali",
    "mn": "Mongolian", "bs": "Bosnian", "kk": "Kazakh", "sq": "Albanian", "sw": "Swahili",
    "gl": "Galician", "mr": "Marathi", "pa": "Punjabi", "si": "Sinhala", "km": "Khmer",
    "sn": "Shona", "yo": "Yoruba", "so": "Somali", "af": "Afrikaans", "oc": "Occitan",
    "ka": "Georgian", "be": "Belarusian", "tg": "Tajik", "sd": "Sindhi", "gu": "Gujarati",
    "am": "Amharic", "yi": "Yiddish", "lo": "Lao", "uz": "Uzbek", "fo": "Faroese",
    "ht": "Haitian Creole", "ps": "Pashto", "tk": "Turkmen", "nn": "Nynorsk", "mt": "Maltese",
    "sa": "Sanskrit", "lb": "Luxembourgish", "my": "Myanmar", "bo": "Tibetan", "tl": "Tagalog",
    "mg": "Malagasy", "as": "Assamese", "tt": "Tatar", "haw": "Hawaiian", "ln": "Lingala",
    "ha": "Hausa", "ba": "Bashkir", "jw": "Javanese", "su": "Sundanese", "yue": "Cantonese",
}

# Shown in the UI next to the English name.
NATIVE_NAMES: dict[str, str] = {
    "hi": "हिन्दी", "mr": "मराठी", "gu": "ગુજરાતી", "bn": "বাংলা", "ta": "தமிழ்",
    "te": "తెలుగు", "kn": "ಕನ್ನಡ", "ml": "മലയാളം", "pa": "ਪੰਜਾਬੀ", "ur": "اردو",
    "ne": "नेपाली", "sa": "संस्कृतम्", "ar": "العربية", "zh": "中文", "ja": "日本語",
    "ko": "한국어", "ru": "Русский", "es": "Español", "fr": "Français", "de": "Deutsch",
}

# Listed first in the UI (Indian languages + English).
PRIORITY = ["en", "hi", "mr", "gu", "bn", "ta", "te", "kn", "ml", "pa", "ur"]

# Whisper is strongest in English; these need a bigger model for usable accuracy.
AUTO = "auto"


def is_valid_language(code: str | None) -> bool:
    return code is None or code == "" or code == AUTO or code in LANGUAGES


def normalize_language(code: str | None) -> str | None:
    """'' / 'auto' / None -> None (auto-detect). Otherwise the lowercase code."""
    if code is None:
        return None
    code = code.strip().lower()
    return None if code in ("", AUTO) else code


def language_name(code: str | None) -> str | None:
    return LANGUAGES.get(code) if code else None


def language_options() -> list[dict[str, str]]:
    """Ordered list for the UI dropdown."""
    rest = sorted((c for c in LANGUAGES if c not in PRIORITY), key=lambda c: LANGUAGES[c])
    return [
        {"code": c, "name": LANGUAGES[c], "native": NATIVE_NAMES.get(c, "")}
        for c in PRIORITY + rest
    ]


# --- per-segment language of mixed meetings, from the script the text is written in ---
_SCRIPT_RANGES = [
    (0x0A80, 0x0AFF, "gu"),   # Gujarati
    (0x0900, 0x097F, "deva"), # Devanagari (Hindi / Marathi / Nepali / Sanskrit)
    (0x0980, 0x09FF, "bn"),   # Bengali
    (0x0A00, 0x0A7F, "pa"),   # Gurmukhi
    (0x0B80, 0x0BFF, "ta"),   # Tamil
    (0x0C00, 0x0C7F, "te"),   # Telugu
    (0x0C80, 0x0CFF, "kn"),   # Kannada
    (0x0D00, 0x0D7F, "ml"),   # Malayalam
    (0x0600, 0x06FF, "arab"), # Arabic script (Arabic / Urdu / Persian)
]
_DEVANAGARI_LANGS = {"hi", "mr", "ne", "sa"}
_ARABIC_LANGS = {"ar", "ur", "fa", "ps", "sd"}


def detect_script_language(text: str, fallback: str | None = None) -> str | None:
    """Best-effort language of one segment from its script. Used for mixed-language meetings.

    Hindi and Marathi share Devanagari, so for those the meeting's main language
    (`fallback`) decides. Latin text is tagged English.
    """
    counts: dict[str, int] = {}
    latin = 0
    for ch in text:
        cp = ord(ch)
        if ch.isascii():
            if ch.isalpha():
                latin += 1
            continue
        for lo, hi, tag in _SCRIPT_RANGES:
            if lo <= cp <= hi:
                counts[tag] = counts.get(tag, 0) + 1
                break
    native = sum(counts.values())
    if native == 0:
        return "en" if latin else fallback
    if latin > native * 2:
        return "en"
    tag = max(counts, key=counts.get)
    if tag == "deva":
        return fallback if fallback in _DEVANAGARI_LANGS else "hi"
    if tag == "arab":
        return fallback if fallback in _ARABIC_LANGS else "ar"
    return tag
