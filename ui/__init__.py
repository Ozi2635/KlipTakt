"""UI localization (locales/*.json), persistent local user settings, and shared dark-glass QSS."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import locale
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from core.gemini_models import DEFAULT_GEMINI_MODEL, GEMINI_MODEL_CHOICES
from core.shorts_ai import DEFAULT_OLLAMA_MODEL

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_VERSION = "v1.5.1"
APP_ICON_PATH = PROJECT_ROOT / "assets" / "kliptakt.ico"
LOCALES_DIR = PROJECT_ROOT / "locales"
SETTINGS_FILE = PROJECT_ROOT / "user_settings.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"

SUPPORTED_UI_LANGS = ("tr", "en", "de", "ru", "zh")
VALID_EDITOR_FORMATS: tuple[str, ...] = ("davinci", "premiere", "both")
VALID_ROUGH_MODES: tuple[str, ...] = ("single", "multi")
VALID_MULTICLIP_BROLL_MODES: tuple[str, ...] = ("keep_short", "disable_short", "skip")
VALID_MONTAGE_GAME_PROFILES: tuple[str, ...] = ("generic", "war_thunder")
VALID_SHORTS_VIDEO_ENCODERS: tuple[str, ...] = ("auto", "cpu")
VALID_SHORTS_MAX_CLIPS: tuple[int, ...] = (3, 5, 8)
WHISPER_MODEL_CHOICES: tuple[str, ...] = ("large-v3", "medium", "small", "base")
DEFAULT_GEMINI_UI_MODELS: tuple[str, ...] = GEMINI_MODEL_CHOICES
DEFAULT_OLLAMA_UI_MODELS: tuple[str, ...] = (
    "qwen2.5:3b",
    "qwen3:4b-instruct",
    "qwen3.5:4b",
    "qwen3:8b",
    "qwen3.5:9b",
    "qwen3:14b",
    "gemma4:12b",
)

_NON_TEXT_MODEL_TOKENS = ("image", "embedding", "aqa", "tts", "veo", "imagen", "audio")


def normalize_editor_format(code: str | None) -> str:
    """Normalize NLE export format to one of ('davinci', 'premiere', 'both')."""
    clean = str(code or "").strip().lower()
    return clean if clean in VALID_EDITOR_FORMATS else "davinci"


def normalize_rough_mode(code: str | None) -> str:
    """Normalize Rough Cut mode to ('single', 'multi')."""
    clean = str(code or "").strip().lower()
    return clean if clean in VALID_ROUGH_MODES else "single"


def normalize_multiclip_broll_mode(code: str | None) -> str:
    """Normalize Multi-Clip silent B-Roll policy to ('keep_short', 'disable_short', 'skip')."""
    clean = str(code or "").strip().lower()
    return clean if clean in VALID_MULTICLIP_BROLL_MODES else "keep_short"


def resolve_drop_mode_transition(current_mode: str, dropped_file_count: int) -> str:
    """Auto-switch Rough Cut from 'single' to 'multi' when 2+ video files are dropped."""
    eff = normalize_rough_mode(current_mode)
    if int(dropped_file_count) >= 2:
        return "multi"
    return eff


def resolve_multiclip_timeline_format(
    clips: list[Any],
    current_width: int,
    current_height: int,
    current_fps: float,
    user_customized: bool,
) -> tuple[int, int, float]:
    """Update default timeline format from the 1st clip unless the user manually customized it."""
    if user_customized or not clips:
        return int(current_width), int(current_height), float(current_fps)
    first = clips[0]
    return int(first.width), int(first.height), float(first.fps)


def normalize_montage_game_profile(code: str | None) -> str:
    """Normalize Shorts Action Montage game profile to ('generic', 'war_thunder')."""
    clean = str(code or "").strip().lower()
    return clean if clean in VALID_MONTAGE_GAME_PROFILES else "generic"


def normalize_shorts_video_encoder(code: str | None) -> str:
    """Normalize Shorts H.264 encoder preference to ('auto', 'cpu')."""
    clean = str(code or "").strip().lower()
    return clean if clean in VALID_SHORTS_VIDEO_ENCODERS else "auto"


def normalize_shorts_max_clips(value: Any) -> int:
    """Normalize Shorts Story max_clips UI setting to one of (3, 5, 8), defaulting to 5."""
    try:
        iv = int(value)
    except (TypeError, ValueError):
        return 5
    return iv if iv in VALID_SHORTS_MAX_CLIPS else 5


def resolve_shorts_middle_card_mode(shorts_style: str | None) -> str:
    """Return 'game_profile' when Shorts mode is 'montage', otherwise 'framing'."""
    return "game_profile" if str(shorts_style or "").strip().lower() == "montage" else "framing"


def is_probe_vfr(probe: dict[str, Any] | None) -> bool:
    """Return True when a probe_media result flags the video stream as VFR."""
    if not isinstance(probe, dict):
        return False
    video_info = probe.get("video")
    if not isinstance(video_info, dict):
        return False
    return bool(video_info.get("is_vfr", False))


def resolve_ai_status_badge(
    shorts_wizard_completed: bool,
    shorts_engine: str,
    ollama_model: str,
    gemini_model: str,
    has_gemini_key: bool,
) -> tuple[str, str, dict[str, str], str, dict[str, str]]:
    """Return (status_prop, label_key, label_kwargs, tooltip_key, tooltip_kwargs) for top-right AI badge."""
    if shorts_wizard_completed and shorts_engine == "ollama":
        return (
            "ollama",
            "ai_badge_ollama",
            {"model": ollama_model or DEFAULT_OLLAMA_MODEL},
            "ai_badge_tooltip",
            {},
        )
    if shorts_wizard_completed and shorts_engine == "gemini":
        if has_gemini_key:
            return (
                "gemini",
                "ai_badge_gemini_connected",
                {},
                "ai_badge_gemini_tooltip",
                {"model": gemini_model or DEFAULT_GEMINI_MODEL},
            )
        return (
            "warn",
            "ai_badge_gemini_no_key",
            {},
            "ai_badge_gemini_no_key_tooltip",
            {},
        )
    return ("off", "ai_badge_off", {}, "ai_badge_tooltip", {})


def resolve_ai_action_guard_state(
    has_video: bool,
    mic_track_no: int | None,
    game_track_no: int | None,
) -> tuple[str, str, str]:
    """Return (active_code, status_locale_key, desc_locale_key) for the AI Edit action guard card.
    Separate game audio track -> ('auto', 'ai_action_auto_active', 'ai_action_desc_audio_active').
    No media or single-track video -> ('off', 'ai_action_off', 'ai_action_soon_desc').
    """
    has_separate_game = (
        bool(has_video)
        and mic_track_no is not None
        and game_track_no is not None
        and int(mic_track_no) != int(game_track_no)
    )
    if has_separate_game:
        return ("auto", "ai_action_auto_active", "ai_action_desc_audio_active")
    return ("off", "ai_action_off", "ai_action_soon_desc")


def fetch_gemini_text_models(api_key: str, timeout_ms: int = 12_000) -> list[str]:
    """Fetch accessible text Gemini model IDs for the given API key (lazy google-genai import)."""
    key = (api_key or "").strip()
    if not key:
        raise ValueError("Missing API key")
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=key,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )
    models: list[str] = []
    seen: set[str] = set()
    for item in client.models.list():
        raw_name = str(getattr(item, "name", "") or "").strip()
        if not raw_name:
            continue
        clean = raw_name[7:] if raw_name.startswith("models/") else raw_name
        low = clean.lower()
        if "gemini" not in low:
            continue
        if any(tok in low for tok in _NON_TEXT_MODEL_TOKENS):
            continue
        if clean not in seen:
            seen.add(clean)
            models.append(clean)
    return models


def get_analysis_cache_stats(cache_dir: Path | None = None) -> tuple[int, int]:
    """Return (file_count, total_bytes) for top-level *.json cache files (ignores thumbs/)."""
    target = Path(cache_dir) if cache_dir is not None else (PROJECT_ROOT / ".cache")
    if not target.is_dir():
        return 0, 0
    count = 0
    total_bytes = 0
    for entry in target.iterdir():
        if entry.is_file() and entry.suffix.lower() == ".json":
            try:
                total_bytes += entry.stat().st_size
                count += 1
            except OSError:
                pass
    return count, total_bytes


def clear_analysis_cache(cache_dir: Path | None = None) -> tuple[int, int]:
    """Delete ONLY top-level *.json files in cache_dir (never touches thumbs/ or subdirs)."""
    target = Path(cache_dir) if cache_dir is not None else (PROJECT_ROOT / ".cache")
    if not target.is_dir():
        return 0, 0
    deleted_count = 0
    deleted_bytes = 0
    for entry in target.iterdir():
        if entry.is_file() and entry.suffix.lower() == ".json":
            try:
                size = entry.stat().st_size
                entry.unlink()
                deleted_count += 1
                deleted_bytes += size
            except OSError:
                pass
    return deleted_count, deleted_bytes

load_dotenv(PROJECT_ROOT / ".env")


def detect_default_ui_lang() -> str:
    """Pick initial UI language matching system locale if supported, otherwise 'tr'."""
    try:
        loc_tuple = locale.getlocale()
        raw = (loc_tuple[0] or "") if loc_tuple else ""
        if not raw:
            raw = os.environ.get("LANG", "")
        code = raw.lower()[:2]
        if code in SUPPORTED_UI_LANGS:
            return code
    except Exception:
        pass
    return "tr"


class I18n:
    """JSON-backed localization loader with zero hardcoded UI strings."""

    def __init__(self, lang: str = "tr") -> None:
        self._fallback: dict[str, str] = self._read_locale_file("en")
        self.lang = lang if lang in SUPPORTED_UI_LANGS else "tr"
        self._strings: dict[str, str] = self._read_locale_file(self.lang)

    @staticmethod
    def _read_locale_file(lang_code: str) -> dict[str, str]:
        path = LOCALES_DIR / f"{lang_code}.json"
        if not path.is_file():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def set_language(self, lang_code: str) -> None:
        self.lang = lang_code if lang_code in SUPPORTED_UI_LANGS else "en"
        self._strings = self._read_locale_file(self.lang)

    def t(self, key: str, **kwargs: Any) -> str:
        template = self._strings.get(key) or self._fallback.get(key) or key
        if kwargs:
            try:
                return template.format(**kwargs)
            except (KeyError, ValueError):
                return template
        return template

    def txt_labels(self) -> dict[str, str]:
        return {
            "txt_title": self.t("txt_title"),
            "txt_description": self.t("txt_description"),
            "txt_reason": self.t("txt_reason"),
            "txt_source_range": self.t("txt_source_range"),
        }

    def gemini_error_labels(self) -> dict[str, str]:
        return {
            "error_gemini_auth": self.t("error_gemini_auth"),
            "error_gemini_quota": self.t("error_gemini_quota"),
            "error_gemini_all_failed": self.t("error_gemini_all_failed"),
        }


@dataclass
class UserSettings:
    ui_lang: str = field(default_factory=detect_default_ui_lang)
    speech_lang: str = "auto"
    hardware: str = "auto"  # "auto" | "cuda" | "cpu"
    output_dir: str = ""
    # Rough cut settings
    editor_format: str = "davinci"  # "davinci" | "premiere" | "both"
    cut_profile: str = "relaxed"  # "tight" | "balanced" | "relaxed"
    use_custom_cut: bool = False
    custom_pad_start: float = 0.65
    custom_pad_end: float = 0.75
    custom_max_silence: float = 5.5
    custom_merge_gap: float = 5.5
    custom_action_pre: float = 10.0
    custom_action_post: float = 7.5
    custom_control_max: float = 90.0
    # Shorts settings
    shorts_wizard_completed: bool = False
    shorts_engine: str = "fast"  # "ollama" | "gemini" | "fast"
    shorts_style: str = "story"  # "story" | "montage"
    montage_game_profile: str = "generic"  # "generic" | "war_thunder"
    framing_mode: str = "center"  # "center" | "podcast" | "split_facecam"
    shorts_output_mode: str = "mp4_davinci"  # "mp4_only" | "mp4_davinci" | "mp4_premiere" | "davinci_only" | "premiere_only"
    shorts_video_encoder: str = "auto"  # "auto" | "cpu"
    shorts_max_clips: int = 5  # 3 | 5 | 8 (strict upper ceiling, default 5)
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    ollama_url: str = "http://127.0.0.1:11434"
    whisper_model: str = "large-v3"
    gemini_api_key: str = ""
    gemini_model: str = DEFAULT_GEMINI_MODEL
    initial_prompt: str = ""
    subtitle_margin_v: int = 520
    # AI Edit settings
    ai_edit_aggressiveness: str = "balanced"  # "light" | "balanced" | "strict"
    ai_edit_output_mode: str = "cut"  # "cut" | "disable"
    # Multi-clip Vlog settings
    hide_multiclip_order_tip: bool = False
    multiclip_broll_mode: str = "keep_short"  # "keep_short" | "disable_short" | "skip"

    def resolved_output_dir(self) -> Path:
        if self.output_dir.strip():
            return Path(self.output_dir.strip()).resolve()
        return DEFAULT_OUTPUT_DIR.resolve()

    def resolved_gemini_key(self) -> str:
        if self.gemini_api_key.strip():
            return self.gemini_api_key.strip()
        return os.environ.get("GEMINI_API_KEY", "").strip()

    def save(self) -> None:
        data = asdict(self)
        # Keep relative default clean if unchanged
        if self.output_dir.strip() and Path(self.output_dir.strip()).resolve() == DEFAULT_OUTPUT_DIR.resolve():
            data["output_dir"] = ""
        SETTINGS_FILE.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls) -> UserSettings:
        if not SETTINGS_FILE.is_file():
            inst = cls()
            env_key = os.environ.get("GEMINI_API_KEY", "").strip()
            if env_key:
                inst.gemini_api_key = env_key
            return inst
        try:
            raw = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
            filtered = {k: v for k, v in raw.items() if k in valid_fields}
            return cls(**filtered)
        except Exception:
            return cls()


DARK_GLASS_QSS = """
QWidget {
    background-color: #090D16;
    color: #E2E8F0;
    font-family: "Segoe UI", "Microsoft YaHei UI", "Noto Sans", sans-serif;
    font-size: 13px;
}

QDialog {
    background-color: #0B101B;
}

QLabel {
    background: transparent;
}

/* Glass Cards */
QFrame#GlassCard {
    background-color: rgba(17, 24, 39, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 14px;
}

QFrame#GlassCardActive {
    background-color: rgba(19, 30, 52, 0.88);
    border: 1.5px solid #22D3EE;
    border-radius: 14px;
}

QFrame#SegmentedBar {
    background-color: rgba(15, 23, 42, 0.90);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 13px;
}

QPushButton#ModeTab {
    background: transparent;
    color: #94A3B8;
    border: 1.5px solid transparent;
    border-radius: 10px;
    padding: 7px 13px;
    font-size: 13px;
    font-weight: 600;
}

QPushButton#ModeTab:hover {
    color: #E2E8F0;
}

QPushButton#ModeTab[active="true"] {
    background-color: rgba(14, 165, 233, 0.14);
    color: #F8FAFC;
    border: 1.5px solid #22D3EE;
}

QPushButton#GearButton {
    background-color: rgba(15, 23, 42, 0.85);
    color: #CBD5E1;
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 11px;
    font-size: 17px;
    padding: 4px 11px;
    min-height: 32px;
    max-height: 32px;
}

QPushButton#GearButton:hover {
    background-color: rgba(30, 41, 59, 0.95);
    color: #38BDF8;
    border-color: rgba(56, 189, 248, 0.55);
}

QLabel#VersionBadge {
    font-size: 10.5px;
    font-weight: 600;
    color: #94A3B8;
    background-color: rgba(30, 41, 59, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 8px;
    padding: 2px 7px;
}

QPushButton#AiStatusPill {
    border-radius: 11px;
    padding: 4px 11px;
    font-size: 12px;
    font-weight: 600;
    min-height: 32px;
    max-height: 32px;
}

QPushButton#AiStatusPill[status="ollama"] {
    background-color: rgba(16, 185, 129, 0.14);
    color: #34D399;
    border: 1px solid rgba(52, 211, 153, 0.40);
}

QPushButton#AiStatusPill[status="ollama"]:hover {
    background-color: rgba(16, 185, 129, 0.24);
    border-color: #34D399;
}

QPushButton#AiStatusPill[status="gemini"] {
    background-color: rgba(16, 185, 129, 0.14);
    color: #34D399;
    border: 1px solid rgba(52, 211, 153, 0.40);
}

QPushButton#AiStatusPill[status="gemini"]:hover {
    background-color: rgba(16, 185, 129, 0.24);
    border-color: #34D399;
}

QPushButton#AiStatusPill[status="warn"] {
    background-color: rgba(245, 158, 11, 0.14);
    color: #FBBF24;
    border: 1px solid rgba(251, 191, 36, 0.40);
}

QPushButton#AiStatusPill[status="warn"]:hover {
    background-color: rgba(245, 158, 11, 0.24);
    border-color: #FBBF24;
}

QPushButton#AiStatusPill[status="off"] {
    background-color: rgba(245, 158, 11, 0.14);
    color: #FBBF24;
    border: 1px solid rgba(251, 191, 36, 0.40);
}

QPushButton#AiStatusPill[status="off"]:hover {
    background-color: rgba(245, 158, 11, 0.24);
    border-color: #FBBF24;
}

QPushButton#LangBadgePill {
    background-color: rgba(15, 23, 42, 0.85);
    color: #CBD5E1;
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 11px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 600;
    min-height: 32px;
    max-height: 32px;
}

QPushButton#LangBadgePill:hover {
    background-color: rgba(30, 41, 59, 0.95);
    color: #7DD3FC;
    border-color: rgba(56, 189, 248, 0.50);
}

QScrollArea#HudScroll {
    background: transparent;
    border: none;
}

QScrollArea#HudScroll > QWidget > QWidget {
    background: transparent;
}

QFrame#AudioStrip {
    background-color: rgba(9, 13, 22, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 10px;
}

QPushButton#AudioMapBtn {
    background-color: rgba(14, 165, 233, 0.14);
    color: #7DD3FC;
    border: 1px solid rgba(56, 189, 248, 0.36);
    border-radius: 9px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 600;
}

QPushButton#AudioMapBtn:hover {
    background-color: rgba(14, 165, 233, 0.24);
    border-color: #38BDF8;
    color: #E0F2FE;
}

QPushButton#AudioMapBtn:disabled {
    background-color: rgba(51, 65, 85, 0.38);
    color: #64748B;
    border-color: rgba(148, 163, 184, 0.14);
}

QFrame#ParamCard {
    background-color: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 16px;
}

QLabel#SectionEyebrow {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
    color: #64748B;
}

QFrame#MiniParamBox {
    background-color: rgba(17, 24, 39, 0.80);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 12px;
}

QFrame#MiniParamBoxDisabled {
    background-color: rgba(15, 23, 42, 0.45);
    border: 1px dashed rgba(148, 163, 184, 0.16);
    border-radius: 12px;
}

QFrame#SegGroup {
    background-color: rgba(9, 13, 22, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 9px;
}

QPushButton#SegBtn {
    background: transparent;
    color: #94A3B8;
    border: 1px solid transparent;
    border-radius: 7px;
    padding: 6px 6px;
    font-size: 12px;
    font-weight: 600;
}

QPushButton#SegBtn:hover {
    color: #E2E8F0;
}

QPushButton#SegBtn[active="true"] {
    background-color: rgba(14, 165, 233, 0.18);
    color: #F8FAFC;
    border: 1px solid #22D3EE;
}

QPushButton#SegBtn:disabled {
    color: #475569;
    border-color: transparent;
    background: transparent;
}

QPushButton#SegBtn[active="true"]:disabled {
    background-color: rgba(14, 165, 233, 0.14);
    color: #7DD3FC;
    border: 1px solid rgba(34, 211, 238, 0.42);
}

QLabel#SoonBadge {
    font-size: 10px;
    font-weight: 700;
    color: #FBBF24;
    background-color: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(251, 191, 36, 0.32);
    border-radius: 6px;
    padding: 1px 6px;
}

QLabel#VfrWarnBadge {
    font-size: 11px;
    font-weight: 600;
    color: #FBBF24;
    background-color: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(251, 191, 36, 0.36);
    border-radius: 7px;
    padding: 3px 8px;
}

QLabel#ParamTitle {
    font-size: 12.5px;
    font-weight: 700;
    color: #E2E8F0;
}

QLabel#ParamDesc {
    font-size: 11.5px;
    color: #94A3B8;
}

/* Drop Zone */
QFrame#DropZone {
    background-color: rgba(15, 23, 42, 0.58);
    border: 2px dashed rgba(148, 163, 184, 0.28);
    border-radius: 18px;
}

QFrame#DropZone[dragOver="true"] {
    background-color: rgba(14, 165, 233, 0.11);
    border: 2px dashed #22D3EE;
}

QFrame#DropZone[hasFile="true"] {
    background-color: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.20);
}

QFrame#FileCard {
    background-color: rgba(23, 33, 54, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.20);
    border-radius: 14px;
}

QPushButton#RemoveFileBtn {
    background-color: rgba(51, 65, 85, 0.55);
    color: #CBD5E1;
    border: 1px solid rgba(148, 163, 184, 0.20);
    border-radius: 14px;
    font-size: 15px;
    font-weight: bold;
    min-width: 28px;
    max-width: 28px;
    min-height: 28px;
    max-height: 28px;
}

QPushButton#RemoveFileBtn:hover {
    background-color: rgba(239, 68, 68, 0.25);
    color: #FCA5A5;
    border-color: rgba(248, 113, 113, 0.55);
}

QPushButton#TrackPill {
    background-color: rgba(14, 165, 233, 0.10);
    color: #7DD3FC;
    border: 1px solid rgba(56, 189, 248, 0.30);
    border-radius: 11px;
    padding: 5px 9px;
    font-size: 11px;
    font-weight: 500;
}

QPushButton#TrackPill:hover {
    background-color: rgba(14, 165, 233, 0.20);
    border-color: #38BDF8;
    color: #E0F2FE;
}

/* Primary Purple-Turquoise Gradient Action Button */
QPushButton#PrimaryStartBtn {
    background: qlineargradient(
        x1: 0, y1: 0, x2: 1, y2: 0,
        stop: 0 #7C3AED,
        stop: 0.48 #4F46E5,
        stop: 1 #06B6D4
    );
    color: #FFFFFF;
    border: none;
    border-radius: 13px;
    padding: 13px 32px;
    font-size: 14px;
    font-weight: 700;
    letter-spacing: 0.5px;
}

QPushButton#PrimaryStartBtn:hover {
    background: qlineargradient(
        x1: 0, y1: 0, x2: 1, y2: 0,
        stop: 0 #8B5CF6,
        stop: 0.48 #6366F1,
        stop: 1 #22D3EE
    );
}

QPushButton#PrimaryStartBtn:disabled {
    background: rgba(51, 65, 85, 0.50);
    color: #64748B;
}

QPushButton#SecondaryBtn {
    background-color: rgba(30, 41, 59, 0.85);
    color: #E2E8F0;
    border: 1px solid rgba(148, 163, 184, 0.26);
    border-radius: 10px;
    padding: 8px 18px;
    font-weight: 600;
}

QPushButton#SecondaryBtn:hover {
    background-color: rgba(51, 65, 85, 0.95);
    border-color: #38BDF8;
    color: #F8FAFC;
}

QPushButton#CancelDangerBtn {
    background-color: rgba(127, 29, 29, 0.28);
    color: #FCA5A5;
    border: 1px solid rgba(248, 113, 113, 0.45);
    border-radius: 10px;
    padding: 5px 16px;
    font-size: 12px;
    font-weight: 600;
    min-height: 20px;
}

QPushButton#CancelDangerBtn:hover {
    background-color: rgba(185, 28, 28, 0.42);
    border-color: #F87171;
    color: #FEE2E2;
}

QPushButton#CancelDangerBtn:disabled {
    background-color: rgba(51, 65, 85, 0.45);
    color: #64748B;
    border-color: rgba(148, 163, 184, 0.18);
}

QPushButton#AccentBtn {
    background-color: rgba(6, 182, 212, 0.18);
    color: #67E8F9;
    border: 1px solid rgba(34, 211, 238, 0.45);
    border-radius: 10px;
    padding: 9px 20px;
    font-weight: 600;
}

QPushButton#AccentBtn:hover {
    background-color: rgba(6, 182, 212, 0.30);
    border-color: #22D3EE;
    color: #ECFEFF;
}

/* Inputs */
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {
    background-color: rgba(15, 23, 42, 0.90);
    color: #F1F5F9;
    border: 1px solid rgba(148, 163, 184, 0.24);
    border-radius: 9px;
    padding: 6px 11px;
    min-height: 22px;
}

QComboBox:hover, QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover {
    border-color: rgba(56, 189, 248, 0.55);
}

QComboBox::drop-down {
    border: none;
    width: 24px;
}

QComboBox QAbstractItemView {
    background-color: #0F172A;
    color: #F1F5F9;
    selection-background-color: rgba(14, 165, 233, 0.30);
    border: 1px solid rgba(148, 163, 184, 0.25);
}

/* Progress Bar */
QProgressBar {
    background-color: rgba(15, 23, 42, 0.90);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 10px;
    min-height: 16px;
    max-height: 16px;
    text-align: center;
    color: transparent;
}

QProgressBar::chunk {
    background: qlineargradient(
        x1: 0, y1: 0, x2: 1, y2: 0,
        stop: 0 #7C3AED,
        stop: 0.5 #6366F1,
        stop: 1 #22D3EE
    );
    border-radius: 9px;
}

QScrollArea {
    border: none;
    background: transparent;
}

QMenu {
    background-color: rgba(15, 23, 42, 0.96);
    color: #F1F5F9;
    border: 1px solid rgba(148, 163, 184, 0.26);
    border-radius: 10px;
    padding: 6px;
}

QMenu::item {
    padding: 8px 18px 8px 14px;
    border-radius: 7px;
    font-size: 13px;
    font-weight: 500;
}

QMenu::item:selected {
    background-color: rgba(14, 165, 233, 0.28);
    color: #F8FAFC;
}

QMenu::item:checked {
    color: #7DD3FC;
    font-weight: 600;
}

QMenu::indicator {
    width: 0px;
    height: 0px;
}

QMenu::separator {
    height: 1px;
    background: rgba(148, 163, 184, 0.22);
    margin: 5px 10px;
}
"""
