"""UI localization (locales/*.json), persistent local user settings, and shared dark-glass QSS."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import locale
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCALES_DIR = PROJECT_ROOT / "locales"
SETTINGS_FILE = PROJECT_ROOT / "user_settings.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"

SUPPORTED_UI_LANGS = ("tr", "en", "de", "ru", "zh")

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
    ollama_model: str = "qwen2.5:7b"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    initial_prompt: str = ""
    subtitle_margin_v: int = 520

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
    padding: 8px 24px;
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
    padding: 6px 12px;
}

QPushButton#GearButton:hover {
    background-color: rgba(30, 41, 59, 0.95);
    color: #38BDF8;
    border-color: rgba(56, 189, 248, 0.55);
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
