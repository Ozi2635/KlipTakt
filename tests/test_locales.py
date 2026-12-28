from __future__ import annotations

import json
from pathlib import Path
import re

LOCALES_DIR = Path(__file__).resolve().parent.parent / "locales"
EXPECTED_LANGS = ("de", "en", "ru", "tr", "zh")
PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")


def _load_all_locales() -> dict[str, dict[str, str]]:
    return {
        lang: json.loads((LOCALES_DIR / f"{lang}.json").read_text(encoding="utf-8"))
        for lang in EXPECTED_LANGS
    }


def test_all_locale_files_exist_and_have_exact_key_parity() -> None:
    locales = _load_all_locales()
    ref_keys = set(locales["en"].keys())
    for lang, data in locales.items():
        assert set(data.keys()) == ref_keys, f"Key mismatch in {lang}.json"
        for key, value in data.items():
            assert isinstance(value, str) and value.strip(), f"Empty value in {lang}.json: {key}"


def test_all_locale_placeholders_match_across_languages() -> None:
    locales = _load_all_locales()
    for key, en_val in locales["en"].items():
        expected = set(PLACEHOLDER_RE.findall(en_val))
        for lang, data in locales.items():
            got = set(PLACEHOLDER_RE.findall(data[key]))
            assert got == expected, f"Placeholder mismatch in {lang}.{key}: {got} != {expected}"


def test_all_ui_referenced_locale_keys_exist_and_no_orphans() -> None:
    root = Path(__file__).resolve().parent.parent
    locales = _load_all_locales()
    ref_keys = set(locales["en"].keys())

    py_files = [
        p
        for folder in ("ui", "core", "exporters", "tests")
        for p in (root / folder).rglob("*.py")
    ]
    all_code = "\n".join(p.read_text(encoding="utf-8") for p in py_files)

    # 1) Every direct i18n.t("literal_key") call in ui/*.py must exist in locales
    ui_code = "\n".join(p.read_text(encoding="utf-8") for p in (root / "ui").rglob("*.py"))
    direct_calls = set(re.findall(r'\.t\(\s*["\']([a-z0-9_]+)["\']', ui_code))
    missing_in_locales = direct_calls - ref_keys
    assert not missing_in_locales, f"Missing locale keys referenced in ui/: {sorted(missing_in_locales)}"

    # 2) No dead orphan keys left behind in locales/*.json
    dynamic_prefixes = (
        "rough_mode_desc_",
        "rough_profile_desc_",
        "rough_editor_desc_",
        "ai_agg_desc_",
        "ai_mode_desc_",
        "shorts_style_desc_",
        "shorts_framing_desc_",
        "shorts_game_profile_desc_",
        "shorts_out_menu_",
        "multiclip_broll_desc_",
        "lang_",
    )
    orphans = [
        k
        for k in sorted(ref_keys)
        if not any(k.startswith(pref) for pref in dynamic_prefixes)
        and not re.search(r'["\']' + re.escape(k) + r'["\']', all_code)
    ]
    assert not orphans, f"Orphan unused locale keys found: {orphans}"
