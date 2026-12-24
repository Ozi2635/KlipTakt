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
