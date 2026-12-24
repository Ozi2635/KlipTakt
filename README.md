# KlipTakt

![CI](https://github.com/Ozi2635/KlipTakt/actions/workflows/ci.yml/badge.svg)
![KlipTakt](docs/screenshot.png)


<p align="center">
  <strong>Open-Source Multi-Track Rough Cut &amp; Vertical Shorts Engine for Desktop Creators</strong><br>
  Built with Python 3.12 · PySide6 · faster-whisper · OpenCV YuNet · FFmpeg · Ollama / Gemini / Zero-AI
</p>

<p align="center">
  <a href="#english">🇬🇧 English</a> ·
  <a href="#türkçe">🇹🇷 Türkçe</a> ·
  <a href="#deutsch">🇩🇪 Deutsch</a> ·
  <a href="#русский">🇷🇺 Русский</a> ·
  <a href="#中文">🇨🇳 中文</a>
</p>

---

<a id="english"></a>
## 🇬🇧 Overview

**KlipTakt** is a minimal, privacy-first dark-glass desktop app (`PySide6`) that turns raw multi-hour recordings (20–40 GB+) into ready-to-edit **DaVinci Resolve / Adobe Premiere Pro timelines** and vertical **9:16 Shorts**—without ever copying your source video files or locking you into cloud subscriptions.

### Key Capabilities

1. **Multi-Track Rough Cut Engine (`.fcpxml` & `.xml`)**
   - **Smart Multi-Track Audio Detection**: Scans all audio streams via shared `ffprobe` + parallel `volumedetect` to distinguish Game/Desktop audio, Microphone audio, OBS Mix tracks, and empty tracks.
   - **Frame-Accurate Synced Microphone WAV**: Exports active auxiliary microphone tracks as sample-accurate 48 kHz PCM WAVs (with cooperative cancellation) attached cleanly to **DaVinci Resolve FCPXML v1.9** (`lane="-1"`) and **Adobe Premiere Pro XMEML v5** (`V1 + A1 + A2` locked with symmetric `<link>` groups).
   - **Shared Whisper Cache & Instant Re-Planning**: Word-level `faster-whisper` (`large-v3`, automatic CUDA `float16` / CPU `int8` fallback) transcript cache is shared between **Rough Cut** and **Shorts** so Whisper never runs twice on the same recording. Changing cut profiles (**Tight**, **Balanced**, **Relaxed**) rebuilds the timeline in **under 1 second**.
   - **Full Unicode Path Support**: RFC-compliant UTF-8 URL encoding for Turkish, Cyrillic, and Chinese file paths across both DaVinci and Premiere XML formats.

2. **3-Engine Vertical Shorts Generator (35–50s, 1080×1920)**
   - **Story & Action Montage Modes**:
     - *Story / Podcast*: **Local AI (Ollama)** with isolated subprocess VRAM cleanup, **Fast Mode (No AI)** using speech density + audio energy peaks, or optional **Google Gemini API** (`gemini-2.5-flash` fallback chain). Includes sentence-boundary & trailing-fragment protection plus transparent fallback notices.
     - *Action Montage*: Pluggable `GameDetector` profile architecture — game-agnostic **`generic`** motion/audio detector by default, plus an optional **`war_thunder`** profile (temporal-delta kill banner, death-card rejection, plane/tank separation).
   - **CPU Smart Reframing (Center / Podcast / Hybrid Split Facecam)**: Powered by the bundled MIT-licensed OpenCV **YuNet ONNX** detector (`0 MB GPU VRAM`). Supports speaker tracking with scene-cut reset, `1416px + 500px` split facecam layouts with **Content ROI** auto-zoom, and `screen_fit` B-roll framing — matched consistently between rendered MP4 and NLE XML exports.
   - **5-Mode Shorts Output**: Export `MP4 Only`, `MP4 + DaVinci (.fcpxml)`, `MP4 + Premiere (.xml)`, `DaVinci Only`, or `Premiere Only`.
   - **HUD-Friendly Subtitles (`.ass`)**: `+0.5s` end breathing pad, CJK character-level line wrapping (10–12 chars + punctuation for Chinese), automatic CJK/Cyrillic font selection (zero `□□□` tofu boxes), safe `MarginV` adjustment for facecams, and companion `.txt` metadata in the video's spoken language.

3. **Headless Architecture & Diagnostics**
   - Clean `core/pipeline.py` orchestration layer with zero `PySide6` dependency, decoupled from the thin `QThread` UI worker.
   - Centralized cooperative cancellation (`core/cancellation.py`), pure-ASCII temporary workspaces, pipe-deadlock-safe FFmpeg logging, and unified UTC ISO-8601 diagnostic/crash logging (`logs/klipTakt.log`) with global exception hooks so `baslat.vbs` never crashes silently.

### Project Structure

```text
KlipTakt/
├── core/
│   ├── pipeline.py         # Headless (PySide6-free) Rough Cut & Shorts orchestrators
│   ├── transcriber.py      # Shared faster-whisper (CUDA float16 / CPU int8) + subprocess VRAM isolation
│   ├── audio_analyzer.py   # Shared ffprobe + volumedetect track classifier + 100ms action peak analyzer
│   ├── rough_cut.py        # Cached JSON rough cut planner (Tight / Balanced / Relaxed profiles)
│   ├── shorts_ai.py        # 3-mode 35-50s selector (Local Ollama / Gemini API / Fast No-AI)
│   ├── shorts_montage.py   # Action Montage builder + pluggable GameDetector (generic / war_thunder)
│   ├── smart_reframe.py    # CPU YuNet Smart Reframe (Center / Podcast / Hybrid Split Facecam + ROI)
│   ├── subtitle_gen.py     # Vertical .ass subtitle builder (Chinese char-wrap & Cyrillic/Latin fonts)
│   ├── shorts_render.py    # FFmpeg 16:9 -> 9:16 (1080x1920) render + .ass burn + .txt metadata
│   ├── cancellation.py     # Cooperative ProcessController & subprocess cleanup
│   ├── logging_utils.py    # Unified UTC ISO-8601 diagnostic & crash logger
│   └── models/             # Bundled MIT YuNet ONNX face detector (face_detection_yunet_2023mar.onnx)
├── exporters/
│   ├── __init__.py         # Shared probe wrapper, cancellable WAV exporter, UTF-8 URI helpers
│   ├── davinci_fcpxml.py   # DaVinci Resolve FCPXML v1.9 + lane="-1" WAV + 9:16 split/screen_fit
│   └── premiere_xml.py     # Premiere Pro XMEML v5 (.xml) + V1+A1+A2 <link> locking + 9:16 split/fit
├── ui/
│   ├── app.py              # Minimal 3-block dark-glass HUD (PySide6) + global crash hooks
│   ├── settings_dialog.py  # Compact 3-card settings dialog (incl. Montage Game Profile)
│   └── shorts_wizard.py    # Smart GPU/VRAM detection & one-click Ollama model wizard
├── tests/                  # Fast mock-based pytest unit suite (zero GPU/FFmpeg/network required)
├── locales/                # Full UI localization: tr.json, en.json, de.json, ru.json, zh.json
├── .github/workflows/      # Lightweight Windows CI workflow (ci.yml)
├── kurulum.bat             # One-click Windows setup (Python 3.12, FFmpeg, .venv, optional CUDA libs)
└── baslat.vbs              # Console-free silent launcher (.venv\Scripts\pythonw.exe ui\app.py)
```

### Quick Start (Windows)

1. Clone or download this repository.
2. Double-click **`kurulum.bat`** — verifies Python 3.12, installs FFmpeg via `winget` if missing, creates `.venv`, installs dependencies, and automatically adds CUDA 12 libraries if an NVIDIA GPU is detected.
3. Double-click **`baslat.vbs`** to launch **KlipTakt** with zero console window clutter.

### Running Tests

The unit test suite requires only lightweight dependencies (`pytest` + `numpy`) with zero GPU, FFmpeg, or network access:

```bash
pip install -r requirements-dev.txt
pytest -v
```

### Third-Party Models & Attribution

- **`core/models/face_detection_yunet_2023mar.onnx`**: From [OpenCV Zoo (`face_detection_yunet`)](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), licensed under the **MIT License** (~232 KB). See [core/models/README.md](core/models/README.md).

---

<a id="türkçe"></a>
## 🇹🇷 Türkçe Özet

**KlipTakt**, 20–40 GB boyutundaki çok kanallı ham kayıtları kopyalamadan doğrudan yerinde okuyan açık kaynaklı bir **Kaba Kurgu** ve **Dikey Shorts (9:16)** masaüstü uygulamasıdır.
- **Kaba Kurgu**: Oyun/masaüstü sesi aksiyon piklerini ve mikrofon konuşmalarını (`faster-whisper large-v3`) birleştirir; DaVinci Resolve (`.fcpxml` v1.9, `lane="-1"` senkron WAV) ve Premiere Pro (`.xml` XMEML v5, `V1+A1+A2` kilitli) çıktılarını üretir. Ortak Whisper önbelleği sayesinde Kaba Kurgu ve Shorts aynı videoda transkripti iki kez çalıştırmaz.
- **Shorts Üretici**: Lokal AI (**Ollama**), **AI'sız Hızlı Mod** veya **Gemini API** ile 35–50 sn Hikâye ya da eklenti tabanlı **Aksiyon Montajı** (`generic` varsayılan + opsiyonel `war_thunder` profili) üretir. CPU tabanlı **YuNet ONNX** Akıllı Kadraj (`Merkez` / `Podcast` / `Bölünmüş Facecam + Content ROI`), 5'li çıktı modu (`MP4` / `DaVinci` / `Premiere`) ve CJK/Kiril `.ass` altyazı desteği sunar.
- **Kurulum & Test**: `kurulum.bat` → `baslat.vbs`. Birim testler için: `pip install -r requirements-dev.txt && pytest -v`.

---

<a id="deutsch"></a>
## 🇩🇪 Kurzbeschreibung (Deutsch)

**KlipTakt** ist eine schlanke Open-Source-Desktop-Anwendung (`PySide6`) für automatisierten **Mehrspur-Rohschnitt** und **vertikale 9:16-Shorts**.
- **Rohschnitt**: Analysiert Spiel-/Systemaudio und Mikrofonspuren ohne Dateikopie, teilt den Whisper-Cache mit dem Shorts-Modul und exportiert nach **DaVinci Resolve (`.fcpxml`)** sowie **Adobe Premiere Pro (`.xml`)** inklusive synchroner 48-kHz-WAV und Farbmarkern.
- **Shorts-Generator**: Drei Engines (**Ollama** mit VRAM-Freigabe, **Schnellmodus ohne KI**, **Gemini API**), Story- & Action-Montage-Modi (`generic` + optional `war_thunder`), CPU-**YuNet Smart Reframe** (Center / Podcast / Split Facecam + Content ROI) und 5 Ausgabeoptionen.
- **Installation & Tests**: `kurulum.bat` → `baslat.vbs`. Tests: `pip install -r requirements-dev.txt && pytest -v`.

---

<a id="русский"></a>
## 🇷🇺 Краткий обзор (Русский)

**KlipTakt** — открытое настольное приложение (`PySide6`) для автоматического **чернового монтажа** многодорожечных записей и нарезки вертикальных **Shorts (9:16)**.
- **Черновой монтаж**: Читает крупные файлы (20–40 ГБ+) напрямую без копирования, использует общий кэш Whisper с режимом Shorts и экспортирует таймлайн для **DaVinci Resolve (`.fcpxml`)** и **Adobe Premiere Pro (`.xml`)** с синхронным WAV и маркерами.
- **Генератор Shorts**: Три движка (**Ollama** с очисткой VRAM, **Быстрый режим без ИИ**, **Gemini API**), режимы *Рассказ* и *Экшен-монтаж* (`generic` по умолчанию + профиль `war_thunder`), CPU **YuNet Smart Reframe** (Центр / Подкаст / Сплит Facecam + Content ROI) и 5 режимов вывода.
- **Запуск и тесты**: `kurulum.bat` → `baslat.vbs`. Тесты: `pip install -r requirements-dev.txt && pytest -v`.

---

<a id="中文"></a>
## 🇨🇳 中文简介

**KlipTakt** 是一款轻量、开源的深色毛玻璃桌面应用（`PySide6`），专为长视频多音轨**自动粗剪**与 **9:16 竖屏短视频**生成打造。
- **多音轨粗剪**：原位读取 20–40 GB+ 录屏文件（零文件复制），与 Shorts 共享 Whisper 转录缓存，导出支持中文/西里尔/土耳其语路径编码的 **DaVinci Resolve (`.fcpxml`)** 与 **Adobe Premiere Pro (`.xml`)** 时间线及同步麦克风 WAV。
- **Shorts 生成与智能构图**：支持 **本地 Ollama AI**（独立子进程释放显存）、**无 AI 极速模式** 与 **Gemini API**；支持故事模式与可插拔 `GameDetector` 高燃混剪模式（默认通用 `generic`，可选 `war_thunder`）；内置基于 MIT **YuNet ONNX** 的纯 CPU 智能构图（居中 / 播客 / 分屏摄像头 + Content ROI），支持 5 种 MP4/XML 输出组合与中文智能断行 `.ass` 字幕。
- **启动与测试**：Windows 下运行 `kurulum.bat` → `baslat.vbs`。单元测试：`pip install -r requirements-dev.txt && pytest -v`。

---

## 🗺️ Community Roadmap

- [x] **Smart Facecam / Hybrid Split Reframing (9:16)**: CPU YuNet ONNX speaker tracking, `1416/500` split facecam, and Content ROI auto-zoom across MP4 & NLE XML exports.
- [ ] **Multi-Track A3 (Discord / Friend Voice) Roles**: Explicit per-track role assignment beyond automatic 2-track + mix classification.
- [ ] **Hardware NVENC / AMF / QSV Encoding Toggle**: Optional GPU-accelerated H.264/HEVC encoding for faster batch Shorts rendering.
- [ ] **Animated Word-by-Word Karaoke Subtitles**: Optional active-word highlight tags (`\k` / color pop) in `.ass` subtitle styles.
- [ ] **macOS & Linux Launcher Scripts**: Native `install.sh` and `.desktop` / `.app` wrappers alongside Windows `kurulum.bat`.
- [ ] **Batch Watch-Folder Queue**: Background queue processing across multiple recordings overnight.

## License

Copyright (C) 2026 **Ozi2635**

KlipTakt is free software licensed under the [GNU General Public License v3.0](LICENSE). Anyone is free to use, study, share, and modify it, provided that original copyright attribution is preserved and any derivative work is also distributed under GPLv3. Contributions, issues, and pull requests are welcome!

