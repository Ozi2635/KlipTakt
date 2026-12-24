# KlipTakt

![KlipTakt](docs/screenshot.png)


<p align="center">
  <strong>Open-Source Multi-Track Rough Cut &amp; Vertical Shorts Engine for Desktop Creators</strong><br>
  Built with Python 3.12 · PySide6 · faster-whisper · FFmpeg · Ollama / Gemini / Zero-AI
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
   - **Smart Multi-Track Audio Detection**: Scans all audio streams via `ffprobe` + parallel `volumedetect` to distinguish Game/Desktop audio, Microphone audio, OBS Mix tracks, and empty tracks.
   - **Frame-Accurate Synced Microphone WAV**: Exports active auxiliary microphone tracks as sample-accurate 48 kHz PCM WAVs attached cleanly to **DaVinci Resolve FCPXML v1.9** (`lane="-1"`) and **Adobe Premiere Pro XMEML v5** (`V1 + A1 + A2` locked with symmetric `<link>` groups).
   - **Instant Cached Re-Planning**: Word-level `faster-whisper` (`large-v3`, automatic CUDA `float16` / CPU `int8` fallback) and 100 ms action-peak energy scores are cached locally—changing cut profiles (**Tight**, **Balanced**, **Relaxed**) rebuilds the timeline in **under 1 second**.
   - **Full Unicode Path Support**: RFC-compliant UTF-8 URL encoding for Turkish, Cyrillic, and Chinese file paths across both DaVinci and Premiere XML formats.

2. **3-Engine Vertical Shorts Generator (35–50s, 1080×1920)**
   - **Local AI (Ollama)**: Runs Whisper in an isolated child subprocess and exits to free **100% of GPU VRAM** before analyzing 5-minute overlapping windows via local Ollama JSON Schema—preventing OOM crashes even on 4–6 GB GPUs.
   - **Fast Mode (No AI)**: Zero extra VRAM and zero API keys—scores natural sentence windows using speech density and audio energy peaks.
   - **Google Gemini API (Optional)**: Structured JSON highlight selection with automatic fallback model rotation.
   - **HUD-Friendly Subtitles (`.ass`)**: Center-cropped 9:16 (`1080×1920`) video with `+0.5s` end breathing pad, CJK character-level line wrapping (10–12 chars + punctuation for Chinese), automatic CJK/Cyrillic font selection (zero `□□□` tofu boxes), and companion `.txt` metadata generated in the video's spoken language.

### Project Structure

```text
KlipTakt/
├── core/
│   ├── transcriber.py      # Shared faster-whisper (CUDA float16 / auto CPU int8) + subprocess VRAM isolation
│   ├── audio_analyzer.py   # ffprobe + volumedetect track classifier + 100ms action peak analyzer
│   ├── rough_cut.py        # Cached JSON rough cut planner (Tight / Balanced / Relaxed profiles)
│   ├── shorts_ai.py        # 3-mode 35-50s selector (Local Ollama / Gemini API / Fast No-AI)
│   ├── subtitle_gen.py     # Vertical .ass subtitle builder (Chinese char-wrap & Cyrillic/Latin fonts)
│   └── shorts_render.py    # FFmpeg 16:9 -> 9:16 (1080x1920) center crop + .ass burn + .txt metadata
├── exporters/
│   ├── davinci_fcpxml.py   # DaVinci Resolve FCPXML v1.9 + synced lane="-1" WAV + color markers
│   └── premiere_xml.py     # Premiere Pro XMEML v5 (.xml) + V1+A1+A2 <link> locking + UTF-8 URIs
├── ui/
│   ├── app.py              # Minimal 3-block dark-glass HUD (PySide6)
│   ├── settings_dialog.py  # Compact 3-card settings dialog
│   └── shorts_wizard.py    # Smart GPU/VRAM detection & one-click Ollama model wizard
├── locales/                # Full UI localization: tr.json, en.json, de.json, ru.json, zh.json
├── kurulum.bat             # One-click Windows setup (Python 3.12, FFmpeg, .venv, optional CUDA libs)
└── baslat.vbs              # Console-free silent launcher (.venv\Scripts\pythonw.exe ui\app.py)
```

### Quick Start (Windows)

1. Clone or download this repository.
2. Double-click **`kurulum.bat`** — verifies Python 3.12, installs FFmpeg via `winget` if missing, creates `.venv`, installs dependencies, and automatically adds CUDA 12 libraries if an NVIDIA GPU is detected.
3. Double-click **`baslat.vbs`** to launch **KlipTakt** with zero console window clutter.

---

<a id="türkçe"></a>
## 🇹🇷 Türkçe Özet

**KlipTakt**, 20–40 GB boyutundaki çok kanallı ham kayıtları kopyalamadan doğrudan yerinde okuyan açık kaynaklı bir **Kaba Kurgu** ve **Dikey Shorts (9:16)** masaüstü uygulamasıdır.
- **Kaba Kurgu**: Oyun/masaüstü sesi aksiyon piklerini ve mikrofon konuşmalarını (`faster-whisper large-v3`) birleştirir; DaVinci Resolve (`.fcpxml` v1.9, `lane="-1"` senkron WAV) ve Premiere Pro (`.xml` XMEML v5, `V1+A1+A2` kilitli) çıktılarını üretir. Önbellekli yapısı sayesinde kesim profilini değiştirdiğinizde Whisper tekrar çalışmadan saniyeler içinde yeni timeline üretilir.
- **Shorts Üretici**: Ekran kartı VRAM miktarınızı algılayarak Lokal AI (**Ollama**), **AI'sız Hızlı Mod** veya **Gemini API** seçenekleriyle 35–50 sn dikey videolar, gömülü `.ass` altyazılar ve `.txt` başlık/açıklamalar oluşturur.
- **Kurulum**: `kurulum.bat` dosyasına çift tıklayın, ardından uygulamayı `baslat.vbs` ile başlatın.

---

<a id="deutsch"></a>
## 🇩🇪 Kurzbeschreibung (Deutsch)

**KlipTakt** ist eine schlanke Open-Source-Desktop-Anwendung (`PySide6`) für automatisierten **Mehrspur-Rohschnitt** und **vertikale 9:16-Shorts**.
- **Rohschnitt**: Analysiert Spiel-/Systemaudio und Mikrofonspuren ohne Dateikopie und exportiert direkt nach **DaVinci Resolve (`.fcpxml`)** sowie **Adobe Premiere Pro (`.xml`)** inklusive synchroner 48-kHz-Mikrofon-WAV und Farbmarkern.
- **Shorts-Generator**: Unterstützt lokale KI über **Ollama** (mit vollständiger VRAM-Freigabe nach Whisper), einen **Schnellmodus ohne KI** sowie optional die **Google Gemini API**.
- **Installation**: Unter Windows einfach `kurulum.bat` ausführen und danach über `baslat.vbs` starten.

---

<a id="русский"></a>
## 🇷🇺 Краткий обзор (Русский)

**KlipTakt** — открытое настольное приложение (`PySide6`) для автоматического **чернового монтажа** многодорожечных записей и нарезки вертикальных **Shorts (9:16)**.
- **Черновой монтаж**: Читает крупные файлы (20–40 ГБ+) напрямую без копирования, определяет дорожки игры и микрофона и экспортирует таймлайн для **DaVinci Resolve (`.fcpxml`)** и **Adobe Premiere Pro (`.xml`)** с синхронным WAV и маркерами.
- **Генератор Shorts**: Три сменных движка — локальный ИИ (**Ollama** с полной очисткой VRAM после Whisper), **Быстрый режим без ИИ** и облачный **Gemini API**, с поддержкой кириллических и CJK субтитров `.ass`.
- **Запуск**: Запустите `kurulum.bat` для установки окружения, затем открывайте программу через `baslat.vbs`.

---

<a id="中文"></a>
## 🇨🇳 中文简介

**KlipTakt** 是一款轻量、开源的深色毛玻璃桌面应用（`PySide6`），专为长视频多音轨**自动粗剪**与 **9:16 竖屏短视频**生成打造。
- **多音轨粗剪**：原位读取 20–40 GB+ 录屏文件（零文件复制），自动识别游戏音轨与麦克风音轨，导出支持中文/西里尔/土耳其语路径编码的 **DaVinci Resolve (`.fcpxml`)** 与 **Adobe Premiere Pro (`.xml`)** 时间线及同步麦克风 WAV。
- **三引擎 Shorts 生成**：内置智能显存向导，支持 **本地 Ollama AI**（独立子进程运行 Whisper 后彻底释放显存，兼容 4–6 GB 显卡）、**无 AI 极速模式** 与 **Gemini API**，并针对中文无空格文本提供 10–12 字标点智能断行与中文字体自动匹配，彻底杜绝方块乱码（`□□□`）。
- **一键启动**：Windows 下双击 `kurulum.bat` 完成环境部署，随后双击 `baslat.vbs` 无黑框启动。

---

## 🗺️ Community Roadmap

- [ ] **Smart Facecam / Subject Tracking (9:16 Split HUD)**: Optional dual-region crop layout placing top facecam above centered gameplay/content.
- [ ] **Hardware NVENC / AMF / QSV Encoding Toggle**: Optional GPU-accelerated H.264/HEVC encoding for faster batch Shorts rendering.
- [ ] **Animated Word-by-Word Karaoke Subtitles**: Optional active-word highlight tags (`\k` / color pop) in `.ass` subtitle styles.
- [ ] **macOS & Linux Launcher Scripts**: Native `install.sh` and `.desktop` / `.app` wrappers alongside Windows `kurulum.bat`.
- [ ] **Batch Watch-Folder Queue**: Background queue processing across multiple recordings overnight.

## License

Copyright (C) 2026 **Ozi2635**

KlipTakt is free software licensed under the [GNU General Public License v3.0](LICENSE). Anyone is free to use, study, share, and modify it, provided that original copyright attribution is preserved and any derivative work is also distributed under GPLv3. Contributions, issues, and pull requests are welcome!

