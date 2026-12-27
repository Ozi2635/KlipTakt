# KlipTakt

![CI](https://github.com/Ozi2635/KlipTakt/actions/workflows/ci.yml/badge.svg)
![KlipTakt](docs/screenshot.png)

<p align="center">
  <strong>v1.3.0 · Open-Source Multi-Track Rough Cut, AI Edit &amp; Vertical Shorts Engine for Desktop Creators</strong><br>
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

**KlipTakt** is a minimal, privacy-first 3-tab dark-glass desktop app (`PySide6`) — **Rough Cut · AI Edit · Shorts** — that turns raw multi-hour recordings (20–40 GB+) into ready-to-edit **DaVinci Resolve / Adobe Premiere Pro timelines** and vertical **9:16 Shorts** without copying your source videos or locking you into cloud subscriptions.

### Key Capabilities (`v1.3.0`)

1. **Multi-Track Rough Cut Engine (`.fcpxml` & `.xml`)**
   - **3-Channel Audio Support (Mic + Game + Discord / A3)**: Scans all audio streams via shared `ffprobe` + parallel `volumedetect` to classify Game/Desktop audio, Microphone, optional Discord/Friend voice (3rd track), OBS Mix, and empty tracks.
   - **Frame-Accurate Synced Auxiliary WAVs**: Exports active auxiliary tracks (Mic & Discord) as sample-accurate 48 kHz PCM WAVs attached cleanly to **DaVinci Resolve FCPXML v1.9** (`lane="-1"`, `lane="-2"`) and **Adobe Premiere Pro XMEML v5** (`V1 + A1 + A2 + A3` locked with symmetric `<link>` groups).
   - **Shared Whisper Cache & Multi-Window Auto Language Detection**: Word-level `faster-whisper` (`large-v3` / `medium` / `small` / `base`, CUDA `float16` / CPU `int8` fallback) uses 3-window active-speech voting for reliable auto language detection and shares a single transcript cache (including 3-track `t1_t3` mixes) across **Rough Cut**, **AI Edit**, and **Shorts**.

2. **AI Edit Tab (Transcript-Based Smart Cutting)**
   - **Local AI (Ollama) & Cloud AI (Google Gemini)**: Powered by a single-source Gemini model manager (`core/gemini_models.py`, default `gemini-3.5-flash-lite`) with automatic fallback rotation on `404`/`429` and immediate clear errors on `401`/`403` or full-quota exhaustion (zero silent 0-cut failures).
   - **Lossless `Disable` Mode & Custom Edit Notes**: Choose **Hard Cut** or **Disable** (keeps dropped blocks disabled on the timeline with `[AI-Eleme]` markers across all audio tracks), guide the AI with a custom edit note, and control drop caps (**Light 30% · Balanced 50% · Strict 70%**) with automatic multi-track audio action protection.
   - **Synced NLE Selector**: Direct `DaVinci | Premiere | Both` selector synchronized across Rough Cut, AI Edit, and Settings.

3. **Vertical Shorts Generator (35–50s, 1080×1920)**
   - **Story & Action Montage Modes**:
     - *Story / Podcast*: Local AI (**Ollama** with custom `ollama_url` support and isolated subprocess VRAM cleanup), **Fast Mode (No AI)**, or **Google Gemini API**. Includes CPU **YuNet ONNX** Smart Reframing (`Center` / `Podcast` / `Split Facecam + Content ROI`, `0 MB GPU VRAM`).
     - *Action Montage*: Dynamic **Game Profile** selector (`Generic` for all games / `War Thunder` HUD kill-banner & vehicle detection) synced with Settings, using fixed 9:16 center framing.
   - **Full 3-Track (Discord) Shorts Parity**: Shares the exact 3-track Whisper cache, mixes Mic + Game + Discord into MP4 (`amix` + `alimiter`), and exports the 3rd audio track in DaVinci/Premiere Shorts XMLs.
   - **GPU Hardware Encoding (`NVENC` / `AMF` / `QSV`) + Auto CPU Fallback**: Live 1-frame hardware probing (`h264_nvenc` → `h264_amf` → `h264_qsv` → `libx264`) cached per session with safe runtime fallback to `libx264` on non-cancelled GPU errors and an explicit `Auto (GPU Preferred)` / `CPU Only` toggle in Settings.
   - **5-Mode Output & HUD-Friendly `.ass` Subtitles**: Export `MP4 Only`, `MP4 + DaVinci`, `MP4 + Premiere`, `DaVinci Only`, or `Premiere Only`, with CJK character-wrap and Cyrillic/Latin font selection.

4. **Overwrite Protection, 4-Card Settings & Headless Architecture**
   - **Automatic Output Numbering & Fingerprinted Plans**: Existing outputs are never silently overwritten (`_2`, `_3`, …), and `.cache` plan files include a short file fingerprint so identically named recordings never collide.
   - **4-Card Settings & Diagnostics**: Dedicated cards for General & Output, Speech & Transcript (Whisper), AI Engine (Ollama URL/model + editable Gemini model with live API fetch), and Cache & Maintenance (`.cache` JSON cleanup preserving thumbnails + logs folder). Global crash hooks log to `logs/klipTakt.log`.

### Project Structure

```text
KlipTakt/
├── assets/
│   └── kliptakt.ico        # Multi-resolution (16–256px) window & Windows taskbar icon
├── core/
│   ├── pipeline.py         # Headless (PySide6-free) Rough Cut, AI Edit & Shorts orchestrators
│   ├── ai_edit.py          # Windowed LLM AI Edit planner (Cut / Disable, 30/50/70% caps, action guard)
│   ├── gemini_models.py    # Single-source Gemini defaults, fallback chain & error classification
│   ├── transcriber.py      # Shared faster-whisper + multi-window language vote + subprocess VRAM isolation
│   ├── audio_analyzer.py   # Shared ffprobe + volumedetect track classifier (Mic/Game/Discord/Mix)
│   ├── rough_cut.py        # Cached JSON rough cut planner (Tight / Balanced / Relaxed profiles)
│   ├── shorts_ai.py        # 3-mode 35-50s selector (Local Ollama / Gemini API / Fast No-AI)
│   ├── shorts_montage.py   # Action Montage builder + pluggable GameDetector (generic / war_thunder)
│   ├── smart_reframe.py    # Offline CPU YuNet Smart Reframe (Center / Podcast / Split Facecam + ROI)
│   ├── subtitle_gen.py     # Vertical .ass subtitle builder (Chinese char-wrap & Cyrillic/Latin fonts)
│   ├── shorts_render.py    # FFmpeg 16:9 -> 9:16 render (NVENC/AMF/QSV + CPU fallback) + 3-track amix + .ass burn
│   ├── cancellation.py     # Cooperative ProcessController & subprocess cleanup
│   ├── logging_utils.py    # Unified UTC ISO-8601 diagnostic & crash logger
│   └── models/             # Bundled MIT YuNet ONNX face detector (face_detection_yunet_2023mar.onnx)
├── exporters/
│   ├── __init__.py         # Shared probe wrapper, cancellable WAV exporter, UTF-8 URI helpers
│   ├── davinci_fcpxml.py   # DaVinci Resolve FCPXML v1.9 + lane="-1/-2" WAV + disabled clips + 9:16
│   └── premiere_xml.py     # Premiere Pro XMEML v5 (.xml) + V1+A1+A2+A3 <link> locking + disabled clips
├── ui/
│   ├── app.py              # 3-tab dark-glass HUD (Rough Cut · AI Edit · Shorts) + crash hooks
│   ├── settings_dialog.py  # 4-card dark-glass settings (incl. Whisper model, Gemini fetch, cache tools)
│   └── shorts_wizard.py    # Smart GPU/VRAM detection & one-click Ollama model wizard
├── tests/                  # Fast mock-based pytest unit suite (zero GPU/FFmpeg/network required)
├── locales/                # Full 5-language UI parity: tr.json, en.json, de.json, ru.json, zh.json
├── .github/workflows/      # Lightweight Windows CI workflow (ci.yml)
├── kurulum.bat             # One-click Windows setup (Python 3.12, FFmpeg, .venv, optional CUDA libs)
└── baslat.vbs              # Console-free silent launcher (.venv\Scripts\pythonw.exe ui\app.py)
```

### Quick Start (Windows)

1. Clone or download this repository.
2. Double-click **`kurulum.bat`** — verifies Python 3.12, installs FFmpeg via `winget` if missing, creates `.venv`, installs dependencies, and automatically adds CUDA 12 libraries if an NVIDIA GPU is detected.
3. Double-click **`baslat.vbs`** to launch **KlipTakt** with zero console window clutter.

### Running Tests

```bash
pip install -r requirements-dev.txt
pytest -v
```

### Third-Party Models & Attribution

- **`core/models/face_detection_yunet_2023mar.onnx`**: From [OpenCV Zoo (`face_detection_yunet`)](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), licensed under the **MIT License** (~232 KB). See [core/models/README.md](core/models/README.md).

---

<a id="türkçe"></a>
## 🇹🇷 Türkçe Özet (`v1.3.0`)

**KlipTakt**, 20–40 GB boyutundaki çok kanallı ham kayıtları kopyalamadan doğrudan yerinde işleyen 3 sekmeli koyu cam HUD masaüstü uygulamasıdır (**Kaba Kurgu · AI Kurgu · Shorts**).

- **Kaba Kurgu**: Oyun/masaüstü sesi, mikrofon ve opsiyonel **3. kanal Discord/arkadaş sesini** (`Mic + Game + Discord`) algılar; çok pencereli otomatik dil algılamalı `faster-whisper` önbelleğini paylaşır ve DaVinci Resolve (`.fcpxml` v1.9) + Premiere Pro (`.xml` XMEML v5) çıktılarını senkron WAV'larla üretir.
- **AI Kurgu**: Lokal AI (**Ollama**, özel `ollama_url` destekli) veya bulut **Google Gemini** (tek kaynak otomatik yedek model geçişi + `401/403` ve tam kota koruması) ile transkript tabanlı akıllı eleme yapar. Sıfır-kayıplı **Devre Dışı Bırak** (`disabled`) modu, özel kurgu notu, agresiflik tavanları (**%30 / %50 / %70**), çok kanallı ses aksiyon koruması ve senkron NLE seçicisi sunar.
- **Shorts (9:16, 35–50 sn)**: **Anlatım** modunda çevrimdışı CPU **YuNet ONNX** Akıllı Kadraj (`Merkez / Podcast / Facecam + Content ROI`), **Montaj** modunda dinamik **Oyun Profili** (`Genel / War Thunder`) seçicisi sunar. Canlı donanım algılamalı **GPU kodlama (`NVENC` / `AMF` / `QSV`) + çalışma anı `libx264` CPU fallback** ile hızlı render alır; 3. kanal Discord sesini ortak Whisper önbelleğinde, MP4 miksajında ve Shorts XML'lerinde eksiksiz destekler.
- **Üzerine Yazma Koruması & 4 Kartlı Ayarlar**: Çıktı dosyaları eski dosyayı ezmeden otomatik numaralandırılır (`_2`, `_3`), `.cache` planları dosya parmak iziyle saklanır.
- **Kurulum & Test**: `kurulum.bat` → `baslat.vbs`. Birim testler: `pip install -r requirements-dev.txt && pytest -v`.

---

<a id="deutsch"></a>
## 🇩🇪 Kurzbeschreibung (`v1.3.0`, Deutsch)

**KlipTakt** ist eine schlanke Open-Source-Desktop-App (`PySide6`) mit 3-Tab-Dark-Glass-HUD (**Rohschnitt · KI-Schnitt · Shorts**) für Mehrspuraufnahmen ohne Dateikopie.

- **Rohschnitt**: Erkennt Spiel-/Systemaudio, Mikrofon und optional eine **3. Discord-/Sprachspur**, nutzt Mehr-Fenster-Spracherkennung (`faster-whisper`) mit gemeinsamem Cache und exportiert nach **DaVinci Resolve (`.fcpxml`)** & **Premiere Pro (`.xml`)** inklusive synchroner 48-kHz-WAVs.
- **KI-Schnitt**: Transkriptbasierte Auswahl über **Ollama** (inkl. benutzerdefinierter `ollama_url`) oder **Google Gemini** (zentrale Fallback-Modellkette, sofortige `401/403`- & Kontingent-Meldungen), verlustfreier **Deaktivieren**-Modus (`disabled`), eigene Schnittnotiz, Schnittstärken (**30 % / 50 % / 70 %**) und automatischer Mehrspur-Actionschutz.
- **Shorts (9:16)**: **Story**-Modus mit Offline-CPU-**YuNet-ONNX** Smart Framing (`Mitte / Podcast / Split Facecam + Content ROI`) und **Montage**-Modus mit dynamischem **Spielprofil** (`Allgemein / War Thunder`), GPU-Hardware-Encoding (**`NVENC` / `AMF` / `QSV`** + automatischem `libx264`-CPU-Fallback), voller 3-Spur-Discord-Unterstützung sowie automatischer Dateinummerierung (`_2`, `_3`) gegen Überschreiben.
- **Start & Tests**: `kurulum.bat` → `baslat.vbs`. Tests: `pip install -r requirements-dev.txt && pytest -v`.

---

<a id="русский"></a>
## 🇷🇺 Краткий обзор (`v1.3.0`, Русский)

**KlipTakt** — открытое настольное приложение (`PySide6`) с 3-вкладочным тёмным HUD (**Черновой монтаж · ИИ-монтаж · Shorts**) для обработки многодорожечных записей (20–40 ГБ+) без копирования файлов.

- **Черновой монтаж**: Определяет звук игры, микрофон и опциональную **3-ю дорожку Discord**, использует многооконное автоопределение языка (`faster-whisper`) с общим кэшем и экспортирует таймлайны **DaVinci Resolve (`.fcpxml`)** и **Premiere Pro (`.xml`)** с синхронными WAV.
- **ИИ-монтаж**: Умная отборка по транскрипту через локальный **Ollama** (с поддержкой пользовательского `ollama_url`) или облачный **Google Gemini** (единая цепочка резервных моделей + явные ошибки `401/403` и квоты), режим без потерь **Отключить** (`disabled`), заметка для ИИ и пороги агрессивности (**30% / 50% / 70%**).
- **Shorts (9:16)**: Режим **Рассказ** с офлайн CPU **YuNet ONNX** Smart Framing (`Центр / Подкаст / Facecam + Content ROI`) и режим **Монтаж** с динамическим **Профилем игры** (`Общий / War Thunder`), аппаратным GPU-кодированием (**`NVENC` / `AMF` / `QSV`** + авто-fallback на `libx264`), полной поддержкой 3-й дорожки Discord и автонумерацией (`_2`, `_3`) для защиты от перезаписи.
- **Запуск и тесты**: `kurulum.bat` → `baslat.vbs`. Тесты: `pip install -r requirements-dev.txt && pytest -v`.

---

<a id="中文"></a>
## 🇨🇳 中文简介 (`v1.3.0`)

**KlipTakt** 是一款轻量、开源的三标签深色毛玻璃桌面应用（`PySide6`：**粗剪 · AI 剪辑 · Shorts**），原位读取 20–40 GB+ 多音轨录屏（零文件复制）。

- **多音轨粗剪**：自动识别游戏音轨、麦克风与可选 **第 3 轨 Discord 语音**，支持多窗口自动语言识别与跨模块共享 `faster-whisper` 转录缓存，导出 **DaVinci Resolve (`.fcpxml`)** 与 **Premiere Pro (`.xml`)** 时间线及同步 48 kHz WAV。
- **AI 剪辑**：支持本地 **Ollama**（支持自定义 `ollama_url`）与云端 **Google Gemini**（统一备用模型自动切换及 `401/403`、配额错误明确提示）；提供无损 **禁用片段**（`disabled`）模式、自定义剪辑备注、**30% / 50% / 70%** 剔除上限以及多音轨音频动作保护。
- **Shorts（9:16 竖屏）**：**故事模式**内置离线纯 CPU **YuNet ONNX** 智能构图（居中 / 播客 / 分屏摄像头 + Content ROI），**混剪模式**提供动态 **游戏配置**（通用 / War Thunder），支持自动探测 **GPU 硬件编码（`NVENC` / `AMF` / `QSV`）+ 运行时 `libx264` CPU 回退**、第 3 轨 Discord 混音/XML 以及自动编号（`_2`、`_3`）防覆盖保护。
- **启动与测试**：Windows 下运行 `kurulum.bat` → `baslat.vbs`。单元测试：`pip install -r requirements-dev.txt && pytest -v`。

---

## 🗺️ Community Roadmap

- [x] **Smart Facecam / Hybrid Split Reframing (9:16)**: Offline CPU YuNet ONNX speaker tracking, `1416/500` split facecam, and Content ROI auto-zoom across MP4 & NLE XML exports.
- [x] **Multi-Track A3 (Discord / Friend Voice) Roles**: Full 3-track support across Rough Cut, AI Edit, and Shorts (shared Whisper cache, MP4 mixing, and NLE XML tracks).
- [x] **Transcript-Based AI Edit Mode**: Windowed Ollama & Gemini smart cutting with lossless `Disable` mode, custom edit notes, and automatic fallback.
- [ ] **Visual Kill / Action Protection for AI Edit (v1.4)**: VLM/visual action guard alongside multi-track audio protection.
- [x] **Hardware NVENC / AMF / QSV Encoding Toggle**: Live hardware-probed GPU H.264 acceleration (`NVENC` / `AMF` / `QSV`) with automatic runtime `libx264` CPU fallback and Settings toggle.
- [ ] **Animated Word-by-Word Karaoke Subtitles**: Optional active-word highlight tags (`\k` / color pop) in `.ass` subtitle styles.
- [ ] **macOS & Linux Launcher Scripts**: Native `install.sh` and `.desktop` / `.app` wrappers alongside Windows `kurulum.bat`.
- [ ] **Batch Watch-Folder Queue**: Background queue processing across multiple recordings overnight.

## License

Copyright (C) 2026 **Ozi2635**

KlipTakt is free software licensed under the [GNU General Public License v3.0](LICENSE). Anyone is free to use, study, share, and modify it, provided that original copyright attribution is preserved and any derivative work is also distributed under GPLv3. Contributions, issues, and pull requests are welcome!
