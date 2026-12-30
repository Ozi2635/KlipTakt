# KlipTakt

![CI](https://github.com/Ozi2635/KlipTakt/actions/workflows/ci.yml/badge.svg)
![KlipTakt](docs/screenshot.png)

<p align="center">
  <strong>v1.5.1 · Open-Source Multi-Track Rough Cut, Multi-Vlog, AI Edit &amp; Vertical Shorts Engine for Desktop Creators</strong><br>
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

### Key Capabilities (`v1.5.1`)

1. **Multi-Track & Multi-Clip Vlog Rough Cut Engine (`.fcpxml` & `.xml`)**
   - **Single Video & Multi-Vlog Unified Timeline**: Process a single multi-hour recording or combine multiple mixed-FPS/resolution clips end-to-end onto one unified **DaVinci Resolve (`.fcpxml` v1.9)** and/or **Adobe Premiere Pro (`.xml` XMEML v5)** timeline with capture-time / natural filename sorting, smart folder/date project naming, **Silent B-Roll protection** (`Keep Short ≤30s` / `Keep Disabled` / `Skip`, including zero-audio clips), and **Reaction Pre-Roll** (rescues silent focus/aiming moments before reactions after `≥ 8s` silence).
   - **3-Channel Audio Support (Mic + Game + Discord / A3)**: Scans all audio streams via shared `ffprobe` + parallel `volumedetect` to classify Game/Desktop audio, Microphone, optional Discord/Friend voice (3rd track), OBS Mix, and empty tracks.
   - **Frame-Accurate Synced Auxiliary WAVs**: Exports active auxiliary tracks (Mic & Discord) as sample-accurate 48 kHz PCM WAVs attached cleanly to **DaVinci Resolve FCPXML v1.9** (`lane="-1"`, `lane="-2"`) and **Adobe Premiere Pro XMEML v5** (`V1 + A1 + A2 + A3` locked with symmetric `<link>` groups).
   - **Shared Whisper Cache & Multi-Window Auto Language Detection**: Word-level `faster-whisper` (`large-v3` / `medium` / `small` / `base`, CUDA `float16` / CPU `int8` fallback) uses 3-window active-speech voting for reliable auto language detection and shares a single per-file fingerprinted transcript cache (including 3-track `t1_t3` mixes) across **Rough Cut**, **AI Edit**, and **Shorts**.

2. **AI Edit Tab (Transcript-Based Smart Cutting)**
   - **Local AI (Ollama) & Cloud AI (Google Gemini)**: Powered by a single-source Gemini model manager (`core/gemini_models.py`, default `gemini-3.5-flash-lite`) with automatic fallback rotation on `404`/`429` and immediate clear errors on `401`/`403` or full-quota exhaustion (zero silent 0-cut failures).
   - **Lossless `Disable` Mode & Custom Edit Notes**: Choose **Hard Cut** or **Disable** (keeps dropped blocks disabled on the timeline with `[AI-Eleme]` markers across all audio tracks), guide the AI with a custom edit note, and control drop caps (**Light 30% · Balanced 50% · Strict 70%**) with automatic multi-track audio action protection.
   - **Synced NLE Selector**: Direct `DaVinci | Premiere | Both` selector synchronized across Rough Cut, AI Edit, and Settings.

3. **Vertical Shorts Generator (35–50s, 1080×1920)**
   - **Story & Action Montage Modes**:
     - *Story / Podcast*: Local AI (**Ollama** with custom `ollama_url` support and isolated subprocess VRAM cleanup), **Fast Mode (No AI)**, or **Google Gemini API** — hardened with **deterministic sentence boundary snapping**, anti-outro/anti-meta-chat filtering, and a strict **`Max Clips` (`3 | 5 | 8`)** ceiling without quota-padding. Includes two-pass CPU **YuNet ONNX** Smart Reframing (`Center` / `Podcast` / `Split Facecam` with corner-anchor hysteresis, static B-Roll face filtering & scene-cut-aligned look-ahead, `0 MB GPU VRAM`).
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
│   ├── pipeline.py         # Headless (PySide6-free) Single/Multi-Clip Rough Cut, AI Edit & Shorts orchestrators
│   ├── media_info.py       # Multi-clip ffprobe metadata, capture-time/natural sorting & smart project naming
│   ├── ai_edit.py          # Windowed LLM AI Edit planner (Cut / Disable, 30/50/70% caps, action guard)
│   ├── gemini_models.py    # Single-source Gemini defaults, fallback chain & error classification
│   ├── transcriber.py      # Shared faster-whisper + multi-window language vote + subprocess VRAM isolation
│   ├── audio_analyzer.py   # Shared ffprobe + volumedetect track classifier (Mic/Game/Discord/Mix)
│   ├── rough_cut.py        # Cached JSON rough cut planner (Tight / Balanced / Relaxed + Reaction Pre-Roll)
│   ├── shorts_ai.py        # 3-mode selector + sentence boundary snapping + global quality-gated top-K pool
│   ├── shorts_montage.py   # Action Montage builder + pluggable GameDetector (generic / war_thunder)
│   ├── smart_reframe.py    # Two-pass CPU YuNet Smart Reframe (corner anchor hysteresis + static face filter)
│   ├── subtitle_gen.py     # Vertical .ass subtitle builder (Chinese char-wrap & Cyrillic/Latin fonts)
│   ├── shorts_render.py    # FFmpeg 16:9 -> 9:16 render (NVENC/AMF/QSV + CPU fallback) + 3-track amix + .ass burn
│   ├── cancellation.py     # Cooperative ProcessController & subprocess cleanup
│   ├── logging_utils.py    # Unified UTC ISO-8601 diagnostic & crash logger
│   └── models/             # Bundled MIT YuNet ONNX face detector (face_detection_yunet_2023mar.onnx)
├── exporters/
│   ├── __init__.py         # Shared probe wrapper, multi-clip unified timeline router, WAV & URI helpers
│   ├── davinci_fcpxml.py   # DaVinci Resolve FCPXML v1.9 (single & multi-asset spine, disabled clips, 9:16)
│   └── premiere_xml.py     # Premiere Pro XMEML v5 (.xml) (single & multi-clip V1+A1+A2+A3 links, disabled clips)
├── ui/
│   ├── app.py              # 3-tab dark-glass HUD (Rough Cut · AI Edit · Shorts) + crash hooks
│   ├── multiclip_dialog.py # Multi-Clip ordering, project naming & timeline resolution/FPS modal
│   ├── settings_dialog.py  # 4-card dark-glass settings (incl. Whisper model, Gemini fetch, cache tools)
│   └── shorts_wizard.py    # Smart GPU/VRAM detection & one-click Ollama model wizard
├── tests/                  # Fast mock-based pytest unit suite (zero GPU/FFmpeg/network required)
├── locales/                # Full 5-language UI parity: tr.json, en.json, de.json, ru.json, zh.json
├── .github/workflows/      # Lightweight Windows CI workflow (ci.yml)
├── kurulum.bat             # One-click Windows setup (Python 3.12, FFmpeg, .venv, CUDA libs & KlipTakt.lnk)
├── baslat.cmd              # Windows 11 VBScript-free fallback launcher (.venv\Scripts\pythonw.exe ui\app.py)
├── baslat.vbs              # Legacy console-free launcher (kept for backwards compatibility)
├── install_linux.sh        # One-click Linux setup (.venv & dependencies)
└── run_linux.sh            # Linux launcher script
```

### Quick Start (Windows)

1. Clone or download this repository.
2. Double-click **`kurulum.bat`** — verifies Python 3.12, installs FFmpeg via `winget` if missing, creates `.venv`, installs dependencies, adds CUDA 12 libraries if an NVIDIA GPU is detected, and generates the **`KlipTakt.lnk`** shortcut.
3. Double-click **`KlipTakt.lnk`** (or **`baslat.cmd`**) to launch **KlipTakt** with zero console window clutter.

### Running Tests

```bash
pip install -r requirements-dev.txt
pytest -v
```

### Third-Party Models & Attribution

- **`core/models/face_detection_yunet_2023mar.onnx`**: From [OpenCV Zoo (`face_detection_yunet`)](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), licensed under the **MIT License** (~232 KB). See [core/models/README.md](core/models/README.md).

---

<a id="türkçe"></a>
## 🇹🇷 Türkçe Özet (`v1.5.1`)

**KlipTakt**, 20–40 GB boyutundaki çok kanallı ham kayıtları ve çoklu vlog kliplerini kopyalamadan doğrudan yerinde işleyen 3 sekmeli koyu cam HUD masaüstü uygulamasıdır (**Kaba Kurgu · AI Kurgu · Shorts**).

- **Kaba Kurgu & Çoklu Vlog**: Tek parça kayıtların yanında birden fazla klibi çekim saatine göre sıralayıp tek **DaVinci Resolve (`.fcpxml` v1.9)** ve **Premiere Pro (`.xml` XMEML v5)** zaman çizelgesinde birleştirir. **Tepki Ön Payı** (`≥ 8 sn` sessizlik sonrası sessiz nişan/dalış koruma), **Sessiz B-Roll koruması** (`Kısa Koru ≤30 sn / Gri Bırak / Atla` + ses-izsiz klip güvenliği), 3. kanal Discord sesi (`Mic + Game + Discord`) ve çok pencereli otomatik dil algılamalı ortak `faster-whisper` önbelleği sunar.
- **AI Kurgu**: Lokal AI (**Ollama**, özel `ollama_url` destekli) veya bulut **Google Gemini** (tek kaynak otomatik yedek model geçişi + `401/403` ve tam kota koruması) ile transkript tabanlı akıllı eleme yapar. Sıfır-kayıplı **Devre Dışı Bırak** (`disabled`) modu, özel kurgu notu, agresiflik tavanları (**%30 / %50 / %70**), çok kanallı ses aksiyon koruması ve senkron NLE seçicisi sunar.
- **Shorts (9:16, 35–50 sn)**: **Anlatım** modunda cümle sınırı koruması, kapanış/meta-sohbet filtresi, kota doldurmayan katı **`Maks. Klip` (`3 | 5 | 8`)** tavanı ve iki aşamalı CPU **YuNet ONNX** Akıllı Kadraj (`Merkez / Podcast / Facecam` — köşe kilidi histerezisi, donuk yüz/B-Roll filtresi ve sahne kesimine hizalı geçiş); **Montaj** modunda dinamik **Oyun Profili** (`Genel / War Thunder`) sunar. Canlı donanım algılamalı **GPU kodlama (`NVENC` / `AMF` / `QSV`) + çalışma anı `libx264` CPU fallback** ve 3. kanal Discord desteği içerir.
- **Üzerine Yazma Koruması & 4 Kartlı Ayarlar**: Çıktı dosyaları eski dosyayı ezmeden otomatik numaralandırılır (`_2`, `_3`), `.cache` planları dosya parmak iziyle saklanır.
- **Kurulum & Test**: `kurulum.bat` → `KlipTakt.lnk` (veya `baslat.cmd`). Birim testler: `pip install -r requirements-dev.txt && pytest -v`.

---

<a id="deutsch"></a>
## 🇩🇪 Kurzbeschreibung (`v1.5.1`, Deutsch)

**KlipTakt** ist eine schlanke Open-Source-Desktop-App (`PySide6`) mit 3-Tab-Dark-Glass-HUD (**Rohschnitt · KI-Schnitt · Shorts**) für Mehrspuraufnahmen und Multi-Clip-Vlogs ohne Dateikopie.

- **Rohschnitt & Multi-Vlog**: Vereint Einzelvideos oder mehrere Clips (automatisch nach Aufnahmezeit sortiert, inkl. **Stummem B-Roll-Schutz** `≤30s aktiv / deaktiviert / überspringen` und **Reaktions-Vorlauf** nach `≥ 8s` Stille) auf einer gemeinsamen **DaVinci Resolve (`.fcpxml`)** & **Premiere Pro (`.xml`)** Timeline — inklusive **3. Discord-Spur**, Mehr-Fenster-Spracherkennung (`faster-whisper`) und synchroner 48-kHz-WAVs.
- **KI-Schnitt**: Transkriptbasierte Auswahl über **Ollama** (inkl. benutzerdefinierter `ollama_url`) oder **Google Gemini** (zentrale Fallback-Modellkette, sofortige `401/403`- & Kontingent-Meldungen), verlustfreier **Deaktivieren**-Modus (`disabled`), eigene Schnittnotiz, Schnittstärken (**30 % / 50 % / 70 %**) und automatischer Mehrspur-Actionschutz.
- **Shorts (9:16)**: **Story**-Modus mit Satzgrenzen-Schutz, Outro-/Meta-Chat-Filter, strikter **`Max. Clips` (`3 | 5 | 8`)** Obergrenze und zweistufigem Offline-CPU-**YuNet-ONNX** Smart Framing (`Mitte / Podcast / Split Facecam` mit Eck-Hysterese, Standbild-Filter & Schnitt-Synchronisierung); **Montage**-Modus mit **Spielprofil** (`Allgemein / War Thunder`), GPU-Encoding (**`NVENC` / `AMF` / `QSV`** + `libx264`-Fallback), 3-Spur-Discord-Audio sowie Überschreibschutz (`_2`, `_3`).
- **Start & Tests**: `kurulum.bat` → `KlipTakt.lnk` (oder `baslat.cmd`). Tests: `pip install -r requirements-dev.txt && pytest -v`.

---

<a id="русский"></a>
## 🇷🇺 Краткий обзор (`v1.5.1`, Русский)

**KlipTakt** — открытое настольное приложение (`PySide6`) с 3-вкладочным тёмным HUD (**Черновой · ИИ-монтаж · Shorts**) для обработки многодорожечных записей (20–40 ГБ+) и мульти-клип влогов без копирования файлов.

- **Черновой монтаж и Мульти-Влог**: Объединяет одиночные записи или несколько клипов на едином таймлайне **DaVinci Resolve (`.fcpxml`)** и **Premiere Pro (`.xml`)** с автосортировкой по времени съёмки, **защитой тихого B-Roll** (`≤30 с оставить / серым / пропустить`, включая клипы без аудио), **предзапасом реакции** после `≥ 8 с` тишины, поддержкой **3-й дорожки Discord** и общим кэшем `faster-whisper`.
- **ИИ-монтаж**: Умная отборка по транскрипту через локальный **Ollama** (с поддержкой пользовательского `ollama_url`) или облачный **Google Gemini** (единая цепочка резервных моделей + явные ошибки `401/403` и квоты), режим без потерь **Отключить** (`disabled`), заметка для ИИ и пороги агрессивности (**30% / 50% / 70%**).
- **Shorts (9:16)**: Режим **Рассказ** с выравниванием по границам предложений, фильтром концовок, строгим потолком **`Макс. клипов` (`3 | 5 | 8`)** без добивки квоты и двухпроходным CPU **YuNet ONNX** Smart Framing (`Центр / Подкаст / Facecam` с гистерезисом угла и фильтром статичных лиц); режим **Монтаж** с **Профилем игры** (`Общий / War Thunder`), GPU-кодированием (**`NVENC` / `AMF` / `QSV`** + авто-fallback на `libx264`), 3-й дорожкой Discord и защитой от перезаписи (`_2`, `_3`).
- **Запуск и тесты**: `kurulum.bat` → `KlipTakt.lnk` (или `baslat.cmd`). Тесты: `pip install -r requirements-dev.txt && pytest -v`.

---

<a id="中文"></a>
## 🇨🇳 中文简介 (`v1.5.1`)

**KlipTakt** 是一款轻量、开源的三标签深色毛玻璃桌面应用（`PySide6`：**粗剪 · AI 剪辑 · Shorts**），原位读取 20–40 GB+ 多音轨录屏与多片段 Vlog（零文件复制）。

- **多音轨粗剪与多片段 Vlog**：支持单长视频或多片段合并至同一 **DaVinci Resolve (`.fcpxml`)** 与 **Premiere Pro (`.xml`)** 时间线（按拍摄时间排序、智能项目命名、**静音 B-Roll 保护** `≤30秒保留 / 置灰禁用 / 跳过` 及无音轨片段安全兼容、**长静音后反应前置留白**），自动识别游戏音轨、麦克风与可选 **第 3 轨 Discord 语音** 并共享 `faster-whisper` 缓存。
- **AI 剪辑**：支持本地 **Ollama**（支持自定义 `ollama_url`）与云端 **Google Gemini**（统一备用模型自动切换及 `401/403`、配额错误明确提示）；提供无损 **禁用片段**（`disabled`）模式、自定义剪辑备注、**30% / 50% / 70%** 剔除上限以及多音轨音频动作保护。
- **Shorts（9:16 竖屏）**：**故事模式**具备句子边界对齐、片尾/闲聊过滤、不凑数的严格 **`最大片段数`（`3 | 5 | 8`）** 上限与双遍纯 CPU **YuNet ONNX** 智能构图（居中 / 播客 / 分屏摄像头：角落锁定迟滞、静态人脸过滤与切镜前瞻对齐）；**混剪模式**提供动态 **游戏配置**（通用 / War Thunder），支持 **GPU 硬件编码（`NVENC` / `AMF` / `QSV`）+ `libx264` CPU 回退**、第 3 轨 Discord 混音及自动编号（`_2`、`_3`）防覆盖。
- **启动与测试**：Windows 下运行 `kurulum.bat` → `KlipTakt.lnk`（或 `baslat.cmd`）。单元测试：`pip install -r requirements-dev.txt && pytest -v`。

---

## 🗺️ Community Roadmap

- [x] **Multi-Clip Vlog Unified Timeline & Silent B-Roll Protection**: Multi-asset FCPXML/XMEML single-sequence Rough Cut with capture-time sorting, smart naming, Reaction Pre-Roll, and video-only B-Roll support.
- [x] **Smart Facecam / Hybrid Split Reframing (9:16)**: Two-pass CPU YuNet ONNX speaker tracking with corner-anchor hysteresis, static B-Roll face filtering, and scene-cut-aligned look-ahead transitions across MP4 & NLE XML exports.
- [x] **Multi-Track A3 (Discord / Friend Voice) Roles**: Full 3-track support across Rough Cut, AI Edit, and Shorts (shared Whisper cache, MP4 mixing, and NLE XML tracks).
- [x] **Transcript-Based AI Edit Mode**: Windowed Ollama & Gemini smart cutting with lossless `Disable` mode, custom edit notes, and automatic fallback.
- [ ] **Visual Kill / Action Protection for AI Edit (v1.5)**: VLM/visual action guard alongside multi-track audio protection.
- [x] **Hardware NVENC / AMF / QSV Encoding Toggle**: Live hardware-probed GPU H.264 acceleration (`NVENC` / `AMF` / `QSV`) with automatic runtime `libx264` CPU fallback and Settings toggle.
- [ ] **Animated Word-by-Word Karaoke Subtitles**: Optional active-word highlight tags (`\k` / color pop) in `.ass` subtitle styles.
- [ ] **macOS & Linux Launcher Scripts**: Native `install.sh` and `.desktop` / `.app` wrappers alongside Windows `kurulum.bat`.
- [ ] **Batch Watch-Folder Queue**: Background queue processing across multiple recordings overnight.

## License

Copyright (C) 2026 **Ozi2635**

KlipTakt is free software licensed under the [GNU General Public License v3.0](LICENSE). Anyone is free to use, study, share, and modify it, provided that original copyright attribution is preserved and any derivative work is also distributed under GPLv3. Contributions, issues, and pull requests are welcome!
