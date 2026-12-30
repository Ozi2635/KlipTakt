# Changelog

All notable changes to **KlipTakt** are documented in this file.

## [v1.5.1] - 2026-12-30

### ✨ Highlights (TR)

- **Bağıl (Adaptive) Oyun Ses Aksiyon Algılama**: `core/audio_analyzer.py` içindeki sabit `-30/-36/-26 dBFS` mutlak tavan kilitleri kaldırılıp kanalın kendi aktif tabanına ve dinamik aralığına göre tamamen bağıl aksiyon tespiti eklendi; kısık OBS oyun kanallarında da çatışma pikleri güvenle yakalanırken ölü/boş kanallarda gürültü eleniyor ve `core/ai_edit.py` tek kaynağa bağlandı.
- **AI Kurgu `%85` Pencere Anomali Soft-Cap & LLM Seçim Önbelleği**: Geçerli AI yanıtlarında pencere eleme oranı `%85`'i aştığında tüm kesimleri sıfırlamak yerine deterministik öncelik sırasıyla `%78`'e yumuşak geri yükleme uygulanıyor. Sağlıklı `AIEditSelection` kararları `.cache` altında saklanarak `Sıkı Kes ↔ Devre Dışı Bırak` ve `DaVinci ↔ Premiere` geçişleri `<1 sn` sürer; isteğe bağlı **"Yeniden AI Analizi"** seçeneği eklendi.
- **Whisper Halüsinasyon Filtresi**: Latin hedefli transkriptlerde yabancı alfabe (CJK/İbranice/Yunanca/Arapça/Kiril) bozulmalarını, sıfır süreli tekrar döngülerini ve aşırı düşük olasılıklı nefes/klavye hayalet segmentlerini eler (`"half hp"`, `"nice"` gibi İngilizce oyun terimlerini korur).
- **Shorts `-14 LUFS`, Senkron NLE `.srt` & Kesilmiş Hafif 48 kHz WAV**: Shorts ses çıkışlarına OBS dengesini bozmadan `-14 LUFS` (`loudnorm`) eklendi; tüm NLE Shorts Anlatım modlarında (`davinci_only` ve `premiere_only` dahil) XML yanına otomatik `.srt` üretiliyor ve Shorts XML'leri tüm saatlik kayıt yerine yalnızca klip aralığını kapsayan kesilmiş hafif WAV dosyalarıyla kare hassasiyetinde hizalanıyor.
- **Altyapı Hijyeni, VFR Rozeti & Windows 11 Başlatıcısı**: `logs/klipTakt.log` için `RotatingFileHandler` (`2 MB × 2`), `tests/conftest.py` ile tam `pytest` log izolasyonu, açılışta `.cache` otomatik LRU temizliği (`30 gün / 100 MB`), tekli/çoklu dosya kartında engellemeyen VFR uyarı rozeti ve `kurulum.bat` sonunda oluşturulan VBScript'siz `KlipTakt.lnk` + `baslat.cmd` başlatıcısı eklendi.

### 🌍 English Release Notes

- **Adaptive Relative Audio Action Detection & Hallucination Filter**: Replaced fixed absolute dBFS floors with channel-relative active-baseline peak/transient thresholds (single source of truth shared with AI Edit) and added a deterministic Whisper hallucination filter for foreign-script noise, zero-duration repetition loops, and ultra-low-confidence breath ghosts while preserving English gaming callouts.
- **AI Edit 85% Window Soft-Cap & Deterministic LLM Selection Cache**: Valid LLM windows exceeding 85% drop ratio now deterministically soft-cap back to 78% via `_restore_priority` instead of discarding all window cuts. Healthy `AIEditSelection` results are cached under `.cache` for `<1s` `Cut ↔ Disable` and `DaVinci ↔ Premiere` switching, with a UI **Re-run AI Analysis** override checkbox.
- **Shorts `-14 LUFS`, Companion NLE `.srt`, & Trimmed Auxiliary WAVs**: Added `-14 LUFS` `loudnorm` without sidechain ducking, automatic companion `.srt` generation across all Shorts Story NLE modes (including `davinci_only`/`premiere_only`), and frame-accurate trimmed `[min_start, max_end]` 48 kHz auxiliary WAVs for DaVinci FCPXML v1.9 and Premiere XMEML v5.
- **Maintenance Hygiene, VFR Warning Badge & Win11 Launcher**: Added `RotatingFileHandler` (`2 MB × 2`), automatic `pytest` log isolation (`tests/conftest.py`), startup `.cache` LRU pruning (`30 days / 100 MB`), non-blocking VFR warning badges in single & multi-clip file cards, and VBScript-free `KlipTakt.lnk` + `baslat.cmd` Windows 11 launchers in `kurulum.bat`.

## [v1.4.1] - 2026-12-28

### ✨ Highlights (TR)

- **Yeni Nesil Yerel Ollama LLM Kademeleri (Qwen 3 / 3.5)**: GPU VRAM algılaması güncel modellere taşındı ve her VRAM kademesinde tek bir net `★ Önerilen` işareti tanımlandı (`≤4 GB → qwen2.5:3b`, `6 GB → qwen3.5:4b`, `8 GB → qwen3:8b`, `10–12 GB+ → qwen3.5:9b`, alternatifler: `qwen3:4b-instruct`, `qwen3:14b`, `gemma4:12b`).
- **Dinamik Kurulu Model Tarama (`/api/tags`) & Sürüm Uyarısı (`/api/version`)**: Kurulum sihirbazı yerel Ollama sunucusunda halihazırda kurulu diğer modelleri otomatik tarayıp seçime ekler; Ollama `< 0.31.2` ise kullanıcıyı engellemeden güncelleme uyarısı gösterir.
- **Ollama API Sertleştirme**: Tüm AI Kurgu ve Shorts çağrılarına top-level `"think": false` + `<think>...</think>` savunma temizliği, Structured Outputs JSON Schema, VRAM'e göre sabit `num_ctx` (`≤4 GB: 4096`, `6 GB+: 8192`), kararlı sampling (`temperature: 0.2`, `top_p: 0.8`, `top_k: 20`, `repeat_penalty: 1.05`) ve `keep_alive: "5m"` + `finally` bloğunda `keep_alive: 0` VRAM boşaltma eklendi.
- **Anti-Moderatör Prompt Kalkanı & Arayüz Düzeltmesi**: AI Kurgu ve Shorts sistem promptlarına oyun içi heyecan/argo tepkilerini politika ihlali saymama kuralı eklendi; Türkçe arayüzdeki `Ücretsiz Çevrimdışı` başlığı düzeltildi.

### 🌍 English Release Notes

- **Next-Gen Local Ollama Model Tiers (Qwen 3 / 3.5)**: Updated GPU VRAM recommendations with a single unambiguous `★ Recommended` badge per tier (`≤4 GB → qwen2.5:3b`, `6 GB → qwen3.5:4b`, `8 GB → qwen3:8b`, `10–12 GB+ → qwen3.5:9b`) plus dynamic locally installed model discovery via `GET /api/tags` and a non-blocking `< 0.31.2` version warning via `GET /api/version`.
- **Ollama API Hardening & Anti-Moderator Prompt Shield**: Added top-level `"think": false` with `<think>` stripping, VRAM-aware `num_ctx` (`4096` / `8192`), deterministic sampling (`temperature: 0.2`, `top_p: 0.8`, `top_k: 20`, `repeat_penalty: 1.05`), `keep_alive: "5m"` chunk warming with `finally` `keep_alive: 0` VRAM eviction, and an anti-moderator video-editor role boundary rule for AI Edit & Shorts.

## [v1.4.0] - 2026-12-28

### ✨ Highlights (TR — GitHub Release Özeti)

- **Çoklu Klip / Vlog Birleşik Timeline (`Multi-Clip Rough Cut`)**: Birden fazla video klibi ara render veya dosya kopyalama olmadan tek bir **DaVinci Resolve (`.fcpxml` v1.9)** ve/veya **Adobe Premiere Pro (`.xml` XMEML v5)** zaman çizelgesinde art arda birleştirir. Çekim saatine (`creation_time`) veya doğal dosya adına göre sıralama, karışık FPS/çözünürlüklü kaynakları kare hassasiyetinde ortak timeline formatına hizalama, akıllı proje/çıktı adlandırma ve klip bazlı çok kanallı ses (`Mic + Game + Discord`) ile ortak Whisper önbelleği korunur.
- **Çoklu Klip Sessiz B-Roll Koruması ve Ses-İzsiz Klip Güvenliği**: Yalnızca Çoklu Klip modunda görünen **Sessiz B-Roll** seçicisi (`Kısa Koru ≤30 sn` · `Gri Bırak` · `Atla`) konuşmasız kısa B-Roll çekimlerini timeline'daki yerinde korur veya NLE'de tek tuşla açılabilecek şekilde devre dışı (`disabled`) bırakır; `> 30 sn` unutulmuş boş kayıtları otomatik atlar. Hiç ses akışı olmayan (`audio_present=False` / drone / timelapse) klipler sesli A-Roll kliplerle aynı timeline'da hatasız işlenir.
- **Kaba Kurgu Tepki Ön Payı (`Reaction Pre-Roll`)**: Uzun sessizlik (`>= 8.0 sn`) sonrasında gelen ilk tepki konuşmalarının ön payını profil bazlı (`Sıkı: 3.0 sn` · `Dengeli: 4.0 sn` · `Rahat: 4.5 sn`) geriye uzatarak nişan alma veya sessiz bomba dalışı gibi odaklanma anlarını kurtarır; kayıt başı koruması ve akıcı sohbette şişmeme garantisiyle çalışır.
- **AI Kurgu Tepki Ön Payı Köprüsü, Giriş/Kapanış Kilidi ve Evrensel Bağlam Kalibrasyonu**: Kaba Kurgu'daki `apply_reaction_preroll` katmanı AI Kurgu aday blok hazırlığına bağlanarak `>= 8.0 sn` sessizlik sonrası gelen tepkilerin profil uyumlu (`Sıkı: 3.0 sn` · `Dengeli: 4.0 sn` · `Hafif: 4.5 sn`) odaklanma ön payını kayıt başını şişirmeden korur. Deterministik `protect_intro_outro` kilidi `Sıkı` modda bile ilk anlamlı açılış/selamlama ve son geçerli kapanış bloklarının kopmasını önlerken, evrensel karar promptu kurulum–sonuç (`Setup–Payoff`) bağlamı, kısa tepki önceliği, çekim içi meta-sohbet/tekrar elemesi ve `AI Kurgu Notu` mutlak önceliği ile keskinleştirildi.
- **Shorts Smart Reframe (İki Aşamalı Facecam Karar Motoru)**:
  - **Köşe Kilidi + Histerezis (`Corner Anchor`)**: Sabit köşedeki facecam kutusunu medyan koordinatlarla kilitler; yayıncı kafasını yana çevirdiğinde yüz algılama anlık kopsa bile sahne kesimi yoksa `4.5 sn` boyunca letterbox'a düşmez ve mikro titreşim yapmaz.
  - **Donuk Yüz / B-Roll Filtresi**: Fotoğraf, B-Roll veya YouTube küçük resimlerindeki sıfır hareketli statik yüzlerin ve kilitli köşe dışındaki rastgele yüzlerin sahte split-screen tetiklemesini engeller.
  - **Sahne Kesimine Hizalı Look-Ahead Geçiş**: İki aşamalı tarama ile mod geçişlerini `t=0.0` ve gerçek sahne kesimlerine hizalayarak klip başındaki ve kesim sonrasındaki 1–2 saniyelik gecikmeli blur letterbox parlamalarını ortadan kaldırır.
- **Shorts Anlatım Kalitesi, Cümle Sınırı Koruması ve Katı `Maks. Klip` Tavanı**:
  - **Cümle Sınırı Koruması (`snap_to_sentence_boundaries`)**: Seçilen kesitleri Whisper kelime/segment zaman damgalarına göre tam cümle başı ve sonuna hizalar; MP4, gömülü `.ass` altyazı ve NLE `.fcpxml`/`.xml` çıktıları aynı sınırları kaymasız paylaşır.
  - **Kapanış & Meta-Sohbet Filtresi**: Uzun video kapanışlarını, abone/yorum çağrılarını ve bağlamsız kanal içi planlama sohbetlerini eleyen sertleştirilmiş çok dilli aday seçim kuralları ve sonda kalan veda kırpıcısı eklendi.
  - **Kota Doldurmayan Katı `Maks. Klip` (`3 | 5 | 8`) Tavanı**: Tüm pencerelerden gelen adaylar global havuzda çakışma temizliğinden ve sabit kalite barajından (`min_score = 7.0`) geçer; barajı geçen az sayıda güçlü an varsa sayı doldurmak için düşük kaliteli klip üretilmez.
- **5 Dilli Arayüz Senkronizasyonu ve HUD Cilası (`TR · EN · DE · RU · ZH`)**: Tüm dil dosyaları %100 anahtar ve yer tutucu eşitliğine getirildi, kullanılmayan eski anahtarlar temizlendi ve uzun etiketli dillerde (Almanca/Rusça) üst sekme ile 3 sütunlu parametre kartı buton taşmaları giderildi.

---

### 🌍 English Release Notes

#### Added
- **Multi-Clip / Vlog Unified Timeline (Rough Cut)**:
  - New `Single Video | Multi-Vlog` mode selector in Rough Cut, automatic multi-file drag-and-drop switch, and **Clip Order & Timeline Format** modal (`ui/multiclip_dialog.py`) with persistent `"Don't show again"` ordering tip.
  - Capture-time (`creation_time` with filesystem `mtime` fallback) and natural filename sorting (`clip_2` < `clip_10`), smart folder/date project naming (`suggest_multiclip_project_name`), and mixed-FPS/resolution multi-asset single-sequence exports for **DaVinci Resolve FCPXML v1.9** and **Adobe Premiere Pro XMEML v5**.
- **Multi-Clip Silent B-Roll Protection & Video-Only Clip Safety**:
  - Deterministic `apply_silent_broll_policy` with 3 modes (`Keep Short ≤30s`, `Keep Disabled`, `Skip`) exclusively in Multi-Clip mode, plus safe handling of zero-audio (`hasAudio="0"`) clips across audio probing, rough cut, and NLE XML exporters.
- **Rough Cut Reaction Pre-Roll**:
  - Deterministic `apply_reaction_preroll` layer rescuing silent aiming/focus moments before reactions that follow `>= 8.0s` silence (`3.0s / 4.0s / 4.5s` for `Tight / Balanced / Relaxed`), without bloating rapid conversation or pulling dead air at recording start (`t=0`).
- **Shorts Story `Max Clips` (`3 | 5 | 8`) & Sentence Boundary Snapping**:
  - Global candidate pooling (`select_top_shorts`) with overlap deduplication, strict `min_score = 7.0` threshold (zero quota-padding), deterministic `snap_to_sentence_boundaries`, and anti-outro / anti-CTA / anti-meta-chat rules.

#### Improved
- **AI Edit Reaction Pre-Roll Bridge, Intro/Outro Lock & Universal Calibration**:
  - Connected `apply_reaction_preroll` directly into AI Edit candidate block preparation (`3.0s / 4.0s / 4.5s` pre-roll after `>= 8.0s` silence with record-start guard and downstream plan preservation), added deterministic `protect_intro_outro` bookend protection across `Cut` and `Disable` modes, and calibrated universal LLM decision rules (setup–payoff continuity, short reactions over long tangents, in-recording meta-talk/repetition filtering, and user edit note override priority).
- **Shorts Smart Reframe (`split_facecam`)**:
  - Two-pass look-ahead timeline engine (`core/smart_reframe.py`) featuring smoothed `CornerAnchor` locking with `4.5s` head-turn hysteresis, ROI motion-energy rejection of static photos/thumbnails, and exact scene-cut transition alignment.
- **Localization & HUD Layout**:
  - Full 290-key parity across `tr.json`, `en.json`, `de.json`, `ru.json`, and `zh.json`, orphan key cleanup, and fixed-size top-bar / compact 3-column segmented buttons preventing text truncation across all 5 languages.
