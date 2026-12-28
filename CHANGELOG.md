# Changelog

All notable changes to **KlipTakt** are documented in this file.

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
