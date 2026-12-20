# Spotify Şarkı Karar Destek Sistemi

Müzik platformlarındaki editör ekiplerinin **günde binlerce yeni yüklenen şarkıyı** yönetmesine yardımcı olan uçtan uca bir makine öğrenmesi karar destek sistemi:

1. **Playlist Yönlendirme (8 sınıf):** Şarkıyı yalnızca ses özelliklerinden 8 ana playlist kategorisinden birine yönlendirir; güven düşükse (`< %45`) editör onayına bırakır.
2. **Hit Potansiyeli (ikili sınıflandırma):** Aynı çıkış yılındaki şarkılar arasında üst %25 dilimine girme olasılığını hesaplayarak editöryal inceleme önceliği üretir.
3. **Ülke Yayılımı (3 sınıf):** 68 ülkenin gerçek Spotify günlük Top 200 listelerine göre bir şarkının **Tek ülke (1)**, **Birkaç ülke (2–5)** veya **Yaygın (6+)** düzeylerinden hangisine ulaşacağını kalibre olasılıklarla tahmin eder.

**Ders:** BİL4011 – Makine Öğrenmesi Final Projesi  
**Canlı Demo:** https://spotify-track-decision-support-4tfxenvrprcrvupg9ez8dh.streamlit.app/

---

## Neden Üç Ayrı Model?

- **Tür / playlist yönlendirme** doğrudan şarkının akustik yapısına bağlıdır; bu nedenle yalnızca ses özellikleriyle (popülerlik olmadan) modellenir.
- **"Hit olur mu?"** sorusu ise sesten çok sanatçının mevcut dinleyici kitlesine bağlıdır; bu nedenle ana yönlendirme kararı yerine ikincil bir **önceliklendirme skoru** olarak tasarlanmıştır.
- **Ülke yayılımı modeli**, Spotify'ın kara kutu popülerlik skoru yerine **gerçek Top 200 liste verisini (20,3M satır)** kullanarak *"başarıyı sesten çok sanatçı geçmişi belirler"* bulgusunu farklı bir etiket ve veri kaynağıyla tutarlı biçimde sınar.

---

## Veri Setleri

| Veri Seti | Kullanım Amacı | Kaynak |
|---|---|---|
| Spotify Tracks Dataset (114 bin satır, `track_genre`) | Playlist etiketleri (8 kategori) | Kaggle / HF: `maharshipandya/spotify-tracks-dataset` |
| "Almost a million Spotify tracks" (~900 bin satır) | Hit modeli (popülerlik, takipçi, çıkış yılı) | Zenodo: `11453410` |
| Spotify Charts (20,3M Top 200 satırı, 2017–2021, 69 bölge) | Ülke yayılımı etiketleri (`Global` hariç 68 ülke) | Kaggle: `dhruvildave/spotify-charts` |
| Spotify 1.2M+ Songs & 1921–2020 (600k+) | Listeye giren şarkıların ses özellikleri | Kaggle: `rodolfofigueroa/spotify-12m-songs`, `yamaerenay/spotify-dataset-19212020-600k-tracks` |

Ham veri dosyaları boyut nedeniyle repoda **bulunmaz**; yeniden üretmek için kaynak sayfalarından indirilmelidir.

---

## Keşifsel Veri Analizi (EDA), Aykırı Değerler ve Ön İşleme

Tüm ham ve temiz veri setleri `Kodlar/00_eda.py` ile incelenmiştir (özet: `results/eda_summary.json`, grafikler: `results/eda_*.png`):

- **Playlist verisi (`114.000 → 69.599` şarkı, `16.009` sanatçı):**
  - 114 Spotify türü el yapımı şemayla **8 kategoriye** indirildi; müzik stilinden çok içerik tipi olan 5 tür (`children`, `kids`, `comedy`, `disney`, `show-tunes`) dışlandı.
  - Birden fazla kategoriye düşen **9.401 belirsiz şarkı**, yinelenen `(track_name, artists)` kayıtları ve bozuk `duration_ms <= 0` kaydı temizlendi.
  - **Sınıf dengesizliği:** En büyük sınıf *Latin/Dünya* (`%22,7`) ve *Dans/Elektronik* (`%21,1`) iken *HipHop/R&B* yalnızca `%3,1`.
  - **Aykırı değerler ve çarpıklık:** Şarkı süresinde `> 10 dk` (`482` şarkı), `tempo = 0` (`144` şarkı) ve `loudness > 0 dB` (`58` şarkı) gözlendi. Süre çarpıklığı `11,74` iken `log1p(duration_ms)` ile `-0,63` düzeyine indirildi; klasik/ambient gibi uzun gerçek parçalar silinmek yerine log ölçekle dengelendi.
- **Hit verisi (`899.702 → 665.223` şarkı):**
  - Ham veride `artist_followers` için `7.206` eksik değer, `455` geçersiz yıl (`1900–2025` dışı) ve **`popularity == 0` olan `228.879` şarkı (`%25,4`)** tespit edilip temizlendi (yeni veya dinlenmemiş şarkıların yanlış biçimde "hit değil" sayılmasını önlemek için).
  - **Hedef tanımı:** Eski ve yeni şarkıları adil kıyaslamak için aynı çıkış yılındaki şarkıların popülerlikte **üst %25'i** `is_hit = 1` olarak etiketlendi (hit oranı `%25,9`).
  - `artist_followers` çarpıklığı `8,72` iken `log1p` dönüşümüyle `-0,19` oldu.
- **Ülke yayılımı verisi (`20,3M` satır → `103.015` şarkı → `39.240` eşleşen → `24.825` modelleme şarkısı):**
  - `Global` çıkarıldı; şarkılar normalize `başlık + ilk sanatçı` anahtarıyla birleştirildi.
  - **Neden regresyon yerine 3 sınıf?** Listeye girilen ülke sayısı aşırı sağa çarpıktır (**çarpıklık = `4,10`**, medyan = `1`, maks = `68`). Editöryal karar açısından 3 net eşik daha eyleme dönüktür: **Tek ülke (1): `%65,6`**, **Birkaç ülke (2–5): `%20,9`**, **Yaygın (6+): `%13,6`**.
  - **Sızıntıya karşı sanatçı geçmişi:** Her şarkı için sanatçının *yalnızca o şarkının listeye ilk girdiği günden ÖNCE* ulaştığı ülke sayısı, şarkı sayısı, önceki ortalama yayılımı ve ana pazarı (`ev_ulkesi`) ikili arama (`bisect_left`) ile hesaplandı. 2017'de geçmiş görünmediği, 2021'de ise ses eşleşmesi `%20`'ye düştüğü için modelleme **2018–2020** dönemiyle sınırlandı (`24.825` şarkı, `7.554` sanatçı).

---

## Metodoloji

- **Sanatçı sızıntısına karşı bölme:** Tüm görevlerde eğitim/test (`GroupShuffleSplit`) ve çapraz doğrulama (`GroupKFold`) sanatçı bazlıdır; test setinde eğitimde hiç görülmemiş sanatçılar yer alır.
- **Nominal ve döngüsel özellik kodlaması:** Müzikal ton (`key`, 0–11) ve ölçü birimi (`time_signature`) sıralı sayı yerine `LogisticRegression` içinde `OneHotEncoder`, `HistGradientBoosting` içinde doğrudan `categorical_features` olarak işlenir. `06_train_spread.py` içinde çıkış ayı döngüsel (`sin/cos`) kodlanır ve `home_levels` / `priors` yalnızca eğitim setinden hesaplanır.
- **3 model ailesi + hiperparametre ayarı:** Her üç görevde de `LogisticRegression` (doğrusal referans), `RandomForest` ve `HistGradientBoosting` karşılaştırılır; `RandomizedSearchCV` ile en iyi hiperparametreler seçilir.
- **Sınıf dengesizliği ve zamansal doğrulama:** Tüm modeller `class_weight="balanced"` ile eğitilir; Hit ve Yayılma modellerinde ek olarak **zamansal test** (geçmişte eğit, gelecekte test et) uygulanır.

---

## Sonuçlar

### 1. Playlist Yönlendirme Modeli (`14.496` test şarkısı, görülmemiş sanatçılar)

| Model (5-katlı GroupKFold CV) | Doğruluk | Macro F1 (± std) | Süre | Not |
|---|---|---|---|---|
| `RandomForestCompact` | 0,4813 | 0,4452 ± 0,0093 | 27,6 sn | ~56 MB |
| **`HistGradientBoosting` (ayarlı, dağıtılan)** | **0,4749** | **0,4423 ± 0,0087 (ayarlı CV: 0,4471)** | **19,5 sn** | **≈ 3,3 MB (3,26 MiB; Kompakt RF ile CV'de eşdeğer, ~16× küçük)** |
| `RandomForest` (tam derinlik) | 0,5149 | 0,4378 ± 0,0100 | 27,7 sn | Tahmini yüzlerce MB (bellek/disk sınırı nedeniyle dağıtıma uygun değil) |
| `LogisticRegression` | 0,3918 | 0,3645 ± 0,0116 | 4,2 sn | Doğrusal referans |

- **Dağıtılan model test sonuçları (`HistGradientBoosting`, ≈ 3,3 MB / 3,26 MiB):**
  - **Doğruluk:** `0,4806` *(çoğunluk sınıfı baseline: `0,2379` — 2 kattan fazla artış)* | **Top-2 Doğruluk:** `0,6800` | **Top-3 Doğruluk:** `0,8030`
  - **Macro F1:** `0,4520` | **Macro Precision:** `0,4505` | **Macro Recall:** `0,4916` | **Macro Özgüllük:** `0,9258`
- **Özellik mühendisliği kontrolü (3-katlı CV):** 4 akustik etkileşim özelliği (`energy*dance`, `acoustic-energy`, `loudness*energy`, `vocal_ratio`) eklemek Macro F1'i yalnızca `+0,0038` (`0,4402 → 0,4440`) artırdığı için daha yalın 14 özellikli model korunmuştur.
- **Sınıf bazlı hata analizi (Test Recall):**
  - **Güçlü sınıflar:** Metal (`%81`), Chill/Enstrümantal (`%62`), Akustik/Folk (`%61`), Dans/Elektronik (`%59`) — akustik imzası belirgin kategoriler.
  - **Zor sınıflar:** Latin/Dünya (`%37`), Pop (`%33`), HipHop/R&B (`%32`), Rock (`%29`) — `eda_audio_by_category.png` grafiğinde görüldüğü gibi Pop/Rock/Latin-Dünya ses profilleri örtüşmektedir; Latin/Dünya ise ses yerine dil/coğrafya temellidir. Bu nedenle en yüksek olasılık `< %45` olduğunda şarkı editör onayına bırakılır.

### 2. Hit Potansiyeli Modeli (`130.927` test şarkısı, rastgele PR-AUC = `0,259`)

| Model (3-katlı CV, tam özellik seti) | PR-AUC (± std) | ROC-AUC | F1 |
|---|---|---|---|
| **`HistGradientBoosting` (dağıtılan)** | **0,6276 ± 0,0121** | **0,8400** | **0,6115** |
| `RandomForest` | 0,6199 ± 0,0075 | 0,8362 | 0,6113 |
| `LogisticRegression` | 0,5967 ± 0,0107 | 0,8212 | 0,5910 |

**Ablation (Test seti – `HistGradientBoosting`):**

| Özellik Seti | PR-AUC | ROC-AUC | Doğruluk | F1 | Özgüllük |
|---|---|---|---|---|---|
| 1. Sadece ses | 0,428 | 0,709 | 0,609 | 0,501 | 0,558 |
| 2. + Yıl, explicit, albüm büyüklüğü | 0,468 | 0,727 | 0,645 | 0,512 | 0,620 |
| 3. + Sanatçı takipçisi | 0,590 | 0,808 | 0,747 | 0,588 | 0,765 |
| **4. + Sanatçı popülerliği & tür sayısı (dağıtılan)** | **0,627** | **0,846** | **0,763** | **0,625** | **0,764** |

> **Önemli not:** Ses tek başına sınırlı sinyal taşır; asıl sıçrama sanatçı takipçisiyle gelir. Son satırdaki `artist_popularity` değişkeni şarkı popülerliğinden kısmen türetilmiş olabileceği için dikkatle yorumlanmalıdır. **Zamansal test** (`≤ 2021` eğit, `≥ 2022` test): PR-AUC sadece ses `0,423`, tam set `0,679` (farklı test kümesi olduğu için yukarıdaki sayılarla doğrudan kıyaslanmaz).

### 3. Ülke Yayılımı Modeli (`4.569` test şarkısı, görülmemiş sanatçılar)

Sınıf dengesizliği nedeniyle (testte `"Tek ülke"` oranı `%70,1`) doğruluk tek başına yanıltıcıdır; ana metrik **Macro F1**'dir.

| Özellik Seti (Ayarlı Random Forest, aynı test seti) | Macro F1 |
|---|---|
| Çoğunluk sınıfı baseline | 0,275 |
| 1. Sadece ses | 0,452 |
| 2. Sadece sanatçı geçmişi | 0,602 |
| 3. Ses + sanatçı geçmişi | 0,611 |
| **4. + Yayın öncesi ek bilgiler (dağıtılan)** | **0,637** |
| 5. + İlk gün listeye girdiği ülke sayısı (erken uyarı) | 0,743 |

- **5-katlı CV model karşılaştırması:** `RandomForest` `0,658 ± 0,011` (ayarlı `0,660`), `HistGradientBoosting` `0,655 ± 0,014`, `LogisticRegression` `0,638 ± 0,011`.
- **Zamansal test (`2018–2019` eğit, `2020` test):** Sadece ses `0,446` → Ses + geçmiş `0,642` → Tüm yayın öncesi bilgi **`0,666`** Macro F1.
- **Kalibrasyon (ayrı eğitim sanatçı grubu, sigmoid):**
  - Çok-sınıflı olasılık kalitesi iyileşir: Log Loss `0,626 → 0,575`, Brier Skoru `0,356 → 0,321` (üst-sınıf ECE `0,034 → 0,039` ile zaten düşük ve benzer kalır). Dağıtılan test metrikleri: Doğruluk `0,727`, Macro F1 `0,626`, Dengeli Doğruluk `0,660`, Macro Özgüllük `0,845`.
- **Güven eşiği ve editör kuyruğu ödünleşimi (`results/spread_confidence_coverage.png`):**
  - **≥ %70 eşiği (önerilen denge):** Şarkıların **%69'unda** otomatik karar verilir; **kapsanan bu alt kümede** **%87 doğruluk** ve **0,656 Macro F1** elde edilir (tüm test setinde Macro F1 `0,626`), kalan %31 editöre gider.
  - **≥ %80 eşiği (kritik uyarı):** Kapsanan %50'lik alt kümede doğruluk **%93'e** çıkarken **Macro F1 `0,321`'e düşer** — çünkü %80+ güven neredeyse yalnızca çoğunluk sınıfı olan *Tek ülke* şarkılarında oluşur ve nadir sınıflar editöre kayar.

---

## Yerel Çalıştırma

```bash
pip install -r requirements.txt
streamlit run Kodlar/app.py
```

Uygulama, modelleri `app.py` ile aynı veya bir üst dizindeki `models/` klasöründen yükler (`MODEL_DIR` ortam değişkeniyle değiştirilebilir).

### Tüm Analiz ve Eğitimleri Yeniden Üretme

```bash
pip install pandas numpy scikit-learn joblib pyarrow matplotlib
python Kodlar/01_prepare_data.py          # ham CSV'lerden temiz parquet dosyalarını üretir
python Kodlar/00_eda.py                   # EDA özet istatistikleri ve 4 Türkçe EDA grafiği
python Kodlar/02_train_playlist.py        # playlist modeli + CV + FE kontrolü + grafikler
python Kodlar/04_train_hit.py             # hit modeli (3 algoritma) + ablation + zaman testi
python Kodlar/05_prepare_spread.py        # Top 200 listeleri + ses özellikleri -> spread_data.parquet
python Kodlar/06_train_spread.py          # yayılma modeli + kalibrasyon + zaman testi
```

Varsayılan veri klasörü `C:\Makine_Ogrenmesi`'dir (`--data-dir` ile değiştirilebilir).

---

## Depo Yapısı

```text
Kodlar/        00_eda.py, 01–06 eğitim/hazırlık betikleri ve Streamlit uygulaması (app.py)
models/        dağıtılan 3 model (.joblib), sanatçı geçmişi tablosu ve 39k şarkı kütüphanesi
results/       EDA grafikleri (eda_*.png), model metrikleri (JSON/CSV) ve değerlendirme grafikleri
requirements.txt
```

## Streamlit Community Cloud Dağıtımı

1. Depoyu GitHub'a gönderin (`models/` altında 3 `.joblib` dosyasının, `spread_artist_history.csv` ve `song_library.csv.gz` dosyalarının bulunduğundan; ham CSV/parquet dosyalarının eklenmediğinden emin olun).
2. `share.streamlit.io` üzerinden **New app** seçip ana dosya yolunu `Kodlar/app.py` olarak ayarlayın.
3. **Advanced settings** altında Python `3.12` sürümünü seçin; `requirements.txt` içindeki `scikit-learn==1.5.0` sürümü eğitim ortamıyla birebir eşleşir.

---

## Sınırlılıklar

- Playlist etiketleri el yapımı tür eşlemesine dayanır; belirsiz şarkılar (`~%10`) dışlanmıştır.
- Yalnızca ses özellikleri kullanıldığı için söz, dil ve dinleyici etkileşimi yoktur (*Latin/Dünya* bu nedenle sınırlıdır).
- Hit tanımı satış yerine Spotify popülerlik skorunun yıl içi göreli üst %25 dilimidir.
- Ülke yayılımı yalnızca en az 1 ülkede Top 200'e giren şarkıları kapsar ve yaygın şarkılar ses verisiyle daha yüksek oranda eşleşmiştir (`%66` vs `%33`).
- **Sağdan ve soldan kırpılma (censoring):** Ülke sayısı 2021 sonuna kadar izlendiği için geç 2020 çıkışlı şarkılar daha kısa süre izlenir (sağdan kırpılma); 2017 başında zaten listede olan şarkılarda ise "ilk liste günü" gerçek çıkışla karışabilir (soldan kırpılma).
- Spotify ses özelliği API uç noktalarının yeni uygulamalara kapatıldığı bildirildiği için yeni şarkılarda özellikler aynı şemadaki başka bir çıkarıcıdan sağlanmalıdır.
