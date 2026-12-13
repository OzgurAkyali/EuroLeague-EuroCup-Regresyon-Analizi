# EuroLeague ve EuroCup maçlarında skor farkı tahmini

[Ana program](regresyon/euroleague_eurocup_regresyon.py) · [Kaynak kodu](regresyon/kaynak/) · [Bağımlılıklar](regresyon/requirements.txt) · [Model karşılaştırması](regresyon/sonuclar/model_karsilastirma.csv) · [Maç tahminleri](regresyon/sonuclar/test_tahminleri.csv)

Takımların maç öncesi istatistikleri, karşılaşmanın kaç sayı farkla biteceğini tahmin etmek için kullanılabilir mi? Bu projede EuroLeague ve EuroCup maçları üzerinde **Ridge regresyonu**, **Random Forest** ve **yapay sinir ağı (ANN)** karşılaştırılır.

Modeller, A takımının maç sonu skorundan B takımının skoru çıkarılarak hesaplanan farkı tahmin eder. Örneğin **+8**, A takımının 8 sayı farkla kazanacağı, **−3** ise B takımının 3 sayı farkla kazanacağı tahminidir. Kazanan, aynı tahminin işaretinden belirlenir.

## Veri seti

Kaynak, Babis Samothrakis’in Kaggle’da paylaştığı [Euroleague & Eurocup Datasets](https://www.kaggle.com/datasets/babissamothrakis/euroleague-datasets/data) veri setidir. Aylık güncellemeler maç sayılarını ve sonuçları değiştirebilir.

Projede kullanılan dört CSV dosyası ana dizinde, `regresyon/` klasörünün yanında bulunur.

| İçerik | EuroLeague | EuroCup |
|---|---|---|
| Maç tarihleri, takımlar ve skorlar | `euroleague_header.csv` | `eurocup_header.csv` |
| Takımların sezonluk maç, sayı ve verimlilik toplamları | `euroleague_teams.csv` | `eurocup_teams.csv` |

## Proje yapısı

Ana program `regresyon/euroleague_eurocup_regresyon.py` sezonlara göre eğitim ve test ayrımını yapar. Aşağıdaki beş modül `regresyon/kaynak/` klasöründe bulunur ve ana program tarafından çağrılır.

| Modül | Görevi |
|---|---|
| [veri_hazirlama.py](regresyon/kaynak/veri_hazirlama.py) | Maçları birleştirme ve takımların geçmiş performansını hesaplama |
| [on_isleme.py](regresyon/kaynak/on_isleme.py) | Eksik değer ataması, uç değer sınırları, çarpıklık, ölçekleme ve VIF |
| [modeller.py](regresyon/kaynak/modeller.py) | Parametre seçimi ve model eğitimi |
| [degerlendirme.py](regresyon/kaynak/degerlendirme.py) | Maç tahminleri, model karşılaştırması ve ortak etki analizi |
| [gorsellestirme.py](regresyon/kaynak/gorsellestirme.py) | SHAP, permütasyon önemi ve grafikler |

## Kurulum ve çalıştırma

Proje Windows üzerinde Python 3.11.9 ile çalıştırılmıştır. [Bağımlılık sürümleri](regresyon/requirements.txt) sabitlenmiştir. İşletim sisteminize uygun komutları proje ana dizininde çalıştırın.

**Windows · PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\regresyon\requirements.txt
.\.venv\Scripts\python.exe .\regresyon\euroleague_eurocup_regresyon.py
```

**macOS ve Linux**

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r regresyon/requirements.txt
.venv/bin/python regresyon/euroleague_eurocup_regresyon.py
```

## Yöntem

1. **Maç öncesi veriler** — İki turnuvanın maçları tarih sırasına konur. Her takım için güncel sezonda ve tüm geçmiş maçlarda attığı ve yediği sayı ortalamaları ile önceki sezonun sayı ve verimlilik ortalamaları hesaplanır. İki takım için toplam 12 girdi kullanılır.
2. **Eğitim ve test** — Her sezonun yaklaşık ilk %85’i eğitime, son %15’i teste ayrılır. Aynı gün oynanan maçlar birlikte tutulur. Ön işleme ayarları yalnızca ilgili eğitim verisinden öğrenilir.
3. **Model seçimi** — Her model için dört ayar karşılaştırılır. Doğrulamada ortalama mutlak hatası (MAE) en düşük ayar seçilir. Test boyunca model sabit kalır, takım ortalamaları tamamlanan maçlarla güncellenir. Rastgelelik tohumu `42` olarak belirlenmiştir.

## Sonuç tabloları

Program her çalıştırıldığında [sonuçlar klasöründeki](regresyon/sonuclar/) 9 CSV dosyası ve 3 grafik güncellenir.

| Konu | Tablolar |
|---|---|
| Performans | [Model karşılaştırması](regresyon/sonuclar/model_karsilastirma.csv) · [Maç tahminleri](regresyon/sonuclar/test_tahminleri.csv) |
| Eğitim ve doğrulama | [Sezon ayrımları](regresyon/sonuclar/sezon_ayrimlari.csv) · [Parametre denemeleri](regresyon/sonuclar/ayar_dogrulama.csv) |
| Veri hazırlama | [Ön işleme ve VIF](regresyon/sonuclar/on_isleme.csv) · [Sezon tarihi uyuşmayan maçlar](regresyon/sonuclar/sezon_tarihi_uyusmayan.csv) |
| Öznitelik önemi | [Permütasyon değerleri](regresyon/sonuclar/permutasyon_onemi.csv) · [Önem sıralaması](regresyon/sonuclar/permutasyon_onemi_siralama.csv) · [Hücum ve savunmanın ortak etkisi](regresyon/sonuclar/ortak_etki.csv) |

## Grafikleri okuma

![EuroLeague ve EuroCup maçlarında gerçek skor farkları ile Ridge tahminlerinin karşılaştırması](regresyon/sonuclar/gercek_tahmin.png)

Her nokta bir test maçını gösterir. Kesikli çizgi üzerindeki noktalarda tahmin ile gerçek skor farkı eşittir. Çizginin üstünde kalan tahminler A takımı lehine, altında kalanlar B takımı lehine sapmıştır.

<details>
<summary>SHAP ve permütasyon önemi grafiklerini göster</summary>

### Ridge tahminine katkılar

![Ridge modelinin 12 girdisi için SHAP özet grafiği](regresyon/sonuclar/ridge_shap.png)

Her nokta bir maçtaki girdi katkısını gösterir. Pozitif değerler tahmini A, negatif değerler B lehine değiştirir. Renk, girdinin düşük veya yüksek olduğunu gösterir.

### Üç modelde değişken önemi

![Ridge, Random Forest ve ANN için permütasyon önemi sıralamaları](regresyon/sonuclar/permutasyon_onemi.png)

Bir girdinin değerleri maçlar arasında karıştırıldığında MAE ne kadar artarsa modelin tahminleri o girdiye o kadar duyarlıdır.

</details>
