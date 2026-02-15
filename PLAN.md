# 🦾 PROJE: VIBRANIUM NANO-PROTOCOL (VNP)

## Plan: Black Panther Nano-Zırh Sistemi

**TL;DR:** Kameradan alınan görüntü üzerinde MediaPipe Pose + Selfie Segmentation kullanarak "Wakanda Forever" hareketini algılayan, sağ paneldeki dairesel nano-rezervuardan parçacıkları kullanıcının vücuduna akıtarak gerçek zamanlı Black Panther nano-zırh illüzyonu yaratan Python tabanlı interaktif VFX sistemi.

---

## Mimari Genel Bakış

```
┌─────────────────────────────────────────────────────┐
│                  Uygulama Penceresi                  │
│  ┌──────────────────────┐  ┌─────────────────────┐  │
│  │                      │  │                     │  │
│  │    KAMERA GÖRÜNTÜSÜ  │  │   NANO-REZERVUAR    │  │
│  │    + Parçacık Overlay │  │   (Dairesel Chart)  │  │
│  │    + Zırh Texture     │  │                     │  │
│  │                      │  │   ● Siyah segment   │  │
│  │                      │  │   ● Mor segment     │  │
│  │                      │  │   ● Gri segment     │  │
│  │                      │  │                     │  │
│  └──────────────────────┘  └─────────────────────┘  │
└─────────────────────────────────────────────────────┘
```

**Sol panel:** Ön kamera görüntüsü + parçacık overlay + nano-zırh texture  
**Sağ panel:** "Nano-Rezervuar" — segmentlere ayrılmış dairesel görsel. Hareket tetiklendiğinde siyah parçacıklar buradan akıp vücuda gidiyor. Rezervuar görsel olarak "boşalıyor."

---

## Faz 1: Temel Altyapı (Foundation)

| Adım | Görev | Detay |
|------|-------|-------|
| **1.1** | Proje iskeletini kur | Dosya yapısını oluştur, `requirements.txt` hazırla |
| **1.2** | Kamera + Pencere yönetimi | OpenCV ile kamera yakalama (640×480), sağ panelle birleşik 1280×720 canvas, `F` ile fullscreen toggle |
| **1.3** | MediaPipe Pose entegrasyonu | 33 landmark takibi, `model_complexity=1`, `smooth_landmarks=True` |
| **1.4** | MediaPipe Selfie Segmentation | Vücut maskesi çıkarma — `model_selection=1` |
| **1.5** | Config modülü | Tüm sabitler merkezi `config.py`'da |

## Faz 2: Hareket Algılama (Gesture Detection)

| Adım | Görev | Detay |
|------|-------|-------|
| **2.1** | Wakanda Forever poz algılama | Bilek-omuz çapraz mesafe kontrolü, `ε < 0.08` |
| **2.2** | Toggle state machine | İlk hareket → aktif, 10s sonra ikinci → deaktif |
| **2.3** | Poz stabilizasyonu | Ardışık 5 frame hysteresis |

## Faz 3: Nano-Rezervuar (Circular Reservoir)

| Adım | Görev | Detay |
|------|-------|-------|
| **3.1** | Dairesel segment çizimi | Siyah %60, Koyu Mor %20, Gri %10, Vibranium Moru %10 |
| **3.2** | Animasyonlu boşalma efekti | Zırh aktifleşince siyah segment küçülür |
| **3.3** | Parçacık çıkış noktası | Reservoir kenarından spawn |

## Faz 4: Parçacık Sistemi (Particle Engine)

| Adım | Görev | Detay |
|------|-------|-------|
| **4.1** | NumPy SoA parçacık yapısı | 2000 parçacık, pre-allocation |
| **4.2** | Spawn mekanizması | Dalga dalga yayılım, her saniye 200-300 parçacık |
| **4.3** | Uçuş fiziği | Bézier eğrisi tabanlı curvy path |
| **4.4** | Yerleşim fiziği | Segmentasyon maskesi içine yayılma |
| **4.5** | Ters akış | Deaktivasyon — vücuttan reservoir'a geri |
| **4.6** | Vektörize render | Additive blend particle layer |

## Faz 5: Nano-Zırh Render (Armor Rendering)

| Adım | Görev | Detay |
|------|-------|-------|
| **5.1** | Segmentasyon maskesi smoothing | Gaussian blur + threshold |
| **5.2** | T'Challa Black Panther texture | Karartılmış frame + mor enerji hatları + pençe deseni |
| **5.3** | Kaplama animasyonu | Üstten aşağıya kademeli oluşum |
| **5.4** | Derinlik tabanlı detay | Z koordinatı ile parlaklık/boyut farkı |
| **5.5** | Mor enerji hatları | Landmark arası pulse animasyonu |

## Faz 6: Entegrasyon ve Optimizasyon

| Adım | Görev | Detay |
|------|-------|-------|
| **6.1** | Ana döngü birleştirme | Tüm modüller main.py'da |
| **6.2** | FPS optimizasyonu | Hedef: 25+ FPS |
| **6.3** | Stand modu | 30s hareketsizlik → otomatik reset |
| **6.4** | Klavye kontrolleri | F, Q/ESC, R, D |

---

## Dosya Yapısı

| Dosya | Sorumluluk |
|-------|-----------|
| `main.py` | Ana döngü, pencere yönetimi |
| `config.py` | Tüm sabitler |
| `pose_detector.py` | MediaPipe Pose sarmalayıcısı |
| `body_segmentation.py` | Selfie Segmentation + maske |
| `gesture.py` | Wakanda algılama + toggle |
| `particle_system.py` | NumPy parçacık motoru |
| `reservoir.py` | Dairesel nano-rezervuar |
| `armor_renderer.py` | Nano-zırh texture + kaplama |
| `renderer.py` | Son compositing + UI |
| `requirements.txt` | Bağımlılıklar |

---

## Görsel Kimlik: T'Challa Black Panther

- **Ana Renk:** Derin siyah nano-metal doku
- **Enerji Hatları:** Vibranium moru (#7B2FBE) pulse efektli damarlar
- **Desen:** Pençe/geometrik tribal pattern (landmark bağlantıları)
- **Gözler:** Beyaz parıltılı göz alanı (yüz landmark'ları kullanılarak)
- **Derinlik:** Kameraya yakın kısımlar daha parlak metalik yansıma
