# Windkessel Modeli ile Arteriyel Basınç Analizi

Bu proje, kardiyovasküler sistemin arteriyel basınç davranışını 0-boyutlu (0D) ı **Windkessel modelinin**sadeleştirilmiş halini kullanarak nümerik olarak analiz etmektedir. Model, kalp tarafından üretilen fizyolojik debi ile yapay kalp pompası (**Ventricular Assist Device – VAD**) tarafından sağlanan ek akışın arteriyel basınç üzerindeki etkilerini içermektedir. Diferansiyel denklem sistemi **Euler** ve **4. mertebe Runge–Kutta (RK4)** yöntemleri ile çözülmüş ve sonuçlar karşılaştırılmıştır.

Bu çalışma **MAT353 – Nümerik Analiz** dersi kapsamında hazırlanmıştır.

---

## Model Özeti

- Arteriyel sistem: 0D üç elemanlı Windkessel modeli  
- Durum değişkeni: Arteriyel basınç \(P(t)\)  
- Giriş debisi:  
  - Kalp debisi \(Q_{heart}(t)\)  
  - VAD debisi \(Q_{VAD}(t)\)  
- Senaryolar:  
  - Normal durum  
  - Kalp yetmezliği  
  - Kalp yetmezliği + VAD  

---

## Nümerik Yöntemler

- **Euler Yöntemi**
  - 1. mertebe doğruluk  
  - Düşük hesaplama maliyeti  
  - Hızlı geçiş bölgelerinde hata üretme eğilimi  

- **Runge–Kutta 4. Mertebe (RK4)**
  - 4. mertebe doğruluk  
  - Daha kararlı ve düzgün çözümler   

Yöntemler arası farklar **RMSE** ve **maksimum hata** metrikleri ile değerlendirilmiştir.

---

## Senaryolar ve Bulgular

- **Normal Durum**
  - Fizyolojik basınç aralıklarında kararlı dalga formu  
  - MAP normal seviyelerde  

- **Kalp Yetmezliği**
  - Sistolik ve ortalama basınç düşüşü  
  - Basınç dalga genliğinde azalma  

- **Kalp Yetmezliği + VAD**
  - MAP, sistolik ve diyastolik basınçlarda artış  
  - Basınç dalga formu normale daha yakın  
  - VAD’in hemodinamik iyileştirici etkisi gözlenmiştir  

---

## Proje Yapısı
├── model.py # Windkessel modeli ve diferansiyel denklem

├── pump.py # Kalp ve VAD pompa modelleri

├── solver.py # Euler ve RK4 çözücüleri, hata metrikleri

├── main.py # Simülasyon akışı ve grafikler

└── README.md


---

## Kullanılan Kütüphaneler ve Teknolojiler

- **Python 3**
- **NumPy** – Sayısal hesaplamalar
- **Matplotlib** – Basınç-zaman grafiklerinin çizimi

---

## Yazarlar

- Ayşe Betül Güneş  
- Gülten Aydın  
- Aslı Akyüz
