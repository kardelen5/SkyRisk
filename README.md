Bu projede, ABD Federal Havacılık İdaresi'nin (FAA) 1990–2015 dönemine ait uçak yaban hayatı çarpışma kayıtları (`174.104` satır, `66` sütun) kullanılarak çarpışma sonucunda uçakta hasar oluşup oluşmayacağı (`Aircraft Damage`) ikili sınıflandırma problemi olarak modellenmiştir.

Veri setindeki pozitif sınıf (hasarlı uçuş) oranı **%8,60** olduğundan değerlendirme sürecinde birincil ölçüt olarak **PR-AUC** (`average_precision`) seçilmiş; bunun yanında **F1**, **Recall** ve **ROC-AUC** metrikleri takip edilmiştir. Tüm ekip üyeleri aynı veri bölmesi, aynı sızıntısız ön işleme boru hattı ve aynı 5 katlı çapraz doğrulama protokolü üzerinde çalışarak bireysel öznitelik seçimi ve modelleme yollarını adil biçimde karşılaştırmaktadır.

```text
SkyRisk/
├── data/
│   └── database.csv                                        # Ham FAA veri seti
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                                    # Ortak temizleme, kilitli bölme yükleme ve Pipeline
│   └── evaluation.py                                       # Ortak 5 katlı StratifiedKFold ve metrik hesaplama
├── notebooks/
│   ├── ortak_kodlar.ipynb                                  # Ortak veri sözlüğü, EDA ve kilitli bölme üretimi
│   ├── KardelenNurKargaci_23040101024_SkyRisk_FET445.ipynb # Kardelen bireysel öznitelik seçimi ve modelleme
│   └── SelenAkdik_23040101043_SkyRisk_FET445.ipynb         # Selen bireysel öznitelik seçimi ve modelleme
├── outputs/
│   ├── veri_sozlugu.csv                                    # 66 değişkenlik tam veri sözlüğü
│   ├── splits/                                             # Kilitli %80/%20 eğitim-test indeksleri (.npy)
│   ├── figures/                                            # Rapor ve sunum grafikleri (300 dpi)
│   ├── kardelen_sonuclar.csv                               # Kardelen model sonuç tablosu
│   ├── kardelen_best_test_proba.npy                        # Kardelen kazanan model test olasılıkları
│   ├── kardelen_best_model.joblib                          # Kardelen kazanan model Pipeline dosyası
│   ├── selen_sonuclar.csv                                  # Selen model sonuç tablosu
│   ├── selen_best_test_proba.npy                           # Selen kazanan model test olasılıkları
│   └── selen_best_model.joblib                             # Selen kazanan model Pipeline dosyası
├── requirements.txt
└── README.md
