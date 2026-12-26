
Bu projede, ABD Federal Havacılık İdaresi'nin (FAA) 1990–2015 dönemine ait uçak yaban hayatı çarpışma kayıtları (`174.104` satır, `66` sütun) kullanılarak çarpışma sonucunda uçakta hasar oluşup oluşmayacağı (`Aircraft Damage`) ikili sınıflandırma problemi olarak modellenmiştir.

Veri setindeki pozitif sınıf (hasarlı uçuş) oranı **%8,60** olduğundan değerlendirme sürecinde birincil ölçüt olarak **PR-AUC** (`average_precision`) seçilmiş; bunun yanında **F1**, **Recall** ve **ROC-AUC** metrikleri takip edilmiştir. Tüm ekip üyeleri aynı veri bölmesi, aynı sızıntısız ön işleme boru hattı ve aynı 5 katlı çapraz doğrulama protokolü üzerinde çalışarak bireysel öznitelik seçimi ve modelleme yollarını adil biçimde karşılaştırmaktadır.


```text
SkyRisk/
├── data/
│   └── database.csv                    # Ham FAA veri seti (göreli yol ile okunur)
├── src/
│   ├── preprocessing.py                # Ortak temizleme, kilitli bölme yükleme ve Pipeline
│   └── evaluation.py                   # Ortak 5 katlı StratifiedKFold ve metrik hesaplama
├── notebooks/
│   ├── 01_veri_sozlugu_ve_eda.ipynb    # Ortak veri sözlüğü, EDA ve kilitli bölme üretimi
│   ├── 02_selen_modelleme.ipynb        # Selen bireysel öznitelik seçimi ve modelleme
│   ├── 03_kardelen_modelleme.ipynb     # Kardelen bireysel öznitelik seçimi ve modelleme
│   └── 04_ekip_karsilastirma.ipynb     # Ortak ekip karşılaştırma tablosu ve grafikleri
├── outputs/
│   ├── splits/                         
│   ├── figures/                        # Rapor ve sunum grafikleri
│   ├── kardelen_sonuclar.csv           # Kardelen model sonuç tablosu
│   ├── kardelen_best_test_proba.npy    # Kardelen kazanan model test olasılıkları
│   └── kardelen_best_model.joblib      # Kardelen kazanan model Pipeline dosyası
├── requirements.txt
└── README.md
