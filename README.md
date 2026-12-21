# Premier League AI Lab

Python 3.12 ile proje kökünde çalıştırın.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python guncelle.py
python validate.py
```

Panel docs/index.html, beş kategorinin olasılıkları docs/cards.json, değerlendirme docs/tahmin_metrikleri.json içindedir. docs/archive.json ilk tahmini korur. Eski maç sonucu geçmişi ayrı CSV'de kalır.

PR iş akışı gerçek verilerle önizleme üretir. Üretim ana dalda üç saatte bir çalışır. Pages kaynağı main dalının /docs dizinidir. Arşivi ve doğrulanan paneli birlikte saklayın. Sezon başında OLD, SEZON ve sağlayıcı dosyalarını doğrulayın.

Kaynaklar [FPL](https://github.com/vaastav/Fantasy-Premier-League), [pl-catalogue](https://github.com/oladeeayo/pl-catalogue) ve [open-matchday](https://github.com/oladeeayo/open-matchday). Yöntem ve sınırlamalar MODEL_CARD.md içinde açıklanır.
