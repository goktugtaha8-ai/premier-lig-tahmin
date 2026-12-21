# Durum · 21 Aralık 2026
[PR 6](https://github.com/goktugtaha8-ai/premier-lig-tahmin/pull/6) taslak. Üretime alınmadı. GitHub Pages API kaynağı legacy, main dalı /docs. Eski iş akışı günlük 06.00 UTC, öneri üç saatte bir 17. dakikada. Üretim yazma, Pages derleme ve canlı özet karşılaştırması henüz denenmedi.

[Actions deneyi](https://github.com/goktugtaha8-ai/premier-lig-tahmin/actions/runs/50770123576) dokuz testi, veri akışını, bir kart ve bir arşiv kaydını doğruladı. 1.670 maç, 1.586 özellik satırı. Son oyuncu verisi 14 Aralık. 16. haftadan kalan Chelsea ve Aston Villa maçı düşük güvenli. PR önizlemesi canlı arşive dahil edilmedi.

## 141 maçta doğru tahmin sayısı

| Kategori | MLP | Eğitim çoğunluğu | Lojistik |
|---|---:|---:|---:|
| Maç sonucu | 58 | 59 | 64 |
| 2,5 gol | 77 | 71 | 77 |
| Karşılıklı gol | 81 | 75 | 78 |
| Ev sahibi golü | 104 | 105 | 106 |
| Deplasman golü | 102 | 102 | 103 |

Beş aday da birden fazla sınıf seçti. Eski panel 67 doğru maç sonucu buldu, 43 beraberlikten yalnız birini bildi. Eski dört ikili model hep olumlu yanıt verdi. Yeni maç sonucu modeli dokuz doğru kaybetti. Bu gerileme çözülmeden sürüm önerilmiyor. Aynı sezon geliştirme sırasında tekrar incelendiğinden sonraki dönem bağımsız değerlendirme için ayrılmalı. Gerçek ana tahmin başarı oranı henüz yok.
