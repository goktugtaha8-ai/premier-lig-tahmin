# Model kartı
2022-23 ile 2025-26 geliştirme, 2026-27 kronolojik test. Tek gözlem bir maçtır. Son beş maçın gol, puan ve xG özeti, son sekiz iç saha veya deplasman maçının puan ve gol ortalamaları, Elo, dinlenme ve önceki kadro devamlılığı kullanılır. Sakatlık haberleri ayrı CSV'de yer alır. Güncel kadronun geçmiş tarihli kopyası yoktur.

42, 73 ve 109 tohumlarıyla eğitilen üç ağın olasılıkları ortalanır. Dengelenmemiş adayda sıcaklık ölçekleme de lojistik kalibrasyona karşı denenir. Her hedef için tanh MLP, iki genişleyen zaman penceresinde denenir. 8 nöron ve α=0,5 ile 16 nöron ve α=1,0 + dengeli örnekleme karşılaştırılır. Öncelik daha az tek sınıflı pencereye, sonra düşük log kaybına verilir. Her eğitim aralığının son yaklaşık %18'i kalibrasyona ayrılır. Ölçekleme, doldurma ve yeniden örnekleme önceki kısımda yapılır. Test bitince üretim modeli mevcut tüm dönemle aynı prosedürü izler.

Sonuç sırası deplasman, beraberlik, ev sahibi. Diğer hedefler hayır/evet sırasındadır. İkili Brier pozitif sınıfta, çok sınıflı Brier sınıfların kare hata toplamında hesaplanır. Precision, recall ve F1 makro ortalamadır. Karışıklık matrisinde satırlar gerçek sınıftır.

Test oranları kategori seçimine girdiği için ana seçimin bağımsız performansı yalnızca yayımdan sonraki kilitli arşivle ölçülebilir. Küçük örneklem, veri gecikmesi ve sezon değişimi güveni sınırlar.

## Ayrı tarihsel deney
experiment.py, analiz_veri_seti.csv içinde bulunan 2022-23 ve 2023-24 maçlarıyla başlar. 2024-25 ve 2025-26 döneminde pazartesi UTC başlangıcında bilgiyi dondurur. Takım adları ve önceki skorlardan özellik üretir. Aynı hafta içinde sonuçlar modele girmez. Kapsam CSV'de yer alan maçlarla sınırlıdır. 2026-27 kullanılmaz.

Deney MLP'si basitleştirilmiş, kalibrasyonsuz bir karşılaştırma modelidir. Canlı sistemin beş hedefli kalibre edilmiş MLP sonuçlarıyla birleştirilmez. Her salı aynı protokol tekrarlanır, tahmin arşivi değişmez. Poisson, lojistik regresyon, Random Forest, XGBoost, eşit ağırlıklı ortalama ve çoğunluk karşılaştırmaları araştırma amaçlıdır. Güncel sakatlık haberleri sadece bilgi amaçlıdır.

## Maç Tahmini · Ek YSA deneyleri
Aynı 13 girdide RBF için 24 K-means merkezi ve σ=2, PNN ve GRNN için σ=1,5 önceden sabitlendi. PNN sınıf önselleri geçmiş frekanslara dayanır. GRNN ev ve deplasman gollerini ayrı hesaplar. Hatalar geçmiş gol ortalamasıyla karşılaştırılır. SOM yalnızca 2025-26 örnekleminde atılan ve yenilen gol ile puan ortalamalarını kullanır. 2×2 harita 100 tur eğitilir. Düğümler sıralama değildir. Canlı seçime ve tarihsel tahmin girdilerine dahil edilmez.
