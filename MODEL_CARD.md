# Model kartı
2022-23 ile 2025-26 geliştirme, 2026-27 kronolojik test. Tek gözlem bir maçtır. Son beş maçın gol, puan ve xG özeti, son sekiz iç saha veya deplasman maçının puan ve gol ortalamaları, Elo, dinlenme ve önceki kadro devamlılığı kullanılır. Sakatlık haberleri ayrı CSV'de yer alır. Güncel kadronun geçmiş tarihli kopyası yoktur.

42, 73 ve 109 tohumlarıyla eğitilen üç ağın olasılıkları ortalanır. Dengelenmemiş adayda sıcaklık ölçekleme de lojistik kalibrasyona karşı denenir. Her hedef için tanh MLP, iki genişleyen zaman penceresinde denenir. 8 nöron ve α=0,5 ile 16 nöron ve α=1,0 + dengeli örnekleme karşılaştırılır. Öncelik daha az tek sınıflı pencereye, sonra düşük log kaybına verilir. Her eğitim aralığının son yaklaşık %18'i kalibrasyona ayrılır. Ölçekleme, doldurma ve yeniden örnekleme önceki kısımda yapılır. Test bitince üretim modeli mevcut tüm dönemle aynı prosedürü izler.

Sonuç sırası deplasman, beraberlik, ev sahibi. Diğer hedefler hayır/evet sırasındadır. İkili Brier pozitif sınıfta, çok sınıflı Brier sınıfların kare hata toplamında hesaplanır. Precision, recall ve F1 makro ortalamadır. Karışıklık matrisinde satırlar gerçek sınıftır.

Test oranları kategori seçimine girdiği için ana seçimin bağımsız performansı yalnızca yayımdan sonraki kilitli arşivle ölçülebilir. Küçük örneklem, veri gecikmesi ve sezon değişimi güveni sınırlar.
