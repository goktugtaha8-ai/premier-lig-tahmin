# Teknik kararlar · 21 Aralık 2026

- İlk maç öncesi tahmini sezon, ev sahibi ve deplasman anahtarıyla kilitle. Ertelemede kartın tarihini yenile, olasılıkları koru. Geçmiş CSV'den geriye dönük ana seçim türetme.
- Testte tek sınıf üreten modeli başarısız işaretle. Önce çoğunluğu geçen, ardından değişken tahmin üreten modelleri sırala. Hiçbiri uygun değilse düşük güven göster.
- Sıralama puanı kalibre olasılık, test isabeti, 30 maçlık önsel ile düzeltilmiş arşiv isabeti, normalize entropi ve çoğunluğa göre farkı kullanır. Ağırlıklar sezgiseldir. Kartta yalnızca kalibre olasılığı göster.
- Üç günü geçen veri gecikmesi veya eksik girdi güveni düşürür. Yüksek güven için en az 50 doğrulanmış kategori sonucu gerekir.
- Ana kaynağa öncelik ver. open-matchday yalnızca sonuç doğrular. Maç öncesi oyuncu istatistikleri bu akıştan türetilemez.

## Yeni ana seçim
Katı çoğunluk filtresi yerine 0,8p + 0,2(p−f) + doğruluk farkı + 0,2 arşiv düzeltmesi + 0,1 normalize kesinlik kullanılır. f seçilen sınıfın eğitim sıklığıdır. Veri kalitesi güven düzeyini etkiler. Puan olasılık değildir. Tek sınıf üreten modeller geriye alınır. İlk ön izleme korunur.

2025–26 (375 maç) geliştirme örneklemidir. 0,6 sıklık cezası ile 231 doğru nedeniyle ceza azaltıldı. Bu dönem bağımsız test değildir.
