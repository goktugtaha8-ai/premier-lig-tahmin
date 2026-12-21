# Teknik kararlar · 21 Aralık 2026

- İlk maç öncesi tahmini sezon, ev sahibi ve deplasman anahtarıyla kilitle. Ertelemede kartın tarihini yenile, olasılıkları koru. Geçmiş CSV'den geriye dönük ana seçim türetme.
- Testte tek sınıf üreten modeli başarısız işaretle. Önce çoğunluğu geçen, ardından değişken tahmin üreten modelleri sırala. Hiçbiri uygun değilse düşük güven göster.
- Sıralama puanı kalibre olasılık, test isabeti, 30 maçlık önsel ile düzeltilmiş arşiv isabeti, normalize entropi ve çoğunluğa göre farkı kullanır. Ağırlıklar sezgiseldir. Kartta yalnızca kalibre olasılığı göster.
- Üç günü geçen veri gecikmesi veya eksik girdi güveni düşürür. Yüksek güven için en az 50 doğrulanmış kategori sonucu gerekir.
- Ana kaynağa öncelik ver. open-matchday yalnızca sonuç doğrular. Maç öncesi oyuncu istatistikleri bu akıştan türetilemez.
