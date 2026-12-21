# Teknik kararlar · 21 Aralık 2026

- İlk maç öncesi tahmini sezon, ev sahibi ve deplasman anahtarıyla kilitle. Ertelemede kartın tarihini yenile, olasılıkları koru. Geçmiş CSV'den geriye dönük ana seçim türetme.
- Testte tek sınıf üreten modeli başarısız işaretle. Önce çoğunluğu geçen, ardından değişken tahmin üreten modelleri sırala. Hiçbiri uygun değilse düşük güveni yalnızca iç kayıtta tut. Panelde güven etiketi gösterme.
- Sıralama puanı kalibre olasılık, test isabeti, 30 maçlık önsel ile düzeltilmiş arşiv isabeti, normalize entropi ve çoğunluğa göre farkı kullanır. Ağırlıklar sezgiseldir. Kartta yalnızca kalibre olasılığı göster.
- Üç günü geçen veri gecikmesi veya eksik girdi güveni düşürür. Yüksek güven için en az 50 doğrulanmış kategori sonucu gerekir.
- Ana kaynağa öncelik ver. open-matchday yalnızca sonuç doğrular. Maç öncesi oyuncu istatistikleri bu akıştan türetilemez.

## Yeni ana seçim
Katı çoğunluk filtresi yerine 0,8p + 0,2(p−f) + doğruluk farkı + 0,2 arşiv düzeltmesi + 0,1 normalize kesinlik kullanılır. f seçilen sınıfın eğitim sıklığıdır. Veri kalitesi güven düzeyini etkiler. Puan olasılık değildir. Tek sınıf üreten modeller geriye alınır. İlk ön izleme korunur.

2025–26 (375 maç) geliştirme örneklemidir. 0,6 sıklık cezası ile 231 doğru nedeniyle ceza azaltıldı. Bu dönem bağımsız test değildir.

## Akademik ana seçim
Takım golü iki yardımcı görevdir. Yeni seçimler maç sonucu, toplam 2,5 gol ve karşılıklı gol ile sınırlıdır. 0,8(p−f) + 0,2p + 0,5 doğruluk farkı + 0,2 arşiv düzeltmesi bir sıralama ölçütüdür. f, seçilen sınıfın geçmiş eğitim sıklığıdır. Fark isabet kazancı değildir. Eski arşiv ve önceki sunum kopyaları korunur.

Asgari olasılık maç sonucu için %40, 2,5 gol ve karşılıklı gol için %55 dahil. Eşiği geçen ve tek sınıfa çökmeyen aday yoksa ana tahmin boş kalır ve isabet hesabına girmez. Eşikler kullanıcı tercihidir.
