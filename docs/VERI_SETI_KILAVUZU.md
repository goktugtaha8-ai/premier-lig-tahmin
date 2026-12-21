# İşlenmiş model veri seti

Bu dosya, Premier Lig maç sonucu tahmini örnek olayında MLP modelinin kullandığı işlenmiş satırları içerir.

- Dosya: analiz_veri_seti.csv
- Gözlem birimi: bir Premier Lig karşılaşması.
- Hedef: y ve sonuc_etiketi sütunları (Deplasman=0, Beraberlik=1, Ev Sahibi=2).
- veri_bolumu: Egitim satırları 2022/23–2025/26 dönemlerini; Test satırları 2026/27 test sezonunu gösterir.
- season, gw, kickoff, home_team, away_team: karşılaşma tanımlayıcıları.
- hg, ag: gerçek skor; yalnızca hedef/analiz alanıdır, model girdisi değildir.
- Model girdileri: son beş maç puan/gol/xG özetleri, Elo farkı, önceki maç dakika geçmişinden türetilen kadro devamlılığı göstergeleri, dinlenme süresi ve takım farkı özellikleri.
- y, sonuc_etiketi: sınıflandırma hedefi.
- Kaynak veriler: vaastav/Fantasy-Premier-League ve oladeeayo/pl-catalogue.
- Geçmiş tahmin sonuçlarını doğrulayan open-matchday CSV akışı model girdisi olarak kullanılmaz.

Bu veri seti, çalıştırma sırasında otomatik oluşturulur. Modelin eğitim/test ayrımını korumak için veri_bolumu alanı kullanılmalıdır. hg ve ag gibi maç sonrası alanlar girdi olarak modele verilmemelidir.
