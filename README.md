# Premier Lig Maç Tahmini (YSA) – Otomatik Güncellenen Panel

Her gün güncel veriyi indirir, MLP modelini yeniden eğitir, sıradaki hafta tahminlerini üretir ve
`docs/index.html` panelini günceller. Biten maçlarda kendi tahminlerini gerçek sonuçla karşılaştırır (`docs/tahmin_gecmisi.csv`).

## Kurulum (bir kez)
1. GitHub'da yeni bir repo aç, bu klasörün içeriğini yükle (`guncelle.py`, `requirements.txt`, `.github/`, `docs/`, `.gitignore`).
2. Repo → **Settings → Actions → General → Workflow permissions** → *Read and write permissions* seç.
3. Repo → **Settings → Pages** → Source: *Deploy from a branch*, Branch: `main`, klasör: `/docs`.
4. **Actions** sekmesinden "Günlük güncelleme" iş akışını bir kez *Run workflow* ile elle çalıştır. Sonra her gün 06:00 UTC'de kendiliğinden çalışır.
5. Paneliniz `https://KULLANICI.github.io/REPO/` adresinde yayınlanır.

## Bilgisayarda çalıştırma
    pip install -r requirements.txt
    python guncelle.py        # sonra docs/index.html dosyasını tarayıcıda aç

## Veri kaynakları
- Eski sezonlar: github.com/vaastav/Fantasy-Premier-League
- Güncel sezon (maçlar, sakatlık/ceza durumu): github.com/oladeeayo/pl-catalogue (haftalık güncellenir)
Yeni sezonda `SEZON` ortam değişkenini ve `OLD` listesini güncellemen yeterli.
