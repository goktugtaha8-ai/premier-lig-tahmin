"""Static Turkish match centre. No external resources or JavaScript required."""
from datetime import datetime, timedelta, timezone
from html import escape

TR = timezone(timedelta(hours=3))
MARKETS = {
    "result": "Maç sonucu", "over25": "Toplam gol", "btts": "Karşılıklı gol",
    "home_goal": "Ev sahibi gol atar", "away_goal": "Deplasman gol atar",
}


def pct(value):
    return "—" if value is None else f"%{100 * value:.1f}".replace(".", ",")


def kickoff(card):
    date = datetime.fromisoformat(str(card["kickoff"]).replace("Z", "+00:00"))
    if date.tzinfo is None:
        date = date.replace(tzinfo=timezone.utc)
    return date.astimezone(TR)


def choice(card, key):
    chances = card["probs"][key]
    index = max(range(len(chances)), key=chances.__getitem__)
    labels = {
        "result": (card["away"], "Beraberlik", card["home"]),
        "over25": ("2,5 Alt", "2,5 Üst"),
    }.get(key, ("Hayır", "Evet"))
    return escape(str(labels[index])), chances[index]


def match_card(card):
    main = card["main"]
    label, prob = choice(card, main)
    confidence = escape(card["confidence"])
    tone = "warn" if confidence == "Düşük" else ""
    rows = []
    for key, name in MARKETS.items():
        if key != main:
            pick, p = choice(card, key)
            rows.append(f'<div class="line"><span>{name}</span><b>{pick}</b><strong>{pct(p)}</strong></div>')
    return f"""<article>
    <header><time>{kickoff(card):%d.%m.%Y · %H:%M}</time>
    <span class="{tone}">{confidence} güven</span></header>
    <h2>{escape(card['home'])} <i>–</i> {escape(card['away'])}</h2>
    <section><small>ANA TAHMİN</small>
    <div class="hero"><div>{MARKETS[main]}<br><b>{label}</b></div><strong>{pct(prob)}</strong></div>
    <div class="track"><div style="width:{float(prob)*100:.3f}%"></div></div></section>
    {''.join(rows)}</article>"""


def history(archive):
    rows = []
    periods = {}
    correct = 0
    for card in sorted(archive, key=kickoff, reverse=True):
        key = card["main"]
        score = card.get("scores", {}).get(key)
        season, week = str(card["season"]), str(card["gw"])
        for period in ((season, None), (season, week)):
            counts = periods.setdefault(period, [0, 0, 0])
            counts[0] += int(bool(score))
            counts[1] += int(score is not None)
            counts[2] += int(score is None)
        if score is None:
            continue
        correct += int(score)
        pick, p = choice(card, key)
        rows.append(f"""<tr><td>{kickoff(card):%d.%m.%Y}</td>
        <td>{escape(card['home'])} – {escape(card['away'])}</td>
        <td>{MARKETS[key]} · {pick}</td><td>{pct(p)}</td>
        <td>{'Doğru' if score else 'Yanlış'}</td></tr>""")
    if not periods:
        return "<p>Henüz sonucu doğrulanmış ana tahmin yok.</p>"
    summary = []
    for season, week in sorted(periods, key=lambda item: (item[0], item[1] is None,
                                                          (item[1] or "").zfill(3)), reverse=True):
        hits, done, pending = periods[season, week]
        label = "Sezon toplamı" if week is None else f"{escape(week)}. hafta"
        style = ' class="total"' if week is None else ""
        summary.append(f"""<tr{style}><td>{escape(season)}</td><td>{label}</td><td>{hits}</td>
        <td>{done}</td><td>{pending}</td><td>{pct(hits / done if done else None)}</td></tr>""")
    table = f"""<h3>Canlı tahminler · Sezon ve hafta</h3>
    <p>Maçtan önce arşivlenen ilk ana tahmin değerlendirilir. Sonucu beklenen maçlar orana dahil edilmez.</p>
    <div class="scroll"><table><thead><tr><th>Sezon</th><th>Dönem</th><th>Doğru</th>
    <th>Sonuçlanan</th><th>Bekleyen</th><th>İsabet</th></tr></thead><tbody>{''.join(summary)}</tbody></table></div>"""
    if not rows:
        return table + "<p>Henüz sonucu doğrulanmış ana tahmin yok.</p>"
    return table + f"""<p>{len(rows)} maçta {correct} doğru ana tahmin · {pct(correct / len(rows))}</p>
    <div class="scroll"><table><thead><tr><th>Tarih</th><th>Maç</th><th>Ana tahmin</th>
    <th>Olasılık</th><th>Durum</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"""


def analysis(metrics):
    rows = []
    for task, name in MARKETS.items():
        if task not in metrics:
            continue
        m = metrics[task]
        diagnosis = " · Başarısız (tek sınıf)" if m.get("collapsed") else ""
        cells = "".join(f"<td>{pct(m.get(k))}</td>" for k in (
            "accuracy", "baseline", "logistic_accuracy", "balanced_accuracy", "precision", "recall", "f1"
        ))
        for k in ("brier_score", "log_loss"):
            val = m.get(k)
            cells += "<td>" + ("—" if val is None else f"{val:.3f}".replace(".", ",")) + "</td>"
        rows.append(f"<tr><td>{name}{diagnosis}</td><td>{escape(str(m.get('test_rows', '—')))}</td>{cells}</tr>")
    season = escape(str(metrics.get("result", {}).get("test_season", "—")))
    return f"""<h3>Yapay Sinir Ağları (YSA) dersi · Proje yöntemi</h3>
    <p>Her kategori için tek gizli katmanlı çok katmanlı algılayıcı (MLP) üç farklı başlangıçla eğitilir.
    Üç ağın ortalama olasılıkları, eğitimden sonraki ayrı bir zaman aralığında kalibre edilir.
    Model ayarları ve kalibrasyon yöntemi, geçmiş sezonlarda eğitim aralığı genişletilerek
    iki ardışık doğrulama döneminde seçilir.</p>
    <h3>Geriye dönük test · {season}</h3>
    <p>Test sezonu model seçimi ve eğitim sırasında ayrı tutulur. Tabloda her kategorinin doğruluğu,
    çoğunluk sınıfı ve lojistik regresyonla karşılaştırılır. Canlı tahminler için model güncel
    sonuçlarla yeniden eğitilir. Bu tahminlerin isabeti yukarıdaki arşivden hesaplanır.</p>
    <p><b>Yorumlama sınırı</b> Aynı test sezonunu tekrar değerlendirmek bağımsız bir doğrulama sağlamaz.
    Sonuçlara bakarak modelde değişiklik yapmak başarıyı olduğundan yüksek gösterebilir.</p>
    <div class="scroll"><table><thead><tr><th>Kategori</th><th>Maç</th><th>MLP</th><th>Çoğunluk</th>
    <th>Lojistik</th><th>Dengeli doğruluk</th><th>Kesinlik</th><th>Duyarlılık</th><th>F1</th>
    <th>Brier</th><th>Log kaybı</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"""


CSS = """
*{box-sizing:border-box}
body{margin:0;background:#eef1ec;color:#122a26;font:15px/1.45 Arial,sans-serif;font-variant-numeric:tabular-nums}
main,nav{width:min(1120px,92%);margin:auto}
nav,header,.hero,.line{display:flex;gap:12px;align-items:center;justify-content:space-between}
nav{padding:22px 0;border-bottom:1px solid #bac7bf;flex-wrap:wrap}
nav b{letter-spacing:-.6px;font-size:19px}
nav b:before{content:"";display:inline-block;vertical-align:middle;width:29px;height:20px;transform:skew(-18deg);margin:0 12px 3px 4px;background:repeating-linear-gradient(90deg,#087352 0 7px,transparent 7px 11px)}
nav div{display:flex;gap:18px}
a{color:inherit;text-underline-offset:5px}
h1{font-size:clamp(36px,6vw,66px);letter-spacing:-.055em;line-height:1.03;margin:36px 0 0}
p,footer{color:#49605b;margin:12px 0 24px}
.grid{display:grid;gap:20px;grid-template-columns:repeat(auto-fit,minmax(min(440px,100%),1fr))}
article,.report{min-width:0;border:1px solid #d6dfd9;border-radius:16px;padding:clamp(15px,3vw,26px);background:white}
article{display:flex;flex-direction:column;overflow-wrap:anywhere}
header{color:#49605b;font-size:14px}
header span{font-weight:bold;background:#def5e8;color:#075437;border-radius:20px;padding:4px 11px}
.warn{background:#ffefcf;color:#814000}
h2{font-size:clamp(21px,2.2vw,27px);letter-spacing:-.04em;line-height:1.2;margin:14px 0 20px}
i{font-style:normal;color:#85958f}
section{background:#103731;color:#f6fffa;border-radius:10px;padding:17px;margin:auto 0 9px}
small{font-size:11px;font-weight:bold;letter-spacing:2px;color:#beff79}
.hero{margin:9px 0 13px;font-size:14px}
.hero b{font-size:21px}
.hero strong{color:#beff79;font-size:clamp(24px,4vw,38px);letter-spacing:-.05em}
.track,.track div{height:5px;border-radius:5px;background:#44635b}
.track div{background:#beff79}
.line{padding:11px 0;font-size:14px}
.line+.line{border-top:1px solid #e7ece9}
.line span{color:#49605b;flex:1}
.line b{text-align:right;max-width:42%}
.line strong{min-width:56px;text-align:right;color:#08664f}
.report{margin-top:26px}
.report h2{margin:0}
.scroll{overflow:auto}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px}
td,th{text-align:left;padding:12px;border-bottom:1px solid #d6dfd9}
th,.total{background:#eef1ec;font-weight:bold}
footer{padding:16px 0}
"""


def render(cards, metrics, archive):
    weeks = {}
    for card in sorted(cards, key=kickoff):
        weeks.setdefault((card["season"], card["gw"]), []).append(match_card(card))
    fixtures = "".join(
        f'<h2>{escape(str(season))} · {escape(str(gw))}. hafta · {len(items)} maç</h2>'
        f'<div class="grid">{"".join(items)}</div>' for (season, gw), items in weeks.items()
    ) or "<p>Güncel veri akışında tahmin üretilebilen gelecek maç bulunamadı.</p>"
    return f"""<!doctype html><html lang="tr"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Premier Lig maç tahminleri · Premier League AI Lab</title><style>{CSS}</style></head>
    <body><nav><b>Premier League AI Lab</b><div><a href="#gecmis">Tahmin geçmişi</a>
    <a href="#analiz">Model analizi</a></div></nav><main><h1>Maç tahminleri</h1>
    <p>Saatler Türkiye saatidir. Yüzdeler kalibre edilmiş model olasılıklarını gösterir.
    Güven düzeyi ayrıca veri kalitesini ve geçmiş performansı dikkate alır.</p>
    {fixtures}<div class="report" id="gecmis"><h2>Tahmin geçmişi</h2>{history(archive)}</div>
    <div class="report" id="analiz"><h2>Model analizi</h2>{analysis(metrics)}</div>
    <footer>Sayfa oluşturma zamanı · {datetime.now(TR):%d.%m.%Y %H:%M} TSİ</footer></main></body></html>"""
