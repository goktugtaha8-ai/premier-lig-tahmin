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


def standings(matches):
    table = {}
    for h, a, hg, ag in matches:
        for team, gf, ga in ((h,hg,ag),(a,ag,hg)):
            row = table.setdefault(team, [0,0,0,0,0,0,0,[]])
            row[0] += 1
            row[1 if gf > ga else 2 if gf == ga else 3] += 1
            row[4] += int(gf)
            row[5] += int(ga)
            row[6] += 3 if gf > ga else int(gf == ga)
            row[7].append("G" if gf > ga else "B" if gf == ga else "M")
    return dict(sorted(table.items(), key=lambda item: (-item[1][6], item[1][5]-item[1][4], -item[1][4], item[0])))


def badges(form):
    return "".join(f'<span class="form {v}">{v}</span>' for v in form[-5:])


def league(table):
    if not table:
        return "<p>Tamamlanmış maç verisi yok.</p>"
    rows = ""
    for i, (team, row) in enumerate(table.items(), 1):
        cells = "".join(f"<td>{v}</td>" for v in row[:6])
        rows += f"<tr><td>{i}</td><td>{escape(team)}</td>{cells}<td>{row[4]-row[5]:+}</td><td><b>{row[6]}</b></td><td>{badges(row[7])}</td></tr>"
    return f"""<p>Modelin işlediği maçlardan hesaplanır. Puan cezaları dahil değildir. Son beş maç soldan sağa eskiden yeniye sıralanır.</p>
    <div class="scroll"><table><thead><tr><th>#</th><th>Takım</th><th>O</th><th>G</th><th>B</th><th>M</th><th>AG</th><th>YG</th><th>AV</th><th>P</th><th>Form</th></tr></thead><tbody>{rows}</tbody></table></div>"""


def distribution(card):
    labels = {"result": (card["away"], "Beraberlik", card["home"]), "over25": ("Alt", "Üst")}
    rows = []
    for task, name in MARKETS.items():
        parts = [f"{escape(label)} {pct(p)}" for label,p in zip(labels.get(task, ("Hayır","Evet")), card["probs"][task])]
        rows.append(f"<p><b>{name}</b><br>{' · '.join(parts)}</p>")
    return '<details><summary>Tüm olasılıklar</summary>'+''.join(rows)+'</details>'


def laboratory(metrics):
    output = []
    for task, name in MARKETS.items():
        report = metrics.get(task, {})
        curves = report.get("training_loss")
        if not curves:
            continue
        width, alpha, balanced, method = report["selected_config"]
        maximum = max(max(c) for c in curves) or 1
        length = max(len(c) for c in curves)
        lines = ""
        for curve, color in zip(curves, ("#72f7c1","#ffbc67","#aab6ff")):
            points = " ".join(f"{i*300/max(length-1,1):.1f},{100-98*v/maximum:.2f}" for i,v in enumerate(curve))
            lines += f'<polyline stroke="{color}" stroke-width="1.6" fill="none" points="{points}"/>'
        matrix = "".join("<tr>"+"".join(f"<td>{v}</td>" for v in row)+"</tr>" for row in report["confusion_matrix"])
        order = "Deplasman, beraberlik, ev sahibi" if task == "result" else "Hayır, evet"
        trials = ""
        for trial in report["walk_forward"]:
            n, reg, balance, cal = trial["config"]
            losses = " · ".join(f'{f["log_loss"]:.4f}' for f in trial["folds"])
            trials += f'<tr><td>{n} / {reg}</td><td>{"Evet" if balance else "Hayır"}</td><td>{"Sıcaklık" if cal=="temperature" else "Lojistik"}</td><td>{losses}</td></tr>'
        output.append(f"""<details><summary>{name} · {width} nöron · α {alpha}</summary>
        <div class="grid"><div><h3>Eğitim kaybı</h3>
        <svg viewBox="0 0 300 102" role="img" aria-label="Üç farklı başlangıç için eğitim kaybı">{lines}</svg>
        <p>1–{length} iterasyon · Dikey ölçek 0–{maximum:.3f}</p></div>
        <div><h3>Karışıklık matrisi</h3><p>Satır gerçek, sütun tahmin. {order}.</p><table>{matrix}</table></div></div>
        <h3>İki kronolojik doğrulama döneminde log kaybı</h3>
        <div class="scroll"><table><tr><th>Nöron / α</th><th>Dengeleme</th><th>Kalibrasyon</th><th>1. ve 2. dönem</th></tr>{trials}</table></div></details>""")
    return "".join(output)


def match_card(card):
    main = card["main"]
    if main is not None:
        label, prob = choice(card, main)
    rows = []
    info = ""
    academic = card.get("rule") == "academic"
    if academic and main is not None:
        freq = card["frequency"]
        delta = f"{100*(prob-freq):+.1f}".replace(".", ",")
        info = f'<div>Geçmiş sıklık {pct(freq)} · Fark {delta} yüzde puan</div>'
    for key, name in MARKETS.items():
        if academic and key == "home_goal":
            rows.append('<h3>Yardımcı istatistikler</h3>')
        if key != main:
            pick, p = choice(card, key)
            rows.append(f'<div class="line"><span>{name}</span><b>{pick}</b><strong>{pct(p)}</strong></div>')
    hero = f"""    <section><small>ANA TAHMİN</small>
    <div class="hero"><div>{MARKETS[main]}<br><b>{label}</b></div><strong>{pct(prob)}</strong></div>
    <div class="track"><div style="width:{float(prob)*100:.3f}%"></div></div>{info}</section>""" if main is not None else "    <section><b>Güvenilir tahmin bulunamadı</b></section>"
    return f"""<article>
    <header><time>{kickoff(card):%d.%m.%Y · %H:%M}</time>
    </header>
    <h2>{escape(card['home'])} <i>–</i> {escape(card['away'])}</h2>
    <div class="forms">{badges(card.get("home_form", []))}<span></span>{badges(card.get("away_form", []))}</div>
{hero}
    {''.join(rows)}{distribution(card)}</article>"""


def history(archive):
    rows = []
    periods = {}
    correct = 0
    skipped = 0
    for card in sorted(archive, key=kickoff, reverse=True):
        key = card["main"]
        if key is None:
            skipped += 1
            continue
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
        return f"<p>{skipped} maçta ana tahmin verilmedi. Sonuçlanan seçim yok.</p>"
    summary = []
    for season, week in sorted(periods, key=lambda item: (item[0], item[1] is None,
                                                          (item[1] or "").zfill(3)), reverse=True):
        hits, done, pending = periods[season, week]
        label = "Sezon toplamı" if week is None else f"{escape(week)}. hafta"
        style = ' class="total"' if week is None else ""
        summary.append(f"""<tr{style}><td>{escape(season)}</td><td>{label}</td><td>{hits}</td>
        <td>{done}</td><td>{pending}</td><td>{pct(hits / done if done else None)}</td></tr>""")
    table = f"""<h3>Canlı tahminler · Sezon ve hafta</h3>
    <p>{len(archive)} maçın {len(archive)-skipped} tanesinde ana tahmin verildi. {skipped} maçta seçim yapılmadı.</p>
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
body{background:radial-gradient(ellipse at top right,#123336,transparent 520px),#080f18;color:#f1f6ff;font-family:system-ui,sans-serif}
nav{border-color:#274050;margin-bottom:36px}nav div{flex-wrap:wrap;font-size:14px}
a{color:#7fe8c6;text-decoration:none}a:hover{text-decoration:underline}
h1{margin:12px 0 26px}article,.report{background:#111d2a;border-color:#29394b}
p,footer,header,.line span{color:#afc0d3}main>p{margin:7px 0;font-size:14px}main>p strong{color:#ffd18b}
main>h2{margin-top:32px}section{background:linear-gradient(115deg,#103a36,#0b282e)}
.line strong,small,.hero strong{color:#72f7c1}.track div{background:#72f7c1}
.line+.line,td,th{border-color:#29394b}th,.total{background:#1d2c3d}
header span{background:#123e37;color:#83f7ca}header .warn{color:#ffd08a;background:#493521}
.forms{display:flex;gap:4px;margin-bottom:18px}.forms span:empty{flex:1}
.form{display:inline-block;text-align:center;font:700 11px/20px system-ui;width:20px;border-radius:5px;margin-right:2px;background:#39495d}
.G{background:#165947;color:#afffe4}.M{background:#642e41;color:#ffbed1}
details{border-top:1px solid #304156;margin-top:12px}summary{cursor:pointer;padding:15px 0;color:#98ead8;font-weight:600}
svg{width:100%;background:#0d1621}h3{margin-top:26px}
@media(min-width:960px){.grid>article:only-child{display:grid;grid-template-columns:1fr 1fr;column-gap:36px}
article:only-child header,article:only-child h2,article:only-child .forms,article:only-child section{grid-column:1}
article:only-child section{grid-row:4/6}article:only-child .line{grid-column:2}
article:only-child .line:nth-of-type(2){grid-row:1}article:only-child .line:nth-of-type(3){grid-row:2}
article:only-child .line:nth-of-type(4){grid-row:3}article:only-child .line:nth-of-type(5){grid-row:4}
article:only-child details{grid-column:1/-1}
.grid>article:only-child:has(h3){display:flex;max-width:800px;width:100%;margin:auto}}
"""


def render(cards, metrics, archive, table=None):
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
    <body><nav><b>Premier League AI Lab</b><div><a href="#puan">Puan durumu</a><a href="#gecmis">Geçmiş</a>
    <a href="#analiz">YSA Laboratuvarı</a></div></nav><main><p role="note" style="border:1px solid currentColor;border-radius:8px;padding:10px 14px;margin:0 0 16px"><strong>YATIRIM TAVSİYESİ DEĞİLDİR.</strong> Bu tahminler akademik çalışma amaçlıdır.</p><small>PREMIER LEAGUE &nbsp; / &nbsp; MAÇ MERKEZİ</small><h1>Maç tahminleri</h1>
    <p>Saatler Türkiye saatidir. Yüzdeler kalibre edilmiş model olasılıklarını gösterir.
    Veri eksikleri tahminleri etkileyebilir.</p>
    {fixtures}<div class="report" id="puan"><h2>Puan durumu</h2>{league(table)}</div><div class="report" id="gecmis"><h2>Tahmin geçmişi</h2>{history(archive)}</div>
    <div class="report" id="analiz"><h2>Model analizi</h2>{analysis(metrics)}<h2>YSA Laboratuvarı</h2><p>Üç başlangıç için eğitim kaybı ve ayrı doğrulama dönemleri. Daha düşük log kaybı daha iyi olasılık tahmini anlamına gelir.</p>{laboratory(metrics)}
    <p><a href="tahmin_metrikleri.json" download>Deney sonuçları (JSON)</a> · <a href="analiz_veri_seti.csv" download>Veri seti (CSV)</a></p></div>
    <footer>Sayfa oluşturma zamanı · {datetime.now(TR):%d.%m.%Y %H:%M} TSİ</footer></main></body></html>"""


def preview_page(cards, created, latest):
    rows = ""
    for c in cards:
        if c["main"] is None:
            rows += f"""<tr><td>{kickoff(c):%d.%m · %H:%M}</td><td>{escape(c['home'])} – {escape(c['away'])}</td><td>Güvenilir tahmin bulunamadı</td><td>—</td></tr>"""
            continue
        pick, prob = choice(c, c["main"])
        rows += f"""<tr><td>{kickoff(c):%d.%m · %H:%M}</td><td>{escape(c['home'])} – {escape(c['away'])}</td>
        <td>{MARKETS[c['main']]} · {pick}</td><td>{pct(prob)}</td></tr>"""
    return f"""<!doctype html><html lang="tr"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>17. hafta · Maç Tahmini</title><style>{CSS}
    @media print {{nav,.grid,footer{{display:none}} body,main,.report,td,th,p{{background:white;color:black}} main{{width:100%}} td,th{{padding:6px;font-size:11px}} h1{{font-size:28px}}}}
    </style></head><body><nav><b>Premier League AI Lab</b><a href="index.html">Güncel tahminler</a></nav>
    <main><p role="note" style="border:1px solid currentColor;border-radius:8px;padding:10px 14px;margin:0 0 16px"><strong>YATIRIM TAVSİYESİ DEĞİLDİR.</strong> Bu tahminler akademik çalışma amaçlıdır.</p><small>2026–27 · YSA UYGULAMASI · ÖN İZLEME</small><h1>17. hafta</h1>
    <p>{created.astimezone(TR):%d.%m.%Y %H:%M} TSİ · {len(cards)} maç · Son model maçı {latest:%d.%m.%Y}</p>
    <p>16. hafta tamamlanmadan üretilen bu tahminler sabittir. Eksik maç verileri tahminleri etkileyebilir. Bu örnekler canlı isabet hesabına katılmaz.</p>
    <div class="report scroll"><table><thead><tr><th>Tarih (TSİ)</th><th>Karşılaşma</th><th>Ana tahmin</th><th>Olasılık</th></tr></thead><tbody>{rows}</tbody></table></div>
    <h2>Maç ayrıntıları</h2><div class="grid">{''.join(match_card(c) for c in cards)}</div></main></body></html>"""
