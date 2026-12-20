# -*- coding: utf-8 -*-
"""
Premier Lig maç tahmini (YSA/MLP) - OTOMATİK GÜNCELLEME BETİĞİ
Her çalıştırmada: güncel veriyi indirir -> özellikleri üretir -> modeli yeniden eğitir ->
sıradaki hafta tahminlerini yazar -> geçmiş tahminleri gerçek sonuçlarla karşılaştırır -> docs/index.html üretir.
Çalıştırma:  python guncelle.py
"""
import os, io, sys, base64, html, datetime, urllib.request, warnings
warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
from collections import defaultdict, deque
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10})

# ------------------------------ Ayarlar ------------------------------
OLD = ["2022-23", "2023-24", "2024-25", "2025-26"]     # bitmiş sezonlar (değişmez, önbelleğe alınır)
NEW = os.environ.get("SEZON", "2026-27")                  # güncel sezon (her çalışmada yeniden indirilir)
FPL = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
PLC = f"https://raw.githubusercontent.com/oladeeayo/pl-catalogue/main/data/{NEW}"
VERI, CIKTI = "veri", "docs"
HIDDEN, ALPHA, N_FORM, K_ELO, HFA = (8,), 3.0, 5, 20, 65   # hiperparametreler (v2'de doğrulama setiyle seçildi)
fix_name = {"Ipswich Town": "Ipswich"}
os.makedirs(VERI, exist_ok=True); os.makedirs(CIKTI, exist_ok=True)

def indir(url, yol, her_seferinde=False):
    if os.path.exists(yol) and not her_seferinde: return yol
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    print("indiriliyor:", url); urllib.request.urlretrieve(url, yol); return yol

# ------------------------------ 1) Veri ------------------------------
parts = []
for s in OLD:
    g = pd.read_csv(indir(f"{FPL}/{s}/gws/merged_gw.csv", f"{VERI}/{s}_merged_gw.csv"), low_memory=False)
    wh = g.was_home.astype(bool)
    parts.append(pd.DataFrame({"season": s, "fixture": g.fixture, "kickoff": pd.to_datetime(g.kickoff_time, utc=True), "gw": g.GW,
        "team": g.team, "home": wh, "element": g.element, "minutes": g.minutes, "pts": g.total_points, "xg": g.expected_goals,
        "tscore": np.where(wh, g.team_h_score, g.team_a_score), "oscore": np.where(wh, g.team_a_score, g.team_h_score)}))
g = pd.read_csv(indir(f"{PLC}/gws/merged_gw.csv", f"{VERI}/{NEW}_merged_gw.csv", True), low_memory=False)
fx = pd.read_csv(indir(f"{PLC}/fixtures.csv", f"{VERI}/{NEW}_fixtures.csv", True))
pl = pd.read_csv(indir(f"{PLC}/players.csv", f"{VERI}/{NEW}_players.csv", True), low_memory=False)
clubs = pd.read_csv(indir(f"{PLC}/clubs.csv", f"{VERI}/{NEW}_clubs.csv", True))
ko = fx.set_index("fixture_id").kickoff_time
parts.append(pd.DataFrame({"season": NEW, "fixture": g.fixture_id, "kickoff": pd.to_datetime(g.fixture_id.map(ko), utc=True), "gw": g.gw,
    "team": g.team, "home": g.was_home.astype(bool), "element": g.element, "minutes": g.minutes, "pts": g.total_points, "xg": g.expected_goals,
    "tscore": g.team_score, "oscore": g.opp_score}))
P = pd.concat(parts, ignore_index=True)
P["team"] = P.team.replace(fix_name)
P = P.dropna(subset=["tscore", "oscore", "kickoff"]).copy()
P["key"] = P.season + "_" + P.fixture.astype(int).astype(str)
P["team"] = P.groupby(["key", "home"]).team.transform(lambda x: x.mode().iloc[0])   # transfer olan oyuncuların takım alanı düzeltmesi

# ------------------------------ 2) Müsaitlik (sakatlık/ceza) ------------------------------
P = P.sort_values(["season", "element", "kickoff"]).reset_index(drop=True)
grp = P.groupby(["season", "element"])
P["pr_min"] = grp.minutes.transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
P["pr_pts"] = grp.pts.transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
P["played"] = (P.minutes > 0).astype(float)
def core_avail(d):
    # Maç öncesi müsaitlik tahmini: yalnızca önceki 5 maçın dakika ortalaması kullanılır.
    # Tahmin edilen maçta oyuncunun gerçekten oynayıp oynamadığı (minutes/played) kullanılmaz.
    c = d.dropna(subset=["pr_min"]).sort_values(["pr_min", "pr_pts"], ascending=False).head(11).copy()
    if len(c) < 11: return np.nan, np.nan
    c["expected_play"] = (c.pr_min.clip(lower=0, upper=90) / 90).clip(0, 1)
    w = 1 + c.pr_pts.clip(lower=0)
    return float((w * c.expected_play).sum() / w.sum()), float((1 - c.expected_play).sum())
rows_ = []
for (key, team), d in P.groupby(["key", "team"]):
    a, m = core_avail(d); r = d.iloc[0]
    rows_.append(dict(season=r.season, key=key, kickoff=r.kickoff, gw=r.gw, team=team, home=r.home, gf=r.tscore, ga=r.oscore, xgf=d.xg.sum(), avail=a, missing=m))
TM = pd.DataFrame(rows_)
M = TM[TM.home].set_index("key").join(TM[~TM.home].set_index("key"), lsuffix="_h", rsuffix="_a", how="inner").reset_index()
M = M.rename(columns={"season_h": "season", "kickoff_h": "kickoff", "gw_h": "gw", "team_h": "home_team", "team_a": "away_team", "gf_h": "hg", "ga_h": "ag"})
M["y"] = np.select([M.hg > M.ag, M.hg == M.ag], [2, 1], 0)
M = M.sort_values(["kickoff", "key"]).reset_index(drop=True)

# ------------------------------ 3) Maç öncesi özellikler ------------------------------
hist = defaultdict(lambda: deque(maxlen=N_FORM)); elo = {}; last = {}; cur = None
def get_elo(t): return elo.setdefault(t, 1500.0 if cur == OLD[0] else 1450.0)
def formvec(t): h = hist[t]; return None if len(h) < N_FORM else np.array(h).mean(0)
rows = []
for _, r in M.iterrows():
    if r.season != cur:
        if cur is not None:
            for t in elo: elo[t] = 1500 + 0.67 * (elo[t] - 1500)
        cur = r.season
    h, a = r.home_team, r.away_team; fh, fa = formvec(h), formvec(a); eh, ea = get_elo(h), get_elo(a)
    rest = lambda t: min((r.kickoff - last[t]).days, 14) if t in last else 7
    rows.append(None if fh is None or fa is None else list(fh) + list(fa) + [eh - ea + HFA, r.avail_h, r.avail_a, r.missing_h, r.missing_a, rest(h), rest(a)])
    hp = 3 if r.hg > r.ag else (1 if r.hg == r.ag else 0); ap = 3 if r.hg < r.ag else (1 if r.hg == r.ag else 0)
    hist[h].append((hp, r.hg, r.ag, r.xgf_h, r.xgf_a)); hist[a].append((ap, r.ag, r.hg, r.xgf_a, r.xgf_h))
    exp = 1 / (1 + 10 ** (-(eh - ea + HFA) / 400)); s = 1 if hp == 3 else (.5 if hp == 1 else 0)
    gd = abs(r.hg - r.ag); mult = 1 if gd <= 1 else (1.5 if gd == 2 else (11 + gd) / 8)
    elo[h] = eh + K_ELO * mult * (s - exp); elo[a] = ea - K_ELO * mult * (s - exp); last[h] = last[a] = r.kickoff
base_cols = [f"{p}_{m}" for p in ("H", "A") for m in ("Puan", "AtilanGol", "YenilenGol", "xG_Atilan", "xG_Yenilen")]
cols = base_cols + ["Elo_Fark", "H_Musaitlik", "A_Musaitlik", "H_Eksik", "A_Eksik", "H_Dinlenme", "A_Dinlenme"]
F = pd.DataFrame([r if r is not None else [np.nan] * len(cols) for r in rows], columns=cols)
D = pd.concat([M[["season", "gw", "kickoff", "home_team", "away_team", "hg", "ag", "y"]], F], axis=1)
def add_diff(df):
    df["Fark_Puan"] = df.H_Puan - df.A_Puan; df["Fark_xG"] = (df.H_xG_Atilan - df.H_xG_Yenilen) - (df.A_xG_Atilan - df.A_xG_Yenilen); return df
D = add_diff(D).dropna(subset=base_cols).reset_index(drop=True)
FULL = base_cols + ["Elo_Fark", "H_Musaitlik", "A_Musaitlik", "H_Eksik", "A_Eksik", "H_Dinlenme", "A_Dinlenme", "Fark_Puan", "Fark_xG"]
son_mac = M[M.season == NEW].kickoff.max()
print(f"Toplam maç: {len(M)} | özellikli: {len(D)} | {NEW} oynanan: {(M.season == NEW).sum()} | son maç: {son_mac}")

# ------------------------------ 4) Eğitim + geriye dönük test ------------------------------
def fit_scaler(df): mu = df[FULL].mean(); sc = StandardScaler().fit(df[FULL].fillna(mu)); return lambda d: sc.transform(d[FULL].fillna(mu))
def mlp(seed): return MLPClassifier(hidden_layer_sizes=HIDDEN, alpha=ALPHA, max_iter=600, random_state=seed)
tr, te = D[D.season != NEW], D[D.season == NEW]
tf = fit_scaler(tr); Pt = np.mean([mlp(s).fit(tf(tr), tr.y).predict_proba(tf(te)) for s in range(5)], 0)
retro_acc = float((Pt.argmax(1) == te.y.values).mean()); retro_n = len(te); base_acc = float((te.y == 2).mean())
print(f"Geriye dönük test ({NEW}, model sadece önceki sezonlarla eğitildi): {retro_acc:.3f} (n={retro_n}) | hep ev sahibi: {base_acc:.3f}")
sf = fit_scaler(D); models = [mlp(s).fit(sf(D), D.y) for s in range(10)]     # final: eldeki tüm veriyle

# ------------------------------ 5) Sıradaki hafta tahminleri ------------------------------
def pplay(r):
    c = r.chance_of_playing_next_round
    return c / 100 if pd.notna(c) else {"a": 1.0, "d": 0.5}.get(r.status, 0.0)
pl["team"] = pl.team.replace(fix_name); pl["p_play"] = pl.apply(pplay, axis=1)
lastp = P[P.season == NEW].sort_values("kickoff").groupby("element").agg(pr_min=("minutes", lambda x: x.tail(5).mean()), pr_pts=("pts", lambda x: x.tail(5).mean()))
snap = pl.merge(lastp, left_on="player_id", right_index=True).dropna(subset=["pr_min"])
def team_now(t):
    c = snap[snap.team == t].sort_values(["pr_min", "pr_pts"], ascending=False).head(11); w = 1 + c.pr_pts.clip(lower=0)
    return float((w * c.p_play).sum() / w.sum()), float((1 - c.p_play).sum()), c
idmap = clubs.set_index("club_id").name.replace(fix_name)
nm = lambda v: idmap[v] if isinstance(v, (int, np.integer)) else fix_name.get(v, v)
fx["kickoff_dt"] = pd.to_datetime(fx["kickoff_time"], utc=True, errors="coerce")
now_utc = pd.Timestamp.now(tz="UTC")
finished = fx["finished"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
nxt = fx[(~finished) & fx.kickoff_dt.notna() & (fx.kickoff_dt > now_utc)].sort_values("kickoff_dt")
preds, inj = [], []
if len(nxt):
    gwn = int(nxt.gw.iloc[0]); nxt = nxt[nxt.gw == gwn]
    for _, r in nxt.iterrows():
        h, a = nm(r.home_team), nm(r.away_team); fh, fa = formvec(h), formvec(a)
        if fh is None or fa is None: continue
        ah, mh, ch = team_now(h); aa, ma, ca = team_now(a); eh, ea = get_elo(h), get_elo(a); ko_ = pd.to_datetime(r.kickoff_time, utc=True)
        row = add_diff(pd.DataFrame([list(fh) + list(fa) + [eh - ea + HFA, ah, aa, mh, ma, min((ko_ - last[h]).days, 14), min((ko_ - last[a]).days, 14)]], columns=cols))
        pr = np.mean([m.predict_proba(sf(row))[0] for m in models], 0)
        preds.append(dict(mac=f"{NEW}|{h}|{a}", hafta=gwn, tarih=ko_.strftime("%Y-%m-%d %H:%M"), ev=h, dep=a, p_ev=round(pr[2], 3), p_ber=round(pr[1], 3), p_dep=round(pr[0], 3),
                          tahmin=["Deplasman", "Beraberlik", "Ev Sahibi"][int(pr.argmax())], ev_musaitlik=round(ah, 2), dep_musaitlik=round(aa, 2)))
        for t, c in ((h, ch), (a, ca)):
            for _, p in c[c.p_play < 1].iterrows(): inj.append(dict(takim=t, oyuncu=p.web_name, oynama_ihtimali=p.p_play, haber=p.news))
PR = pd.DataFrame(preds); INJ = pd.DataFrame(inj)
PR.to_csv(f"{CIKTI}/siradaki_hafta_tahminleri.csv", index=False); INJ.to_csv(f"{CIKTI}/kilit_oyuncu_eksikleri.csv", index=False)

# ------------------------------ 6) Tahmin günlüğü (kendini değerlendirir) ------------------------------
LOG = f"{CIKTI}/tahmin_gecmisi.csv"
lg = pd.read_csv(LOG, dtype={"gercek": str, "skor": str}) if os.path.exists(LOG) else pd.DataFrame(columns=["mac", "hafta", "tarih", "ev", "dep", "p_ev", "p_ber", "p_dep", "tahmin", "gercek", "skor"])
lg["gercek"] = lg.gercek.fillna("")
res = {f"{r.season}|{r.home_team}|{r.away_team}": (r.hg, r.ag) for r in M.itertuples()}
for i, r in lg.iterrows():                                   # biten maçların gerçek sonucunu doldur
    if not r.gercek and r.mac in res:
        hg, ag = res[r.mac]; lg.loc[i, "gercek"] = "Ev Sahibi" if hg > ag else ("Beraberlik" if hg == ag else "Deplasman"); lg.loc[i, "skor"] = f"{int(hg)}-{int(ag)}"
now = pd.Timestamp.now(tz="UTC")
for r in preds:                                             # henüz başlamamış maçlar için tahmini (yeniden) yaz
    if pd.Timestamp(r["tarih"], tz="UTC") > now and not ((lg.mac == r["mac"]) & (lg.gercek != "")).any():
        lg = lg[lg.mac != r["mac"]]; lg = pd.concat([lg, pd.DataFrame([{k: r[k] for k in lg.columns if k in r}])], ignore_index=True)
lg["gercek"] = lg.gercek.fillna(""); lg["skor"] = lg.skor.fillna("")
lg.to_csv(LOG, index=False)
done = lg[lg.gercek != ""]; live_acc, live_n = (float((done.tahmin == done.gercek).mean()), len(done)) if len(done) else (None, 0)

# ------------------------------ 7) Form grafiği ------------------------------
Lg = []
for r in M[M.season == NEW].itertuples():
    Lg += [(r.home_team, r.kickoff, 3 if r.hg > r.ag else (1 if r.hg == r.ag else 0)), (r.away_team, r.kickoff, 3 if r.hg < r.ag else (1 if r.hg == r.ag else 0))]
L = pd.DataFrame(Lg, columns=["team", "kickoff", "pts"]).sort_values("kickoff")
top = L.groupby("team").pts.sum().sort_values(ascending=False).head(6).index
fig, ax = plt.subplots(figsize=(7, 3.6))
for t in top:
    d = L[L.team == t].reset_index(drop=True); ax.plot(np.arange(1, len(d) + 1), d.pts.rolling(5, min_periods=1).mean(), marker="o", ms=3, label=t)
ax.set_xlabel(f"Oynanan maç sayısı ({NEW})"); ax.set_ylabel("Son 5 maçta puan ort."); ax.set_title("Form grafiği – ilk 6 takım"); ax.legend(fontsize=8, ncol=3); fig.tight_layout()
fig.savefig(f"{CIKTI}/grafik_form.png", dpi=150); buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=150); plt.close(fig)
form_b64 = base64.b64encode(buf.getvalue()).decode()

# ------------------------------ 8) HTML panel ------------------------------
E = html.escape
def bar(r): return (f'<div class="bar"><span class="h" style="width:{r.p_ev*100:.0f}%">{r.p_ev*100:.0f}</span><span class="d" style="width:{r.p_ber*100:.0f}%">{r.p_ber*100:.0f}</span>'
                    f'<span class="a" style="width:{r.p_dep*100:.0f}%">{r.p_dep*100:.0f}</span></div>')
tr_rows = "".join(f"<tr><td>{E(r.tarih)}</td><td class=t>{E(r.ev)}</td><td class=t>{E(r.dep)}</td><td>{bar(r)}</td><td><b>{E(r.tahmin)}</b></td></tr>" for r in PR.itertuples()) or "<tr><td colspan=5>Yaklaşan maç bulunamadı.</td></tr>"
inj_rows = "".join(f"<tr><td>{E(r.takim)}</td><td>{E(r.oyuncu)}</td><td>{r.oynama_ihtimali*100:.0f}%</td><td>{E(str(r.haber))}</td></tr>" for r in INJ.itertuples()) or "<tr><td colspan=4>Kilit oyuncu eksiği yok.</td></tr>"
hist_rows = "".join(f"<tr><td>{E(str(r.tarih)[:10])}</td><td class=t>{E(r.ev)} – {E(r.dep)}</td><td>{E(r.tahmin)}</td><td>{E(r.gercek)} ({E(str(r.skor))})</td><td>{'✓' if r.tahmin == r.gercek else '✗'}</td></tr>" for r in done.sort_values("tarih", ascending=False).head(20).itertuples())
live_txt = f"%{live_acc*100:.1f} ({int((done.tahmin == done.gercek).sum())}/{live_n} maç)" if live_n else "Henüz sonuçlanan tahmin yok – ilk hafta sonuçları gelince burada görünecek."
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%d.%m.%Y %H:%M UTC")
page = f"""<!doctype html><html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Premier Lig Maç Tahmini – YSA</title>
<style>:root{{--bg:#fff;--fg:#1a1a1a;--mut:#666;--line:#ddd;--h:#2a7;--d:#999;--a:#c55}}@media(prefers-color-scheme:dark){{:root{{--bg:#16181c;--fg:#eee;--mut:#aaa;--line:#333}}}}
body{{font-family:Georgia,'Times New Roman',serif;background:var(--bg);color:var(--fg);max-width:980px;margin:0 auto;padding:20px}}h1{{font-size:1.5rem}}h2{{margin-top:2rem;font-size:1.15rem;border-bottom:1px solid var(--line);padding-bottom:4px}}
table{{border-collapse:collapse;width:100%;font-size:.9rem}}th,td{{padding:6px 8px;border-bottom:1px solid var(--line);text-align:center}}td.t{{text-align:left}}.wrap{{overflow-x:auto}}
.bar{{display:flex;min-width:170px;height:20px;border-radius:4px;overflow:hidden;font-size:.72rem;color:#fff;line-height:20px}}.bar span{{text-align:center;overflow:hidden}}.h{{background:var(--h)}}.d{{background:var(--d)}}.a{{background:var(--a)}}
.k{{display:flex;gap:12px;flex-wrap:wrap}}.card{{flex:1;min-width:200px;border:1px solid var(--line);border-radius:8px;padding:10px 14px}}.card b{{font-size:1.4rem;display:block}}small,.m{{color:var(--mut)}}img{{max-width:100%}}</style></head><body>
<h1>⚽ Premier Lig Maç Sonucu Tahmini – Yapay Sinir Ağı</h1><p class=m>Son güncelleme: {stamp} · {NEW} sezonu, son işlenen maç: {son_mac.strftime('%d.%m.%Y')}</p>
<div class=k><div class=card><small>Geriye dönük test ({NEW}, {retro_n} maç)</small><b>%{retro_acc*100:.1f}</b><small>Hep ev sahibi: %{base_acc*100:.1f}</small></div>
<div class=card><small>Canlı doğruluk (bu panelin yaptığı tahminler)</small><b style="font-size:1.05rem">{live_txt}</b></div></div>
<h2>Sıradaki hafta{(' (Hafta ' + str(PR.hafta.iloc[0]) + ')') if len(PR) else ''}</h2><div class=wrap><table><tr><th>Tarih (UTC)</th><th>Ev sahibi</th><th>Deplasman</th><th>Olasılık (ev % / ber. % / dep. %)</th><th>Tahmin</th></tr>{tr_rows}</table></div>
<h2>Kilit oyuncu durumu (ilk 11 içinde, oynama ihtimali &lt; %100)</h2><div class=wrap><table><tr><th>Takım</th><th>Oyuncu</th><th>Oynama ihtimali</th><th>Haber</th></tr>{inj_rows}</table></div>
<h2>Form grafiği</h2><img alt="Form grafiği" src="data:image/png;base64,{form_b64}">
<h2>Son sonuçlanan tahminler</h2><div class=wrap><table><tr><th>Tarih</th><th>Maç</th><th>Tahmin</th><th>Gerçek</th><th></th></tr>{hist_rows or '<tr><td colspan=5>Henüz yok.</td></tr>'}</table></div>
<h2>Yöntem ve sınırlar</h2><p><small>Model: 8 nöronlu tek gizli katmanlı MLP (10 modelin ortalaması). Girdiler: son 5 maçlık form (puan, gol, xG), Elo gücü, ilk 11 müsaitlik indeksi (sakatlık/ceza durumu), dinlenme süresi.
Veriler: vaastav/Fantasy-Premier-League ve oladeeayo/pl-catalogue (açık veri). Eğitimde müsaitlik, maçta oynayan oyunculardan; tahminde ise güncel sakatlık/oynama ihtimalinden hesaplanır.
Futbol sonuçları yüksek belirsizlik içerir; model beraberlikleri neredeyse hiç tahmin edemez. Bu sayfa eğitim amaçlıdır, bahis tavsiyesi değildir.</small></p></body></html>"""
open(f"{CIKTI}/index.html", "w", encoding="utf-8").write(page)
print("Tamam: docs/index.html güncellendi.")
