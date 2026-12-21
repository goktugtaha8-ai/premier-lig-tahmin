# -*- coding: utf-8 -*-
"""
Premier Lig maç tahmini (YSA/MLP) - OTOMATİK GÜNCELLEME BETİĞİ
Her çalıştırmada: güncel veriyi indirir -> özellikleri üretir -> modeli yeniden eğitir ->
sıradaki hafta tahminlerini yazar -> geçmiş tahminleri gerçek sonuçlarla karşılaştırır -> docs/index.html üretir.
Çalıştırma:  python guncelle.py
"""
import os, urllib.request, warnings
import pandas as pd, numpy as np
from collections import defaultdict, deque
import json
from pathlib import Path
from lab_model import train
from archive import update, key
from selection import select, selection_info
from panel import render, standings, preview_page

# ------------------------------ Ayarlar ------------------------------
OLD = ["2022-23", "2023-24", "2024-25", "2025-26"]     # bitmiş sezonlar (değişmez, önbelleğe alınır)
NEW = os.environ.get("SEZON", "2026-27")                  # güncel sezon (her çalışmada yeniden indirilir)
FPL = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
PLC = f"https://raw.githubusercontent.com/oladeeayo/pl-catalogue/main/data/{NEW}"
VERI, CIKTI = "veri", "docs"
N_FORM, K_ELO, HFA = 5, 20, 65   # hiperparametreler (v2'de doğrulama setiyle seçildi)
fix_name = {"Ipswich Town": "Ipswich"}
os.makedirs(VERI, exist_ok=True); os.makedirs(CIKTI, exist_ok=True)

def indir(url, yol, her_seferinde=False):
    if os.path.exists(yol) and not her_seferinde: return yol
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    print("indiriliyor:", url)
    tmp = yol + ".part"
    try:
        with urllib.request.urlopen(url, timeout=45) as stream, open(tmp, "wb") as output:
            output.write(stream.read())
        pd.read_csv(tmp, nrows=1)
        os.replace(tmp, yol)
    except (OSError, ValueError) as exc:
        if not os.path.exists(yol):
            raise
        warnings.warn(f"Önbellek kullanılıyor: {yol} ({exc})")
        stale_sources.append(yol)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return yol

stale_sources = []
def flag(series):
    return series.astype(str).str.strip().str.lower().map(
        {"1": True, "1.0": True, "yes": True, "true": True,
         "0": False, "0.0": False, "no": False, "false": False})

# ------------------------------ 1) Veri ------------------------------
parts = []
for s in OLD:
    g = pd.read_csv(indir(f"{FPL}/{s}/gws/merged_gw.csv", f"{VERI}/{s}_merged_gw.csv"), low_memory=False)
    wh = flag(g.was_home)
    parts.append(pd.DataFrame({"season": s, "fixture": g.fixture, "kickoff": pd.to_datetime(g.kickoff_time, utc=True), "gw": g.GW,
        "team": g.team, "home": wh, "element": g.element, "minutes": g.minutes, "pts": g.total_points, "xg": g.expected_goals,
        "tscore": np.where(wh, g.team_h_score, g.team_a_score), "oscore": np.where(wh, g.team_a_score, g.team_h_score)}))
g = pd.read_csv(indir(f"{PLC}/gws/merged_gw.csv", f"{VERI}/{NEW}_merged_gw.csv", True), low_memory=False)
fx = pd.read_csv(indir(f"{PLC}/fixtures.csv", f"{VERI}/{NEW}_fixtures.csv", True))
try:
    pl = pd.read_csv(indir(f"{PLC}/players.csv", f"{VERI}/{NEW}_players.csv", True), low_memory=False)
except (OSError, ValueError) as exc:
    warnings.warn(f"Kadro verisi yok: {exc}")
    stale_sources.append("players.csv")
    pl = pd.DataFrame(columns=["team", "player_id", "web_name", "news", "status", "chance_of_playing_next_round"])
clubs = pd.read_csv(indir(f"{PLC}/clubs.csv", f"{VERI}/{NEW}_clubs.csv", True))
fx = fx.dropna(subset=["fixture_id"]).drop_duplicates("fixture_id", keep="last").copy()
fx["kickoff_dt"] = pd.to_datetime(fx.kickoff_time, utc=True, errors="coerce")
finished = flag(fx.finished)
now_utc = pd.Timestamp.now(tz="UTC")
ko = fx[finished.eq(True) & (fx.kickoff_dt < now_utc)].set_index("fixture_id").kickoff_dt
parts.append(pd.DataFrame({"season": NEW, "fixture": g.fixture_id, "kickoff": pd.to_datetime(g.fixture_id.map(ko), utc=True), "gw": g.gw,
    "team": g.team, "home": flag(g.was_home), "element": g.element, "minutes": g.minutes, "pts": g.total_points, "xg": g.expected_goals,
    "tscore": g.team_score, "oscore": g.opp_score}))
P = pd.concat(parts, ignore_index=True)
P["team"] = P.team.replace(fix_name)
for field in ["tscore", "oscore", "minutes", "pts", "xg", "fixture", "gw"]:
    P[field] = pd.to_numeric(P[field], errors="coerce")
P = P.dropna(subset=["tscore", "oscore", "kickoff", "fixture", "gw", "home", "element", "team"]).copy()
P = P[(P.kickoff < now_utc) & (P.tscore >= 0) & (P.oscore >= 0)].copy()
P["home"] = P.home.astype(bool)
P["key"] = P.season + "_" + P.fixture.astype(int).astype(str)
P = P.drop_duplicates(["key", "element"], keep="last").copy()
bad = P.groupby(["key", "home"])[["tscore", "oscore"]].nunique().gt(1).any(axis=1)
P = P[~P.key.isin(bad[bad].index.get_level_values("key"))].copy()
P["team"] = P.groupby(["key", "home"]).team.transform(lambda x: x.mode().iloc[0])   # transfer olan oyuncuların takım alanı düzeltmesi

# ------------------------------ 2) Müsaitlik (sakatlık/ceza) ------------------------------
P = P.sort_values(["season", "element", "kickoff"]).reset_index(drop=True)
grp = P.groupby(["season", "element"])
# Maç sonu kadro özeti, yalnızca takımın sonraki maçında kullanılacak.
P["pr_min"] = grp.minutes.transform(lambda x: x.rolling(5, min_periods=1).mean())
P["pr_pts"] = grp.pts.transform(lambda x: x.rolling(5, min_periods=1).mean())
def core_avail(d):
    # Son beş maçın dakika ve puanları. Takım özeti aşağıda bir maç kaydırılır.
    c = d.dropna(subset=["pr_min"]).sort_values(["pr_min", "pr_pts"], ascending=False).head(11).copy()
    if len(c) < 11: return np.nan, np.nan
    c["expected_play"] = (c.pr_min.clip(lower=0, upper=90) / 90).clip(0, 1)
    w = 1 + c.pr_pts.clip(lower=0)
    return float((w * c.expected_play).sum() / w.sum()), float((1 - c.expected_play).sum())
rows_ = []
for (match_id, team), d in P.groupby(["key", "team"]):
    a, m = core_avail(d); r = d.iloc[0]
    rows_.append(dict(season=r.season, key=match_id, kickoff=r.kickoff, gw=r.gw, team=team, home=r.home, gf=r.tscore, ga=r.oscore, xgf=d.xg.sum(min_count=1), avail=a, missing=m))
TM = pd.DataFrame(rows_).sort_values(["kickoff", "key"])
TM[["avail", "missing"]] = TM.groupby(["season", "team"])[["avail", "missing"]].shift(1)
M = TM[TM.home].set_index("key").join(TM[~TM.home].set_index("key"), suffixes=("_h", "_a"), how="inner").reset_index()
M = M.rename(columns={"season_h": "season", "kickoff_h": "kickoff", "gw_h": "gw", "team_h": "home_team", "team_a": "away_team", "gf_h": "hg", "ga_h": "ag"})
M = M[(M.hg == M.ga_a) & (M.ag == M.gf_a) & (M.kickoff == M.kickoff_a)].copy()
M.loc[(M.xgf_h == 0) & (M.xgf_a == 0), ["xgf_h", "xgf_a"]] = np.nan
M["y"] = np.select([M.hg > M.ag, M.hg == M.ag], [2, 1], 0)
M = M.sort_values(["kickoff", "key"]).reset_index(drop=True)

# ------------------------------ 3) Maç öncesi özellikler ------------------------------
hist = defaultdict(lambda: deque(maxlen=N_FORM)); elo = {}; last = {}; cur = None
def get_elo(t): return elo.setdefault(t, 1500.0 if cur == OLD[0] else 1450.0)
def formvec(t): h = hist[t]; return None if len(h) < N_FORM else np.array(h).mean(0)
venue = defaultdict(lambda: deque(maxlen=8))
venue_cols = [f"{side}_Saha_{metric}" for side in ("H","A") for metric in ("Gol","Yenilen","Puansal")]
def venue_form(h, a):
    values = []
    for k in ((h, True), (a, False)):
        sample = venue[k]
        values.extend(np.mean(sample, axis=0) if len(sample) >= 3 else [np.nan]*3)
    return values

venue_rows = []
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
    venue_rows.append(venue_form(h, a))
    venue[h, True].append((r.hg,r.ag,hp))
    venue[a, False].append((r.ag,r.hg,ap))
    hist[h].append((hp, r.hg, r.ag, r.xgf_h, r.xgf_a)); hist[a].append((ap, r.ag, r.hg, r.xgf_a, r.xgf_h))
    exp = 1 / (1 + 10 ** (-(eh - ea + HFA) / 400)); s = 1 if hp == 3 else (.5 if hp == 1 else 0)
    gd = abs(r.hg - r.ag); mult = 1 if gd <= 1 else (1.5 if gd == 2 else (11 + gd) / 8)
    elo[h] = eh + K_ELO * mult * (s - exp); elo[a] = ea - K_ELO * mult * (s - exp); last[h] = last[a] = r.kickoff
base_cols = [f"{p}_{m}" for p in ("H", "A") for m in ("Puan", "AtilanGol", "YenilenGol", "xG_Atilan", "xG_Yenilen")]
cols = base_cols + ["Elo_Fark", "H_Musaitlik", "A_Musaitlik", "H_Eksik", "A_Eksik", "H_Dinlenme", "A_Dinlenme"]
F = pd.DataFrame([r if r is not None else [np.nan] * len(cols) for r in rows], columns=cols)
F[venue_cols] = pd.DataFrame(venue_rows, columns=venue_cols)
D = pd.concat([M[["season", "gw", "kickoff", "home_team", "away_team", "hg", "ag", "y"]], F], axis=1)
def add_diff(df):
    df["Fark_Puan"] = df.H_Puan - df.A_Puan; df["Fark_xG"] = (df.H_xG_Atilan - df.H_xG_Yenilen) - (df.A_xG_Atilan - df.A_xG_Yenilen); return df
D = add_diff(D).dropna(subset=["H_Puan", "A_Puan"]).reset_index(drop=True)
FULL = base_cols + venue_cols + ["Elo_Fark", "H_Musaitlik", "A_Musaitlik", "H_Eksik", "A_Eksik", "H_Dinlenme", "A_Dinlenme", "Fark_Puan", "Fark_xG"]
son_mac = M[M.season == NEW].kickoff.max()
print(f"Toplam maç: {len(M)} | özellikli: {len(D)} | {NEW} oynanan: {(M.season == NEW).sum()} | son maç: {son_mac}")

# ------------------------------ 4) Eğitim + geriye dönük test ------------------------------
D["y_over25"] = ((D.hg + D.ag) >= 3).astype(int)
D["y_btts"] = ((D.hg > 0) & (D.ag > 0)).astype(int)
D["y_home_goal"] = (D.hg > 0).astype(int)
D["y_away_goal"] = (D.ag > 0).astype(int)
predict, metrics = train(D, FULL, NEW)
out = Path(CIKTI)
test_season = metrics["result"]["test_season"]
(out / "tahmin_metrikleri.json").write_text(json.dumps(
    dict(test_season=test_season, features=FULL, tasks=metrics, last_match=str(son_mac)),
    ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
# Dönem projesi teslimi için kullanılan işlenmiş veri setini ve ölçüm özetini sakla.
dataset_export = D.copy()
dataset_export["sonuc_etiketi"] = dataset_export["y"].map({0: "Deplasman", 1: "Beraberlik", 2: "Ev Sahibi"})
dataset_export["veri_bolumu"] = np.where(dataset_export["season"] == test_season, "Test", "Egitim")
dataset_export.to_csv(f"{CIKTI}/analiz_veri_seti.csv", index=False, encoding="utf-8-sig")

dataset_guide = """# İşlenmiş model veri seti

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
"""
with open(f"{CIKTI}/VERI_SETI_KILAVUZU.md", "w", encoding="utf-8") as fp:
    fp.write(dataset_guide)
LOG = f"{CIKTI}/tahmin_gecmisi.csv"
lg = pd.read_csv(LOG, dtype={"gercek": str, "skor": str}) if os.path.exists(LOG) else pd.DataFrame(columns=["mac", "hafta", "tarih", "ev", "dep", "p_ev", "p_ber", "p_dep", "tahmin", "gercek", "skor"])
lg["gercek"] = lg.gercek.fillna("")
res = {f"{r.season}|{r.home_team}|{r.away_team}": (r.hg, r.ag) for r in M.itertuples()}

# Oyuncu/FPL akışından bağımsız ikinci sonuç kaynağı:
# Bu kaynak yalnızca önceden üretilmiş tahminleri skorla doğrular; model girdilerini veya eğitim verisini değiştirmez.
season_code = NEW[2:4] + NEW[-2:]
RESULTS_URL = f"https://raw.githubusercontent.com/oladeeayo/open-matchday/master/data/ENG_1_premier-league/results_{season_code}.csv"
result_source_name = "open-matchday"
result_source_date = "Bilinmiyor"
external_result_count = 0
external_verified_n = 0
external_results = {}
try:
    ext = pd.read_csv(RESULTS_URL)
    needed = {"date", "home", "away", "ft_home", "ft_away"}
    if not needed.issubset(ext.columns):
        raise ValueError(f"Sonuç kaynağında beklenen sütunlar yok: {sorted(needed - set(ext.columns))}")
    ext["ft_home"] = pd.to_numeric(ext["ft_home"], errors="coerce")
    ext["ft_away"] = pd.to_numeric(ext["ft_away"], errors="coerce")
    ext["date_dt"] = pd.to_datetime(ext["date"], errors="coerce", utc=True)
    played_ext = ext.dropna(subset=["ft_home", "ft_away", "date_dt", "home", "away"]).copy()
    goals = played_ext[["ft_home","ft_away"]]
    played_ext = played_ext[(played_ext.date_dt <= now_utc) & (goals.ge(0) & goals.mod(1).eq(0)).all(axis=1)]
    result_source_date = played_ext["date_dt"].max().strftime("%d.%m.%Y") if len(played_ext) else "Bilinmiyor"
    external_result_count = len(played_ext)
    aliases = {
        "Coventry": "Coventry City",
        "Hull": "Hull City",
        "Ipswich Town": "Ipswich",
        "Nottingham Forest": "Nott'm Forest",
        "Nottingham": "Nott'm Forest",
        "Manchester City": "Man City",
        "Manchester United": "Man Utd",
        "Tottenham": "Spurs",
        "Tottenham Hotspur": "Spurs",
    }
    for r in played_ext.itertuples():
        h = aliases.get(str(r.home).strip(), str(r.home).strip())
        a = aliases.get(str(r.away).strip(), str(r.away).strip())
        external_results[f"{NEW}|{h}|{a}"] = (int(r.ft_home), int(r.ft_away))
    for fixture, goals in external_results.items():
        res.setdefault(fixture, goals)
except Exception as exc:
    print(f"İkincil sonuç kaynağı kullanılamadı; ana veriyle devam ediliyor: {exc}")

for i, r in lg.iterrows():                                   # biten maçların gerçek sonucunu doldur
    if not r.gercek and r.mac in res:
        hg, ag = res[r.mac]
        lg.loc[i, "gercek"] = "Ev Sahibi" if hg > ag else ("Beraberlik" if hg == ag else "Deplasman")
        lg.loc[i, "skor"] = f"{int(hg)}-{int(ag)}"
        if r.mac in external_results:
            external_verified_n += 1

results = {tuple(k.split("|")): v for k, v in res.items()}
archive_path = out / "archive.json"
history = update(archive_path, [], results)
stale = bool(stale_sources or pd.isna(son_mac) or now_utc - son_mac > pd.Timedelta(days=3))
cards = []
def pplay(r):
    c = r.chance_of_playing_next_round
    return float(np.clip(c / 100, 0, 1)) if pd.notna(c) else {"a": 1.0, "d": 0.5}.get(r.status, np.nan)
def live_form(t):
    return np.array(hist[t]).mean(0) if hist[t] else np.full(5, np.nan)
pl = pl.copy()
pl["team"] = pl.team.replace(fix_name)
pl["p_play"] = pl.apply(pplay, axis=1) if len(pl) else np.nan
lastp = P[P.season == NEW].sort_values("kickoff").groupby("element").agg(pr_min=("minutes", lambda x: x.tail(5).mean()), pr_pts=("pts", lambda x: x.tail(5).mean()))
snap = pl.merge(lastp, left_on="player_id", right_index=True).dropna(subset=["pr_min"]) if len(pl) else pl.assign(pr_min=np.nan, pr_pts=np.nan)
def team_now(t):
    # Eğitimdeki müsaitlik tanımıyla aynı ölçek: önceki beş maçtaki dakika ortalaması.
    # Güncel sakatlık/ceza haberleri p_play alanında tutulur ve ayrı tabloda gösterilir.
    c = snap[snap.team == t].sort_values(["pr_min", "pr_pts"], ascending=False).head(11).copy()
    if len(c) < 11:
        return np.nan, np.nan, c
    c["expected_play"] = (c.pr_min.clip(lower=0, upper=90) / 90).clip(0, 1)
    w = 1 + c.pr_pts.clip(lower=0)
    return float((w * c.expected_play).sum() / w.sum()), float((1 - c.expected_play).sum()), c
idmap = clubs.set_index("club_id").name.replace(fix_name)
nm = lambda v: idmap[v] if isinstance(v, (int, np.integer)) else fix_name.get(v, v)
fx["gw"] = pd.to_numeric(fx.gw, errors="coerce")
pending = fx[finished.eq(False)]
if pending.kickoff_dt.isna().any():
    warnings.warn("Tarihi belirsiz maçlar sonraki güncellemede yeniden kontrol edilecek.")
nxt = pending[pending.kickoff_dt > now_utc].dropna(subset=["gw", "home_team", "away_team"]).sort_values("kickoff_dt")
preds, inj = [], []
nxt = nxt[~nxt.apply(lambda r: (NEW, nm(r.home_team), nm(r.away_team)) in results, axis=1)] if len(nxt) else nxt
snapshot = out / "hafta17.html"
preview = []
if len(nxt):
    gwn = int(nxt.gw.iloc[0])
    early = NEW == "2026-27" and gwn == 16 and not snapshot.exists()
    batch = nxt[nxt.gw.isin([gwn,17] if early else [gwn])]
    nxt = nxt[nxt.gw == gwn]
    for _, r in batch.iterrows():
        h, a = nm(r.home_team), nm(r.away_team); fh, fa = formvec(h), formvec(a)
        if (NEW, h, a) in results:
            continue
        quality = min(len(hist[h]), len(hist[a])) / N_FORM
        fh, fa = live_form(h), live_form(a)
        ah, mh, ch = team_now(h); aa, ma, ca = team_now(a); eh, ea = get_elo(h), get_elo(a); ko_ = pd.to_datetime(r.kickoff_time, utc=True)
        row = add_diff(pd.DataFrame([list(fh) + list(fa) + [eh - ea + HFA, ah, aa, mh, ma, min((ko_ - last.get(h, ko_ - pd.Timedelta(days=7))).days, 14), min((ko_ - last.get(a, ko_ - pd.Timedelta(days=7))).days, 14)]], columns=cols))
        row[venue_cols] = venue_form(h, a)
        if stale or row.isna().any().any():
            quality *= .5
        probs = predict(row)[0]
        main, confidence = select(probs, metrics, history, quality)
        target = cards if r.gw == gwn else preview
        target.append(dict(home=h, away=a, season=NEW, gw=int(r.gw), kickoff=ko_.isoformat(),
                          probs=probs, main=main, confidence=confidence, quality=quality, **selection_info(probs, main, metrics)))
        if target is preview:
            continue
        for t, c in ((h, ch), (a, ca)):
            for _, p in c[c.p_play < 1].iterrows(): inj.append(dict(takim=t, oyuncu=p.web_name, oynama_ihtimali=p.p_play, haber=p.news))

history = update(archive_path, cards, results)
saved = {key(r): r for r in history}
publish_at = pd.Timestamp.now(tz="UTC")
cards = [c for c in cards if pd.Timestamp(c["kickoff"]) > publish_at]
if len(cards) != int((nxt.kickoff_dt > publish_at).sum()) or any(key(c) not in saved for c in cards):
    raise RuntimeError("Fikstür ve tahmin sayıları uyuşmuyor")
cards = [dict(saved[key(c)], kickoff=c["kickoff"], gw=c["gw"]) for c in cards if key(c) in saved]
table = standings((r.home_team, r.away_team, r.hg, r.ag) for r in M[M.season == NEW].itertuples())
for c in cards:
    for side in ("home", "away"):
        c[side+"_form"] = table[c[side]][7][-5:] if c[side] in table else []
    p = c["probs"]
    away, draw, home = p["result"]
    preds.append(dict(mac="|".join(key(c)), hafta=c["gw"], tarih=c["kickoff"], ev=c["home"],
                      dep=c["away"], p_ev=home, p_ber=draw, p_dep=away,
                      tahmin=["Deplasman","Beraberlik","Ev Sahibi"][int(np.argmax(p["result"]))],
                      ana=c["main"], guven=c["confidence"],
                      **{"p_"+k: v[1] for k,v in p.items() if k != "result"}))
    if preds[-1]["mac"] not in set(lg.mac):
        lg.loc[len(lg)] = {k: preds[-1].get(k, "") for k in lg.columns}
lg.to_csv(LOG, index=False)
pd.DataFrame(preds, columns="mac hafta tarih ev dep p_ev p_ber p_dep tahmin ana guven p_over25 p_btts p_home_goal p_away_goal".split()).to_csv(out / "siradaki_hafta_tahminleri.csv", index=False)
pd.DataFrame(inj, columns=["takim","oyuncu","oynama_ihtimali","haber"]).to_csv(out / "kilit_oyuncu_eksikleri.csv", index=False)
(out / "cards.json").write_text(json.dumps(cards, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
if preview and not snapshot.exists():
    for c in preview:
        for side in ("home", "away"):
            c[side+"_form"] = table[c[side]][7][-5:] if c[side] in table else []
    snapshot.write_text(preview_page(preview, now_utc, son_mac), encoding="utf-8")
    (out/"hafta17.json").write_text(json.dumps(preview, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
revised = out / "hafta17-v2.html"
if snapshot.exists() and not revised.exists() and NEW == "2026-27":
    sample = json.loads((out/"hafta17.json").read_text(encoding="utf-8"))
    for card in sample:
        card["main"], card["confidence"] = select(card["probs"], metrics, [], card["quality"])
    (out/"hafta17-v2.json").write_text(json.dumps(sample, ensure_ascii=False, indent=2), encoding="utf-8")
    revised.write_text(preview_page(sample, now_utc, son_mac).replace("<h1>17. hafta</h1>",
        '<h1>17. hafta · Yeni seçim</h1><p>Olasılıklar değişmedi. Maç olasılığı ve geçmiş sıklığa göre farkı birlikte değerlendirildi. <a href="hafta17.html">İlk seçimleri gör</a></p>'), encoding="utf-8")
academic = out / "hafta17-ysa.html"
if snapshot.exists() and not academic.exists() and NEW == "2026-27":
    sample = json.loads((out/"hafta17.json").read_text(encoding="utf-8"))
    for card in sample:
        card["main"], card["confidence"] = select(card["probs"], metrics, [], card["quality"])
        card.update(selection_info(card["probs"], card["main"], metrics))
    (out/"hafta17-ysa.json").write_text(json.dumps(sample, ensure_ascii=False, indent=2), encoding="utf-8")
    academic.write_text(preview_page(sample, now_utc, son_mac).replace("<h1>17. hafta</h1>",
        '<h1>17. hafta · Maç Tahmini</h1><p>Maç sonucu, 2,5 alt/üst ve karşılıklı gol arasından seçim yapılır. Model olasılığının geçmiş sıklıktan farkı seçimde ağırlık taşır. Bu fark başarı artışı değildir. Takım golü yalnızca yardımcı bilgidir.</p>'), encoding="utf-8")
academic = out / "hafta17-esik50.html"
if snapshot.exists() and not academic.exists() and NEW == "2026-27":
    sample = json.loads((out/"hafta17.json").read_text(encoding="utf-8"))
    for card in sample:
        card["main"], card["confidence"] = select(card["probs"], metrics, [], card["quality"])
        card.update(selection_info(card["probs"], card["main"], metrics))
    (out/"hafta17-esik50.json").write_text(json.dumps(sample, ensure_ascii=False, indent=2), encoding="utf-8")
    academic.write_text(preview_page(sample, now_utc, son_mac).replace("<h1>17. hafta</h1>",
        '<h1>17. hafta · Maç Tahmini</h1><p>Maç sonucu için en az %40, 2,5 alt/üst ve karşılıklı gol için en az %50 olasılık aranır. Eşikler güven garantisi değildir. Model olasılığının geçmiş sıklıktan farkı seçimde ağırlık taşır. Bu fark başarı artışı değildir. Takım golü yalnızca yardımcı bilgidir. <a href="hafta17-esik.html">Önceki seçimler</a></p>'), encoding="utf-8")
notice = f"<p>Son model maçı (UTC) · {son_mac}</p>"
if snapshot.exists() and NEW == "2026-27" and now_utc < pd.Timestamp("2026-12-29", tz="UTC"):
    notice += '<h2><a href="hafta17-esik50.html">17. hafta · Sunum ön izlemesi →</a></h2>'
notice += "<p>Yeni ana seçimlerde alt sınır maç sonucunda %40, toplam gol ve karşılıklı golde %50.</p>"
if stale:
    notice += "<p><strong>Veri gecikmesi veya eksik kadro bilgisi var. Tahminleri temkinli değerlendirin.</strong></p>"
notice += '<p><a href="kilit_oyuncu_eksikleri.csv">Kadro eksikleri</a> · <a href="tahmin_gecmisi.csv">Maç sonucu arşivi</a></p>'
(out / "index.html").write_text(render(cards, metrics, history, table).replace("</h1>", "</h1>"+notice, 1), encoding="utf-8")
