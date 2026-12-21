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
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss, confusion_matrix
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
tf = fit_scaler(tr)
test_models = [mlp(s).fit(tf(tr), tr.y) for s in range(5)]
Pt = np.mean([m.predict_proba(tf(te)) for m in test_models], axis=0)
test_pred = Pt.argmax(1)
retro_acc = float((test_pred == te.y.values).mean())
retro_bal_acc = float(balanced_accuracy_score(te.y, test_pred))
retro_macro_f1 = float(f1_score(te.y, test_pred, labels=[0, 1, 2], average="macro", zero_division=0))
retro_logloss = float(log_loss(te.y, Pt, labels=[0, 1, 2]))
retro_cm = confusion_matrix(te.y, test_pred, labels=[0, 1, 2])
retro_n = len(te); base_acc = float((te.y == 2).mean())
# ------------------------------ 4B) Ek ikili tahmin modelleri ------------------------------
D["y_over25"] = ((D.hg + D.ag) >= 3).astype(int)
D["y_btts"] = ((D.hg > 0) & (D.ag > 0)).astype(int)
D["y_home_goal"] = (D.hg > 0).astype(int)
D["y_away_goal"] = (D.ag > 0).astype(int)
TASKS = {"over25": ("y_over25", "2.5 Üst"), "btts": ("y_btts", "Karşılıklı gol"), "home_goal": ("y_home_goal", "Ev sahibi gol atar"), "away_goal": ("y_away_goal", "Deplasman gol atar")}
def fit_binary(df, target, scaler, seeds):
    return [MLPClassifier(hidden_layer_sizes=HIDDEN, alpha=ALPHA, max_iter=600, random_state=100+s).fit(scaler(df), df[target].astype(int)) for s in seeds]
def positive_probability(fitted, scaler, frame):
    out = []
    for model in fitted:
        probs = model.predict_proba(scaler(frame))
        out.append(probs[:, list(model.classes_).index(1)])
    return np.mean(out, axis=0)
binary_metrics = {}
binary_models = {}
for task, (target, label) in TASKS.items():
    fitted = fit_binary(tr, target, tf, range(5))
    probability = positive_probability(fitted, tf, te)
    actual = te[target].to_numpy(dtype=int)
    predicted = (probability >= 0.5).astype(int)
    rate = float(actual.mean())
    clipped = np.clip(probability, 1e-7, 1-1e-7)
    binary_metrics[task] = {"label": label, "test_rows": int(len(actual)), "positive_rate": rate, "accuracy": float((predicted == actual).mean()), "majority_baseline_accuracy": float(max(rate, 1-rate)), "brier_score": float(np.mean((probability-actual)**2)), "log_loss": float(-np.mean(actual*np.log(clipped)+(1-actual)*np.log(1-clipped))), "positive_recall": float(((predicted == 1) & (actual == 1)).sum()/max(1, (actual == 1).sum()))}
    binary_models[task] = fit_binary(D, target, fit_scaler(D), range(10))

# Dönem projesi teslimi için kullanılan işlenmiş veri setini ve ölçüm özetini sakla.
dataset_export = D.copy()
dataset_export["sonuc_etiketi"] = dataset_export["y"].map({0: "Deplasman", 1: "Beraberlik", 2: "Ev Sahibi"})
dataset_export["veri_bolumu"] = np.where(dataset_export["season"] == NEW, "Test", "Egitim")
dataset_export.to_csv(f"{CIKTI}/analiz_veri_seti.csv", index=False, encoding="utf-8-sig")

metrics_export = {
    "project": "Premier League match outcome prediction with MLP",
    "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "test_season": NEW,
    "total_matches_joined": int(len(M)),
    "feature_rows": int(len(D)),
    "training_rows": int(len(tr)),
    "test_rows": int(len(te)),
    "input_feature_count": int(len(FULL)),
    "additional_prediction_tasks": binary_metrics,
    "architecture": {"hidden_layers": list(HIDDEN), "activation": "relu", "alpha": ALPHA, "max_iter": 600},
    "test_metrics": {
        "accuracy": retro_acc,
        "balanced_accuracy": retro_bal_acc,
        "macro_f1": retro_macro_f1,
        "log_loss": retro_logloss,
        "home_win_baseline_accuracy": base_acc,
        "difference_vs_home_baseline_percentage_points": (retro_acc - base_acc) * 100,
    },
    "class_order": ["Deplasman", "Beraberlik", "Ev Sahibi"],
    "confusion_matrix": retro_cm.tolist(),
    "actual_class_counts": {str(k): int(v) for k, v in te.y.value_counts().sort_index().items()},
    "predicted_class_counts": {str(k): int(v) for k, v in pd.Series(test_pred).value_counts().sort_index().items()},
    "notes": [
        "The test season is not used to fit the historical test models.",
        "The test split is chronological by season, not a random row split.",
        "open-matchday is used only to reconcile recorded prediction outcomes; it is not a model input.",
        "The latest FPL/player performance source can lag behind the secondary match-results source."
    ]
}
with open(f"{CIKTI}/tahmin_metrikleri.json", "w", encoding="utf-8") as fp:
    import json
    json.dump(metrics_export, fp, ensure_ascii=False, indent=2)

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
print(
    f"Geriye dönük test ({NEW}, model sadece önceki sezonlarla eğitildi): "
    f"accuracy={retro_acc:.3f} | balanced_accuracy={retro_bal_acc:.3f} | "
    f"macro_f1={retro_macro_f1:.3f} | log_loss={retro_logloss:.3f} "
    f"(n={retro_n}) | hep ev sahibi={base_acc:.3f}"
)
sf = fit_scaler(D); models = [mlp(s).fit(sf(D), D.y) for s in range(10)]     # final: eldeki tüm veriyle

# ------------------------------ 5) Sıradaki hafta tahminleri ------------------------------
def pplay(r):
    c = r.chance_of_playing_next_round
    return c / 100 if pd.notna(c) else {"a": 1.0, "d": 0.5}.get(r.status, 0.0)
pl["team"] = pl.team.replace(fix_name); pl["p_play"] = pl.apply(pplay, axis=1)
lastp = P[P.season == NEW].sort_values("kickoff").groupby("element").agg(pr_min=("minutes", lambda x: x.tail(5).mean()), pr_pts=("pts", lambda x: x.tail(5).mean()))
snap = pl.merge(lastp, left_on="player_id", right_index=True).dropna(subset=["pr_min"])
def team_now(t):
    # Eğitimdeki müsaitlik tanımıyla aynı ölçek: önceki beş maçtaki dakika ortalaması.
    # Güncel sakatlık/ceza haberleri p_play alanında tutulur ve ayrı tabloda gösterilir.
    c = snap[snap.team == t].sort_values(["pr_min", "pr_pts"], ascending=False).head(11).copy()
    c["expected_play"] = (c.pr_min.clip(lower=0, upper=90) / 90).clip(0, 1)
    w = 1 + c.pr_pts.clip(lower=0)
    return float((w * c.expected_play).sum() / w.sum()), float((1 - c.expected_play).sum()), c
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
        extra = {k: float(positive_probability(binary_models[k], sf, row)[0]) for k in TASKS}
        preds.append(dict(mac=f"{NEW}|{h}|{a}", hafta=gwn, tarih=ko_.strftime("%Y-%m-%d %H:%M"), ev=h, dep=a, p_ev=round(pr[2], 3), p_ber=round(pr[1], 3), p_dep=round(pr[0], 3), p_over25=round(extra["over25"], 3), p_btts=round(extra["btts"], 3), p_home_goal=round(extra["home_goal"], 3), p_away_goal=round(extra["away_goal"], 3),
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

# Oyuncu/FPL akışından bağımsız ikinci sonuç kaynağı:
# Bu kaynak yalnızca önceden üretilmiş tahminleri skorla doğrular; model girdilerini veya eğitim verisini değiştirmez.
RESULTS_URL = "https://raw.githubusercontent.com/oladeeayo/open-matchday/master/data/ENG_1_premier-league/results_2627.csv"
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
    ext["date_dt"] = pd.to_datetime(ext["date"], errors="coerce")
    played_ext = ext.dropna(subset=["ft_home", "ft_away", "date_dt", "home", "away"]).copy()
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
    res.update(external_results)
except Exception as exc:
    print(f"İkincil sonuç kaynağı kullanılamadı; ana veriyle devam ediliyor: {exc}")

for i, r in lg.iterrows():                                   # biten maçların gerçek sonucunu doldur
    if not r.gercek and r.mac in res:
        hg, ag = res[r.mac]
        lg.loc[i, "gercek"] = "Ev Sahibi" if hg > ag else ("Beraberlik" if hg == ag else "Deplasman")
        lg.loc[i, "skor"] = f"{int(hg)}-{int(ag)}"
        if r.mac in external_results:
            external_verified_n += 1
now = pd.Timestamp.now(tz="UTC")
for r in preds:                                             # henüz başlamamış maçlar için tahmini (yeniden) yaz
    if pd.Timestamp(r["tarih"], tz="UTC") > now and not ((lg.mac == r["mac"]) & (lg.gercek != "")).any():
        lg = lg[lg.mac != r["mac"]]; lg = pd.concat([lg, pd.DataFrame([{k: r[k] for k in lg.columns if k in r}])], ignore_index=True)
lg["gercek"] = lg.gercek.fillna(""); lg["skor"] = lg.skor.fillna("")
lg.to_csv(LOG, index=False)
done = lg[lg.gercek != ""].copy()
now = pd.Timestamp.now(tz="UTC")
lg["tarih_dt"] = pd.to_datetime(lg["tarih"], utc=True, errors="coerce")
pending_past = lg[(lg.gercek == "") & lg.tarih_dt.notna() & (lg.tarih_dt < now)].copy()
pending_past_n = len(pending_past)
live_correct = int((done.tahmin == done.gercek).sum()) if len(done) else 0
live_acc, live_n = (float(live_correct / len(done)), len(done)) if len(done) else (None, 0)
live_value = f"%{live_acc*100:.1f}" if live_acc is not None else "—"
live_hint = f"{live_correct}/{live_n} doğrulanmış tahmin" if live_n else "Henüz doğrulanmış sonuç yok"
result_source_href = "https://github.com/oladeeayo/open-matchday"
data_age_days = max(0.0, (now - son_mac).total_seconds() / 86400) if pd.notna(son_mac) else float("inf")
data_stale = data_age_days > 3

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

def bar(r):
    return (
        f'<div class="bar">'
        f'<span class="h" style="width:{r.p_ev*100:.1f}%">{r.p_ev*100:.0f}</span>'
        f'<span class="d" style="width:{r.p_ber*100:.1f}%">{r.p_ber*100:.0f}</span>'
        f'<span class="a" style="width:{r.p_dep*100:.1f}%">{r.p_dep*100:.0f}</span>'
        f'</div>'
    )

tr_rows = "".join(
    f"<tr><td>{E(str(r.tarih))}</td><td class=t>{E(str(r.ev))}</td>"
    f"<td class=t>{E(str(r.dep))}</td><td>{bar(r)}</td><td><b>{E(str(r.tahmin))}</b></td><td>2.5 Üst %{r.p_over25*100:.0f} · KG %{r.p_btts*100:.0f}<br>Ev gol %{r.p_home_goal*100:.0f} · Dep gol %{r.p_away_goal*100:.0f}</td></tr>"
    for r in PR.itertuples()
) or '<tr><td colspan="6" class="empty">Şu anda bu veri akışında listelenecek gelecek maç bulunamadı.</td></tr>'

inj_rows = "".join(
    f"<tr><td class=t>{E(str(r.takim))}</td><td class=t>{E(str(r.oyuncu))}</td>"
    f"<td>{r.oynama_ihtimali*100:.0f}%</td><td>{E(str(r.haber))}</td></tr>"
    for r in INJ.itertuples()
) or '<tr><td colspan="4" class="empty">Güncel kadro verisinde eksik oyuncu bildirimi bulunamadı.</td></tr>'

hist_rows = "".join(
    f"<tr><td>{E(str(r.tarih)[:10])}</td><td class=t>{E(str(r.ev))} – {E(str(r.dep))}</td>"
    f"<td>{E(str(r.tahmin))}</td><td>{E(str(r.gercek))} ({E(str(r.skor))})</td>"
    f'<td><span class="result {"ok" if r.tahmin == r.gercek else "bad"}">'
    f'{"Doğru" if r.tahmin == r.gercek else "Yanlış"}</span></td></tr>'
    for r in done.sort_values("tarih", ascending=False).head(20).itertuples()
) or '<tr><td colspan="5" class="empty">Veri kaynağında henüz doğrulanmış tahmin sonucu yok.</td></tr>'

pending_rows = "".join(
    f"<tr><td>{E(str(r.tarih)[:16])}</td><td class=t>{E(str(r.ev))} – {E(str(r.dep))}</td>"
    f"<td>{E(str(r.tahmin))}</td><td><span class='result wait'>Sonuç bekleniyor</span></td></tr>"
    for r in pending_past.sort_values("tarih", ascending=False).head(12).itertuples()
) or '<tr><td colspan="4" class="empty">Geçmiş tarihli, sonucu bekleyen tahmin bulunmuyor.</td></tr>'

live_txt = (
    f"%{live_acc*100:.1f} ({int((done.tahmin == done.gercek).sum())}/{live_n} maç)"
    if live_n else "Henüz doğrulanmış tahmin sonucu yok"
)
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%d.%m.%Y %H:%M UTC")
source_date = son_mac.strftime("%d.%m.%Y") if pd.notna(son_mac) else "Bilinmiyor"
age_txt = f"{data_age_days:.1f} gün" if np.isfinite(data_age_days) else "Bilinmiyor"
health_html = (
    f'<div class="notice warn"><strong>Model verisi ve skor doğrulaması ayrı akışlardan geliyor</strong>'
    f'<span>Modelin form/oyuncu veri akışında son işlenen maç {source_date} ({age_txt} önce). '
    f'<a href="{result_source_href}" target="_blank" rel="noopener">open-matchday</a> sonuç akışı ise '
    f'{result_source_date} tarihine kadar {external_result_count} tamamlanmış maç sağladı ve '
    f'{external_verified_n} tahmin sonucunu ayrıca doğruladı. {pending_past_n} geçmiş tarihli tahmin hâlâ sonuç bekliyor. '
    f'İkincil skor kaynağı model eğitim girdilerini değiştirmez.</span></div>'
    if data_stale or pending_past_n
    else f'<div class="notice good"><strong>Veri akışı kontrol edildi</strong>'
         f'<span>Model veri son tarihi: {source_date}. Skor doğrulama kaynağı: {result_source_date}.</span></div>'
)

cm_labels = ["Deplasman", "Beraberlik", "Ev sahibi"]
cm_head = "".join(f"<th>{label}</th>" for label in cm_labels)
cm_rows = "".join(
    f"<tr><th>{cm_labels[i]}</th>" + "".join(f"<td>{int(retro_cm[i, j])}</td>" for j in range(3)) + "</tr>"
    for i in range(3)
)

form_b64 = base64.b64encode(open(f"{CIKTI}/grafik_form.png", "rb").read()).decode()

page = f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="theme-color" content="#101827">
<title>Premier Lig Analitik | YSA Maç Tahmini</title>
<style>
:root{{--bg:#0b1220;--panel:#111c2f;--panel2:#17243a;--fg:#edf3fc;--mut:#9aabc2;--line:#263750;--accent:#68d5b2;--home:#35b58b;--draw:#8695ad;--away:#e29b72;--warn:#f0bc68}}
*{{box-sizing:border-box}}
body{{margin:0;background:radial-gradient(ellipse at 15% 0%,#162743 0,transparent 42%),var(--bg);color:var(--fg);font:15px/1.55 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:28px 22px 60px}}
header{{display:flex;justify-content:space-between;align-items:flex-start;gap:20px;margin-bottom:22px}}
.eyebrow{{color:var(--accent);text-transform:uppercase;letter-spacing:.14em;font-size:11px;font-weight:800}}
h1{{font-size:clamp(26px,4vw,40px);line-height:1.12;margin:7px 0 8px;letter-spacing:-.04em}}
.sub{{color:var(--mut);margin:0;font-size:13px}}
.pill{{display:inline-flex;align-items:center;gap:8px;border:1px solid var(--line);background:#101b2d;padding:8px 12px;border-radius:999px;color:var(--mut);font-size:12px;white-space:nowrap}}
.dot{{width:7px;height:7px;border-radius:50%;background:var(--accent);display:inline-block}}
.notice{{padding:14px 16px;border:1px solid var(--line);border-radius:14px;display:flex;gap:14px;flex-direction:column;margin:18px 0 22px;background:var(--panel)}}
.notice strong{{font-size:13px}}.notice span{{font-size:13px;color:var(--mut)}}
.notice.warn{{border-color:#75582d;background:linear-gradient(120deg,#2c2418,#151e2c)}}.notice.warn strong{{color:var(--warn)}}
.notice.good strong{{color:var(--accent)}}
.metrics{{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px;margin-bottom:22px}}
.card,.section{{background:linear-gradient(145deg,var(--panel),#0f192a);border:1px solid var(--line);border-radius:16px}}
.card{{padding:17px 18px;min-height:112px}}
.card .label{{color:var(--mut);font-size:12px}}
.card .value{{font-size:30px;font-weight:800;letter-spacing:-.04em;margin:4px 0}}
.card .hint{{font-size:11px;color:var(--mut)}}
.section{{padding:20px;margin:18px 0}}
.section-head{{display:flex;justify-content:space-between;align-items:flex-start;gap:15px;margin-bottom:14px}}
h2{{font-size:18px;letter-spacing:-.02em;margin:0 0 4px}}
.desc{{font-size:12px;color:var(--mut);margin:0}}
.badge{{font-size:11px;border:1px solid var(--line);border-radius:999px;padding:5px 9px;color:var(--mut);white-space:nowrap}}
.table-wrap{{width:100%;overflow:auto}}
table{{border-collapse:collapse;width:100%;min-width:620px;font-size:13px}}
th,td{{padding:12px 10px;border-bottom:1px solid var(--line);text-align:center;vertical-align:middle}}
th{{color:var(--mut);font-size:11px;text-transform:uppercase;letter-spacing:.06em;font-weight:700}}
td.t{{text-align:left;font-weight:650}}
tr:last-child td,tr:last-child th{{border-bottom:0}}
.bar{{display:flex;min-width:190px;height:24px;overflow:hidden;border-radius:7px;background:#263750;font-size:11px;font-weight:750;color:#09111d;line-height:24px}}
.bar span{{display:block;text-align:center;min-width:0;overflow:hidden;white-space:nowrap}}
.h{{background:var(--home)}}.d{{background:var(--draw);color:#101827}}.a{{background:var(--away)}}
.legend{{display:flex;gap:15px;flex-wrap:wrap;color:var(--mut);font-size:11px;margin-top:10px}}
.legend i{{width:8px;height:8px;border-radius:2px;display:inline-block;margin-right:5px}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
.chart{{width:100%;height:auto;display:block;border-radius:12px;background:#fff;padding:8px}}
.result{{font-size:11px;font-weight:750;border-radius:999px;padding:5px 8px}}
.result.ok{{color:#7ae0b8;background:#123c35}}.result.bad{{color:#f2a18c;background:#48251f}}.result.wait{{color:#f0bc68;background:#3a2c19}}
.empty{{color:var(--mut);padding:20px}}
.search{{background:#0b1526;color:var(--fg);border:1px solid var(--line);border-radius:9px;padding:8px 11px;width:min(250px,100%);outline:none}}
.matrix{{max-width:640px}}.matrix table{{min-width:0}}
.matrix td{{font-weight:800;font-size:16px}}
.method{{color:var(--mut);font-size:13px;max-width:950px}}
footer{{color:#70819a;font-size:11px;padding:12px 2px}}
@media(max-width:800px){{.metrics{{grid-template-columns:repeat(2,minmax(0,1fr))}}.grid2{{grid-template-columns:1fr}}header{{display:block}}header .pill{{margin-top:14px}}}}
@media(max-width:460px){{main{{padding:20px 13px 40px}}.metrics{{gap:8px}}.card{{padding:13px;min-height:100px}}.card .value{{font-size:25px}}.section{{padding:14px}}.section-head{{display:block}}.section-head .badge,.section-head .search{{display:inline-block;margin-top:10px}}}}
</style>
</head>
<body><main>
<header>
 <div><div class="eyebrow">Yapay sinir ağı · Spor analitiği</div>
 <h1>Premier Lig Maç Tahmini</h1>
 <p class="sub">Gelecek fikstür, olasılık dağılımı ve model performansı tek panelde.</p></div>
 <div class="pill"><span class="dot"></span> Son üretim: {stamp}</div>
</header>
{health_html}
<div class="metrics">
 <div class="card"><div class="label">Test doğruluğu</div><div class="value">%{retro_acc*100:.1f}</div><div class="hint">{retro_n} maç · geçmiş sezonlarla eğitim</div></div>
 <div class="card"><div class="label">Dengeli doğruluk</div><div class="value">%{retro_bal_acc*100:.1f}</div><div class="hint">Üç sonuç sınıfının ortalama başarısı</div></div>
 <div class="card"><div class="label">Macro F1</div><div class="value">{retro_macro_f1:.3f}</div><div class="hint">Sınıf bazında precision / recall dengesi</div></div>
 <div class="card"><div class="label">Canlı tahmin doğruluğu</div><div class="value">{live_value}</div><div class="hint">{live_hint}</div></div>
 <div class="card"><div class="label">Ev sahibi baseline</div><div class="value">%{base_acc*100:.1f}</div><div class="hint">Her maça ev sahibi kazanır demek</div></div>
</div>

<section class="section">\n <div class="section-head"><div><h2>Ek tahmin modelleri</h2><p class="desc">Aynı kronolojik test döneminde ölçülen bağımsız ikili MLP modelleri</p></div></div>\n <div class="table-wrap"><table><thead><tr><th>Görev</th><th>Doğruluk</th><th>Çoğunluk baseline</th><th>Brier</th><th>Log-loss</th><th>Pozitif recall</th></tr></thead><tbody>{"".join("<tr><td class=t>"+E(v["label"])+"</td><td>"+format(v["accuracy"]*100,".1f")+"%</td><td>"+format(v["majority_baseline_accuracy"]*100,".1f")+"%</td><td>"+format(v["brier_score"],".3f")+"</td><td>"+format(v["log_loss"],".3f")+"</td><td>"+format(v["positive_recall"]*100,".1f")+"%</td></tr>" for v in binary_metrics.values())}</tbody></table></div>\n</section>\n\n<section class="section">
 <div class="section-head"><div><h2>Yaklaşan maçlar</h2><p class="desc">En yakın oynanmamış maç haftasının tahminleri · saatler UTC</p></div>
 <span class="badge">{len(PR)} maç listeleniyor</span></div>
 <div class="table-wrap"><table><thead><tr><th>Tarih</th><th>Ev sahibi</th><th>Deplasman</th><th>Olasılıklar</th><th>En yüksek olasılık</th><th>Gol tahminleri</th></tr></thead><tbody>{tr_rows}</tbody></table></div>
 <div class="legend"><span><i style="background:var(--home)"></i>Ev sahibi</span><span><i style="background:var(--draw)"></i>Beraberlik</span><span><i style="background:var(--away)"></i>Deplasman</span></div>
</section>

<div class="grid2">
 <section class="section">
  <div class="section-head"><div><h2>Kadro / sakatlık notları</h2><p class="desc">Veri kaynağının bildirdiği oynama ihtimalleri</p></div></div>
  <div class="table-wrap"><table><thead><tr><th>Takım</th><th>Oyuncu</th><th>Oynama ihtimali</th><th>Not</th></tr></thead><tbody>{inj_rows}</tbody></table></div>
 </section>
 <section class="section">
  <div class="section-head"><div><h2>Model hata matrisi</h2><p class="desc">Satır: gerçek sonuç · sütun: model tahmini</p></div></div>
  <div class="matrix table-wrap"><table><thead><tr><th>Gerçek / Tahmin</th>{cm_head}</tr></thead><tbody>{cm_rows}</tbody></table></div>
  <p class="desc" style="margin-top:12px">Log-loss: {retro_logloss:.3f}. Daha düşük değer, olasılık tahminlerinin daha iyi olduğunu gösterir.</p>
 </section>
</div>

<section class="section">
 <div class="section-head"><div><h2>Takım form grafiği</h2><p class="desc">{NEW} sezonunda en çok puan toplayan altı takımın son beş maç formu</p></div></div>
 <img class="chart" alt="Premier Lig takım form grafiği" src="data:image/png;base64,{form_b64}">
</section>

<section class="section">
 <div class="section-head"><div><h2>Tahmin geçmişi</h2><p class="desc">Sonuçları veri kaynağında yayımlanmış tahminler</p></div>
 <input class="search" id="historySearch" type="search" placeholder="Takım veya maç ara..." oninput="filterHistory()"></div>
 <div class="table-wrap"><table id="historyTable"><thead><tr><th>Tarih</th><th>Maç</th><th>Tahmin</th><th>Gerçek sonuç</th><th>Durum</th></tr></thead><tbody>{hist_rows}</tbody></table></div>
</section>

<section class="section">
 <div class="section-head"><div><h2>Sonucu henüz alınamayan tahminler</h2><p class="desc">Başlama zamanı geçmiş, ancak veri kaynağında skor görünmeyen maçlar</p></div><span class="badge">{pending_past_n} kayıt</span></div>
 <div class="table-wrap"><table><thead><tr><th>Tarih</th><th>Maç</th><th>Model tahmini</th><th>Durum</th></tr></thead><tbody>{pending_rows}</tbody></table></div>
</section>

<section class="section">
 <h2>Model ve veri yöntemi</h2>
 <p class="method">Model, 8 nöronlu tek gizli katmanlı bir MLP sınıflandırıcısının 10 farklı başlangıçla eğitilmiş modellerinin olasılık ortalamasını kullanır. Girdiler; takımların son beş maçtaki puan, gol ve beklenen gol performansı, Elo güç farkı, dinlenme süresi ve önceki maçlardaki dakika ortalamasından türetilen kadro devamlılığı göstergeleridir. Güncel sakatlık ve ceza haberleri ayrı tabloda gösterilir; modelin tarihsel müsaitlik değişkeniyle aynı ölçekte olmadığı için doğrudan modele verilmez.</p>
 <p class="method">Test, {NEW} sezonundaki {retro_n} maç üzerinde; eğitim ise yalnızca önceki sezonlarda yapılmıştır. Bu tek dönem testi gelecekte aynı başarının garanti olduğu anlamına gelmez. Özellikle beraberlik sınıfında hatalar oluşabilir. Oyuncu ve model girdileri için vaastav/Fantasy-Premier-League ile oladeeayo/pl-catalogue; tamamlanmış maçların tahmin günlüğünü doğrulamak için ayrıca open-matchday sonuç CSV'si kullanılır. İkincil sonuç akışı geçmiş skor etiketlerini kontrol eder, modelin tarihsel özelliklerini veya eğitim setini değiştirmez. Uygulama eğitim ve karar desteği amaçlıdır; bahis önerisi değildir.</p>
</section>
<footer>Model özellik akışındaki son işlenen maç: {source_date} · Skor doğrulama akışındaki son maç: {result_source_date} · Model güncelleme zamanı: {stamp} · Olasılıklar kesin sonuç vaadi değildir.</footer>
</main>
<script>
function filterHistory() {{
 const q = document.getElementById("historySearch").value.toLocaleLowerCase("tr-TR");
 document.querySelectorAll("#historyTable tbody tr").forEach(row => {{
   row.style.display = row.innerText.toLocaleLowerCase("tr-TR").includes(q) ? "" : "none";
 }});
}}
</script>
</body></html>"""
open(f"{CIKTI}/index.html", "w", encoding="utf-8").write(page)
print("Dashboard V3 generated.")