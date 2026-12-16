"""
input_modeling.py
=================
Complete input modeling of the two arrival streams used to train and test the GP and PPO:

    NE   non-elective requests   (sheet Arrivals, Elective? = 0)
    ER   elective requests       (sheet Arrivals, Elective? = 1)

Press Run in VS Code (or: python input_modeling.py). Missing libraries are installed
automatically. Run clean_data.py first if you want the cleaned files to be used
(the result is the same: cleaning does not change the columns used here).

The four steps of input modeling (Law, Simulation Modeling and Analysis, ch. 6;
Banks et al., Discrete-Event System Simulation, ch. Input Modeling):

    Step 1  Look at the data             tables 1A-1C + charts, pages "Step 1"
    Step 2  Propose distributions        table 2A (proposal + reason) + parameter tables 2B-2H
    Step 3  Goodness of fit, independence tables 3A-3F
    Step 4  Monte Carlo reproduces data  tables 4A-4B + charts, pages "Step 4"

Every decision is listed in sheet 01_Decisions with the test that supports it.

Input : data/cleaned/InstanceX_clean.xlsx (or data/InstanceX.xlsx), X = 0..5; data/Data.xlsx
Output: results/input_modeling/
        input_modeling_report.xlsx   all tables (00_Read_Me explains every sheet)
        charts.pdf, png/             all charts, in the order of the steps
        simulation_params.json       every parameter of the generator
        mc_sample_weeks.csv          10 simulated weeks (NE + ER together), same columns as Arrivals

Use the generator in other code:
        from input_modeling import load_simulation_params, generate_scenario
        params = load_simulation_params()                 # reads simulation_params.json
        weeks = generate_scenario(params, n_weeks=10, seed=1000)
"""
from __future__ import annotations

# =========================================================================== #
# 0. Libraries
# =========================================================================== #
import importlib.util
import subprocess
import sys

REQUIRED = ["numpy", "pandas", "scipy", "matplotlib", "openpyxl"]


def ensure_packages(packages=REQUIRED):
    missing = [p for p in packages if importlib.util.find_spec(p) is None]
    if not missing:
        return
    print("Installing:", ", ".join(missing))
    cmd = [sys.executable, "-m", "pip", "install", *missing]
    if subprocess.call(cmd) != 0:
        subprocess.check_call(cmd[:4] + ["--user"] + cmd[4:])


ensure_packages()

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats, optimize
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

warnings.filterwarnings("ignore", category=RuntimeWarning)

# =========================================================================== #
# 1. Settings (change here)
# =========================================================================== #
BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
OUT_DIR = BASE / "results" / "input_modeling"
DATA_FILE = DATA_DIR / "Data.xlsx"
PARAMS_FILE = OUT_DIR / "simulation_params.json"

INSTANCES = [0, 1, 2, 3, 4, 5]     # instances used to check (NE) and to estimate (ER)
ALPHA = 0.05                       # significance level of every test
MIN_N_KS = 8                       # KS test of log(duration) only for specialties with n >= 8
AD_BOOTSTRAP = 499                 # bootstrap samples of the Anderson-Darling test
# Step 4 - how many simulated instances (Law 2015, sec. 9.4.1; Banks et al. 2010, sec. 11.4)
WEEKS_PER_INSTANCE = 10            # one replication = one instance of 10 weeks (= baseline horizon)
PILOT_INSTANCES = 20               # pilot replications used to estimate the variability
CONFIDENCE = 0.95                  # joint confidence of all target metrics (Bonferroni)
REL_PRECISION = 0.02               # half-width of the CI / mean, for counts and durations
REL_PRECISION_BY_METRIC = {        # looser target for sub-components with very high variability (CV ~ 0.4)
    "ER3 Monday cases": 0.05, "ER3 Monday cases, week 1": 0.05}
ABS_PRECISION = {"ER3 share of weeks with Monday = 0": 0.02, "ER cancel share": 0.002}
MAX_INSTANCES = 5000               # safety cap of the sequential procedure
MC_SEED = 1000                     # seed of Step 4 (train/validation/test must use other seeds)
EXPORT_WEEKS = 10                  # simulated weeks written to mc_sample_weeks.csv

N_SPEC = 27
HOURS_WEEK = 168
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SETUP, CLEAN, NOTICE, CANCEL = "SetUp (hours)", "CleanUp (hours)", "NoticeRequired (hours)", "Will Cancel?"
COLUMN_MAP = {"Duration (expected)": "Duration (Expected)", "NoticeRequired": NOTICE,
              "CleanUp": CLEAN, "SetUp": SETUP}
OUT_COLUMNS = ["ArrivalTime", "Category", "DaysWaiting", "SpecialtyNum", "SurgeonNum", "Mu", "Sigma",
               "Duration (Expected)", "Duration (Actual)", CANCEL, "Elective?", NOTICE, CLEAN, SETUP]
GRID = np.round(np.arange(0, 0.2501, 0.01), 2)          # values of SetUp / CleanUp
GRID_W = np.r_[0.5, np.ones(24), 0.5] / 25.0            # rounded U(0, 0.25): end values half weight


# =========================================================================== #
# 2. Data
# =========================================================================== #
def load_reference() -> pd.DataFrame:
    """Data.xlsx: weekly rates and lognormal parameters per specialty."""
    wl = pd.read_excel(DATA_FILE, sheet_name="Waiting List", header=1).iloc[:N_SPEC]
    wl.columns = ["s", "initial", "NE_per_week", "E_per_week"]
    dp = pd.read_excel(DATA_FILE, sheet_name="Duration Parameters", header=1).iloc[:N_SPEC]
    dp.columns = ["s", "mu_E", "sigma_E", "mu_NE", "sigma_NE"]
    ref = wl.merge(dp, on="s")
    ref["s"] = ref["s"].astype(int)
    return ref.set_index("s")


def load_arrivals() -> pd.DataFrame:
    frames = []
    for i in INSTANCES:
        clean, raw = DATA_DIR / "cleaned" / f"Instance{i}_clean.xlsx", DATA_DIR / f"Instance{i}.xlsx"
        path = clean if clean.exists() else raw
        if not path.exists():
            print(f"Not found, skipped: {raw}")
            continue
        a = pd.read_excel(path, sheet_name="Arrivals").rename(columns=COLUMN_MAP)
        a["Instance"] = i
        a["Stream"] = np.where(a["Elective?"] == 1, "ER", "NE")
        frames.append(a)
        print(f"Instance{i}: {(a['Stream'] == 'NE').sum()} NE, {(a['Stream'] == 'ER').sum()} ER  ({path.name})")
    df = pd.concat(frames, ignore_index=True)
    df["SpecialtyNum"] = df["SpecialtyNum"].astype(int)
    df["Key"] = np.where(df["Stream"] == "NE", 0, df["Category"].fillna(0)).astype(int)   # 0 = NE, 1-3 = ER category
    return df


def add_windows(df: pd.DataFrame) -> pd.DataFrame:
    """The files stop after 500 rows per stream (NE) or per category (ER). Only the whole days
    before the last arrival of each stream are complete: In_Window = 1."""
    df = df.copy()
    last = df.groupby(["Instance", "Key"])["ArrivalTime"].transform("max")
    df["WindowDays"] = np.floor(last / 24).astype(int)
    df["In_Window"] = (df["ArrivalTime"] < 24 * df["WindowDays"]).astype(int)
    df["Day"] = (df["ArrivalTime"] // 24).astype(int)
    df["Weekday"] = df["Day"] % 7
    df["HourOffset"] = (df["ArrivalTime"] % 24).astype(int)          # hours after 08:00
    return df


def daily_counts(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (instance, key, day) inside the window, including days with zero arrivals."""
    rows = []
    for (i, k), g in df[df["In_Window"] == 1].groupby(["Instance", "Key"]):
        D = int(g["WindowDays"].iloc[0])
        cnt = np.bincount(g["Day"], minlength=D)[:D]
        for d in range(D):
            rows.append({"Instance": i, "Key": k, "Day": d, "Weekday": d % 7, "Week": d // 7,
                         "Count": int(cnt[d]), "FullWeek": d // 7 < D // 7})
    return pd.DataFrame(rows)


def weekly_counts(daily: pd.DataFrame) -> pd.DataFrame:
    f = daily[daily["FullWeek"]]
    wk = f.pivot_table(index=["Instance", "Key", "Week"], columns="Weekday", values="Count").reset_index()
    wk["Monday"] = wk[0]
    wk["Rest"] = wk[[1, 2, 3, 4, 5, 6]].sum(axis=1)
    wk["Total"] = wk["Monday"] + wk["Rest"]
    return wk


# =========================================================================== #
# 3. Statistical helpers
# =========================================================================== #
def holm(p):
    p = np.asarray(pd.Series(p).fillna(1.0), float)
    order = np.argsort(p)
    adj, run = np.empty_like(p), 0.0
    for r, k in enumerate(order):
        run = max(run, (len(p) - r) * p[k])
        adj[k] = min(1.0, run)
    return adj


def decide(p):
    return "" if pd.isna(p) else ("reject H0" if p < ALPHA else "not rejected")


def poisson_two_sided(n, mu):
    """Exact Poisson test: p = min(1, 2 x smaller tail)."""
    return float(min(1.0, 2 * min(stats.poisson.cdf(n, mu), stats.poisson.sf(n - 1, mu))))


def dispersion_test(x):
    """Index of dispersion D = (n-1) s^2 / mean ~ chi2(n-1) under Poisson; two-tailed."""
    x = np.asarray(x, float)
    m, n = x.mean(), len(x)
    D = (n - 1) * x.var(ddof=1) / m
    return x.var(ddof=1) / m, float(min(1.0, 2 * min(stats.chi2.cdf(D, n - 1), stats.chi2.sf(D, n - 1))))


def runs_test(x):
    """Wald-Wolfowitz runs test above / below the median (two-tailed)."""
    x = np.asarray(x)
    s = x[x != np.median(x)] > np.median(x)
    n1, n2 = s.sum(), (~s).sum()
    r = 1 + (s[1:] != s[:-1]).sum()
    mu = 2 * n1 * n2 / (n1 + n2) + 1
    var = 2 * n1 * n2 * (2 * n1 * n2 - n1 - n2) / ((n1 + n2) ** 2 * (n1 + n2 - 1))
    z = (r - mu) / np.sqrt(var)
    return float(z), float(2 * stats.norm.sf(abs(z)))


def lag1(x):
    r, p = stats.pearsonr(x[:-1], x[1:])
    return float(r), float(p)


def grid_counts(v):
    v = np.asarray(v, float)
    return np.array([np.isclose(v, g).sum() for g in GRID])


def setup_gof(v):
    """Chi-square goodness of fit of SetUp/CleanUp vs U(0, 0.25) rounded to 0.01 h (26 cells)."""
    o = grid_counts(v)
    off = int(len(v) - o.sum())
    chi, p = stats.chisquare(o, GRID_W * o.sum())
    return chi, p, off


def chi2_table(t):
    """Chi-square test of independence/homogeneity; rare columns merged into 'other' (expected < 5)."""
    t = pd.DataFrame(t).copy()
    t = t.loc[t.sum(axis=1) > 0, t.sum(axis=0) > 0]
    small = (t.sum(axis=0) * t.sum(axis=1).min() / t.values.sum()) < 5
    if small.any() and (~small).sum() >= 2:
        t["other"] = t.loc[:, small].sum(axis=1)
        t = t.loc[:, list(~small) + [True]]
    if t.shape[0] < 2 or t.shape[1] < 2:
        return np.nan, np.nan
    chi, p, _, _ = stats.chi2_contingency(t.values)
    return chi, p


def fit_count(x) -> dict:
    """Poisson vs negative binomial (AIC, NegBin k by MLE). The generator uses the moment
    estimate k = m^2 / (v - m), so the simulated variance equals the observed one."""
    x = np.asarray(x, int)
    m = float(x.mean())
    v = float(x.var(ddof=1)) if len(x) > 1 else m
    out = {"n_days": len(x), "mean": m, "var": v, "var_mean": v / m if m > 0 else np.nan}
    if m <= 0:
        out.update(dist="zero", k=None, k_mle=None, aic_pois=None, aic_nb=None)
        return out
    ll_p = stats.poisson.logpmf(x, m).sum()
    res = optimize.minimize_scalar(lambda lk: -stats.nbinom.logpmf(x, np.exp(lk), np.exp(lk) / (np.exp(lk) + m)).sum(),
                                   bounds=(-6, 8), method="bounded")
    aic_p, aic_nb = 2 - 2 * ll_p, 4 + 2 * res.fun
    k_mom = m * m / (v - m) if v > m else None
    dist = "negbin" if (aic_nb + 2 < aic_p and k_mom) else "poisson"
    out.update(dist=dist, k=k_mom if dist == "negbin" else None, k_mle=float(np.exp(res.x)),
               aic_pois=float(aic_p), aic_nb=float(aic_nb))
    return out


# =========================================================================== #
# 4. STEP 1 - look at the data
# =========================================================================== #
def step1(df, daily):
    w = df.groupby(["Instance", "Key"]).agg(Rows=("ArrivalTime", "size"), Last_arrival_h=("ArrivalTime", "max"),
                                            Complete_days=("WindowDays", "first"), Rows_in_window=("In_Window", "sum")).reset_index()
    w["Stream"] = np.where(w["Key"] == 0, "NE", "ER cat " + w["Key"].astype(str))
    t1a = w[["Instance", "Stream", "Rows", "Last_arrival_h", "Complete_days", "Rows_in_window"]]

    rows = []
    for (k), d in daily.groupby("Key"):
        x = d["Count"]
        wd = d.groupby("Weekday")["Count"].mean()
        rows.append({"Stream": "NE" if k == 0 else f"ER cat {k}", "Days": len(x), "Mean/day": x.mean(),
                     "Var/mean": x.var(ddof=1) / x.mean(), "Min": x.min(), "Max": x.max(),
                     **{f"Mean {DAYS[j]}": wd.get(j, np.nan) for j in range(7)}})
    t1b = pd.DataFrame(rows)

    rows = []
    dw = df[df["In_Window"] == 1]
    for (st, k), g in dw.groupby(["Stream", "Key"]):
        name = "NE" if k == 0 else f"ER cat {k}"
        for col in ["Duration (Actual)", SETUP, CLEAN, NOTICE, CANCEL]:
            v = pd.to_numeric(g[col], errors="coerce")
            if v.notna().sum() == 0:
                continue
            rows.append({"Stream": name, "Variable": col, "Count": int(v.notna().sum()), "Card.": v.nunique(),
                         "Min": v.min(), "1st Qrt.": v.quantile(.25), "Mean": v.mean(), "Median": v.median(),
                         "3rd Qrt.": v.quantile(.75), "Max": v.max(), "Std. Dev.": v.std()})
    t1c = pd.DataFrame(rows)
    return t1a, t1b, t1c


# =========================================================================== #
# 5. STEP 2 + 3 for NE: the model is the claim of the key reference (Data.xlsx)
# =========================================================================== #
def ne_params(ref) -> dict:
    spec = {}
    for s, r in ref.iterrows():
        if r["NE_per_week"] > 0:
            spec[str(int(s))] = {"rate_per_week": float(r["NE_per_week"]), "lam": float(r["NE_per_week"]) / HOURS_WEEK,
                                 "mu": float(r["mu_NE"]), "sigma": float(r["sigma_NE"]),
                                 "expected": float(np.exp(r["mu_NE"] + r["sigma_NE"] ** 2 / 2))}
    return {"spec": spec, "lam_total": sum(v["lam"] for v in spec.values())}


def ne_fit_tests(df, daily, P):
    """Step 3 for NE, per instance: does each instance follow the claimed model?"""
    rows, spec_rows = [], []
    lam_tot = P["lam_total"]
    for i, g in df[(df["Stream"] == "NE") & (df["In_Window"] == 1)].groupby("Instance"):
        D = int(g["WindowDays"].iloc[0])
        t = np.sort(g["ArrivalTime"].to_numpy())
        gaps = np.diff(t)
        cnt = daily[(daily["Instance"] == i) & (daily["Key"] == 0)]["Count"].to_numpy()
        add = lambda prop, test, h0, stat, p, note="": rows.append(
            {"Instance": i, "Property": prop, "Test": test, "H0": h0, "Statistic": stat, "p-value": p, "Note": note})
        add("Total count", "Exact Poisson, two-tailed", f"N ~ Poisson({lam_tot:.4f} x {24 * D} h)", len(t),
            poisson_two_sided(len(t), lam_tot * 24 * D), f"expected {lam_tot * 24 * D:.1f}")
        vm, p = dispersion_test(cnt)
        add("Daily counts: variance = mean", "Index of dispersion", "Var/mean = 1", vm, p)
        add("Gaps ~ Exp(claimed rate)", "Kolmogorov-Smirnov", f"gaps ~ Exp({lam_tot:.4f})",
            *stats.kstest(gaps, stats.expon(scale=1 / lam_tot).cdf)[:2])
        ad = stats.goodness_of_fit(stats.expon, gaps, known_params={"loc": 0}, statistic="ad",
                                   n_mc_samples=AD_BOOTSTRAP, random_state=0)
        add("Gaps exponential (rate from data)", "Anderson-Darling, parametric bootstrap", "gaps ~ Exp", ad.statistic, ad.pvalue)
        add("Gaps independent (order)", "Wald-Wolfowitz runs", "random order", *runs_test(gaps))
        add("Gaps independent (lag 1)", "Lag-1 correlation", "rho_1 = 0", *lag1(gaps))
        chi, p = stats.chisquare(np.bincount(g["HourOffset"], minlength=24))
        add("Constant rate over the day", "Chi-square GOF, 24 hourly cells", "equal counts per hour", chi, p)
        st, p = stats.kruskal(*[cnt[np.arange(D) % 7 == j] for j in range(7)])
        add("Constant rate over the week", "Kruskal-Wallis, daily counts by weekday", "same distribution every weekday", st, p)
        # per specialty: counts and log(duration)
        for s, sp in P["spec"].items():
            gs = g[g["SpecialtyNum"] == int(s)]
            p_cnt = poisson_two_sided(len(gs), sp["lam"] * 24 * D)
            p_ks = (stats.kstest(np.log(gs["Duration (Actual)"]), stats.norm(sp["mu"], sp["sigma"]).cdf).pvalue
                    if len(gs) >= MIN_N_KS else np.nan)
            mu_ok = bool(gs.empty or (np.isclose(gs["Mu"], sp["mu"], atol=5e-3).all() and np.isclose(gs["Sigma"], sp["sigma"], atol=5e-3).all()))
            spec_rows.append({"Instance": i, "Specialty": int(s), "Observed": len(gs), "Expected": sp["lam"] * 24 * D,
                              "Count p (exact Poisson)": p_cnt, "n for KS": len(gs),
                              "KS p log(duration) vs N(mu, sigma)": p_ks, "Mu/Sigma = Data.xlsx": mu_ok})
    t = pd.DataFrame(rows)
    t["Decision"] = t["p-value"].map(decide)
    sp = pd.DataFrame(spec_rows)
    sp["Count decision"] = sp["Count p (exact Poisson)"].map(decide)
    sp["KS decision"] = sp["KS p log(duration) vs N(mu, sigma)"].map(decide)
    summ = sp.groupby("Instance").agg(
        Specialty_count_tests=("Count p (exact Poisson)", "size"),
        Rejected_count=("Count decision", lambda s: (s == "reject H0").sum()),
        KS_tests=("KS p log(duration) vs N(mu, sigma)", lambda s: s.notna().sum()),
        Rejected_KS=("KS decision", lambda s: (s == "reject H0").sum()),
        MuSigma_all_match=("Mu/Sigma = Data.xlsx", "all")).reset_index()
    summ["Expected rejections by chance (count)"] = summ["Specialty_count_tests"] * ALPHA
    summ["Expected rejections by chance (KS)"] = summ["KS_tests"] * ALPHA
    summ["Holm: any count rejected"] = [bool((holm(x["Count p (exact Poisson)"]) < ALPHA).any()) for _, x in sp.groupby("Instance")]
    summ["Holm: any KS rejected"] = [bool((holm(x["KS p log(duration) vs N(mu, sigma)"].dropna()) < ALPHA).any())
                                    for _, x in sp.groupby("Instance")]
    return t, sp, summ


# =========================================================================== #
# 6. STEP 2 + 3 for ER: estimated from the pooled instances
# =========================================================================== #
def er_claim_test(df, daily, ref):
    """Is the claim of Data.xlsx valid for ER? (if yes, the claim would be used as for NE)"""
    claim_day = ref["E_per_week"].sum() / 7
    rows = []
    d = daily[daily["Key"] > 0]
    for i, x in d.groupby("Instance"):
        D = int(x.groupby("Key")["Day"].max().min()) + 1          # days complete for all categories
        n = int(x[x["Day"] < D]["Count"].sum())
        rows.append({"Instance": i, "Days (all categories complete)": D, "Observed cases": n,
                     "Claimed cases (Data.xlsx)": claim_day * D, "Observed/claimed": n / (claim_day * D),
                     "Exact Poisson p": poisson_two_sided(n, claim_day * D)})
    t = pd.DataFrame(rows)
    t["Decision"] = t["Exact Poisson p"].map(decide)
    return t


def er_homogeneity(df, daily):
    """Do the instances come from one population (may they be pooled)?"""
    rows = []
    er = df[(df["Stream"] == "ER") & (df["In_Window"] == 1)]
    for k in sorted(er["Key"].unique()):
        d, g = daily[daily["Key"] == k], er[er["Key"] == k]
        tests = [("Cases per day", "Kruskal-Wallis", *stats.kruskal(*[x["Count"] for _, x in d.groupby("Instance")]))]
        tests.append(("Weekday profile", "Chi-square homogeneity",
                      *chi2_table(pd.crosstab(d["Instance"], d["Weekday"], values=d["Count"], aggfunc="sum").fillna(0))))
        tests.append(("Specialty mix", "Chi-square homogeneity", *chi2_table(pd.crosstab(g["Instance"], g["SpecialtyNum"]))))
        tests.append(("Hour of arrival (4-h bins)", "Chi-square homogeneity",
                      *chi2_table(pd.crosstab(g["Instance"], g["HourOffset"] // 4))))
        tests.append(("Cancellation", "Chi-square homogeneity", *chi2_table(pd.crosstab(g["Instance"], g[CANCEL]))))
        tests.append(("NoticeRequired", "Kruskal-Wallis", *stats.kruskal(*[x[NOTICE] for _, x in g.groupby("Instance")])))
        for f, t, st, p in tests:
            rows.append({"ER category": k, "Feature": f, "Test": t, "H0": "same distribution in all instances",
                         "Statistic": st, "p-value": p})
    t = pd.DataFrame(rows)
    t["p Holm (per category)"] = t.groupby("ER category")["p-value"].transform(holm)
    t["Decision (Holm)"] = t["p Holm (per category)"].map(decide)
    return t


def er_model_selection(df, daily, weekly):
    """Choose the daily count model and the hour profile of each ER category."""
    rows, models = [], {}
    er = df[(df["Stream"] == "ER") & (df["In_Window"] == 1)]
    for k in sorted(er["Key"].unique()):
        d, w, g = daily[daily["Key"] == k], weekly[weekly["Key"] == k], er[er["Key"] == k]
        st_wd, p_wd = stats.kruskal(*[x["Count"] for _, x in d.groupby("Weekday")])
        rho, p_wk = stats.spearmanr(w["Monday"], w["Rest"])
        p_mon0 = float((w["Monday"] == 0).mean())
        first, other = w[w["Week"] == 0], w[w["Week"] > 0]
        p_act = float((other["Monday"] > 0).mean())
        k1 = int((first["Monday"] > 0).sum())
        p_first = stats.binomtest(k1, len(first), p_act).pvalue if 0 < p_act < 1 else np.nan
        if p_wk < ALPHA and p_mon0 > 0.1:
            kind = "week type"
        elif p_wd < ALPHA:
            kind = "weekday"
        else:
            kind = "homogeneous"
        m = {"kind": kind}
        if kind == "homogeneous":
            m["count"] = fit_count(d["Count"])
        elif kind == "weekday":
            m["count"] = {str(j): fit_count(d.loc[d["Weekday"] == j, "Count"]) for j in range(7)}
        else:
            act = set(map(tuple, w.loc[w["Monday"] > 0, ["Instance", "Week"]].to_numpy()))
            dd = d[d["FullWeek"]].copy()
            dd["Type"] = ["active" if (i, wk) in act else "quiet" for i, wk in zip(dd["Instance"], dd["Week"])]
            m["p_active"] = p_act
            m["p_active_week1"] = float((first["Monday"] > 0).mean())
            m["count"] = {t: {str(j): fit_count(dd.loc[(dd["Type"] == t) & (dd["Weekday"] == j), "Count"])
                              for j in range(7)} for t in ("active", "quiet")}
        groups = {"all": g} if kind == "homogeneous" else {"Monday": g[g["Weekday"] == 0], "Tue-Sun": g[g["Weekday"] > 0]}
        m["hour"] = {}
        hour_res = []
        for name, gg in groups.items():
            c = np.bincount(gg["HourOffset"], minlength=24)
            _, p = stats.chisquare(c)
            m["hour"][name] = (np.full(24, 1 / 24) if p >= ALPHA else c / c.sum()).tolist()
            hour_res.append((name, p, "uniform" if p >= ALPHA else "empirical 24 bins"))
        models[str(k)] = m

        def add(prop, test, h0, stat, p, note=""):
            rows.append({"ER category": k, "Property": prop, "Test": test, "H0": h0, "Statistic": stat,
                         "p-value": p, "Decision": decide(p), "Note": note})
        add("Weekday effect", "Kruskal-Wallis, daily counts by weekday", "same distribution every weekday", st_wd, p_wd)
        add("Week effect", "Spearman: Monday vs Tue-Sun of the same week", "rho = 0", rho, p_wk, f"P(Monday = 0) = {p_mon0:.2f}")
        add("First week differs", "Binomial: active Mondays in week 1", "same P(active) as other weeks", k1, p_first,
            f"week 1: {k1}/{len(first)} active; other weeks {p_act:.2f}")
        if kind == "homogeneous":
            vm, p = dispersion_test(d["Count"])
            c = m["count"]
            add("Poisson (variance = mean)", "Index of dispersion", "Var/mean = 1", vm, p,
                f"AIC Poisson {c['aic_pois']:.1f} vs NegBin {c['aic_nb']:.1f} -> {c['dist']}")
            gaps = np.concatenate([np.diff(np.sort(x["ArrivalTime"].to_numpy())) for _, x in g.groupby("Instance")])
            lam = len(g) / (24 * d.groupby("Instance")["Day"].count().sum())
            add("Gaps ~ Exp", "Kolmogorov-Smirnov", f"gaps ~ Exp({lam:.4f})",
                *stats.kstest(gaps, stats.expon(scale=1 / lam).cdf)[:2])
            add("Gaps independent", "Wald-Wolfowitz runs", "random order", *runs_test(gaps))
        for name, p, choice in hour_res:
            add(f"Constant rate over the day ({name})", "Chi-square GOF, 24 cells", "equal counts per hour", np.nan, p,
                f"profile used: {choice}")
        add("Chosen count model", "-", "-", np.nan, np.nan, kind)
    return pd.DataFrame(rows), models


def count_param_table(models):
    rows = []
    for k, m in models.items():
        if m["kind"] == "homogeneous":
            items = [("all", "every day", m["count"])]
        elif m["kind"] == "weekday":
            items = [("all", DAYS[int(j)], c) for j, c in m["count"].items()]
        else:
            items = [(t, DAYS[int(j)], c) for t in ("active", "quiet") for j, c in m["count"][t].items()]
        for typ, day, c in items:
            rows.append({"ER category": int(k), "Model": m["kind"], "Week type": typ, "Day": day,
                         "Days observed": c["n_days"], "Mean/day": c["mean"], "Var/mean": c["var_mean"],
                         "Distribution": c["dist"], "NegBin k (moments, used)": c["k"],
                         "NegBin k (MLE)": c["k_mle"] if c["dist"] == "negbin" else None,
                         "AIC Poisson": c["aic_pois"], "AIC NegBin": c["aic_nb"]})
        if m["kind"] == "week type":
            rows.append({"ER category": int(k), "Model": m["kind"], "Week type": "P(active week)", "Day": "weeks 2+",
                         "Mean/day": m["p_active"]})
            rows.append({"ER category": int(k), "Model": m["kind"], "Week type": "P(active week)", "Day": "week 1",
                         "Mean/day": m["p_active_week1"]})
    return pd.DataFrame(rows)


# =========================================================================== #
# 7. STEP 3 - attributes: SetUp, CleanUp, NoticeRequired, Will Cancel?, durations
# =========================================================================== #
def attribute_fit(df, ref):
    """Goodness of fit of the attribute distributions, per instance and pooled."""
    rows = []
    for st in ["NE", "ER"]:
        g = df[df["Stream"] == st]
        for col in [SETUP, CLEAN]:
            for i, x in list(g.groupby("Instance")) + [("pooled", g)]:
                chi, p, off = setup_gof(x[col].dropna())
                rows.append({"Variable": col, "Stream": st, "Instance": i, "Proposed": "U(0, 0.25) rounded to 0.01 h",
                             "Test": "Chi-square GOF, 26 cells", "n": len(x), "Values off the 0.01 grid": off,
                             "Statistic": chi, "p-value": p})
    er = df[df["Stream"] == "ER"]
    vals = sorted(er[NOTICE].astype(int).unique())
    for i, x in list(er.groupby("Instance")) + [("pooled", er)]:
        c = np.bincount(x[NOTICE].astype(int), minlength=max(vals) + 1)[vals]
        chi, p = stats.chisquare(c)
        rows.append({"Variable": NOTICE, "Stream": "ER", "Instance": i,
                     "Proposed": f"discrete uniform {vals[0]}..{vals[-1]} h ({len(vals)} values)",
                     "Test": "Chi-square GOF", "n": len(x), "Statistic": chi, "p-value": p})
    t = pd.DataFrame(rows)
    t["Decision"] = t["p-value"].map(decide)
    t["p Holm (per variable and stream)"] = t.groupby(["Variable", "Stream"])["p-value"].transform(holm)
    t["Decision (Holm)"] = t["p Holm (per variable and stream)"].map(decide)

    # durations of ER per specialty (NE durations are in 3A)
    drows = []
    for s, x in er.groupby("SpecialtyNum"):
        rm, rs = ref.loc[s, "mu_E"], ref.loc[s, "sigma_E"]
        drows.append({"Specialty": s, "n": len(x), "Mu (data)": x["Mu"].iloc[0], "Sigma (data)": x["Sigma"].iloc[0],
                      "Mu (Data.xlsx)": rm, "Sigma (Data.xlsx)": rs,
                      "Parameters match": bool(np.isclose(x["Mu"].iloc[0], rm, atol=5e-3) and np.isclose(x["Sigma"].iloc[0], rs, atol=5e-3)),
                      "KS p log(duration) vs N(mu, sigma)": stats.kstest(np.log(x["Duration (Actual)"]), stats.norm(rm, rs).cdf).pvalue})
    d = pd.DataFrame(drows)
    d["Decision"] = d["KS p log(duration) vs N(mu, sigma)"].map(decide)
    d["p Holm"] = holm(d["KS p log(duration) vs N(mu, sigma)"])
    d["Decision (Holm)"] = d["p Holm"].map(decide)

    # cancellation: Bernoulli; what must be tested is the probability
    crow = []
    for k, x in er.groupby("Key"):
        crow.append({"ER category": k, "n": len(x), "Cancelled": int(x[CANCEL].sum()), "P(Will Cancel? = 1)": x[CANCEL].mean()})
    c = pd.DataFrame(crow)
    chi, p = chi2_table(pd.crosstab(er["Key"], er[CANCEL]))
    c["Test: same probability in all categories (chi-square) p"] = p
    c["Used in generator"] = "per category" if p < ALPHA else "one common probability"
    return t, d, c


def independence_tests(df):
    """Independence between attributes (a generator that draws them separately needs this)."""
    rows = []

    def add(st, a, b, test, stat, p):
        rows.append({"Stream": st, "Variable": a, "Independent of": b, "Test": test, "Statistic": stat, "p-value": p})

    for st in ["NE", "ER"]:
        g = df[df["Stream"] == st]
        for col in [SETUP, CLEAN]:
            add(st, col, "specialty", "Chi-square (5 bins x specialty)", *chi2_table(pd.crosstab(g["SpecialtyNum"], g[col] * 100 // 5)))
            add(st, col, "actual duration", "Spearman", *stats.spearmanr(g[col], g["Duration (Actual)"]))
            if st == "ER":
                add(st, col, "category", "Chi-square (5 bins x category)", *chi2_table(pd.crosstab(g["Key"], g[col] * 100 // 5)))
        add(st, SETUP, "CleanUp", "Spearman", *stats.spearmanr(g[SETUP], g[CLEAN]))
        add(st, "Specialty", "hour of arrival", "Chi-square (specialty x 4-h bin)",
            *chi2_table(pd.crosstab(g["SpecialtyNum"], g["HourOffset"] // 4)))
        add(st, "Specialty", "consecutive arrival (lag 1)", "Chi-square (specialty_t x specialty_t+1)",
            *chi2_table(pd.crosstab(g["SpecialtyNum"].values[:-1], g["SpecialtyNum"].values[1:])))
    er = df[df["Stream"] == "ER"]
    add("ER", NOTICE, "category", "Chi-square", *chi2_table(pd.crosstab(er["Key"], er[NOTICE])))
    add("ER", NOTICE, "specialty", "Chi-square (4-h bins)", *chi2_table(pd.crosstab(er["SpecialtyNum"], er[NOTICE] // 4)))
    for k, x in er.groupby("Key"):
        y = x[CANCEL].to_numpy()
        add("ER", f"{CANCEL} (cat {k})", "specialty", "Chi-square", *chi2_table(pd.crosstab(x["SpecialtyNum"], y)))
        add("ER", f"{CANCEL} (cat {k})", "weekday", "Chi-square", *chi2_table(pd.crosstab(x["Weekday"], y)))
        add("ER", f"{CANCEL} (cat {k})", "NoticeRequired", "Mann-Whitney",
            *stats.mannwhitneyu(x.loc[y == 1, NOTICE], x.loc[y == 0, NOTICE]))
        add("ER", f"{CANCEL} (cat {k})", "actual duration", "Mann-Whitney",
            *stats.mannwhitneyu(x.loc[y == 1, "Duration (Actual)"], x.loc[y == 0, "Duration (Actual)"]))
        seq = np.concatenate([z.sort_values("ArrivalTime")[CANCEL].to_numpy() for _, z in x.groupby("Instance")])
        add("ER", f"{CANCEL} (cat {k})", "previous request (lag 1)", "Lag-1 correlation", *lag1(seq))
    t = pd.DataFrame(rows)
    t["p Holm (per stream)"] = t.groupby("Stream")["p-value"].transform(holm)
    t["Decision (Holm)"] = t["p Holm (per stream)"].map(decide)
    return t


# =========================================================================== #
# 8. Parameters of the generator
# =========================================================================== #
def er_params(df, models, ref, cancel_table):
    er = df[df["Stream"] == "ER"]
    common = cancel_table["Used in generator"].iloc[0] == "one common probability"
    p_all = float(er[CANCEL].mean())
    cats = {}
    for k, m in models.items():
        x = er[er["Key"] == int(k)]
        mix = x["SpecialtyNum"].value_counts(normalize=True).sort_index()
        cats[k] = {**m, "specialty_prob": {str(s): float(p) for s, p in mix.items()},
                   "p_cancel": p_all if common else float(x[CANCEL].mean())}
    surg = {str(s): {str(int(h)): float(p) for h, p in x["SurgeonNum"].value_counts(normalize=True).items()}
            for s, x in er.groupby("SpecialtyNum")}
    dur = {str(s): {"mu": float(ref.loc[s, "mu_E"]), "sigma": float(ref.loc[s, "sigma_E"])} for s in er["SpecialtyNum"].unique()}
    return {"categories": cats, "surgeon_prob": surg, "duration": dur,
            "notice_values": [int(v) for v in sorted(er[NOTICE].astype(int).unique())]}


def build_params(ne, er):
    return {"time_origin": "t = 0 is Monday 08:00 of week 1; day d = [24d, 24d + 24); week = 168 h",
            "setup_cleanup": "U(0, 0.25) h rounded to 0.01 h, independent",
            "NE": ne, "ER": er}


def load_simulation_params(path=PARAMS_FILE) -> dict:
    with open(path) as f:
        return json.load(f)


# =========================================================================== #
# 9. Generator
# =========================================================================== #
def _setup(rng, n):
    return np.round(rng.uniform(0, .25, n), 2)


def generate_ne_week(P, rng, scale=1.0):
    """NE: Poisson process per specialty (rate from Data.xlsx), lognormal duration."""
    rows = []
    for s, sp in P["spec"].items():
        lam = sp["lam"] * scale
        n = rng.poisson(lam * HOURS_WEEK)                 # Poisson count + uniform times = Poisson process
        if n == 0:
            continue
        t = np.sort(rng.uniform(0, HOURS_WEEK, n))
        act = rng.lognormal(sp["mu"], sp["sigma"], n)
        su, cu = _setup(rng, n), _setup(rng, n)
        for j in range(n):
            rows.append({"ArrivalTime": t[j], "Category": np.nan, "DaysWaiting": np.nan, "SpecialtyNum": int(s),
                         "SurgeonNum": np.nan, "Mu": sp["mu"], "Sigma": sp["sigma"], "Duration (Expected)": sp["expected"],
                         "Duration (Actual)": act[j], CANCEL: np.nan, "Elective?": 0, NOTICE: 0, CLEAN: cu[j], SETUP: su[j]})
    return pd.DataFrame(rows, columns=OUT_COLUMNS)


def _draw_count(rng, c):
    if c["dist"] == "zero" or c["mean"] <= 0:
        return 0
    if c["dist"] == "poisson":
        return int(rng.poisson(c["mean"]))
    return int(rng.negative_binomial(c["k"], c["k"] / (c["k"] + c["mean"])))


def generate_er_week(P, rng, week_index=1):
    """ER: daily counts from the chosen model of each category, hour profile, attributes."""
    rows = []
    for k, cp in P["categories"].items():
        typ = None
        if cp["kind"] == "week type":
            typ = "active" if rng.random() < (cp["p_active_week1"] if week_index == 1 else cp["p_active"]) else "quiet"
        specs = np.array(list(cp["specialty_prob"]), int)
        sp = np.array(list(cp["specialty_prob"].values()))
        for j in range(7):
            c = cp["count"] if cp["kind"] == "homogeneous" else (cp["count"][str(j)] if typ is None else cp["count"][typ][str(j)])
            n = _draw_count(rng, c)
            if n == 0:
                continue
            prof = np.array(cp["hour"].get("all") or cp["hour"]["Monday" if j == 0 else "Tue-Sun"])
            t = 24 * j + rng.choice(24, n, p=prof / prof.sum()) + rng.random(n)
            s = rng.choice(specs, n, p=sp / sp.sum())
            su, cu = _setup(rng, n), _setup(rng, n)
            for q in range(n):
                sv = P["surgeon_prob"][str(s[q])]
                mu, sg = P["duration"][str(s[q])]["mu"], P["duration"][str(s[q])]["sigma"]
                rows.append({"ArrivalTime": t[q], "Category": int(k), "DaysWaiting": 0, "SpecialtyNum": int(s[q]),
                             "SurgeonNum": int(rng.choice(np.array(list(sv), int), p=np.array(list(sv.values())) / sum(sv.values()))),
                             "Mu": mu, "Sigma": sg, "Duration (Expected)": float(np.exp(mu + sg ** 2 / 2)),
                             "Duration (Actual)": float(rng.lognormal(mu, sg)), CANCEL: int(rng.random() < cp["p_cancel"]),
                             "Elective?": 1, NOTICE: int(rng.choice(P["notice_values"])), CLEAN: cu[q], SETUP: su[q]})
    return pd.DataFrame(rows, columns=OUT_COLUMNS)


def generate_scenario(params, n_weeks, seed, ne_scale=1.0):
    """n_weeks consecutive weeks of NE + ER. NE and ER use independent random streams
    (children of one SeedSequence), so the same seed always gives the same scenario."""
    ss = np.random.SeedSequence(seed)
    rng_ne, rng_er = [np.random.default_rng(c) for c in ss.spawn(2)]
    out = []
    for w in range(n_weeks):
        for f in (generate_ne_week(params["NE"], rng_ne, ne_scale), generate_er_week(params["ER"], rng_er, w + 1)):
            if len(f):
                f = f.copy()
                f["ArrivalTime"] += HOURS_WEEK * w
                f.insert(0, "Week", w + 1)
                out.append(f)
    return pd.concat(out, ignore_index=True).sort_values("ArrivalTime", ignore_index=True)


# =========================================================================== #
# 10. STEP 4 - Monte Carlo vs data
# =========================================================================== #
def simulate_like_data(params, n_weeks, seed, weeks_per_instance=10):
    """Simulate independent pseudo-instances of 10 weeks (so week 1 appears as often as in the data)."""
    frames = []
    for r in range(int(np.ceil(n_weeks / weeks_per_instance))):
        s = generate_scenario(params, weeks_per_instance, seed + r)
        s["Instance"] = r
        frames.append(s)
    mc = pd.concat(frames, ignore_index=True)
    mc["Stream"] = np.where(mc["Elective?"] == 1, "ER", "NE")
    mc["Key"] = np.where(mc["Stream"] == "NE", 0, mc["Category"].fillna(0)).astype(int)
    mc["WindowDays"] = 7 * weeks_per_instance
    mc["In_Window"] = 1
    mc["Day"] = (mc["ArrivalTime"] // 24).astype(int)
    mc["Weekday"] = mc["Day"] % 7
    mc["HourOffset"] = (mc["ArrivalTime"] % 24).astype(int)
    return mc



# =========================================================================== #
# 10b. STEP 4a - how many simulated instances? (sample size of the Monte Carlo)
# =========================================================================== #
TARGETS = ["NE cases/week", "ER1 cases/week", "ER2 cases/week", "ER3 cases/week", "ER3 Monday cases",
           "ER3 share of weeks with Monday = 0", "ER3 Monday cases, week 1", "NE mean duration (h)",
           "ER mean duration (h)", "Mean SetUp (h)", "Mean CleanUp (h)", "ER cancel share", "ER mean NoticeRequired (h)"]


def instance_metrics(sim: pd.DataFrame, W: int) -> dict:
    """Target metrics of ONE simulated instance (W weeks). One instance = one replication."""
    ne, er = sim[sim["Elective?"] == 0], sim[sim["Elective?"] == 1]
    e3 = er[er["Category"] == 3]
    day = (e3["ArrivalTime"] // 24).astype(int)
    mon = np.bincount(day[day % 7 == 0] // 7, minlength=W)[:W]
    allrows = sim
    return {
        "NE cases/week": len(ne) / W,
        "ER1 cases/week": (er["Category"] == 1).sum() / W,
        "ER2 cases/week": (er["Category"] == 2).sum() / W,
        "ER3 cases/week": len(e3) / W,
        "ER3 Monday cases": mon.mean(),
        "ER3 share of weeks with Monday = 0": (mon == 0).mean(),
        "ER3 Monday cases, week 1": mon[0],
        "NE mean duration (h)": ne["Duration (Actual)"].mean(),
        "ER mean duration (h)": er["Duration (Actual)"].mean(),
        "Mean SetUp (h)": allrows[SETUP].mean(),
        "Mean CleanUp (h)": allrows[CLEAN].mean(),
        "ER cancel share": er[CANCEL].mean(),
        "ER mean NoticeRequired (h)": er[NOTICE].mean(),
    }


def run_instances(params, n, seed0, W=WEEKS_PER_INSTANCE):
    """n independent instances of W weeks: returns (metrics per instance, all rows)."""
    rows, frames = [], []
    for r in range(n):
        s = generate_scenario(params, W, seed0 + r)
        rows.append(instance_metrics(s, W))
        s["Instance"] = r
        frames.append(s)
    return pd.DataFrame(rows), pd.concat(frames, ignore_index=True)


def required_instances(m: pd.DataFrame, K: int):
    """Law (2015) sec. 9.4.1, fixed relative (or absolute) precision with Bonferroni joint confidence:
    smallest n with t(n-1, 1 - a/2K) * s / sqrt(n) <= gamma' * |mean|, gamma' = gamma / (1 + gamma)."""
    a = (1 - CONFIDENCE) / K
    out = []
    for col in TARGETS:
        x = m[col].to_numpy(float)
        mean, sd = x.mean(), x.std(ddof=1)
        if col in ABS_PRECISION:
            target, kind = ABS_PRECISION[col], "absolute"
        else:
            g = REL_PRECISION_BY_METRIC.get(col, REL_PRECISION)
            target, kind = g / (1 + g) * abs(mean), "relative"
        n = len(x)
        while n < MAX_INSTANCES and stats.t.ppf(1 - a / 2, n - 1) * sd / np.sqrt(n) > target:
            n += 1
        out.append({"Metric": col, "Precision type": kind,
                    "Target half-width": target, "Target": f"±{REL_PRECISION_BY_METRIC.get(col, REL_PRECISION):.0%} of mean" if kind == "relative" else f"±{ABS_PRECISION[col]}",
                    "Pilot mean": mean, "Pilot s.d.": sd, "Pilot CV": sd / mean if mean else np.nan,
                    "Required instances": n})
    return pd.DataFrame(out)


def theoretical_values(P, W=WEEKS_PER_INSTANCE) -> dict:
    """Expected value of each target metric implied by the parameters (what the generator SHOULD give)."""
    ne = P["NE"]["spec"]
    lam = sum(v["lam"] for v in ne.values())
    cats = P["ER"]["categories"]
    dur = P["ER"]["duration"]

    def nbp0(c):
        if c["dist"] == "zero" or c["mean"] <= 0:
            return 1.0
        if c["dist"] == "poisson":
            return float(np.exp(-c["mean"]))
        return float((c["k"] / (c["k"] + c["mean"])) ** c["k"])

    week_mean, mon_mean = {}, {}
    for k, c in cats.items():
        if c["kind"] == "homogeneous":
            week_mean[k] = 7 * c["count"]["mean"]
        elif c["kind"] == "weekday":
            week_mean[k] = sum(v["mean"] for v in c["count"].values())
    c3 = cats["3"]
    p, p1 = c3["p_active"], c3["p_active_week1"]
    A = sum(v["mean"] for v in c3["count"]["active"].values())
    Q = sum(v["mean"] for v in c3["count"]["quiet"].values())
    mA, mQ = c3["count"]["active"]["0"]["mean"], c3["count"]["quiet"]["0"]["mean"]
    week_mean["3"] = (p1 * A + (1 - p1) * Q + (W - 1) * (p * A + (1 - p) * Q)) / W
    mon = (p1 * mA + (1 - p1) * mQ + (W - 1) * (p * mA + (1 - p) * mQ)) / W
    z1 = p1 * nbp0(c3["count"]["active"]["0"]) + (1 - p1) * nbp0(c3["count"]["quiet"]["0"])
    z = p * nbp0(c3["count"]["active"]["0"]) + (1 - p) * nbp0(c3["count"]["quiet"]["0"])
    ne_dur = sum(v["lam"] * v["expected"] for v in ne.values()) / lam
    tot = sum(week_mean.values())
    er_dur = sum(week_mean[k] / tot * sum(pp * np.exp(dur[s]["mu"] + dur[s]["sigma"] ** 2 / 2)
                                          for s, pp in c["specialty_prob"].items()) for k, c in cats.items())
    cancel = sum(week_mean[k] / tot * c["p_cancel"] for k, c in cats.items())
    return {"NE cases/week": lam * HOURS_WEEK, "ER1 cases/week": week_mean["1"], "ER2 cases/week": week_mean["2"],
            "ER3 cases/week": week_mean["3"], "ER3 Monday cases": mon,
            "ER3 share of weeks with Monday = 0": (z1 + (W - 1) * z) / W,
            "ER3 Monday cases, week 1": p1 * mA + (1 - p1) * mQ, "NE mean duration (h)": ne_dur,
            "ER mean duration (h)": er_dur, "Mean SetUp (h)": 0.125, "Mean CleanUp (h)": 0.125,
            "ER cancel share": cancel, "ER mean NoticeRequired (h)": float(np.mean(P["ER"]["notice_values"]))}


def sample_size_and_verification(P):
    """Sequential procedure: pilot -> required n -> run -> check achieved half-widths -> enlarge if needed.
    Then verification: does the generator reproduce the values implied by its own rules?"""
    K = len(TARGETS)
    pilot, _ = run_instances(P, PILOT_INSTANCES, MC_SEED + 100000)
    req = required_instances(pilot, K)
    n = int(max(req["Required instances"].max(), PILOT_INSTANCES))
    a = (1 - CONFIDENCE) / K
    history = []
    while True:
        m, rows = run_instances(P, n, MC_SEED)
        hw = {c: stats.t.ppf(1 - a / 2, n - 1) * m[c].std(ddof=1) / np.sqrt(n) for c in TARGETS}
        def tgt(c):
            if c in ABS_PRECISION:
                return ABS_PRECISION[c]
            g = REL_PRECISION_BY_METRIC.get(c, REL_PRECISION)
            return g / (1 + g) * abs(m[c].mean())
        ok = {c: hw[c] <= tgt(c) for c in TARGETS}
        history.append({"Run": len(history) + 1, "Instances": n, "Weeks": n * WEEKS_PER_INSTANCE,
                        "All targets met": all(ok.values()), "Targets not met": ", ".join(c for c, v in ok.items() if not v)})
        if all(ok.values()) or n >= MAX_INSTANCES:
            break
        n = min(MAX_INSTANCES, int(np.ceil(n * 1.2)))
    theo = theoretical_values(P)
    ver = []
    for c in TARGETS:
        x = m[c]
        mean, h = x.mean(), hw[c]
        tstat, pval = stats.ttest_1samp(x, theo[c])
        ver.append({"Metric": c, "Value implied by the rules": theo[c], "Monte Carlo mean": mean,
                    f"CI low ({CONFIDENCE:.0%} joint)": mean - h, f"CI high ({CONFIDENCE:.0%} joint)": mean + h,
                    "Half-width / mean": h / abs(mean) if mean else np.nan, "Precision met": ok[c],
                    "Rule value inside CI": bool(mean - h <= theo[c] <= mean + h), "t-test p": pval})
    ver = pd.DataFrame(ver)
    ver["p Holm"] = holm(ver["t-test p"])
    ver["Decision (Holm)"] = ver["p Holm"].map(decide)
    rows["Stream"] = np.where(rows["Elective?"] == 1, "ER", "NE")
    rows["Key"] = np.where(rows["Stream"] == "NE", 0, rows["Category"].fillna(0)).astype(int)
    rows["WindowDays"] = 7 * WEEKS_PER_INSTANCE
    rows["In_Window"] = 1
    rows["Day"] = (rows["ArrivalTime"] // 24).astype(int)
    rows["Weekday"] = rows["Day"] % 7
    rows["HourOffset"] = (rows["ArrivalTime"] % 24).astype(int)
    plan = pd.DataFrame([
        {"Item": "Replication unit", "Value": f"1 instance = {WEEKS_PER_INSTANCE} consecutive weeks",
         "Why": "Same horizon as the 10-week baseline; ER category 3 has a week-1 effect, so a replication must start at week 1"},
        {"Item": "Target metrics (K)", "Value": K, "Why": "Quantities the simulation must reproduce (sheet 4A_Sample_Size)"},
        {"Item": "Joint confidence", "Value": f"{CONFIDENCE:.0%} (Bonferroni: each metric {1 - a:.4f})", "Why": "All K intervals hold together with 95 % probability"},
        {"Item": "Precision", "Value": f"half-width <= {REL_PRECISION:.0%} of the mean (counts, durations); 5 % for ER3 Monday counts; absolute for shares",
         "Why": "Simulation noise much smaller than the differences of interest"},
        {"Item": "Pilot", "Value": f"{PILOT_INSTANCES} instances (seed {MC_SEED + 100000})", "Why": "Estimate s.d. of each metric"},
        {"Item": "Required instances (pilot)", "Value": int(req["Required instances"].max()),
         "Why": f"Largest requirement: {req.loc[req['Required instances'].idxmax(), 'Metric']}"},
        {"Item": "Final instances", "Value": n, "Why": "After the sequential check (sheet 4A_Sequential)"},
        {"Item": "Final weeks", "Value": n * WEEKS_PER_INSTANCE, "Why": "Instances x weeks per instance"},
    ])
    return plan, req, pd.DataFrame(history), ver, rows, m


def band_coverage(weekly, daily, mweekly, mdaily):
    """95 % band check: share of REAL weeks/days that fall inside the 2.5-97.5 % range of the simulation.
    If the generator is right, about 95 % should be inside (binomial test)."""
    rows = []
    for key in sorted(weekly["Key"].unique()):
        for name, real, sim, col in [("cases per week", weekly, mweekly, "Total"), ("cases per day", daily, mdaily, "Count")]:
            r = real[real["Key"] == key][col].to_numpy()
            s = sim[sim["Key"] == key][col].to_numpy()
            lo, hi = np.percentile(s, [2.5, 97.5])
            inside = int(((r >= lo) & (r <= hi)).sum())
            sim_in = float(((s >= lo) & (s <= hi)).mean())     # discrete data: exact coverage of the band
            p = stats.binomtest(inside, len(r), sim_in).pvalue
            rows.append({"Stream": "NE" if key == 0 else f"ER cat {key}", "Quantity": name, "MC 2.5 %": lo, "MC 97.5 %": hi,
                         "Real values": len(r), "Inside band": inside, "Share inside": inside / len(r),
                         "Expected share (MC)": sim_in, "Binomial p": p})
    t = pd.DataFrame(rows)
    t["Decision"] = t["Binomial p"].map(decide)
    return t

def mc_vs_data(df, daily, weekly, mc):
    mdaily = daily_counts(mc)
    mweekly = weekly_counts(mdaily)
    rows = []

    def add(key, feat, test, p, dv="", mv=""):
        rows.append({"Stream": "NE" if key == 0 else f"ER cat {key}", "Feature": feat, "Test": test,
                     "Data": dv, "Monte Carlo": mv, "p-value": p})

    dw = df[df["In_Window"] == 1]
    for key in sorted(dw["Key"].unique()):
        d, m = daily[daily["Key"] == key], mdaily[mdaily["Key"] == key]
        g, gm = dw[dw["Key"] == key], mc[mc["Key"] == key]
        for j in range(7):
            x, y = d.loc[d["Weekday"] == j, "Count"], m.loc[m["Weekday"] == j, "Count"]
            add(key, f"Cases on {DAYS[j]}", "Two-sample KS (discrete: conservative)", stats.ks_2samp(x, y).pvalue,
                f"mean {x.mean():.2f}, var/mean {x.var() / max(x.mean(), 1e-9):.2f}",
                f"mean {y.mean():.2f}, var/mean {y.var() / max(y.mean(), 1e-9):.2f}")
        wd_, wm = weekly[weekly["Key"] == key], mweekly[mweekly["Key"] == key]
        add(key, "Cases per week", "Two-sample KS", stats.ks_2samp(wd_["Total"], wm["Total"]).pvalue,
            f"mean {wd_['Total'].mean():.1f}, sd {wd_['Total'].std():.1f}", f"mean {wm['Total'].mean():.1f}, sd {wm['Total'].std():.1f}")
        if key == 3:
            z0, z1 = int((wd_["Monday"] == 0).sum()), int((wm["Monday"] == 0).sum())
            tab = np.array([[z0, len(wd_) - z0], [z1, len(wm) - z1]])
            add(key, "Share of weeks with Monday = 0", "Chi-square 2x2", stats.chi2_contingency(tab)[1],
                f"{z0 / len(wd_):.2f}", f"{z1 / len(wm):.2f}")
            rd, rm = stats.spearmanr(wd_["Monday"], wd_["Rest"])[0], stats.spearmanr(wm["Monday"], wm["Rest"])[0]
            z = (np.arctanh(rd) - np.arctanh(rm)) / np.sqrt(1 / (len(wd_) - 3) + 1 / (len(wm) - 3))
            add(key, "Correlation Monday vs Tue-Sun", "Fisher z, two correlations", 2 * stats.norm.sf(abs(z)), f"{rd:.2f}", f"{rm:.2f}")
        if key in (0, 1, 2):
            gd = np.concatenate([np.diff(np.sort(x["ArrivalTime"].to_numpy())) for _, x in g.groupby("Instance")])
            gmc = np.concatenate([np.diff(np.sort(x["ArrivalTime"].to_numpy())) for _, x in gm.groupby("Instance")])
            add(key, "Inter-arrival gaps", "Two-sample KS", stats.ks_2samp(gd, gmc).pvalue, f"mean {gd.mean():.3f} h", f"mean {gmc.mean():.3f} h")
        feats = [("Hour of arrival (24 cells)", lambda s: s["HourOffset"]), ("Specialty mix", lambda s: s["SpecialtyNum"]),
                 ("SetUp", lambda s: (s[SETUP] * 100).round().astype(int)), ("CleanUp", lambda s: (s[CLEAN] * 100).round().astype(int))]
        if key > 0:
            feats += [("NoticeRequired", lambda s: s[NOTICE].astype(int)), ("Will Cancel?", lambda s: s[CANCEL].astype(int))]
        for name, f in feats:
            tab = pd.concat([f(g).value_counts().rename("Data"), f(gm).value_counts().rename("MC")], axis=1).fillna(0).T
            add(key, name, "Chi-square homogeneity", chi2_table(tab)[1])
        dd, dm = np.log(g["Duration (Actual)"]), np.log(gm["Duration (Actual)"])
        add(key, "log(actual duration)", "Two-sample KS", stats.ks_2samp(dd, dm).pvalue, f"mean {dd.mean():.3f}", f"mean {dm.mean():.3f}")
    t = pd.DataFrame(rows)
    t["p Holm (per stream)"] = t.groupby("Stream")["p-value"].transform(holm)
    t["Decision (Holm)"] = t["p Holm (per stream)"].map(decide)
    return t, mdaily, mweekly


# =========================================================================== #
# 11. Decision log
# =========================================================================== #
def decision_log(ne_fit, ne_spec, er_claim, er_hom, er_sel, attr, dur, cancel, indep, mcv, models):
    def pmin(t, mask=None, col="p-value"):
        x = t if mask is None else t[mask]
        return float(x[col].min())

    def nrej(t, col):
        return int((t[col] == "reject H0").sum()), len(t)

    rows = []
    add = lambda var, stream, decision, basis, evidence, key, result: rows.append(
        {"Input": var, "Stream": stream, "Decision (distribution used)": decision, "Basis": basis,
         "Evidence (sheet)": evidence, "Key result": key, "Conclusion": result})
    r, n = nrej(ne_fit, "Decision")
    add("Arrival process", "NE", "Poisson process per specialty, rate = Data.xlsx / 168 (total 0.647/h)",
        "Claim of the key reference (Sec. 5.1) with parameters from Data.xlsx",
        "3A_NE_Fit, 3B_NE_Specialty, 3C_NE_Summary", f"{r} of {n} single tests rejected (6 instances)",
        "Instances agree with the claim -> use the claim")
    add("Arrival process", "ER", "Estimated from the 6 pooled instances (not the claim)",
        "Claim rejected in every instance", "2A_ER_Claim_Test",
        f"observed/claimed = {er_claim['Observed/claimed'].min():.2f}-{er_claim['Observed/claimed'].max():.2f}, "
        f"max p = {er_claim['Exact Poisson p'].max():.2g}", "Claim not valid for ER -> estimate from data")
    r, n = nrej(er_hom, "Decision (Holm)")
    add("Pooling the instances", "ER", "Pool Instance 0-5 into one population",
        "Homogeneity tests between instances", "3D_ER_Homogeneity", f"{r} of {n} rejected after Holm",
        "Pooling accepted" + ("" if r == 0 else " (rejections concern the weekday profile; see the week-type model)"))
    for k, m in models.items():
        sel = er_sel[(er_sel["ER category"] == int(k))]
        if m["kind"] == "homogeneous":
            c = m["count"]
            add(f"Daily count, ER cat {k}", "ER", f"Poisson process 24/7, {c['mean']:.2f} cases/day",
                "No weekday or week effect; var/mean ~ 1; gaps exponential", "3E_ER_Model_Selection, 2E_ER_Count_Params",
                f"weekday p = {sel.loc[sel['Property'] == 'Weekday effect', 'p-value'].iloc[0]:.3f}, var/mean = {c['var_mean']:.2f}",
                "Poisson process")
        else:
            add(f"Daily count, ER cat {k}", "ER",
                f"{m['kind']}: P(active week) = {m.get('p_active', float('nan')):.2f} (week 1: {m.get('p_active_week1', float('nan')):.2f}); "
                "Poisson/NegBin per weekday and week type",
                "Weekday effect and week effect significant", "3E_ER_Model_Selection, 2E_ER_Count_Params",
                f"weekday p = {sel.loc[sel['Property'] == 'Weekday effect', 'p-value'].iloc[0]:.2g}, "
                f"week p = {sel.loc[sel['Property'] == 'Week effect', 'p-value'].iloc[0]:.2g}", "Week-type model")
        for _, h in sel[sel["Property"].str.startswith("Constant rate over the day")].iterrows():
            add(f"Hour of arrival, ER cat {k} ({h['Property'].split('(')[-1].rstrip(')')})", "ER", h["Note"].replace("profile used: ", ""),
                "Chi-square vs equal rate per hour", "3E_ER_Model_Selection, 2F_ER_Hour_Profile", f"p = {h['p-value']:.3g}",
                "uniform" if h["p-value"] >= ALPHA else "empirical profile")
    for st in ["NE", "ER"]:
        for col in [SETUP, CLEAN]:
            a = attr[(attr["Variable"] == col) & (attr["Stream"] == st)]
            r, n = nrej(a, "Decision (Holm)")
            add(col, st, "U(0, 0.25) h rounded to 0.01 h, independent", "No distribution in the key reference; data",
                "3F_Attribute_Fit, 3H_Independence", f"pooled p = {a.loc[a['Instance'] == 'pooled', 'p-value'].iloc[0]:.3f}; "
                f"{r} of {n} rejected after Holm", "Accepted" if r == 0 else "Check")
    a = attr[attr["Variable"] == NOTICE]
    r, n = nrej(a, "Decision (Holm)")
    add(NOTICE, "ER", a["Proposed"].iloc[0], "No distribution in the key reference; data", "3F_Attribute_Fit, 3H_Independence",
        f"pooled p = {a.loc[a['Instance'] == 'pooled', 'p-value'].iloc[0]:.3f}; {r} of {n} rejected after Holm",
        "Accepted" if r == 0 else "Check")
    add(CANCEL, "ER", f"Bernoulli, {cancel['Used in generator'].iloc[0]} "
        f"({', '.join(f'cat {int(k)}: {p:.3f}' for k, p in zip(cancel['ER category'], cancel['P(Will Cancel? = 1)']))})",
        "0/1 variable -> Bernoulli; test that p is constant and draws independent", "3G_Cancel, 3D_ER_Homogeneity, 3H_Independence",
        f"categories differ: p = {cancel.iloc[0, 4]:.3f}", "Bernoulli accepted")
    add("Duration", "NE", "Lognormal(mu_NE, sigma_NE) of Data.xlsx; expected = exp(mu + sigma^2/2)",
        "Claim of the key reference", "3B_NE_Specialty, 3C_NE_Summary",
        f"KS rejected {int(ne_spec['KS decision'].eq('reject H0').sum())} of {int(ne_spec['KS p log(duration) vs N(mu, sigma)'].notna().sum())}",
        "Accepted (rejections at chance level)")
    r, n = nrej(dur, "Decision (Holm)")
    add("Duration", "ER", "Lognormal(mu_E, sigma_E) of Data.xlsx", "Claim of the key reference; parameters match the data",
        "3F_ER_Duration", f"all parameters match: {bool(dur['Parameters match'].all())}; {r} of {n} rejected after Holm", "Accepted")
    add("Specialty, surgeon", "ER", "Empirical: P(specialty | category), P(surgeon | specialty)", "Data (pooled instances)",
        "2G_ER_Specialty, 2H_ER_Surgeon, 3D_ER_Homogeneity", "specialty mix homogeneous between instances", "Empirical probabilities")
    r, n = nrej(indep, "Decision (Holm)")
    add("Independence of attributes", "NE + ER", "Attributes drawn independently", "Independence tests",
        "3H_Independence", f"{r} of {n} rejected after Holm", "Accepted" if r == 0 else "Check rejected rows")
    for st in mcv["Stream"].unique():
        x = mcv[mcv["Stream"] == st]
        r, n = nrej(x, "Decision (Holm)")
        add("Monte Carlo reproduces data", st, "-", "Two-sample tests, simulated vs real", "4C_MC_vs_Data",
            f"{r} of {n} rejected after Holm", "Generator valid" if r == 0 else "Check rejected rows")
    return pd.DataFrame(rows)


# =========================================================================== #
# 12. Charts
# =========================================================================== #
def charts(df, daily, weekly, mc, mdaily, mweekly, P, out_png, pdf):
    def save(fig, name):
        fig.savefig(out_png / f"{name}.png", dpi=100)
        pdf.savefig(fig)
        plt.close(fig)

    names = {0: "NE", 1: "ER category 1", 2: "ER category 2", 3: "ER category 3"}
    dw = df[df["In_Window"] == 1]
    # Step 1: look at the data
    for key in sorted(dw["Key"].unique()):
        d, g = daily[daily["Key"] == key], dw[dw["Key"] == key]
        fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
        fig.suptitle(f"Step 1 - look at the data: {names[key]} (Instances {INSTANCES})", fontsize=13)
        a = ax[0, 0]
        for i, x in d.groupby("Instance"):
            a.plot(x["Day"], x["Count"], lw=1, label=f"I{i}")
        a.set(title="Cases per day", xlabel="day (0 = Monday)", ylabel="cases")
        a.legend(fontsize=7, ncol=3)
        a = ax[0, 1]
        a.boxplot([x["Count"] for _, x in d.groupby("Weekday")], tick_labels=DAYS)
        a.set(title="Cases per day by weekday", ylabel="cases")
        a = ax[0, 2]
        a.bar(range(24), np.bincount(g["HourOffset"], minlength=24))
        a.set(title="Hour of arrival (hours after 08:00)", xlabel="t mod 24", ylabel="cases")
        a = ax[1, 0]
        sp = g["SpecialtyNum"].value_counts().sort_index()
        a.bar(sp.index.astype(str), sp.values)
        a.set(title="Cases per specialty", xlabel="specialty")
        a.tick_params(axis="x", labelsize=7)
        a = ax[1, 1]
        a.bar(GRID - .002, grid_counts(g[SETUP]), width=.004, label="SetUp")
        a.bar(GRID + .002, grid_counts(g[CLEAN]), width=.004, label="CleanUp")
        a.set(title="SetUp / CleanUp values", xlabel="hours")
        a.legend()
        a = ax[1, 2]
        if key > 0:
            a.bar(*np.unique(g[NOTICE].astype(int), return_counts=True))
            a.set(title=f"NoticeRequired; P(Will Cancel?) = {g[CANCEL].mean():.3f}", xlabel="hours")
        else:
            gaps = np.concatenate([np.diff(np.sort(x["ArrivalTime"].to_numpy())) for _, x in g.groupby("Instance")])
            a.hist(gaps, bins=40, density=True, alpha=.7)
            x = np.linspace(0, gaps.max(), 200)
            a.plot(x, P["NE"]["lam_total"] * np.exp(-P["NE"]["lam_total"] * x), "r", label="Exp(claimed rate)")
            a.set(title="Inter-arrival gaps", xlabel="hours")
            a.legend()
        fig.tight_layout()
        save(fig, f"step1_{names[key].replace(' ', '_')}")
    # Step 3: durations (z-scores against the claimed lognormal)
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
    fig.suptitle("Step 3 - durations: z = (log actual - mu) / sigma, should be N(0, 1)", fontsize=13)
    x = np.linspace(-4, 4, 200)
    for a, st in zip(ax, ["NE", "ER"]):
        g = dw[dw["Stream"] == st]
        z = (np.log(g["Duration (Actual)"]) - g["Mu"]) / g["Sigma"]
        a.hist(z, bins=60, density=True, alpha=.7)
        a.plot(x, stats.norm.pdf(x), "r", label="N(0, 1)")
        a.set(title=st)
        a.legend()
    fig.tight_layout()
    save(fig, "step3_durations")
    # Step 4: Monte Carlo vs data
    for key in sorted(dw["Key"].unique()):
        d, m = daily[daily["Key"] == key], mdaily[mdaily["Key"] == key]
        g, gm = dw[dw["Key"] == key], mc[mc["Key"] == key]
        wd_, wm = weekly[weekly["Key"] == key], mweekly[mweekly["Key"] == key]
        fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
        fig.suptitle(f"Step 4 - Monte Carlo vs data: {names[key]}", fontsize=13)
        a = ax[0, 0]
        for q, (src, lab) in enumerate([(d, "data"), (m, "Monte Carlo")]):
            s = src.groupby("Weekday")["Count"]
            a.bar(np.arange(7) + (q - .5) * .4, s.mean(), width=.4, yerr=s.std(), capsize=3, label=lab)
        a.set_xticks(range(7))
        a.set_xticklabels(DAYS)
        a.set(title="Mean cases per weekday (± s.d.)")
        a.legend()
        a = ax[0, 1]
        bins = np.arange(0, max(d["Count"].max(), m["Count"].max()) + 2) - .5
        a.hist(d["Count"], bins=bins, density=True, alpha=.6, label="data")
        a.hist(m["Count"], bins=bins, density=True, histtype="step", lw=2, label="Monte Carlo")
        a.set(title="Cases per day", xlabel="cases")
        a.legend()
        a = ax[0, 2]
        hd, hm = np.bincount(g["HourOffset"], minlength=24), np.bincount(gm["HourOffset"], minlength=24)
        a.bar(range(24), hd / hd.sum(), alpha=.6, label="data")
        a.step(range(24), hm / hm.sum(), where="mid", lw=2, color="C1", label="Monte Carlo")
        a.set(title="Hour of arrival (t mod 24)")
        a.legend()
        a = ax[1, 0]
        for xx, lab in [(wd_["Total"], "data"), (wm["Total"], "Monte Carlo")]:
            xs = np.sort(xx)
            a.step(xs, np.arange(1, len(xs) + 1) / len(xs), where="post", label=lab)
        a.set(title="Cases per week (ECDF)")
        a.legend()
        a = ax[1, 1]
        sd = g["SpecialtyNum"].value_counts(normalize=True).sort_index()
        sm = gm["SpecialtyNum"].value_counts(normalize=True).reindex(sd.index).fillna(0)
        a.bar(np.arange(len(sd)) - .2, sd.values, width=.4, label="data")
        a.bar(np.arange(len(sd)) + .2, sm.values, width=.4, label="Monte Carlo")
        a.set_xticks(range(len(sd)))
        a.set_xticklabels(sd.index, fontsize=7)
        a.set(title="Specialty mix")
        a.legend()
        a = ax[1, 2]
        for xx, lab in [(np.log(g["Duration (Actual)"]), "data"), (np.log(gm["Duration (Actual)"]), "Monte Carlo")]:
            xs = np.sort(xx)
            a.step(xs, np.arange(1, len(xs) + 1) / len(xs), where="post", label=lab)
        a.set(title="log(actual duration) (ECDF)")
        a.legend()
        fig.tight_layout()
        save(fig, f"step4_{names[key].replace(' ', '_')}")


# =========================================================================== #
# 13. Main
# =========================================================================== #
READ_ME = [
    ("01_Decisions", "START HERE. One row per input: the distribution used, why, the sheet with the evidence, the key result."),
    ("1A_Data_Windows", "STEP 1. Rows per instance and stream; Complete_days = whole days before the last arrival "
                        "(the files stop at 500 rows per stream/category); only these days are used."),
    ("1B_Daily_Counts", "STEP 1. Cases per day: mean, var/mean (1 = Poisson), mean per weekday."),
    ("1C_Attributes", "STEP 1. Data quality summary of durations and attributes."),
    ("2A_ER_Claim_Test", "STEP 2. Does ER follow Data.xlsx? Exact Poisson test per instance. Reject = no -> ER is estimated from data."),
    ("2B_Proposed", "STEP 2. Proposed distribution of every input and the reason."),
    ("2C_NE_Params", "STEP 2. NE parameters (Data.xlsx): rate per week, lambda per hour, mu, sigma, expected duration."),
    ("2E_ER_Count_Params", "STEP 2. ER daily count model: mean/day, var/mean, Poisson or NegBin (k), P(active week)."),
    ("2F_ER_Hour_Profile", "STEP 2. Probability of each hour inside the day (t mod 24; clock = +8 h)."),
    ("2G_ER_Specialty / 2H_ER_Surgeon", "STEP 2. P(specialty | category), P(surgeon | specialty)."),
    ("3A_NE_Fit", "STEP 3. NE tests per instance: count, dispersion, gaps KS/AD, runs, lag-1, hour, weekday. Not rejected = consistent with the claim."),
    ("3B_NE_Specialty / 3C_NE_Summary", "STEP 3. NE per specialty: count test and KS of log(duration); summary compares rejections with the number expected by chance (5 %)."),
    ("3D_ER_Homogeneity", "STEP 3. May the 6 instances be pooled? Read 'Decision (Holm)'."),
    ("3E_ER_Model_Selection", "STEP 3. Tests that choose the ER count model and the hour profile."),
    ("3F_Attribute_Fit", "STEP 3. SetUp/CleanUp vs rounded U(0, 0.25), NoticeRequired vs discrete uniform; per instance and pooled."),
    ("3F_ER_Duration", "STEP 3. ER lognormal parameters vs Data.xlsx and KS of log(duration) per specialty."),
    ("3G_Cancel", "STEP 3. Will Cancel?: probability per category and test that it is equal between categories."),
    ("3H_Independence", "STEP 3. Independence between attributes; needed because the generator draws them separately."),
    ("4A_Sample_Size_Plan", "STEP 4a. How many instances are simulated and why (replication unit, confidence, precision, pilot, result)."),
    ("4A_Sample_Size", "STEP 4a. Per target metric: pilot mean and s.d., target half-width, required number of instances."),
    ("4A_Sequential", "STEP 4a. Runs of the sequential procedure: instances used and whether every precision target was met."),
    ("4B_Verification", "STEP 4b. VERIFICATION: does the generator give the values implied by its own rules? Rule value inside the CI / not rejected = correct."),
    ("4C_MC_vs_Data", "STEP 4c. VALIDATION: simulated vs real data, feature by feature (two-sample tests). Not rejected after Holm = the generator reproduces the data."),
    ("4D_95pct_Band", "STEP 4d. Share of real weeks/days inside the 2.5-97.5 % band of the simulation; about 95 % expected (binomial test)."),
    ("How to read a test", "H0 = the data follow the proposed model. p >= 0.05: not rejected (data consistent with the model). "
                           "p < 0.05: rejected. With many tests about 5 % are rejected by chance: compare with the expected number or use the Holm column."),
]

PROPOSED = [
    ("NE arrival times", "Poisson process per specialty", "Key reference Sec. 5.1; rates Data.xlsx"),
    ("NE duration", "Lognormal(mu_NE, sigma_NE)", "Key reference Sec. 5.1; Data.xlsx"),
    ("ER arrival times", "Poisson process per specialty (claim) -> rejected; replaced by a count model per category",
     "Claim test 2A; daily counts, weekday and week effects in 1B and 3E"),
    ("ER daily count", "Poisson or negative binomial (overdispersion), per weekday / week type if needed",
     "var/mean in 1B; AIC and dispersion test in 3E"),
    ("ER time inside the day", "Uniform over 24 h, or empirical 24-bin profile if rejected", "Hour chart in Step 1; chi-square in 3E"),
    ("ER duration", "Lognormal(mu_E, sigma_E)", "Key reference; parameters equal in data"),
    ("ER specialty, surgeon", "Empirical probabilities", "Categorical variables; homogeneity in 3D"),
    ("SetUp, CleanUp", "U(0, 0.25) rounded to 0.01 h", "Values 0.00-0.25 on a 0.01 grid, flat bar chart (Step 1)"),
    ("NoticeRequired", "Discrete uniform on the observed integers", "23 integer values 2-24, flat bar chart (Step 1)"),
    ("Will Cancel?", "Bernoulli(p)", "0/1 variable"),
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / "png"
    png.mkdir(exist_ok=True)
    ref = load_reference()
    df = add_windows(load_arrivals())
    dw = df[df["In_Window"] == 1].copy()
    daily = daily_counts(df)
    weekly = weekly_counts(daily)

    print("Step 1: data")
    t1a, t1b, t1c = step1(df, daily)
    print("Step 2-3: NE")
    P_ne = ne_params(ref)
    t3a, t3b, t3c = ne_fit_tests(df, daily, P_ne)
    print("Step 2-3: ER")
    t2a = er_claim_test(df, daily, ref)
    t3d = er_homogeneity(df, daily)
    t3e, models = er_model_selection(df, daily, weekly)
    t3f, t3f_dur, t3g = attribute_fit(dw, ref)
    t3h = independence_tests(dw)
    P = build_params(P_ne, er_params(dw, models, ref, t3g))
    with open(PARAMS_FILE, "w") as f:
        json.dump(P, f, indent=1, default=float)
    print("Step 4a: sample size (pilot + sequential procedure) and verification against the rules")
    t4plan, t4req, t4seq, t4ver, mc, _ = sample_size_and_verification(P)
    print(f"         {int(t4seq['Instances'].iloc[-1])} instances x {WEEKS_PER_INSTANCE} weeks")
    print("Step 4b: Monte Carlo vs data")
    t4, mdaily, mweekly = mc_vs_data(df, daily, weekly, mc)
    t4band = band_coverage(weekly, daily, mweekly, mdaily)
    generate_scenario(P, EXPORT_WEEKS, MC_SEED).to_csv(OUT_DIR / "mc_sample_weeks.csv", index=False)
    dec = decision_log(t3a, t3b, t2a, t3d, t3e, t3f, t3f_dur, t3g, t3h, t4, models)
    n_inst = int(t4seq["Instances"].iloc[-1])
    extra = pd.DataFrame([
        {"Input": "Number of simulated instances", "Stream": "all",
         "Decision (distribution used)": f"{n_inst} instances x {WEEKS_PER_INSTANCE} weeks = {n_inst * WEEKS_PER_INSTANCE} weeks",
         "Basis": f"Pilot {PILOT_INSTANCES} instances; {CONFIDENCE:.0%} joint CI, half-width <= {REL_PRECISION:.0%} of the mean",
         "Evidence (sheet)": "4A_Sample_Size_Plan, 4A_Sample_Size, 4A_Sequential",
         "Key result": f"largest requirement: {t4req.loc[t4req['Required instances'].idxmax(), 'Metric']}",
         "Conclusion": "Precision reached" if bool(t4seq["All targets met"].iloc[-1]) else "Precision NOT reached"},
        {"Input": "Generator follows its rules (verification)", "Stream": "all", "Decision (distribution used)": "-",
         "Basis": "Monte Carlo mean vs value implied by the parameters", "Evidence (sheet)": "4B_Verification",
         "Key result": f"{int((t4ver['Decision (Holm)'] == 'reject H0').sum())} of {len(t4ver)} rejected after Holm; "
                       f"{int(t4ver['Rule value inside CI'].sum())} of {len(t4ver)} rule values inside the CI",
         "Conclusion": "Generator verified" if (t4ver['Decision (Holm)'] != 'reject H0').all() else "Check"},
        {"Input": "Real data inside the 95 % simulation band", "Stream": "all", "Decision (distribution used)": "-",
         "Basis": "Share of real weeks/days inside the 2.5-97.5 % range of the simulation", "Evidence (sheet)": "4D_95pct_Band",
         "Key result": f"share inside {t4band['Share inside'].min():.2f}-{t4band['Share inside'].max():.2f}; "
                       f"{int((t4band['Decision'] == 'reject H0').sum())} of {len(t4band)} rejected",
         "Conclusion": "Accepted" if (t4band['Decision'] != 'reject H0').all() else "Check"}])
    dec = pd.concat([dec, extra], ignore_index=True)

    print("Charts")
    with PdfPages(OUT_DIR / "charts.pdf") as pdf:
        charts(df, daily, weekly, mc, mdaily, mweekly, P, png, pdf)

    t2c = pd.DataFrame([{"Specialty": int(s), **v} for s, v in P_ne["spec"].items()])
    hour = [{"ER category": int(k), "Days": n, "Offset hour (t mod 24)": h, "Clock hour": (h + 8) % 24, "Probability": p}
            for k, m in models.items() for n, prof in m["hour"].items() for h, p in enumerate(prof)]
    mix = [{"ER category": int(k), "Specialty": int(s), "Probability": p}
           for k, c in P["ER"]["categories"].items() for s, p in c["specialty_prob"].items()]
    surg = [{"Specialty": int(s), "Surgeon": int(h), "Probability": p} for s, v in P["ER"]["surgeon_prob"].items() for h, p in v.items()]
    sheets = [("00_Read_Me", pd.DataFrame(READ_ME, columns=["Sheet", "How to read"])), ("01_Decisions", dec),
              ("1A_Data_Windows", t1a), ("1B_Daily_Counts", t1b), ("1C_Attributes", t1c),
              ("2A_ER_Claim_Test", t2a), ("2B_Proposed", pd.DataFrame(PROPOSED, columns=["Input", "Proposed distribution", "Reason"])),
              ("2C_NE_Params", t2c), ("2E_ER_Count_Params", count_param_table(models)), ("2F_ER_Hour_Profile", pd.DataFrame(hour)),
              ("2G_ER_Specialty", pd.DataFrame(mix)), ("2H_ER_Surgeon", pd.DataFrame(surg)),
              ("3A_NE_Fit", t3a), ("3B_NE_Specialty", t3b), ("3C_NE_Summary", t3c), ("3D_ER_Homogeneity", t3d),
              ("3E_ER_Model_Selection", t3e), ("3F_Attribute_Fit", t3f), ("3F_ER_Duration", t3f_dur), ("3G_Cancel", t3g),
              ("3H_Independence", t3h), ("4A_Sample_Size_Plan", t4plan), ("4A_Sample_Size", t4req),
              ("4A_Sequential", t4seq), ("4B_Verification", t4ver), ("4C_MC_vs_Data", t4), ("4D_95pct_Band", t4band)]
    with pd.ExcelWriter(OUT_DIR / "input_modeling_report.xlsx", engine="openpyxl") as xw:
        for name, t in sheets:
            t.round(4).to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.sheets[name[:31]]
            for j, col in enumerate(t.columns):
                width = min(60, max(10, len(str(col)) + 2, int(t[col].astype(str).str.len().quantile(.9)) + 2 if len(t) else 10))
                ws.column_dimensions[ws.cell(1, j + 1).column_letter].width = width
            ws.freeze_panes = "A2"

    pd.set_option("display.width", 250, "display.max_colwidth", 70, "display.max_columns", 10)
    print("\n=== 01_Decisions ===")
    print(dec[["Input", "Stream", "Key result", "Conclusion"]].to_string(index=False))
    print(f"\nReport : {OUT_DIR / 'input_modeling_report.xlsx'}  (start with sheet 01_Decisions)")
    print(f"Charts : {OUT_DIR / 'charts.pdf'}")
    print(f"Params : {PARAMS_FILE}")


if __name__ == "__main__":
    main()
