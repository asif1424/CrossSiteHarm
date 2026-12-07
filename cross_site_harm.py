# %% [markdown]
# # Do No Harm Across Sites: Cross-Site Sign Reversals and the Transportability of Learned Treatment Rules in Multi-Site Experiments
#
# **Setting.** A treatment rule (who should receive an intervention) is learned from a randomised
# experiment run in several sites and then applied in a *new* site. If treatment effects for some
# subgroups reverse sign from site to site, a rule that helps on average in the training sites can
# harm people in the new site.
#
# **Questions.**
# 1. **Measurement.** In a real multi-site experiment, how much do subgroup treatment effects vary
#    across sites, and how likely is a sign reversal in a new site once sampling noise is removed?
# 2. **Transportability.** When whole sites are held out, how much do learned treatment rules gain,
#    and how often do they lose, in the new sites?
# 3. **Methods.** How do pooled machine-learning rules, a quantile-robust rule, meta-analytic rules
#    and a harm-aware empirical-Bayes rule compare?
# 4. **Guarantees.** Does a site-level conformal bound give valid predictions of a rule's gain in a
#    new site?
#
# **Data.** Tennessee STAR, kindergarten cohort: class size (small vs regular) randomised to
# students and teachers within 79 schools (Krueger, 1999). A semi-synthetic benchmark on the same
# students, schools and treatment assignments, with known treatment effects and a controlled amount
# of cross-site heterogeneity, checks every method against the truth.
#
# | Section | Content |
# |---|---|
# | 0 | Configuration |
# | 1 | Data |
# | 2 | Estimation tools (cross-fitted outcome models, doubly robust scores) |
# | 3 | Measurement of cross-site heterogeneity and sign reversals |
# | 4 | Treatment rules |
# | 5 | Leave-sites-out evaluation |
# | 6 | Semi-synthetic benchmark |
# | 7 | Site-level conformal bounds |
# | 8 | Sanity checks |
# | 9 | Experiments |
# | 10 | Results |
#
# The notebook needs no GPU. Results are stored in Google Drive; completed experiments are loaded
# instead of recomputed.

# %% [markdown]
# ## 0. Configuration

# %%
import os
import sys
import time
import warnings

import matplotlib
import numpy as np
import pandas as pd

try:
    get_ipython()  # noqa: F821
except NameError:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore", category=FutureWarning)
IN_COLAB = "google.colab" in sys.modules

CFG = dict(
    VERSION="v1",                 # tag of the stored results; changing it starts new runs
    COSTS=[0.0, 0.15],            # cost of treatment in outcome units (control-group SD)
    MAIN_COST=0.15,
    N_FOLDS=10,                   # folds of schools for leave-sites-out evaluation
    REPEATS=20,                   # random fold assignments of schools
    INNER_FOLDS=5,                # folds of training schools for cross-fitting
    MIN_ARM=3,                    # minimum treated and control students for a site-cell estimate
    EB_ALPHAS=[0.4, 0.3, 0.2],    # harm-aware rules: treat a cell if P(new-site effect > cost) >= 1 - alpha
    MAIN_ALPHA=0.3,
    ROBUST_Q=0.2,                 # quantile-robust rule: maximise the 20th percentile of true school gains
    SIM_RHO=[0.0, 1.0, 2.0],      # semi-synthetic: scale of cross-site effect heterogeneity
    SIM_REPLICATES=10,
    CONF_ALPHA=0.2,               # site-level conformal bound at level 1 - alpha
    CONF_SPLITS=50,
    CONF_SITES=(39, 20, 20),      # learn, calibrate, test schools
    GBM=dict(max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=40, l2_regularization=1.0),
    BOOTSTRAP=2000,
)

USE_DRIVE = IN_COLAB
ROOT = "/content/drive/MyDrive/CrossSiteHarm" if USE_DRIVE else "crosssite_work"
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
DATA_DIR, RES_DIR, FIG_DIR = (os.path.join(ROOT, d) for d in ("data", "results", "figures"))
for _d in (DATA_DIR, RES_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)


def result_path(name):
    return os.path.join(RES_DIR, f"{name}_{CFG['VERSION']}.pkl")


def cached(name, fn):
    """Load a stored result or compute and store it."""
    path = result_path(name)
    if os.path.exists(path):
        return pd.read_pickle(path)
    out = fn()
    pd.to_pickle(out, path)
    return out


print(f"numpy {np.__version__} | pandas {pd.__version__} | scikit-learn {sklearn.__version__}")
print(f"storage: {ROOT}")

# %% [markdown]
# ## 1. Data
#
# **Tennessee STAR (Project STAR), kindergarten cohort**, from the `AER` R package (Kleiber &
# Zeileis), distributed through the Rdatasets collection.
#
# * **Units and sites:** students with kindergarten class type, reading and mathematics scores and
#   school identifier; the 79 schools are the sites.
# * **Treatment:** small class (13–17 students) = 1; regular class with or without a teacher's
#   aide = 0, the standard comparison in the STAR literature.
# * **Outcome:** sum of the kindergarten reading and mathematics scaled scores, standardised by the
#   mean and standard deviation of the control group, so effects are in control-group SD units.
# * **Covariates (pre-treatment):** female, African American, free lunch, age on 1 September 1985
#   (from birth quarter), and school type (inner-city, suburban, rural, urban).
# * **Propensity:** students were randomised within schools, so the probability of a small class is
#   the school's share of small-class students in the analysis sample.
#
# Students with a missing kindergarten class type, score or covariate are excluded. Attrition and
# missing scores in STAR are not fully random; all results refer to the analysis sample.

# %%
RDATASETS_URL = "https://vincentarelbundock.github.io/Rdatasets/csv/AER/STAR.csv"
X_COLS = ["female", "afam", "lunch", "age", "inner_city", "suburban", "rural"]   # urban is the reference
CELL_NAMES = {0: "non-free lunch, not Afr. Am.", 1: "non-free lunch, Afr. Am.",
              2: "free lunch, not Afr. Am.", 3: "free lunch, Afr. Am."}


def load_star():
    path = os.path.join(DATA_DIR, "STAR.csv")
    if not os.path.exists(path):
        pd.read_csv(RDATASETS_URL).to_csv(path, index=False)
    raw = pd.read_csv(path)
    d = raw.dropna(subset=["stark", "readk", "mathk", "schoolidk", "gender", "ethnicity", "lunchk",
                           "birth", "schoolk"]).copy()
    year = d["birth"].str[:4].astype(float)
    quarter = d["birth"].str[-1].astype(float)
    df = pd.DataFrame({
        "site": d["schoolidk"].astype(int).to_numpy(),
        "T": (d["stark"] == "small").astype(int).to_numpy(),
        "score": (d["readk"] + d["mathk"]).to_numpy(float),
        "female": (d["gender"] == "female").astype(float).to_numpy(),
        "afam": (d["ethnicity"] == "afam").astype(float).to_numpy(),
        "lunch": (d["lunchk"] == "free").astype(float).to_numpy(),
        "age": (1985 + 8 / 12) - (year + (quarter - 1) / 4 + 0.125).to_numpy(),
        "inner_city": (d["schoolk"] == "inner-city").astype(float).to_numpy(),
        "suburban": (d["schoolk"] == "suburban").astype(float).to_numpy(),
        "rural": (d["schoolk"] == "rural").astype(float).to_numpy(),
    })
    ctrl = df["T"] == 0
    df["Y"] = (df["score"] - df.loc[ctrl, "score"].mean()) / df.loc[ctrl, "score"].std()
    df["e"] = df.groupby("site")["T"].transform("mean")
    df["cell"] = (2 * df["lunch"] + df["afam"]).astype(int)
    keep = (df["e"] > 0) & (df["e"] < 1)            # schools with both arms
    return df[keep].reset_index(drop=True), len(raw), int((~keep).sum())

# %% [markdown]
# ## 2. Estimation tools
#
# * **Outcome models** μ₀(x), μ₁(x): gradient-boosted trees fitted separately to control and treated
#   students. Inside a training set they are *cross-fitted by school*, so a student's prediction never
#   uses the student's own school.
# * **Doubly robust (AIPW) score** for each student:
#   Γ = μ₁(x) − μ₀(x) + T (Y − μ₁(x)) / e − (1 − T)(Y − μ₀(x)) / (1 − e).
#   Because e is known by design, E[Γ | x] equals the conditional effect even if μ is misspecified.
# * **Gain of a rule π** in a site, relative to treating no one and with treatment cost c:
#   the mean over the site's students of π(x)(Γ − c). This estimates the per-student welfare change
#   of applying π in that site.

# %%
def gbm():
    return HistGradientBoostingRegressor(random_state=0, **CFG["GBM"])


def fit_outcome_models(X, T, Y):
    m0, m1 = gbm().fit(X[T == 0], Y[T == 0]), gbm().fit(X[T == 1], Y[T == 1])
    return lambda Z: (m0.predict(Z), m1.predict(Z))


def aipw(Y, T, e, mu0, mu1):
    return mu1 - mu0 + T * (Y - mu1) / e - (1 - T) * (Y - mu0) / (1 - e)


def site_folds(sites, k, seed):
    """Random assignment of the unique sites to k folds; returns fold id per unit."""
    u = np.unique(sites)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(u), np.arange(len(u)) % k))
    return np.array([fold_of[s] for s in sites])


def crossfit_scores(df, seed=0):
    """AIPW scores with outcome models cross-fitted over folds of sites."""
    X, T, Y = df[X_COLS].to_numpy(), df["T"].to_numpy(), df["Y"].to_numpy()
    fold = site_folds(df["site"].to_numpy(), CFG["INNER_FOLDS"], seed)
    mu0, mu1 = np.zeros(len(df)), np.zeros(len(df))
    for k in range(CFG["INNER_FOLDS"]):
        tr = fold != k
        mu0[~tr], mu1[~tr] = fit_outcome_models(X[tr], T[tr], Y[tr])(X[~tr])
    return aipw(Y, T, df["e"].to_numpy(), mu0, mu1), fold


def site_gains(df, treat, gamma, cost):
    """Estimated gain per site: mean over the site's students of treat * (gamma - cost)."""
    v = treat * (gamma - cost)
    return pd.Series(v).groupby(df["site"].to_numpy()).mean()

# %% [markdown]
# ## 3. Measurement of cross-site heterogeneity and sign reversals
#
# Subgroups ("cells") are the four combinations of free lunch and African American, the dimensions
# along which STAR effects are usually reported to differ (Krueger, 1999).
#
# For each cell *g* and school *s* with at least `MIN_ARM` treated and control students, the
# difference in means τ̂_sg and its standard error are computed. A random-effects meta-analysis per
# cell (DerSimonian–Laird) models τ̂_sg ~ N(τ_sg, se²_sg) with τ_sg ~ N(μ_g, σ²_g), separating true
# cross-site variation σ_g from sampling noise. Reported per cell:
#
# * μ̂_g, σ̂_g, I² and Cochran's Q test of homogeneity;
# * the predicted probability that a **new** school's effect has the opposite sign to μ̂_g,
#   Φ(−|μ̂_g| / √(σ̂²_g + se(μ̂_g)²));
# * the share of schools whose *estimated* effect has the opposite sign, compared with the share
#   expected from sampling noise alone if all schools had the same effect (σ_g = 0).
#
# The same model is used for the school-level average effect.
#
# *Interpretation.* In STAR each school typically has one or two small classes and two to four
# regular classes, so a school-level effect also contains the difference in quality between the
# particular teachers and classrooms. Classroom identifiers are not in this version of the data, so the
# standard errors treat students as independent within a school arm. Part of σ̂_g is therefore
# classroom-level variation. For deciding whether to treat students in a new school this variation is
# relevant (a new school also draws its own teachers), but σ̂_g should not be read as variation in the
# effect of class size alone.

# %%
def site_cell_effects(df, by="cell"):
    rows = []
    for (s, g), grp in df.groupby(["site", by]):
        y1, y0 = grp.loc[grp["T"] == 1, "Y"], grp.loc[grp["T"] == 0, "Y"]
        if len(y1) >= CFG["MIN_ARM"] and len(y0) >= CFG["MIN_ARM"]:
            rows.append(dict(site=s, cell=g, est=y1.mean() - y0.mean(),
                             se=np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0)),
                             n1=len(y1), n0=len(y0)))
    return pd.DataFrame(rows)


def dersimonian_laird(est, se):
    """Random-effects meta-analysis: mean, its SE, between-site SD, I^2 and Cochran's Q p-value."""
    est, v = np.asarray(est, float), np.asarray(se, float) ** 2
    w = 1 / v
    mu_fe = (w * est).sum() / w.sum()
    Q = (w * (est - mu_fe) ** 2).sum()
    df_ = len(est) - 1
    tau2 = max(0.0, (Q - df_) / (w.sum() - (w ** 2).sum() / w.sum())) if df_ > 0 else 0.0
    wr = 1 / (v + tau2)
    mu = (wr * est).sum() / wr.sum()
    return dict(mu=float(mu), se_mu=float(np.sqrt(1 / wr.sum())), sigma=float(np.sqrt(tau2)),
                I2=float(max(0.0, (Q - df_) / Q)) if Q > 0 else 0.0,
                Q_p=float(1 - stats.chi2.cdf(Q, df_)) if df_ > 0 else np.nan, k=len(est))


def measurement(df, n_null=2000, seed=0):
    eff = site_cell_effects(df)
    site_all = site_cell_effects(df.assign(all_=0), by="all_")
    rng = np.random.default_rng(seed)
    rows = []
    for name, sub in [("all students", site_all)] + [(CELL_NAMES[g], eff[eff["cell"] == g]) for g in range(4)]:
        m = dersimonian_laird(sub["est"], sub["se"])
        sign = np.sign(m["mu"])
        p_new = stats.norm.cdf(-abs(m["mu"]) / np.sqrt(m["sigma"] ** 2 + m["se_mu"] ** 2))
        observed = float((np.sign(sub["est"]) == -sign).mean())
        null = (np.sign(m["mu"] + rng.standard_normal((n_null, len(sub))) * sub["se"].to_numpy()) == -sign).mean(1)
        rows.append(dict(group=name, schools=m["k"], mu=m["mu"], se_mu=m["se_mu"], sigma=m["sigma"],
                         I2=m["I2"], Q_p=m["Q_p"], p_reversal_new_site=p_new, observed_opposite=observed,
                         expected_opposite_if_homogeneous=float(null.mean()),
                         p_excess_opposite=float((null >= observed).mean())))
    return pd.DataFrame(rows), eff, site_all

# %% [markdown]
# ## 4. Treatment rules
#
# Every rule is learned from the training schools only and maps a student's covariates to treat (1)
# or not (0). With cost c, treating a student is worthwhile when the student's effect exceeds c.
#
# | Rule | Description |
# |---|---|
# | Treat none | baseline (gain 0 by definition) |
# | Treat all | everyone treated |
# | Pooled CATE | DR-learner: gradient boosting of the cross-fitted AIPW scores on covariates; treat if τ̂(x) > c |
# | Quantile-robust | treat if τ̂(x) > t; t maximises the estimated 20th percentile of *true* school-level gains across training schools (cross-fitted τ̂; random-effects model of school gains, because estimated school gains are noisy) |
# | Pooled cell mean | per cell, mean AIPW score over all training students; treat the cell if it exceeds c |
# | Meta-analytic mean | per cell, random-effects mean μ̂_g across training schools; treat if μ̂_g > c |
# | Harm-aware EB (α) | per cell, treat only if the predicted probability that the effect in a new school exceeds c is at least 1 − α: (μ̂_g − c) / √(σ̂²_g + se(μ̂_g)²) ≥ z₁₋α; α = 0.4, 0.3, 0.2 (α = 0.5 is the meta-analytic mean rule) |
#
# The harm-aware rule uses the cross-site variance σ̂²_g, so it declines to treat cells whose effect is
# positive on average but often negative in individual schools. The meta-analytic and pooled cell
# rules ignore that variance; the pooled CATE rule uses all covariates but treats schools as one
# population.

# %%
def learn_rules(train, costs, seed=0):
    """Rules for each cost in `costs`, learned from `train`: {cost: (rules, info)}."""
    X, cells = train[X_COLS].to_numpy(), train["cell"].to_numpy()
    gamma, inner = crossfit_scores(train, seed)
    # Pooled CATE (DR-learner); out-of-fold tau-hat for the quantile-robust threshold.
    tau_model = gbm().fit(X, gamma)
    tau_oof = np.zeros(len(train))
    for k in range(CFG["INNER_FOLDS"]):
        tr = inner != k
        tau_oof[~tr] = gbm().fit(X[tr], gamma[tr]).predict(X[~tr])
    pooled = pd.Series(gamma).groupby(cells).mean()
    eff = site_cell_effects(train)
    meta = {g: dersimonian_laird(eff.loc[eff["cell"] == g, "est"], eff.loc[eff["cell"] == g, "se"])
            for g in range(4) if (eff["cell"] == g).sum() >= 3}
    return {cost: _rules_for_cost(train, cost, gamma, tau_model, tau_oof, pooled, meta) for cost in costs}


def eb_quantile(gains, ses, q):
    """q-quantile of the distribution of true school-level gains under a random-effects model."""
    ok = ses > 1e-9
    if ok.sum() < 3:
        return float(np.mean(gains))
    m = dersimonian_laird(gains[ok], ses[ok])
    return m["mu"] + stats.norm.ppf(q) * m["sigma"]


def _rules_for_cost(train, cost, gamma, tau_model, tau_oof, pooled, meta):
    rules = {"Treat none": lambda d: np.zeros(len(d)), "Treat all": lambda d: np.ones(len(d))}
    rules["Pooled CATE"] = lambda d, m=tau_model: (m.predict(d[X_COLS].to_numpy()) > cost).astype(float)

    # Quantile-robust: estimated school gains are noisy, so the quantile of *true* school gains is
    # estimated with a random-effects model (mean + z_q * between-school SD) for each threshold.
    sites = train["site"].to_numpy()
    candidates = np.r_[-np.inf, np.quantile(tau_oof, np.linspace(0.02, 0.98, 49)), np.inf]
    objective = []
    for t in candidates:
        v = pd.Series((tau_oof > t) * (gamma - cost)).groupby(sites)
        g, sd, n = v.mean().to_numpy(), v.std(ddof=1).fillna(0).to_numpy(), v.size().to_numpy()
        objective.append(0.0 if np.all(g == 0) else eb_quantile(g, sd / np.sqrt(n), CFG["ROBUST_Q"]))
    t_star = candidates[int(np.argmax(objective))]
    rules["Quantile-robust"] = lambda d, m=tau_model, t=t_star: (m.predict(d[X_COLS].to_numpy()) > t).astype(float)

    # Cell rules
    treat_pooled = {g: float(pooled.get(g, -np.inf) > cost) for g in range(4)}
    treat_meta = {g: float(meta[g]["mu"] > cost) if g in meta else treat_pooled[g] for g in range(4)}
    rules["Pooled cell mean"] = lambda d, tb=treat_pooled: d["cell"].map(tb).to_numpy(float)
    rules["Meta-analytic mean"] = lambda d, tb=treat_meta: d["cell"].map(tb).to_numpy(float)
    info = dict(t_star=float(t_star), treat_meta=treat_meta)
    for alpha in CFG["EB_ALPHAS"]:
        z = stats.norm.ppf(1 - alpha)
        tb = {g: float((meta[g]["mu"] - cost) / np.sqrt(meta[g]["sigma"] ** 2 + meta[g]["se_mu"] ** 2) >= z)
              if g in meta else 0.0 for g in range(4)}
        rules[eb_name(alpha)] = lambda d, tb=tb: d["cell"].map(tb).to_numpy(float)
        info[f"treat_eb_{alpha}"] = tb
    return rules, info


def eb_name(alpha):
    return f"Harm-aware EB (α={alpha})"


RULES = (["Treat all", "Pooled CATE", "Quantile-robust", "Pooled cell mean", "Meta-analytic mean"]
         + [eb_name(a) for a in CFG["EB_ALPHAS"]])
MAIN_EB = eb_name(CFG["MAIN_ALPHA"])

# %% [markdown]
# ## 5. Leave-sites-out evaluation (real data)
#
# Schools are split into `N_FOLDS` folds. For each fold, rules are learned on the other schools and
# evaluated on the held-out schools, using AIPW scores whose outcome models are fitted on the
# training schools only. This is repeated for `REPEATS` random fold assignments; each school is held
# out once per repeat, and its gains are averaged over repeats.
#
# Reported per rule: mean gain per student over held-out schools, its standard error across schools,
# the share of schools with negative estimated gain, the 20th percentile of school gains, and the
# share of students treated. School-level *estimated* gains include sampling noise, so the share of
# negative schools overstates true harm; the semi-synthetic benchmark (Section 6) measures true harm.

# %%
def evaluate_real(df):
    X, T, Y, e = df[X_COLS].to_numpy(), df["T"].to_numpy(), df["Y"].to_numpy(), df["e"].to_numpy()
    records, treated, infos = [], [], []
    t0 = time.time()
    for rep in range(CFG["REPEATS"]):
        fold = site_folds(df["site"].to_numpy(), CFG["N_FOLDS"], 1000 + rep)
        for k in range(CFG["N_FOLDS"]):
            tr, te = fold != k, fold == k
            train, test = df[tr].reset_index(drop=True), df[te].reset_index(drop=True)
            mu = fit_outcome_models(X[tr], T[tr], Y[tr])
            mu0, mu1 = mu(X[te])
            gamma_te = aipw(Y[te], T[te], e[te], mu0, mu1)
            learned = learn_rules(train, CFG["COSTS"], seed=rep)
            for cost in CFG["COSTS"]:
                rules, info = learned[cost]
                infos.append(dict(rep=rep, fold=k, cost=cost, **info))
                for name in RULES:
                    a = rules[name](test)
                    g = site_gains(test, a, gamma_te, cost)
                    records += [dict(rep=rep, cost=cost, rule=name, site=s, gain=v) for s, v in g.items()]
                    treated.append(dict(rep=rep, cost=cost, rule=name, share=float(a.mean())))
        print(f"[real data] repeat {rep + 1}/{CFG['REPEATS']} ({(time.time() - t0) / 60:.1f} min)")
    return dict(gains=pd.DataFrame(records), treated=pd.DataFrame(treated), info=pd.DataFrame(infos))


def summarise_gains(gains, treated, cost):
    g = gains[gains["cost"] == cost].groupby(["rule", "site"])["gain"].mean().unstack(0)   # site x rule
    sh = treated[treated["cost"] == cost].groupby("rule")["share"].mean()
    rows = []
    for name in RULES:
        v = g[name]
        rows.append(dict(rule=name, mean_gain=v.mean(), se=v.std(ddof=1) / np.sqrt(len(v)),
                         share_negative_sites=(v < 0).mean(), q20_site_gain=v.quantile(0.2),
                         share_treated=sh[name]))
    return pd.DataFrame(rows).set_index("rule"), g


def paired_site_tests(site_table, pairs):
    """Mean difference in school-level gain (A - B) with t-test across schools and Holm correction."""
    rows = []
    for a, b in pairs:
        d = site_table[a] - site_table[b]
        t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
        rows.append(dict(comparison=f"{a} − {b}", diff=d.mean(), t=t,
                         p=2 * (1 - stats.t.cdf(abs(t), len(d) - 1)), share_sites_A_better=(d > 0).mean()))
    out = pd.DataFrame(rows)
    order = np.argsort(out["p"].to_numpy())
    adj, running = np.empty(len(out)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(out) - rank) * out["p"].iloc[i]))
        adj[i] = running
    out["p_holm"] = adj
    return out


def gates(df, n_groups=3, reps=5):
    """Group average treatment effects on held-out schools.

    For each fold assignment and fold, the pooled CATE model is fitted on the training schools and the
    held-out students are split into terciles of its prediction *within that fold* (ranking across
    folds would mix models trained on different schools and can create spurious differences, because
    the training and held-out schools of a fold are drawn from the same fixed set of 79). A group's
    GATE is the mean AIPW score (outcome models from the training schools); the SE is clustered by
    school. Estimates and SEs are averaged over `reps` fold assignments."""
    X, T, Y, e = df[X_COLS].to_numpy(), df["T"].to_numpy(), df["Y"].to_numpy(), df["e"].to_numpy()
    sites = df["site"].to_numpy()
    results = []
    for rep in range(reps):
        fold = site_folds(sites, CFG["N_FOLDS"], 5000 + rep)
        group, tau, gamma = np.zeros(len(df), int), np.zeros(len(df)), np.zeros(len(df))
        for k in range(CFG["N_FOLDS"]):
            tr, te = fold != k, fold == k
            g_tr, _ = crossfit_scores(df[tr].reset_index(drop=True), seed=rep)
            tau[te] = gbm().fit(X[tr], g_tr).predict(X[te])
            group[te] = pd.qcut(pd.Series(tau[te]).rank(method="first"), n_groups, labels=False)
            mu0, mu1 = fit_outcome_models(X[tr], T[tr], Y[tr])(X[te])
            gamma[te] = aipw(Y[te], T[te], e[te], mu0, mu1)
        rows, means = [], {}
        for k in range(n_groups):
            m = group == k
            est = gamma[m].mean()
            resid = pd.Series(gamma[m] - est).groupby(sites[m]).sum()
            rows.append(dict(group=f"tercile {k + 1}", students=int(m.sum()), tau_hat_mean=tau[m].mean(),
                             gate=est, se=np.sqrt((resid ** 2).sum()) / m.sum()))
            means[k] = (m, est)
        (mt, et), (mb, eb_) = means[n_groups - 1], means[0]
        contrib = pd.Series(np.where(mt, (gamma - et) / mt.sum(), 0) - np.where(mb, (gamma - eb_) / mb.sum(), 0))
        rows.append(dict(group="top − bottom", students=int(mt.sum() + mb.sum()), tau_hat_mean=np.nan,
                         gate=et - eb_, se=np.sqrt((contrib.groupby(sites).sum() ** 2).sum())))
        results.append(pd.DataFrame(rows))
    out = pd.concat(results).groupby("group", sort=False).mean().reset_index()
    out["ci_low"], out["ci_high"] = out["gate"] - 1.96 * out["se"], out["gate"] + 1.96 * out["se"]
    return out


def gates_check(df, rho=1.0, seed=99):
    """GATES on semi-synthetic data, with the true mean effect of each group (rep 0 grouping)."""
    sim = simulate(df, rho, seed)
    est = gates(sim)
    X, sites = sim[X_COLS].to_numpy(), sim["site"].to_numpy()
    fold = site_folds(sites, CFG["N_FOLDS"], 5000)
    group = np.zeros(len(sim), int)
    for k in range(CFG["N_FOLDS"]):
        tr, te = fold != k, fold == k
        g_tr, _ = crossfit_scores(sim[tr].reset_index(drop=True), seed=0)
        tau = gbm().fit(X[tr], g_tr).predict(X[te])
        group[te] = pd.qcut(pd.Series(tau).rank(method="first"), 3, labels=False)
    truth = [sim["tau_true"][group == k].mean() for k in range(3)]
    est["true_effect_fold_assignment_0"] = truth + [truth[2] - truth[0]]
    return est


# %% [markdown]
# ## 6. Semi-synthetic benchmark
#
# Real covariates, schools and treatment assignments are kept; outcomes are simulated so that the
# true effect of every student in every school is known:
#
# * Y(0) = −0.40·lunch − 0.30·afam + 0.20·female + 0.10·age_z + u_s + ε, with u_s ~ N(0, 0.3²) and
#   ε ~ N(0, 0.8²);
# * τ(x, s) = 0.15 + 0.10·lunch + 0.05·afam + ρ·(a_s + b_s·(2·lunch − 1)), with a_s, b_s ~ N(0, 0.15²)
#   drawn per school.
#
# ρ controls cross-site heterogeneity: ρ = 0 gives identical effects in every school; at ρ = 2 the
# school-level variation (SD about 0.42 per cell) exceeds the mean effects, so sign reversals are
# frequent. Each replicate draws new school effects and noise.
#
# Reported on held-out schools, with the *true* effects: mean true gain per student, share of schools
# with negative true gain, and harm rate (share of treated students whose true effect is negative).

# %%
def simulate(df, rho, seed):
    rng = np.random.default_rng(seed)
    sites = np.unique(df["site"])
    u, a, b = (dict(zip(sites, rng.normal(0, sd, len(sites)))) for sd in (0.3, 0.15, 0.15))
    s = df["site"].to_numpy()
    lunch, afam = df["lunch"].to_numpy(), df["afam"].to_numpy()
    age_z = (df["age"] - df["age"].mean()) / df["age"].std()
    y0 = (-0.40 * lunch - 0.30 * afam + 0.20 * df["female"].to_numpy() + 0.10 * age_z.to_numpy()
          + np.vectorize(u.get)(s) + rng.normal(0, 0.8, len(df)))
    tau = 0.15 + 0.10 * lunch + 0.05 * afam + rho * (np.vectorize(a.get)(s) + np.vectorize(b.get)(s) * (2 * lunch - 1))
    out = df.copy()
    out["Y"] = y0 + df["T"].to_numpy() * tau
    out["tau_true"] = tau
    return out


def evaluate_sim(df, rho, cost):
    rows = []
    for r in range(CFG["SIM_REPLICATES"]):
        sim = simulate(df, rho, seed=10_000 + 97 * r + int(10 * rho))
        fold = site_folds(sim["site"].to_numpy(), CFG["N_FOLDS"], 2000 + r)
        for k in range(CFG["N_FOLDS"]):
            train, test = sim[fold != k].reset_index(drop=True), sim[fold == k].reset_index(drop=True)
            rules, _ = learn_rules(train, [cost], seed=r)[cost]
            for name in RULES:
                a = rules[name](test)
                true_gain = site_gains(test, a, test["tau_true"].to_numpy(), cost)
                harmed = ((a == 1) & (test["tau_true"].to_numpy() < 0)).sum()
                rows += [dict(rho=rho, rep=r, rule=name, site=s, gain=v) for s, v in true_gain.items()]
                rows.append(dict(rho=rho, rep=r, rule=name, site=-1, treated=float(a.sum()), harmed=float(harmed)))
    return pd.DataFrame(rows)


def summarise_sim(res):
    g = res[res["site"] >= 0]
    c = res[res["site"] < 0].groupby(["rho", "rule"])[["treated", "harmed"]].sum()
    out = g.groupby(["rho", "rule"])["gain"].agg(mean_true_gain="mean",
                                                 share_negative_sites=lambda v: (v < 0).mean())
    out["harm_rate"] = c["harmed"] / c["treated"].replace(0, np.nan)
    return out


def eb_calibration(df, rho, replicates=20):
    """Predicted probability of a sign reversal in a new school (from training schools) vs the share of
    held-out schools whose true cell effect has the opposite sign to the estimated mean."""
    rows = []
    for r in range(replicates):
        sim = simulate(df, rho, seed=50_000 + r)
        fold = site_folds(sim["site"].to_numpy(), 2, 3000 + r)
        train, test = sim[fold == 0].reset_index(drop=True), sim[fold == 1]
        eff = site_cell_effects(train)
        for g in range(4):
            sub = eff[eff["cell"] == g]
            if len(sub) < 3:
                continue
            m = dersimonian_laird(sub["est"], sub["se"])
            p_pred = stats.norm.cdf(-abs(m["mu"]) / np.sqrt(m["sigma"] ** 2 + m["se_mu"] ** 2))
            true_cell = test[test["cell"] == g].groupby("site")["tau_true"].mean()
            rows.append(dict(rep=r, cell=g, predicted=p_pred,
                             realised=float((np.sign(true_cell) == -np.sign(m["mu"])).mean())))
    return pd.DataFrame(rows)

# %% [markdown]
# ## 7. Site-level conformal bounds
#
# If schools are exchangeable, a rule learned on one set of schools ("learn") can be given a
# distribution-free lower prediction bound for its gain in a new school: compute its estimated gain in
# m separate calibration schools and take the k-th smallest, k = ⌊α(m + 1)⌋. A new school's estimated
# gain is then at least this bound with probability ≥ 1 − α (marginally over the draw of schools).
#
# The guarantee applies to the *estimated* school-level gain (AIPW), which is unbiased for the true
# gain but includes sampling noise. Coverage is checked on held-out test schools over `CONF_SPLITS`
# random learn/calibrate/test partitions, on the real data and on the semi-synthetic data, where the
# coverage of the true gain is also reported (not guaranteed by the theory).

# %%
def conformal_check(df, cost, true_col=None):
    X, T, Y, e = df[X_COLS].to_numpy(), df["T"].to_numpy(), df["Y"].to_numpy(), df["e"].to_numpy()
    sites = np.unique(df["site"])
    n_learn, n_cal, n_test = CFG["CONF_SITES"]
    k = int(np.floor(CFG["CONF_ALPHA"] * (n_cal + 1)))
    rows = []
    for split in range(CFG["CONF_SPLITS"]):
        perm = np.random.default_rng(7000 + split).permutation(sites)
        groups = perm[:n_learn], perm[n_learn:n_learn + n_cal], perm[n_learn + n_cal:n_learn + n_cal + n_test]
        masks = [df["site"].isin(gs).to_numpy() for gs in groups]
        learn = df[masks[0]].reset_index(drop=True)
        rules, _ = learn_rules(learn, [cost], seed=split)[cost]
        mu = fit_outcome_models(X[masks[0]], T[masks[0]], Y[masks[0]])
        for name in RULES:
            gains = []
            for m in masks[1:]:
                sub = df[m].reset_index(drop=True)
                mu0, mu1 = mu(X[m])
                gains.append(site_gains(sub, rules[name](sub), aipw(Y[m], T[m], e[m], mu0, mu1), cost))
            bound = np.sort(gains[0].to_numpy())[k - 1] if k >= 1 else -np.inf
            row = dict(split=split, rule=name, bound=bound, coverage=float((gains[1] >= bound).mean()))
            if true_col is not None:
                sub = df[masks[2]].reset_index(drop=True)
                tg = site_gains(sub, rules[name](sub), sub[true_col].to_numpy(), cost)
                row["coverage_true"] = float((tg >= bound).mean())
            rows.append(row)
    return pd.DataFrame(rows)

# %% [markdown]
# ## 8. Sanity checks
#
# 1. **AIPW unbiasedness:** with known propensities and a deliberately wrong outcome model, the mean
#    AIPW score recovers the true average effect in a simulation.
# 2. **DerSimonian–Laird:** on simulated site effects with known between-site SD, the estimate is close
#    to the truth, and it is zero for homogeneous effects.
# 3. **Leave-sites-out folds:** no school appears in both a training and a test fold.
# 4. **Conformal bound:** with exchangeable synthetic site gains, the empirical coverage is at least
#    1 − α.

# %%
def sanity_checks(df):
    rng = np.random.default_rng(0)
    n = 200_000
    x = rng.normal(size=n)
    e = np.full(n, 0.3)
    T = (rng.random(n) < e).astype(float)
    tau = 0.5 + 0.5 * x
    Y = x + T * tau + rng.normal(size=n)
    est = aipw(Y, T, e, np.zeros(n), np.zeros(n)).mean()          # outcome model deliberately wrong
    assert abs(est - tau.mean()) < 0.03, est
    k = 400
    se = rng.uniform(0.1, 0.3, k)
    true = rng.normal(0.2, 0.25, k)
    m = dersimonian_laird(true + rng.normal(0, se), se)
    assert abs(m["sigma"] - 0.25) < 0.05 and abs(m["mu"] - 0.2) < 0.05, m
    m0 = dersimonian_laird(0.2 + rng.normal(0, se), se)
    assert m0["sigma"] < 0.06, m0
    fold = site_folds(df["site"].to_numpy(), CFG["N_FOLDS"], 0)
    for f in range(CFG["N_FOLDS"]):
        assert not set(df["site"][fold == f]) & set(df["site"][fold != f])
    alpha, m_cal, cover = 0.2, 20, []
    kk = int(np.floor(alpha * (m_cal + 1)))
    for _ in range(5000):
        g = rng.standard_t(3, m_cal + 1)
        cover.append(g[-1] >= np.sort(g[:m_cal])[kk - 1])
    assert np.mean(cover) >= 1 - alpha - 0.015, np.mean(cover)
    print(f"sanity checks passed: AIPW mean {est:.3f} (truth {tau.mean():.3f}); DL sigma {m['sigma']:.3f} "
          f"(truth 0.25); conformal coverage {np.mean(cover):.3f} (target ≥ {1 - alpha})")

# %% [markdown]
# ## 9. Experiments
#
# ### 9.1 Data summary

# %%
DF, N_RAW, N_ONE_ARM = load_star()
print(f"STAR: {N_RAW:,} students in the data set; analysis sample {len(DF):,} kindergarten students in "
      f"{DF['site'].nunique()} schools ({N_ONE_ARM} students in schools without both arms removed)")
print(f"small class: {DF['T'].mean():.3f} of students; students per school: median "
      f"{DF.groupby('site').size().median():.0f} (range {DF.groupby('site').size().min()}–{DF.groupby('site').size().max()})")
summary = DF.groupby("cell").agg(students=("Y", "size"), small_class=("T", "mean"),
                                 schools=("site", "nunique"))
summary.index = [CELL_NAMES[g] for g in summary.index]
print(summary.round(3).to_string())
naive = DF.loc[DF["T"] == 1, "Y"].mean() - DF.loc[DF["T"] == 0, "Y"].mean()
print(f"difference in means (small − regular): {naive:.3f} control-group SD; "
      f"mean AIPW score: {crossfit_scores(DF)[0].mean():.3f}")

# %%
sanity_checks(DF)

# %% [markdown]
# ### 9.2 Running the experiments

# %%
t_start = time.time()
MEAS, EFF, SITE_ALL = cached("measurement", lambda: measurement(DF))
REAL = cached("real_evaluation", lambda: evaluate_real(DF))
GATES = cached("gates", lambda: gates(DF))
GATES_SIM = cached("gates_sim", lambda: gates_check(DF))
SIM = cached("simulation", lambda: pd.concat([evaluate_sim(DF, rho, CFG["MAIN_COST"]) for rho in CFG["SIM_RHO"]]))
CALIB = cached("eb_calibration", lambda: pd.concat([eb_calibration(DF, rho).assign(rho=rho) for rho in CFG["SIM_RHO"]]))
CONF_REAL = cached("conformal_real", lambda: conformal_check(DF, CFG["MAIN_COST"]))
CONF_SIM = cached("conformal_sim", lambda: conformal_check(simulate(DF, 1.0, seed=99), CFG["MAIN_COST"], true_col="tau_true"))
print(f"experiments complete ({(time.time() - t_start) / 60:.1f} min)")

# %% [markdown]
# ## 10. Results
#
# ### 10.1 Measurement: cross-site heterogeneity and sign reversals (all 79 schools)
#
# Effects in control-group SD units. `sigma` is the estimated SD of true effects across schools;
# `p_reversal_new_site` is the predicted probability that a new school's effect has the opposite sign
# to the mean; `observed_opposite` vs `expected_opposite_if_homogeneous` compares the share of schools
# with an opposite-sign *estimate* with what sampling noise alone would produce.

# %%
pd.set_option("display.width", 220)
print(MEAS.round(3).to_string(index=False))
MEAS.round(4).to_csv(os.path.join(RES_DIR, f"measurement_{CFG['VERSION']}.csv"), index=False)

# %% [markdown]
# ### 10.2 Transportability of learned rules (real data, held-out schools)
#
# Gain per student relative to treating no one, in control-group SD units, averaged over held-out
# schools and repeats. SE is across the 79 schools.

# %%
SITE_TABLES = {}
for cost in CFG["COSTS"]:
    table, SITE_TABLES[cost] = summarise_gains(REAL["gains"], REAL["treated"], cost)
    print(f"\ncost c = {cost}")
    print(table.round(4).to_string())
    table.round(4).to_csv(os.path.join(RES_DIR, f"real_rules_cost{cost}_{CFG['VERSION']}.csv"))

info = REAL["info"]
for cost in CFG["COSTS"]:
    i = info[info["cost"] == cost]
    cols = {"meta-analytic mean": pd.DataFrame(list(i["treat_meta"])).mean()}
    for a in CFG["EB_ALPHAS"]:
        cols[f"EB α={a}"] = pd.DataFrame(list(i[f"treat_eb_{a}"])).mean()
    print(f"\ncost {cost}: share of training sets in which each cell is treated")
    print(pd.DataFrame(cols).rename(index=CELL_NAMES).round(2).to_string())

# %% [markdown]
# ### 10.3 Paired comparisons (real data, main cost)
#
# Difference in school-level gain (A − B), t-test across the 79 schools, Holm-adjusted over the
# comparisons shown.

# %%
PAIRS = [(MAIN_EB, "Meta-analytic mean"), (MAIN_EB, "Pooled CATE"), (MAIN_EB, "Treat all"),
         ("Pooled CATE", "Treat all"), ("Quantile-robust", "Pooled CATE"), ("Meta-analytic mean", "Pooled cell mean")]
PAIRED = paired_site_tests(SITE_TABLES[CFG["MAIN_COST"]], PAIRS)
print(PAIRED.round(4).to_string(index=False))
PAIRED.round(4).to_csv(os.path.join(RES_DIR, f"paired_real_{CFG['VERSION']}.csv"), index=False)

# %% [markdown]
# ### 10.4 Heterogeneity discovered by machine learning (held-out schools)
#
# Group average treatment effects by tercile of the out-of-school pooled CATE prediction (terciles
# formed within each held-out fold), with school-clustered 95% intervals, averaged over 5 fold
# assignments. On the semi-synthetic data (ρ = 1) the true group effects are known: the true top −
# bottom difference is printed for comparison, as a check that the procedure is not biased.

# %%
print(GATES.round(3).to_string(index=False))
print("\nsemi-synthetic check (ρ = 1)")
print(GATES_SIM.round(3).to_string(index=False))
GATES.round(4).to_csv(os.path.join(RES_DIR, f"gates_{CFG['VERSION']}.csv"), index=False)

# %% [markdown]
# ### 10.5 Semi-synthetic benchmark (true effects known)
#
# Cost c = `MAIN_COST`. `mean_true_gain` is the true gain per student in held-out schools;
# `share_negative_sites` the share of held-out schools where the rule truly loses; `harm_rate` the share
# of treated students whose true effect is negative.

# %%
SIM_TABLE = summarise_sim(SIM)
print(SIM_TABLE.round(4).to_string())
SIM_TABLE.round(4).to_csv(os.path.join(RES_DIR, f"simulation_{CFG['VERSION']}.csv"))

calib = CALIB.groupby("rho")[["predicted", "realised"]].mean()
print("\nPredicted vs realised probability of a sign reversal in new schools (mean over cells and replicates)")
print(calib.round(3).to_string())

# %% [markdown]
# ### 10.6 Site-level conformal bounds
#
# Coverage of the lower bound (target ≥ 1 − α = 0.8) on held-out test schools, averaged over random
# partitions. On the semi-synthetic data (ρ = 1) the coverage of the true school gain is also shown.

# %%
conf = pd.concat({"real (estimated gain)": CONF_REAL.groupby("rule")[["bound", "coverage"]].mean(),
                  "semi-synthetic": CONF_SIM.groupby("rule")[["bound", "coverage", "coverage_true"]].mean()}, axis=1)
print(conf.loc[RULES].round(3).to_string())
conf.round(4).to_csv(os.path.join(RES_DIR, f"conformal_{CFG['VERSION']}.csv"))

# %% [markdown]
# ### 10.7 Figures

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
order = EFF.groupby("cell")["est"].count().index
for g in order:
    sub = EFF[EFF["cell"] == g].sort_values("est")
    axes[0].errorbar(sub["est"], np.arange(len(sub)) / len(sub) + g, xerr=1.96 * sub["se"], fmt="o", ms=2,
                     lw=0.5, alpha=0.6, label=CELL_NAMES[g])
axes[0].axvline(0, color="black", lw=0.6)
axes[0].set(title="School-level effect estimates by cell (95% intervals)", xlabel="effect (control-group SD)",
            yticks=[])
axes[0].legend(fontsize=7, loc="lower right")
m = MEAS.set_index("group")
axes[1].bar(np.arange(len(m)) - 0.2, m["observed_opposite"], 0.4, label="observed")
axes[1].bar(np.arange(len(m)) + 0.2, m["expected_opposite_if_homogeneous"], 0.4, label="expected if homogeneous")
axes[1].set_xticks(np.arange(len(m)))
axes[1].set_xticklabels(m.index, rotation=20, ha="right", fontsize=7)
axes[1].set(title="Share of schools with an opposite-sign estimate", ylabel="share of schools")
axes[1].legend(fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, f"measurement_{CFG['VERSION']}.png"), dpi=150, bbox_inches="tight")
plt.show()

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for ax, metric, title in zip(axes, ["mean_true_gain", "share_negative_sites", "harm_rate"],
                             ["True gain per student (held-out schools)", "Share of schools with true loss",
                              "Harm rate among treated students"]):
    for name in RULES:
        v = SIM_TABLE.xs(name, level="rule")[metric]
        ax.plot(v.index, v.values, marker="o", ms=4, label=name)
    ax.set(title=title, xlabel="cross-site heterogeneity ρ")
axes[0].axhline(0, color="black", lw=0.6)
axes[0].legend(fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, f"simulation_{CFG['VERSION']}.png"), dpi=150, bbox_inches="tight")
plt.show()
