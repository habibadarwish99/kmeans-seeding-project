"""Turn raw CSVs into every table and figure of the paper. Usage: python analysis/analyze.py [results_dir]"""
import os, sys, json, itertools
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

R = sys.argv[1] if len(sys.argv) > 1 else "results"
T, F = os.path.join(R, "tables"), os.path.join(R, "figures"); os.makedirs(T, exist_ok=True); os.makedirs(F, exist_ok=True)
INITS = ["random", "kpp", "kpar"]; LABEL = {"random": "Random", "kpp": "k-means++", "kpar": "k-means||"}
plt.rcParams.update({"figure.dpi": 150, "font.size": 9})

def tex_table(df, path, caption, label, bold_min_cols=()):
    """df -> LaTeX; bold the minimum within each group of columns passed as lists of column names."""
    d = df.copy()
    for cols in bold_min_cols:
        vals = d[list(cols)].astype(float)
        for i in d.index:
            m = vals.loc[i].min()
            for c in cols:
                s = f"{float(d.at[i, c]):.4g}"; d[c] = d[c].astype(object); d.at[i, c] = f"\\textbf{{{s}}}" if float(vals.at[i, c]) == m else s
    esc = lambda v: v.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#") if isinstance(v, str) and "\\" not in v and "$" not in v else v
    d.columns = [esc(c) if "$" not in str(c) else c for c in d.columns]
    for c in d.columns:
        if not pd.api.types.is_numeric_dtype(d[c]): d[c] = d[c].map(esc)
    body = d.to_latex(index=False, escape=False, float_format=lambda x: f"{x:.4g}")
    open(path, "w").write("\\begin{table}[t]\\centering\\small\n" + body + f"\\caption{{{caption}}}\\label{{{label}}}\\end{{table}}\n")

# ------------------------------------------------------------ main results
mp = os.path.join(R, "main_raw.csv")
if os.path.exists(mp):
    m = pd.read_csv(mp); m["dist_total"] = m.dist_seed + m.dist_lloyd
    inst = (m.groupby(["dataset", "k", "init"]).agg(final_cost=("final_cost", "median"), seed_cost=("seed_cost", "median"), iters=("iters", "median"),
            t_seed=("t_seed_ms", "median"), t_total=("t_total_ms", "median"), t_iqr=("t_total_iqr_ms", "median"),
            dist_seed=("dist_seed", "median"), dist_total=("dist_total", "median"), maxrss_mb=("maxrss_kb", lambda v: np.median(v) / 1024)).reset_index())
    inst.to_csv(os.path.join(T, "main_instances_long.csv"), index=False)
    wide = inst.pivot(index=["dataset", "k"], columns="init", values=["final_cost", "iters", "t_total"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]; wide = wide.reset_index(); wide.to_csv(os.path.join(T, "main_wide.csv"), index=False)
    # compact paper table: cost and total time per init, best in bold
    SIGNIF = {}   # filled after the Wilcoxon block below; the table is written afterwards
    pt = wide[["dataset", "k"] + [f"final_cost_{i}" for i in INITS] + [f"t_total_{i}" for i in INITS]].copy()
    # Wilcoxon signed-rank across instances (dataset,k), on per-instance medians
    rows = []
    for metric in ["final_cost", "seed_cost", "iters", "t_seed", "t_total", "dist_seed", "dist_total"]:
        W = inst.pivot(index=["dataset", "k"], columns="init", values=metric)
        for a_, b_ in [("kpp", "random"), ("kpar", "random"), ("kpar", "kpp")]:
            x, y = W[a_].values, W[b_].values; diff = x - y
            p = wilcoxon(x, y).pvalue if np.any(diff != 0) and len(x) >= 5 else np.nan
            rows.append(dict(metric=metric, A=LABEL[a_], B=LABEL[b_], n_instances=len(x), median_ratio_A_over_B=np.median(x / np.where(y == 0, np.nan, y)) if np.any(y != 0) else np.nan,
                             A_wins=int((x < y).sum()), p_value=p, significant_0_05=bool(p < 0.05) if p == p else False))
    wt = pd.DataFrame(rows); wt.to_csv(os.path.join(T, "wilcoxon.csv"), index=False)
    tex_table(wt, os.path.join(T, "wilcoxon.tex"), "Wilcoxon signed-rank tests over instances (ratio $<1$ favours A).", "tab:wilcoxon")
    def mark(metric, init):  # dagger = significantly better (lower) than Random across instances, Wilcoxon p < 0.05
        r = wt[(wt.metric == metric) & (wt.A == LABEL[init]) & (wt.B == "Random")]
        return "$^\\dagger$" if len(r) and bool(r.significant_0_05.iloc[0]) and float(r.median_ratio_A_over_B.iloc[0]) < 1 else ""
    ren = {**{f"final_cost_{i}": f"cost {LABEL[i]}{mark('final_cost', i) if i != 'random' else ''}" for i in INITS},
           **{f"t_total_{i}": f"ms {LABEL[i]}{mark('t_total', i) if i != 'random' else ''}" for i in INITS}}
    tex_table(pt.rename(columns=ren), os.path.join(T, "main_table.tex"),
              "Median final cost (SSE) and median total time (ms) over seeds; best per row in bold. $\\dagger$: significantly lower than Random across instances (Wilcoxon signed-rank, $p<0.05$, Table~\\ref{tab:wilcoxon}).",
              "tab:main", bold_min_cols=[[ren[f"final_cost_{i}"] for i in INITS], [ren[f"t_total_{i}"] for i in INITS]])
    # per-instance ratios for the instance/error analysis section
    ratios = wide[["dataset", "k"]].copy()
    for a_ in ["kpp", "kpar"]:
        ratios[f"cost_{a_}/random"] = wide[f"final_cost_{a_}"] / wide["final_cost_random"]
        ratios[f"time_{a_}/random"] = wide[f"t_total_{a_}"] / wide["t_total_random"]
        ratios[f"iters_{a_}/random"] = wide[f"iters_{a_}"] / wide["iters_random"]
    ratios.to_csv(os.path.join(T, "instance_ratios.csv"), index=False)
    # performance profiles (Dolan & More): fraction of instances within factor tau of the best
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
    for a_, (metric, title) in zip(ax, [("final_cost", "final cost"), ("t_total", "total time")]):
        W = inst.pivot(index=["dataset", "k"], columns="init", values=metric); ratio = W.div(W.min(axis=1), axis=0)
        taus = np.linspace(1, max(1.05, min(ratio.max().max(), 5)), 200)
        for i in INITS: a_.step(taus, [(ratio[i] <= t).mean() for t in taus], where="post", label=LABEL[i])
        a_.set_xlabel(r"factor $\tau$ of best"); a_.set_ylabel("fraction of instances"); a_.set_title(f"Performance profile: {title}"); a_.legend()
    fig.tight_layout(); fig.savefig(os.path.join(F, "perf_profile.pdf")); plt.close(fig)
    # cost distribution over seeds per dataset (variance matters for seeding)
    ds = sorted(m.dataset.unique()); fig, axs = plt.subplots(1, len(ds), figsize=(2.6 * len(ds), 2.8), squeeze=False)
    kmax = m.k.max()
    for a_, d_ in zip(axs[0], ds):
        sub = m[(m.dataset == d_) & (m.k == kmax)]
        a_.boxplot([sub[sub.init == i].final_cost.values for i in INITS], tick_labels=[LABEL[i] for i in INITS]); a_.set_title(f"{d_} (k={kmax})", fontsize=8)
        a_.tick_params(axis="x", labelrotation=30)
    axs[0][0].set_ylabel("final cost over seeds"); fig.tight_layout(); fig.savefig(os.path.join(F, "cost_boxplots.pdf")); plt.close(fig)

    # ---- instance groups (requirement 10): dataset family, dimensionality, and how much variance k clusters explain
    INFO = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "dataset_info.json"))) if os.path.exists(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "dataset_info.json")) else {}
    REAL = {"covtype", "mnist", "satimage", "letter", "pendigits"}
    g = ratios.copy(); g["family"] = np.where(g.dataset.isin(REAL), "real", "synthetic")
    dmap = m.groupby("dataset").d.first(); g["d"] = g.dataset.map(dmap); g["dim"] = np.where(g.d > 20, "d>20", "d<=20")
    if INFO:
        tss = g.dataset.map(lambda x: INFO.get(x, {}).get("total_ss", np.nan))
        g["explained_var_kpp"] = 1 - wide.final_cost_kpp.values / tss.values
    g.to_csv(os.path.join(T, "instance_ratios_grouped.csv"), index=False)
    cols = [c for c in g.columns if "/random" in c]
    for key in ["family", "dim"]:
        gg = g.groupby(key)[cols].median().reset_index(); gg.insert(1, "n_instances", g.groupby(key).size().values)
        gg.to_csv(os.path.join(T, f"groups_by_{key}.csv"), index=False)
    # operation counts vs time: why does an algorithm win? (hardware-independent second measure)
    fig, ax = plt.subplots(figsize=(3.6, 3))
    for i in INITS:
        sub = inst[inst.init == i]; ax.loglog(sub.dist_total, sub.t_total, "o", ms=3, label=LABEL[i])
    ax.set_xlabel("distance evaluations (seeding + Lloyd)"); ax.set_ylabel("total time (ms)"); ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(os.path.join(F, "ops_vs_time.pdf")); plt.close(fig)

# ------------------------------------------------------------ library baseline (OpenCV cv::kmeans)
bp = os.path.join(R, "baseline_raw.csv")
if os.path.exists(bp):
    b = pd.read_csv(bp); b["time_ratio_cv_over_ours"] = b.t_cv_ms / b.t_ours_ms; b["cost_rel_diff"] = (b.cost_cv - b.cost_ours).abs() / b.cost_ours
    b["us_per_iter_ours"] = 1000 * b.t_ours_ms / b.iters_ours
    eng = b[b.kind == "engine"].groupby(["dataset", "k"]).agg(iters=("iters_ours", "median"), t_ours_ms=("t_ours_ms", "median"), t_cv_ms=("t_cv_ms", "median"),
            t_ours_iqr=("t_ours_iqr_ms", "median"), t_cv_iqr=("t_cv_iqr_ms", "median"), ratio_cv_over_ours=("time_ratio_cv_over_ours", "median"),
            max_cost_rel_diff=("cost_rel_diff", "max")).reset_index()
    eng.to_csv(os.path.join(T, "baseline_engine.csv"), index=False)
    tex_table(eng, os.path.join(T, "baseline_engine.tex"), "Lloyd engine vs OpenCV \\texttt{cv::kmeans}, same start, run to the same fixed point; median over seeds (ms). Ratio $>1$: OpenCV slower.", "tab:baseline")
    e2e = b[b.kind.str.startswith("e2e")].groupby(["dataset", "k", "kind"]).agg(cost_ours=("cost_ours", "median"), cost_cv=("cost_cv", "median"),
            t_ours_ms=("t_ours_ms", "median"), t_cv_ms=("t_cv_ms", "median")).reset_index()
    e2e["cost_cv_over_ours"] = e2e.cost_cv / e2e.cost_ours; e2e.to_csv(os.path.join(T, "baseline_e2e.csv"), index=False)
    rows = []
    for kind, gdf in e2e.groupby("kind"):
        W = gdf.pivot(index=["dataset", "k"], columns="kind", values="cost_cv_over_ours")
        p = wilcoxon(gdf.cost_cv.values, gdf.cost_ours.values).pvalue if len(gdf) >= 5 and np.any(gdf.cost_cv.values != gdf.cost_ours.values) else np.nan
        rows.append(dict(kind=kind, n_instances=len(gdf), median_cost_ratio_cv_over_ours=gdf.cost_cv_over_ours.median(), p_value_cost=p))
    pd.DataFrame(rows).to_csv(os.path.join(T, "baseline_e2e_summary.csv"), index=False)

# ------------------------------------------------------------ ablation
ap_ = os.path.join(R, "ablation_raw.csv")
if os.path.exists(ap_):
    a = pd.read_csv(ap_); a["level"] = a["level"] if "level" in a else np.nan
    a["level"] = a["level"].fillna(-1).astype(str)   # NaN would silently drop rows in groupby (pandas>=3)
    g = a.groupby(["factor", "dataset", "level", "lf", "rounds", "recluster"]).agg(final_cost=("final_cost", "median"), seed_cost=("seed_cost", "median"),
            t_seed=("t_seed_ms", "median"), t_total=("t_total_ms", "median"), iters=("iters", "median"), dist_seed=("dist_seed", "median")).reset_index()
    g.to_csv(os.path.join(T, "ablation.csv"), index=False)
    fig, axs = plt.subplots(2, 2, figsize=(7, 5))
    for col, fac in enumerate(["rounds", "lf"]):
        s_ = g[g.factor == fac]
        for d_, sd in s_.groupby("dataset"):
            sd = sd.sort_values(fac)
            axs[0][col].plot(sd[fac], sd.seed_cost / sd.seed_cost.min(), marker="o", label=d_)
            axs[1][col].plot(sd[fac], sd.t_seed, marker="o", label=d_)
        axs[0][col].set_ylabel("seed cost / best in sweep"); axs[1][col].set_ylabel("seeding time (ms)"); axs[1][col].set_yscale("log")
        axs[1][col].set_xlabel("rounds r" if fac == "rounds" else r"oversampling $\ell/k$"); axs[0][col].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(F, "ablation_kpar.pdf")); plt.close(fig)
    rc = g[g.factor.isin(["recluster_wkpp", "recluster_wrand"])]
    if len(rc):
        W = rc.pivot(index="dataset", columns="factor", values=["seed_cost", "final_cost", "t_seed"]); W.columns = [f"{a_}_{b_}" for a_, b_ in W.columns]
        W["seed_cost_ratio_wrand/wkpp"] = W.seed_cost_recluster_wrand / W.seed_cost_recluster_wkpp
        W["final_cost_ratio_wrand/wkpp"] = W.final_cost_recluster_wrand / W.final_cost_recluster_wkpp
        W.reset_index().to_csv(os.path.join(T, "ablation_recluster.csv"), index=False)
        tex_table(W.reset_index()[["dataset", "seed_cost_ratio_wrand/wkpp", "final_cost_ratio_wrand/wkpp"]], os.path.join(T, "ablation_recluster.tex"),
                  "Ablation: replacing the weighted $k$-means++ recluster step of $k$-means$\\|$ by weight-proportional sampling (ratio $>1$: worse without the $D^2$ step).", "tab:abl-recluster")
    tl = g[g.factor.str.startswith("tol_")].copy()
    if len(tl):
        tl["init"] = tl.factor.str.replace("tol_", ""); tl["tol"] = tl.level.astype(float)
        fig, axs = plt.subplots(1, 2, figsize=(7, 2.8))
        piv = tl.groupby(["tol", "init"])[["final_cost", "iters"]].median()
        for init in INITS:
            sub = tl[tl.init == init].groupby("tol").agg(final_cost=("final_cost", "median"), iters=("iters", "median")).reset_index()
            ref = tl[tl.init == "random"].groupby("tol").final_cost.median()
            axs[0].semilogx(sub.tol, sub.final_cost.values / ref.reindex(sub.tol).values, marker="o", label=LABEL[init]); axs[1].semilogx(sub.tol, sub.iters, marker="o", label=LABEL[init])
        axs[0].set_xlabel("Lloyd stopping tolerance"); axs[0].set_ylabel("median cost / Random cost"); axs[1].set_xlabel("Lloyd stopping tolerance"); axs[1].set_ylabel("median iterations")
        axs[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(F, "ablation_tol.pdf")); plt.close(fig)

# ------------------------------------------------------------ scaling (theory link, requirement 8)
THEORY = {"seed": {"random": (0, "O(kd): no pass over the data"), "kpp": (1, "O(nkd)"), "kpar": (1, "O(r*l*n*d) = O(nkd) with r,l/k fixed")},
          "total": {"random": (1, "O(nkd) per Lloyd iteration"), "kpp": (1, "O(nkd) per Lloyd iteration"), "kpar": (1, "O(nkd) per Lloyd iteration")}}
def scaling_block(path, xcol, tag, xlabel, theory_k=False):
    if not os.path.exists(path): return
    s = pd.read_csv(path); s["dist_total"] = s.dist_seed + s.dist_lloyd
    g = s.groupby(["init", xcol]).agg(t_seed=("t_seed_ms", "median"), t_lloyd=("t_lloyd_ms", "median"), t_total=("t_total_ms", "median"),
                                      dist_seed=("dist_seed", "median"), iters=("iters", "median")).reset_index()
    g.to_csv(os.path.join(T, f"{tag}.csv"), index=False)
    fig, axs = plt.subplots(1, 3, figsize=(10, 2.9)); slopes = []
    for a_, col, title in [(axs[0], "t_seed", "seeding time (ms)"), (axs[1], "t_total", "total time (ms)"), (axs[2], "dist_seed", "seeding distance evaluations")]:
        for i in INITS:
            sub = g[g.init == i].sort_values(xcol); sub = sub[sub[col] > 0]
            if len(sub) == 0: continue
            a_.loglog(sub[xcol], sub[col], marker="o", label=LABEL[i])
            if len(sub) >= 2:
                sl = np.polyfit(np.log(sub[xcol]), np.log(sub[col]), 1)[0]
                th = THEORY["seed" if col != "t_total" else "total"][i]
                if xcol == "k" and i == "random" and col != "t_total": th = (1, "O(kd) (+O(k^2) duplicate check)")
                slopes.append(dict(measure=col, init=LABEL[i], x=xcol, measured_loglog_slope=round(sl, 3), theoretical_slope=th[0], theory=th[1]))
        xs = sorted(g[xcol].unique()); ref = g[g.init == "kpp"].sort_values(xcol)[col].iloc[0]
        a_.loglog(xs, [ref * x / xs[0] for x in xs], "k:", label="slope 1"); a_.set_xlabel(xlabel); a_.set_title(title, fontsize=8)
    axs[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(F, f"{tag}.pdf")); plt.close(fig)
    pd.DataFrame(slopes).to_csv(os.path.join(T, f"{tag}_slopes.csv"), index=False)
scaling_block(os.path.join(R, "scaling_raw.csv"), "n", "scaling", "n (points)")
scaling_block(os.path.join(R, "scaling_k_raw.csv"), "k", "scaling_k", "k (clusters)")
print("tables ->", T, "| figures ->", F)
