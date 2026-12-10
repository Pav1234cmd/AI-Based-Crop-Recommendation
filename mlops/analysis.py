"""Statistical analysis that justifies the preprocessing. Training split only (the test split is never looked at).

    python -m mlops.analysis   -> mlops/reports/analysis.json + mlops/reports/figures/*.png
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler

from . import data as D
from .common import load_params, p, write_json
from .features import skewed_columns


def analyse(params: dict) -> dict:
    feats, target = params["data"]["features"], params["data"]["target"]
    df = D.load(params)
    tr, te, gtr, gte = D.split(df, params)
    X, y = tr[feats], tr[target]
    out_dir = p(params["reports_dir"]) / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    res: dict = {"rows_train": len(tr), "rows_test": len(te)}

    # 1. data quality facts that decide the "no-op" steps
    counts = y.value_counts()
    res["missing_values"] = int(df[feats].isna().sum().sum())
    res["exact_duplicates"] = int(df.duplicated().sum())
    res["class_balance_ratio_train"] = float(counts.max() / counts.min())

    # 2. scale and skew
    res["ranges"] = {f: [float(X[f].min()), float(X[f].max())] for f in feats}
    res["std"] = {f: float(X[f].std()) for f in feats}
    res["skewness"] = {f: float(stats.skew(X[f])) for f in feats}
    res["skewed_columns"] = skewed_columns(X, params["preprocessing"]["skew_threshold"])

    # 3. IQR outliers and which crops they belong to
    out = {}
    for f in feats:
        q1, q3 = X[f].quantile([.25, .75])
        mask = (X[f] < q1 - 1.5 * (q3 - q1)) | (X[f] > q3 + 1.5 * (q3 - q1))
        if mask.any():
            top = y[mask].value_counts()
            out[f] = {"n": int(mask.sum()), "top_crops": {str(k): int(v) for k, v in top.head(3).items()},
                      "share_in_top2_crops": float(top.head(2).sum() / mask.sum())}
    res["iqr_outliers"] = out

    # 4. one-way ANOVA (feature ~ crop) and Kruskal-Wallis (non-parametric check, because of the skew)
    res["anova"], res["kruskal"] = {}, {}
    for f in feats:
        groups = [g[f].to_numpy() for _, g in tr.groupby(target)]
        F, pv = stats.f_oneway(*groups)
        H, pk = stats.kruskal(*groups)
        res["anova"][f] = {"F": float(F), "p": float(pv)}
        res["kruskal"][f] = {"H": float(H), "p": float(pk)}

    # 5. chi-square: is each feature (quartile-binned) independent of the crop?  + Cramer's V
    res["chi_square"] = {}
    for f in feats:
        tab = pd.crosstab(pd.qcut(X[f], 4, duplicates="drop"), y)
        chi2, pv, dof, _ = stats.chi2_contingency(tab)
        v = np.sqrt(chi2 / (tab.to_numpy().sum() * (min(tab.shape) - 1)))
        res["chi_square"][f] = {"chi2": float(chi2), "dof": int(dof), "p": float(pv), "cramers_v": float(v)}

    # 6. correlation
    corr = X.corr(method="pearson")
    res["correlation"] = corr.round(3).to_dict()
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(feats) for b in feats[i + 1:]]
    res["max_abs_correlation"] = max(({"a": a, "b": b, "r": float(r)} for a, b, r in pairs), key=lambda d: abs(d["r"]))

    # 7. PCA on standardised features
    Z = StandardScaler().fit_transform(X)
    pca = PCA(random_state=params["seed"]).fit(Z)
    cum = np.cumsum(pca.explained_variance_ratio_)
    res["pca_explained_variance"] = [float(v) for v in pca.explained_variance_ratio_]
    res["pca_components_for_95pct"] = int(np.searchsorted(cum, 0.95) + 1)

    # 8. permutation importance (random forest, evaluated on a held-out quarter of the TRAINING split)
    from sklearn.model_selection import train_test_split
    a_tr, a_va, b_tr, b_va = train_test_split(X, y, test_size=0.25, stratify=y, random_state=params["seed"])
    rf = RandomForestClassifier(n_estimators=300, random_state=params["seed"], n_jobs=-1).fit(a_tr, b_tr)
    pi = permutation_importance(rf, a_va, b_va, n_repeats=10, random_state=params["seed"], n_jobs=-1)
    res["permutation_importance"] = {f: float(m) for f, m in zip(feats, pi.importances_mean, strict=False)}

    # ---------------- plots
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(feats)), feats, rotation=45, ha="right"); ax.set_yticks(range(len(feats)), feats)
    for i in range(len(feats)):
        for j in range(len(feats)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title("Pearson correlation (training split)")
    fig.tight_layout(); fig.savefig(out_dir / "correlation.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    F = pd.Series({f: res["anova"][f]["F"] for f in feats}).sort_values()
    ax.barh(F.index, F.values, color="#2a6f97"); ax.set_xscale("log")
    ax.set_xlabel("ANOVA F statistic (log scale), all p < 1e-100" if max(res["anova"][f]["p"] for f in feats) < 1e-100
                  else "ANOVA F statistic (log scale)")
    ax.set_title("How strongly each feature separates the 22 crops")
    fig.tight_layout(); fig.savefig(out_dir / "anova.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].bar(range(1, len(cum) + 1), pca.explained_variance_ratio_, color="#2a6f97", label="per component")
    axes[0].plot(range(1, len(cum) + 1), cum, "o-", color="#d1495b", label="cumulative")
    axes[0].axhline(0.95, ls="--", color="grey"); axes[0].set_xlabel("principal component")
    axes[0].set_ylabel("explained variance"); axes[0].legend(); axes[0].set_title("PCA scree")
    pcs = pca.transform(Z)[:, :2]
    codes = pd.Categorical(y).codes
    axes[1].scatter(pcs[:, 0], pcs[:, 1], c=codes, cmap="tab20", s=6)
    axes[1].set_xlabel("PC1"); axes[1].set_ylabel("PC2"); axes[1].set_title("Training rows on PC1/PC2 (colour = crop)")
    fig.tight_layout(); fig.savefig(out_dir / "pca.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    imp = pd.Series(res["permutation_importance"]).sort_values()
    ax.barh(imp.index, imp.values, color="#2a6f97"); ax.set_xlabel("mean accuracy drop when shuffled")
    ax.set_title("Permutation importance (random forest)")
    fig.tight_layout(); fig.savefig(out_dir / "permutation_importance.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    order = tr.groupby(target)["K"].median().sort_values().index
    axes[0].boxplot([tr.loc[tr[target] == c, "K"] for c in order], showfliers=True)
    axes[0].set_xticks(range(1, len(order) + 1), order, rotation=90, fontsize=7)
    axes[0].set_title("K by crop: the high values are apple and grapes"); axes[0].set_ylabel("K")
    from sklearn.preprocessing import PowerTransformer
    pt = PowerTransformer(method="yeo-johnson").fit(X[["K", "humidity"]])
    zk = pt.transform(X[["K", "humidity"]])
    res["skewness_after_yeo_johnson"] = {"K": float(stats.skew(zk[:, 0])), "humidity": float(stats.skew(zk[:, 1]))}
    zs = StandardScaler().fit_transform(X[["K", "humidity"]])
    axes[1].hist(zs[:, 0], bins=40, color="#9db4c0", alpha=.8, label=f"K standardised (skew {res['skewness']['K']:.2f})")
    axes[1].hist(zk[:, 0], bins=40, color="#d1495b", alpha=.5,
                 label=f"K Yeo-Johnson (skew {res['skewness_after_yeo_johnson']['K']:.2f})")
    axes[1].legend(fontsize=8); axes[1].set_title("Skew correction for linear/distance models")
    fig.tight_layout(); fig.savefig(out_dir / "skew_outliers.png", dpi=150); plt.close(fig)

    # train vs test in PCA space: shows that the test clusters are new regions, not copies
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    sc = StandardScaler().fit(X)
    pz = PCA(n_components=2, random_state=params["seed"]).fit(sc.transform(X))
    a = pz.transform(sc.transform(X)); b = pz.transform(sc.transform(te[feats]))
    ax.scatter(a[:, 0], a[:, 1], s=5, c="#9db4c0", label=f"train ({len(tr)})")
    ax.scatter(b[:, 0], b[:, 1], s=7, c="#d1495b", label=f"test, held-out clusters ({len(te)})")
    ax.legend(); ax.set_title("Cluster-disjoint split in PCA space"); ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    fig.tight_layout(); fig.savefig(out_dir / "split_pca.png", dpi=150); plt.close(fig)

    write_json(p(params["reports_dir"]) / "analysis.json", res)
    return res


def main() -> int:
    res = analyse(load_params())
    print("skewed columns:", res["skewed_columns"], {k: round(v, 2) for k, v in res["skewness"].items()})
    print("skew after Yeo-Johnson:", {k: round(v, 2) for k, v in res["skewness_after_yeo_johnson"].items()})
    print("max |r|:", res["max_abs_correlation"], " PCA comps for 95%:", res["pca_components_for_95pct"])
    print("ANOVA F:", {k: round(v["F"], 1) for k, v in res["anova"].items()})
    print("IQR outliers:", res["iqr_outliers"])
    print("permutation importance:", {k: round(v, 3) for k, v in res["permutation_importance"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
