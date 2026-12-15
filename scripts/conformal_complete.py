"""Pelengkap analisis: validitas terhadap teori Beta dan aturan PAC untuk metode berambang tunggal, dan kepekaan terhadap ukuran data kalibrasi.

V. Split acak separuh-separuh rekaman TEST (1.000 kali, model utama seed 42). Metode berambang tunggal memiliki jaminan pada kuantitas yang
   dikalibrasinya: M1 (pooled) dan APS dan RAPS pada coverage pasangan (rekaman, kelas positif) gabungan, clustered pada tiap kelompok kelas,
   M2 (per-class) pada tiap kelas. Teori: coverage bersyarat kalibrasi ~ Beta(k, n+1-k), k = ⌈(n+1)(1-α)⌉; coverage uji ~ Beta-Binomial(m, k, n+1-k).
   Dilaporkan rata-rata dan simpangan baku empiris, nilainya menurut teori pada split yang sama, bagian split dengan coverage < 1-α (empiris dan teori),
   dan ukuran set. Aturan PAC (δ = 0,1): k_δ menggantikan k. Pasangan dalam satu rekaman tidak bebas dan ada selisih ties, sehingga teori hanya pendekatan.
N. Ukuran data kalibrasi: n rekaman acak dari VAL_B, 200 pengulangan, semua metode, evaluasi TEST, alpha 0,10.
Tanpa pelatihan ulang dan tanpa penyetelan.

Jalankan:  .venv/Scripts/python.exe scripts/conformal_complete.py
Keluaran:  results/metrics/c0_resnet1d18_crop250_v1/conformal_comparison/{validity_single_threshold,calibration_size}.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from conformal_comparison import METHODS, RUN, sets_for  # noqa: E402
from ecgdig.config import code_fingerprint  # noqa: E402
from ecgdig.eval.validity import pac_rank  # noqa: E402
from ecgdig.models.conformal import conformal_rank  # noqa: E402
from ecgdig.models.conformal_baselines import RAPS_K_REG, RAPS_LAMBDA, cluster_classes, mass_scores  # noqa: E402
from ecgdig.models.temperature import apply_temperature, fit_temperature  # noqa: E402
from ecgdig.runlog import log_test_access  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/metrics" / RUN / "conformal_comparison"
SEED, SEED_SPLIT, N_SPLITS, DELTA = 42, 11, 1000, 0.10


def groups_and_scores(method, p):
    """Skor (N, K) dan daftar kelompok kelas (satu ambang per kelompok)."""
    if method == "APS":
        return mass_scores(p), None
    if method == "RAPS":
        return mass_scores(p, RAPS_LAMBDA, RAPS_K_REG), None
    return 1.0 - p, None


def one_split(method, pc, yc, pt, yt, alpha):
    """Daftar (rule, n, k, cakupan uji, m, ukuran set) per kuantitas terjamin; rule ∈ standard, pac."""
    s_c, s_t = groups_and_scores(method, pc)[0], groups_and_scores(method, pt)[0]
    if method == "M2":
        grp = [[k] for k in range(5)]
    elif method == "Clustered":
        lab = cluster_classes(pc, yc, 2)
        grp = [list(np.flatnonzero(lab == c)) for c in np.unique(lab)]
    else:
        grp = [list(range(5))]
    out = []
    for rule in ("standard", "pac"):
        qs = np.full(5, np.inf)
        for g in grp:
            sc = np.sort(s_c[:, g][yc[:, g]])
            n = sc.size
            k = conformal_rank(n, alpha) if rule == "standard" else pac_rank(n, alpha, DELTA)
            q = np.inf if k > n else sc[k - 1]
            qs[g] = q
        hits = s_t <= qs[None, :]
        for g in grp:
            n = int(yc[:, g].sum())
            k = conformal_rank(n, alpha) if rule == "standard" else pac_rank(n, alpha, DELTA)
            pos = yt[:, g]
            m = int(pos.sum())
            out.append((rule, n, k, hits[:, g][pos].mean(), m, hits.sum(1).mean()))
    return out


def main() -> None:
    log_test_access(ROOT / "results/analyses/TEST_ACCESS_LOG.md", Path(RUN + "__local"), "bc7ff884924c", code_fingerprint(),
                    "validitas teori Beta, aturan PAC dan ukuran kalibrasi untuk semua metode pada TEST/VAL_B")
    d = np.load(ROOT / "results/inferences" / RUN / f"seed_{SEED}" / "preds.npz")
    T = fit_temperature(d["logits_VAL_A"], d["y_VAL_A"])
    pA, pB, pT = (apply_temperature(d[f"logits_{P}"], T) for P in ("VAL_A", "VAL_B", "TEST"))
    yB, yT = d["y_VAL_B"].astype(bool), d["y_TEST"].astype(bool)
    n = len(pT)
    rng = np.random.default_rng(SEED_SPLIT)
    perms = [rng.permutation(n) for _ in range(N_SPLITS)]
    rows = []
    for alpha in (0.10, 0.20):
        for method in ("M1", "APS", "RAPS", "Clustered", "M2"):
            acc = {}
            for perm in perms:
                cal, te = perm[: n // 2], perm[n // 2:]
                for rule, nc, k, cov, m, size in one_split(method, pT[cal], yT[cal], pT[te], yT[te], alpha):
                    a = acc.setdefault(rule, {"cov": [], "tm": [], "tv": [], "tb": [], "size": []})
                    a["cov"].append(cov)
                    if k <= nc:
                        bb = stats.betabinom(m, k, nc + 1 - k)
                        a["tm"].append(bb.mean() / m); a["tv"].append(bb.var() / m**2)
                        a["tb"].append(bb.cdf(int(np.ceil(m * (1 - alpha) - 1e-9)) - 1))
                    else:
                        a["tm"].append(1.0); a["tv"].append(0.0); a["tb"].append(0.0)
                    a["size"].append(size)
            for rule, a in acc.items():
                cov = np.array(a["cov"])
                rows.append({"alpha": alpha, "method": method, "rule": rule, "emp_mean": cov.mean(), "theory_mean": np.mean(a["tm"]),
                             "emp_sd": cov.std(ddof=1), "theory_sd": float(np.sqrt(np.mean(a["tv"]) + np.var(a["tm"]))),
                             "emp_p_below": float((cov < 1 - alpha).mean()), "theory_p_below": float(np.mean(a["tb"])), "set_size": float(np.mean(a["size"]))})
            print("V", alpha, method, flush=True)
    pd.DataFrame(rows).round(4).to_csv(OUT / "validity_single_threshold.csv", index=False)

    # N. ukuran data kalibrasi
    rng = np.random.default_rng(23)
    rows = []
    for ncal in (100, 200, 400, 800, len(pB)):
        res = {m: [] for m in METHODS}
        for _ in range(200 if ncal < len(pB) else 1):
            idx = rng.choice(len(pB), ncal, replace=False)
            for m in METHODS:
                h = sets_for(m, pA, pB[idx], pT, yB[idx], 0.10)
                res[m].append((np.mean([h[yT[:, k], k].mean() for k in range(5)]), h.sum(1).mean()))
        for m, v in res.items():
            v = np.array(v)
            rows.append({"n_cal": ncal, "method": m, "cov_avg": v[:, 0].mean(), "cov_sd": v[:, 0].std(ddof=1) if len(v) > 1 else np.nan,
                         "p_below_target": float((v[:, 0] < 0.9).mean()) if len(v) > 1 else np.nan, "set_size": v[:, 1].mean()})
        print("N", ncal, flush=True)
    cs = pd.DataFrame(rows).round(4)
    cs.to_csv(OUT / "calibration_size.csv", index=False)
    print(pd.read_csv(OUT / "validity_single_threshold.csv").to_string(index=False))
    print(cs.pivot(index="method", columns="n_cal", values="cov_avg").to_string())
    print(cs.pivot(index="method", columns="n_cal", values="cov_sd").to_string())
    print(cs.pivot(index="method", columns="n_cal", values="set_size").to_string())


if __name__ == "__main__":
    main()
