"""
bootstrap_kappa_ci.py
Computes 95% bootstrap confidence intervals for all 6 kappa pairs.
Outputs a table ready to paste into the paper.
"""

import csv, sys, random
from pathlib import Path
from sklearn.metrics import cohen_kappa_score

ANNOTATION_SHEET = Path("gold_set/annotation_sheet.csv")
CSV_GPT5         = Path("gold_annotation_results/_summary.csv")
CSV_4OMINI       = Path("gold_annotation_results_4omini/_summary.csv")

SEED = 42
N_BOOT = 2000


def load_annotation_sheet(path):
    c_arc, c_conf, d_arc, d_conf = {}, {}, {}, {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            gid = int(row["gold_id"])
            ca = row.get("annotator_c_arc", "").strip().lower()
            cc = row.get("annotator_c_conflict", "").strip().lower()
            da = row.get("annotator_d_arc", "").strip().lower()
            dc = row.get("annotator_d_conflict", "").strip().lower()
            valid   = {"tragic","triumphant","cautionary","ironic","bittersweet",
                       "comedic","wondrous","horrific","didactic"}
            valid_c = {"man_vs_man","man_vs_nature","man_vs_self",
                       "man_vs_society","man_vs_supernatural","man_vs_fate"}
            if ca in valid:   c_arc[gid]  = ca
            if cc in valid_c: c_conf[gid] = cc
            if da in valid:   d_arc[gid]  = da
            if dc in valid_c: d_conf[gid] = dc
    return c_arc, c_conf, d_arc, d_conf


def load_model_csv(path):
    arcs, confs = {}, {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            gid = int(row["gold_id"])
            a = row.get("new_arc", "").strip().lower()
            c = row.get("new_conflict", "").strip().lower()
            if a and a not in ("uncertain","error",""):
                arcs[gid] = a
            if c and c not in ("uncertain","error",""):
                confs[gid] = c
    return arcs, confs


def bootstrap_kappa_ci(dict_a, dict_b, n_boot=N_BOOT, seed=SEED):
    rng = random.Random(seed)
    shared = sorted(set(dict_a) & set(dict_b))
    la = [dict_a[i] for i in shared]
    lb = [dict_b[i] for i in shared]
    n  = len(la)
    point = cohen_kappa_score(la, lb)

    boot_k = []
    for _ in range(n_boot):
        idx = [rng.randint(0, n-1) for _ in range(n)]
        sa = [la[i] for i in idx]
        sb = [lb[i] for i in idx]
        # skip if only one class present (kappa undefined)
        if len(set(sa)) < 2 or len(set(sb)) < 2:
            continue
        try:
            boot_k.append(cohen_kappa_score(sa, sb))
        except Exception:
            pass

    boot_k.sort()
    lo = boot_k[int(0.025 * len(boot_k))]
    hi = boot_k[int(0.975 * len(boot_k))]
    return point, lo, hi, n


def main():
    for p in [ANNOTATION_SHEET, CSV_GPT5, CSV_4OMINI]:
        if not p.exists():
            print(f"ERROR: {p} not found"); sys.exit(1)

    c_arc, c_conf, d_arc, d_conf = load_annotation_sheet(ANNOTATION_SHEET)
    gpt5_arc,  gpt5_conf  = load_model_csv(CSV_GPT5)
    mini_arc,  mini_conf  = load_model_csv(CSV_4OMINI)

    pairs = [
        ("C vs D (human ceiling)",   c_arc,    d_arc,    c_conf,    d_conf),
        ("C vs GPT-5.2",             c_arc,    gpt5_arc, c_conf,    gpt5_conf),
        ("D vs GPT-5.2",             d_arc,    gpt5_arc, d_conf,    gpt5_conf),
        ("C vs GPT-4o-mini",         c_arc,    mini_arc, c_conf,    mini_conf),
        ("D vs GPT-4o-mini",         d_arc,    mini_arc, d_conf,    mini_conf),
        ("GPT-4o-mini vs GPT-5.2",   mini_arc, gpt5_arc, mini_conf, gpt5_conf),
    ]

    print(f"\n  {'Pair':<30}  {'Arc k':>6}  {'95% CI':^13}  {'N':>4}  |  {'Conf k':>6}  {'95% CI':^13}  {'N':>4}")
    print(f"  {'-'*30}  {'-'*6}  {'-'*13}  {'-'*4}  |  {'-'*6}  {'-'*13}  {'-'*4}")

    results = []
    for label, da_arc, db_arc, da_conf, db_conf in pairs:
        ka, lo_a, hi_a, na = bootstrap_kappa_ci(da_arc, db_arc)
        kc, lo_c, hi_c, nc = bootstrap_kappa_ci(da_conf, db_conf)
        print(f"  {label:<30}  {ka:.3f}  [{lo_a:.3f}, {hi_a:.3f}]  {na:>4}  |  "
              f"{kc:.3f}  [{lo_c:.3f}, {hi_c:.3f}]  {nc:>4}")
        results.append((label, ka, lo_a, hi_a, na, kc, lo_c, hi_c, nc))

    print(f"\n  Bootstrap: {N_BOOT} resamples, seed={SEED}\n")
    return results


if __name__ == "__main__":
    main()
