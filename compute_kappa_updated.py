"""
compute_kappa_updated.py
Reads corrected human annotations from gold_set/annotation_sheet.csv
(annotator_c_arc, annotator_c_conflict, annotator_d_arc, annotator_d_conflict)
and model annotations from the two _summary.csv files.

Computes Cohen's kappa for every pair:
  human C vs human D      (inter-human ceiling)
  human C vs GPT-5.2
  human D vs GPT-5.2
  human C vs GPT-4o-mini
  human D vs GPT-4o-mini
  GPT-4o-mini vs GPT-5.2  (cross-model, same prompt)
"""

import csv
import sys
from pathlib import Path
from sklearn.metrics import cohen_kappa_score

ANNOTATION_SHEET = Path("gold_set/annotation_sheet.csv")
CSV_GPT5         = Path("gold_annotation_results/_summary.csv")
CSV_4OMINI       = Path("gold_annotation_results_4omini/_summary.csv")


# ── Loaders ────────────────────────────────────────────────────────────────────

def load_annotation_sheet(path):
    """Returns four dicts: {gold_id: label} for C-arc, C-conflict, D-arc, D-conflict."""
    c_arc, c_conf, d_arc, d_conf = {}, {}, {}, {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            gid = int(row["gold_id"])
            ca = row.get("annotator_c_arc", "").strip().lower()
            cc = row.get("annotator_c_conflict", "").strip().lower()
            da = row.get("annotator_d_arc", "").strip().lower()
            dc = row.get("annotator_d_conflict", "").strip().lower()
            valid = {"tragic","triumphant","cautionary","ironic",
                     "bittersweet","comedic","wondrous","horrific","didactic"}
            valid_c = {"man_vs_man","man_vs_nature","man_vs_self",
                       "man_vs_society","man_vs_supernatural","man_vs_fate"}
            if ca in valid:   c_arc[gid]  = ca
            if cc in valid_c: c_conf[gid] = cc
            if da in valid:   d_arc[gid]  = da
            if dc in valid_c: d_conf[gid] = dc
    return c_arc, c_conf, d_arc, d_conf


def load_model_csv(path):
    """Returns {gold_id: (arc, conflict)} from a _summary.csv."""
    arcs, confs = {}, {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            gid = int(row["gold_id"])
            a = row.get("new_arc", "").strip().lower()
            c = row.get("new_conflict", "").strip().lower()
            if a and a not in ("uncertain", "error", ""):
                arcs[gid] = a
            if c and c not in ("uncertain", "error", ""):
                confs[gid] = c
    return arcs, confs


# ── Kappa helper ───────────────────────────────────────────────────────────────

def interp(k):
    if k >= 0.80: return "almost perfect"
    if k >= 0.60: return "substantial"
    if k >= 0.40: return "moderate"
    if k >= 0.20: return "fair"
    return "slight/poor"


def kappa_pair(name_a, name_b, dict_a, dict_b, task):
    shared = sorted(set(dict_a) & set(dict_b))
    la = [dict_a[i] for i in shared]
    lb = [dict_b[i] for i in shared]
    n  = len(la)
    if n < 5:
        print(f"  {task:<15}  {name_a} vs {name_b}: only {n} shared stories — skip")
        return None
    k     = cohen_kappa_score(la, lb)
    agree = sum(a == b for a, b in zip(la, lb))
    print(f"  {task:<15}  {name_a:<14} vs {name_b:<14}  "
          f"N={n:3}  agree={agree}/{n} ({agree/n*100:.1f}%)  "
          f"kappa={k:.3f}  ({interp(k)})")
    return k


def section(title):
    print(f"\n{'='*72}")
    print(f"  {title}")
    print(f"{'='*72}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    for p in [ANNOTATION_SHEET, CSV_GPT5, CSV_4OMINI]:
        if not p.exists():
            print(f"ERROR: {p} not found"); sys.exit(1)

    c_arc, c_conf, d_arc, d_conf = load_annotation_sheet(ANNOTATION_SHEET)
    gpt5_arc,   gpt5_conf   = load_model_csv(CSV_GPT5)
    mini_arc,   mini_conf   = load_model_csv(CSV_4OMINI)

    print(f"\nLoaded: Annotator C = {len(c_arc)} arc / {len(c_conf)} conflict labels")
    print(f"Loaded: Annotator D = {len(d_arc)} arc / {len(d_conf)} conflict labels")
    print(f"Loaded: GPT-5.2     = {len(gpt5_arc)} arc / {len(gpt5_conf)} conflict labels")
    print(f"Loaded: GPT-4o-mini = {len(mini_arc)} arc / {len(mini_conf)} conflict labels")

    # ── 1. Human-human ceiling ─────────────────────────────────────────────────
    section("1. HUMAN–HUMAN CEILING  (annotator C vs annotator D)")
    k_cd_arc  = kappa_pair("C", "D", c_arc,  d_arc,  "arc")
    k_cd_conf = kappa_pair("C", "D", c_conf, d_conf, "conflict")

    # ── 2. GPT-5.2 vs humans ──────────────────────────────────────────────────
    section("2. GPT-5.2 vs HUMANS")
    k_c5_arc  = kappa_pair("C",     "GPT-5.2", c_arc,    gpt5_arc,  "arc")
    k_c5_conf = kappa_pair("C",     "GPT-5.2", c_conf,   gpt5_conf, "conflict")
    k_d5_arc  = kappa_pair("D",     "GPT-5.2", d_arc,    gpt5_arc,  "arc")
    k_d5_conf = kappa_pair("D",     "GPT-5.2", d_conf,   gpt5_conf, "conflict")

    # ── 3. GPT-4o-mini vs humans ──────────────────────────────────────────────
    section("3. GPT-4o-mini vs HUMANS")
    k_cm_arc  = kappa_pair("C",     "4o-mini",  c_arc,    mini_arc,  "arc")
    k_cm_conf = kappa_pair("C",     "4o-mini",  c_conf,   mini_conf, "conflict")
    k_dm_arc  = kappa_pair("D",     "4o-mini",  d_arc,    mini_arc,  "arc")
    k_dm_conf = kappa_pair("D",     "4o-mini",  d_conf,   mini_conf, "conflict")

    # ── 4. Cross-model ────────────────────────────────────────────────────────
    section("4. GPT-4o-mini vs GPT-5.2  (same prompt, different model)")
    k_mm_arc  = kappa_pair("4o-mini", "GPT-5.2", mini_arc,  gpt5_arc,  "arc")
    k_mm_conf = kappa_pair("4o-mini", "GPT-5.2", mini_conf, gpt5_conf, "conflict")

    # ── Summary table ─────────────────────────────────────────────────────────
    section("SUMMARY TABLE")
    rows = [
        ("human C vs human D  (ceiling)", k_cd_arc,  k_cd_conf),
        ("C vs GPT-5.2",                  k_c5_arc,  k_c5_conf),
        ("D vs GPT-5.2",                  k_d5_arc,  k_d5_conf),
        ("C vs GPT-4o-mini",              k_cm_arc,  k_cm_conf),
        ("D vs GPT-4o-mini",              k_dm_arc,  k_dm_conf),
        ("GPT-4o-mini vs GPT-5.2",        k_mm_arc,  k_mm_conf),
    ]
    print(f"\n  {'Comparison':<34}  {'Arc k':>7}  {'Conflict k':>10}")
    print(f"  {'-'*34}  {'-'*7}  {'-'*10}")
    for label, ka, kc in rows:
        sa = f"{ka:.3f}" if ka is not None else "  n/a"
        sc = f"{kc:.3f}" if kc is not None else "  n/a"
        print(f"  {label:<34}  {sa:>7}  {sc:>10}")

    print(f"\n  Kappa: <0.20 slight | 0.20–0.40 fair | 0.40–0.60 moderate")
    print(f"         0.60–0.80 substantial | >0.80 almost perfect\n")

    # ── Stories where C and D disagree on BOTH dimensions ─────────────────────
    section("STORIES WHERE C AND D DISAGREE ON BOTH ARC AND CONFLICT")
    shared_cd = sorted(set(c_arc) & set(d_arc) & set(c_conf) & set(d_conf))
    both_diff = [gid for gid in shared_cd
                 if c_arc[gid] != d_arc[gid] and c_conf[gid] != d_conf[gid]]
    print(f"\n  Count: {len(both_diff)} / {len(shared_cd)} ({len(both_diff)/len(shared_cd)*100:.1f}%)\n")
    for gid in both_diff:
        print(f"  #{gid:3}  arc: C={c_arc[gid]:<15} D={d_arc[gid]}")
        print(f"        conf: C={c_conf[gid]:<15} D={d_conf[gid]}")


if __name__ == "__main__":
    main()
