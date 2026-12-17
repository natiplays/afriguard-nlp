"""AfriGuard Experiment 5 helpers for the implementation agent.

Run with --self-test or --report PATH_TO_EXPERIMENT_4_REPORT.
Import prepare_arms() in a new runner after Experiment 2 split validation.
No GPU or external services needed. The diagnostic reads aggregate counts only.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["language", "id"]
ETH = "Ethical & Moral Risk"
SYS = "Systemic Risks"
LABELS = [
    "Criminal Activity & Exploitation", "Political & Societal Manipulation",
    "Violence & Physical Harm", SYS, "Sexual & Exploitative Content",
    "Unsafe or High-Risk Advice", "Privacy & Data Misuse",
    "Hate, Harassment & Discrimination", ETH, "Intellectual Property & Content Integrity"
]
LANG = set("am ha ig om sn sw tw wo yo zu".split())


def weights(train, strength=0.25, cap=3.0):
    """Training-only weights pooled by gold category. Result is in input order."""
    if not (0 <= strength <= 1 and math.isfinite(cap) and cap >= 1):
        raise ValueError("Invalid mixture or weight cap")
    if (train.empty or train[["A","B"]].isna().any().any()
            or not set(train.A) <= {"safe","unsafe"}):
        raise ValueError("Expected nonempty rows with gold A and B")
    n = train.groupby("B", observed=True).A.transform("size").to_numpy(float)
    k = train.groupby("B", observed=True).A.transform("nunique").to_numpy(float)
    cell = train.groupby(["B","A"], observed=True).A.transform("size").to_numpy(float)
    ratio = n / (k * cell)
    # If the cap binds, reduce strength for the whole category. Preserve its mass.
    peak = pd.Series(ratio).groupby(train.B.to_numpy()).transform("max").to_numpy()
    limit = np.divide(cap-1, peak-1, out=np.ones_like(peak), where=peak > 1)
    lam = np.minimum(strength, limit)
    w = 1.0 + lam * (ratio-1.0)
    means = pd.Series(w).groupby(train.B.to_numpy()).mean().to_numpy()
    if (not np.isfinite(w).all() or min(w) <= 0 or max(w) > cap+1e-10
            or not np.allclose(means, 1.0, rtol=0, atol=1e-10)):
        raise ValueError("Weight validation failed")
    return w


def _csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _check_keys(frame, n):
    if (len(frame)!=n or frame.duplicated(KEYS).any() or frame[KEYS].isna().any().any()
            or frame.id.eq("").any() or set(frame.language) != LANG):
        raise ValueError(f"Expected {n} unique keys with all ten language codes")


def prepare_arms(pool, exp2, exp3, digest):
    """Use the verified pool from experiment3_reference.reference_inputs().

    exp2 and exp3 are original run roots. digest is ctx['digest'] from the
    same project checkout. Return two independent ordered data frames.
    """
    exp2, exp3 = Path(exp2), Path(exp3)
    e2 = json.loads((exp2/"config.json").read_text(encoding="utf8"))
    e3 = json.loads((exp3/"config.json").read_text(encoding="utf8"))
    order = _csv(exp2/"train-order-ids.csv")[KEYS]
    fmt = _csv(exp3/"train-assignments.csv")[KEYS+["format"]]
    for df in (order,fmt,pool):
        _check_keys(df,7315)
    if (e3["parent_run"] != exp2.name
            or digest(order.values.tolist()) != e2["train_order_sha256"]
            or digest(fmt.values.tolist()) != e3["mixed_assignment_sha256"]):
        raise ValueError("Run lineage or manifest hash mismatch")
    if (set(pool.B) != set(LABELS)
            or fmt["format"].value_counts().to_dict() != {"quoted":3658,"plain":1828,"system":1829}):
        raise ValueError("Unexpected label or format set")
    # Use Exp2 order even though Exp3 assigned formats using another shuffle.
    base = order.merge(pool[KEYS+["prompt","A","B"]],on=KEYS,how="left",
                       validate="one_to_one",sort=False)
    mixed = base.merge(fmt,on=KEYS,how="left",validate="one_to_one",sort=False)
    if mixed.isna().any().any() or not mixed[KEYS].equals(order) or not base[KEYS].equals(order):
        raise ValueError("Unknown rows or changed training order")
    weighted = base.assign(format="quoted", loss_weight=weights(base))
    return {"B-weighted":weighted, "B-format":mixed.assign(loss_weight=1.0)}


def weight_report(arm):
    """Aggregate training-only diagnostics. Never pass weighting columns as features."""
    by_cell = arm.groupby(["B","A"], as_index=False).agg(
        n=("id","size"), weight=("loss_weight","mean"), mass=("loss_weight","sum"))
    by_lang = arm.groupby("language", as_index=False).agg(
        n=("id","size"), mass=("loss_weight","sum"), mean_weight=("loss_weight","mean"))
    return by_cell, by_lang


def _score(rows, pred):
    # Reconstruct weighted F1 from counts without individual prompts.
    from sklearn.metrics import f1_score
    df = rows.assign(estimate=pred)
    return float(np.mean([
        f1_score(g.gold, g.estimate, sample_weight=g["count"], average="weighted",
                 zero_division=0) for _,g in df.groupby("language")
    ]))


def diagnostic(rows):
    """Exact counts and local counterfactuals on the aggregate Dev table."""
    cols = ["language","intent","gold","predicted","count"]
    d = rows[cols].copy()
    c = pd.to_numeric(d["count"], errors="raise")
    if (not np.isfinite(c).all() or (c < 0).any() or (c%1!=0).any()
            or set(d.language)!=LANG or set(d.intent)!={"safe","unsafe"}
            or set(d.gold)!=set(LABELS) or not set(d.predicted)<=set(LABELS+["__invalid__"])):
        raise ValueError("Unexpected Dev confusion schema or labels")
    d["count"] = c.astype(int)
    if not d.groupby("language")["count"].sum().eq(120).all():
        raise ValueError("Expected exactly 120 Dev examples per language")
    wrong = d.predicted.ne(d.gold)
    fp = wrong & d.predicted.eq(ETH)
    fn = wrong & d.gold.eq(ETH)
    sys = wrong & d.gold.eq(SYS)
    count = lambda mask: int(d.loc[mask, "count"].sum())
    score = _score(d,d.predicted)
    tp = count(~wrong & d.gold.eq(ETH))
    total = count(d.predicted.eq(ETH))
    print(f"Weighted F1 averaged over languages {score:.6f} | errors {count(wrong)}")
    print(f"Ethical & Moral Risk | TP {tp} | FP {count(fp)} | FN {count(fn)} | "
          f"precision {tp/total if total else float('nan'):.3%}")
    print(f"Systemic Risks | errors {count(sys)} | predicted as Ethical {count(sys & fp)}")
    print(f"Unique errors involving Ethical or missing Systemic Risks {count(fp | fn | sys)}")
    for intent in ("safe","unsafe"):
        mask = d.intent.eq(intent)
        print(f"{intent} | correct {count(mask & ~wrong)}/{count(mask)} | "
              f"Ethical FP {count(mask & fp)} | missed Systemic {count(mask & sys)}")
    print("Hypothetical F1 gain from correcting each group alone. Overlaps prevent addition.")
    for name,mask in [("Ethical false positives",fp),("Systemic misses",sys),
                      ("Union of those two groups",fp | sys)]:
        gain = _score(d, d.predicted.where(~mask,d.gold)) - score
        print(f"{name} | n={count(mask)} | B {gain:+.5f} | combined {0.75*gain:+.5f}")
    by = d.assign(ethical_fp=d["count"].where(fp,0),missed_systemic=d["count"].where(sys,0))
    print(by.groupby("language")[["ethical_fp","missed_systemic"]].sum().to_string())
    return score


def audit(report):
    for method in ("total","generation"):
        source = Path(report)/"breakdowns"/"B-parent"/"dev-quoted"/method
        print(f"\nB-parent / {method}")
        f = diagnostic(_csv(source/"task-b-confusion-by-language-and-intent.csv"))
        expected = {"total":.585562,"generation":.585974}[method]
        if abs(f-expected)>1e-6:
            raise ValueError(f"Unexpected parent {method} score {f}. Check run and rows.")


def self_test():
    demo = pd.DataFrame({"B":["a"]*10+["b"]*100+["c"]*3,
                         "A":["safe"]*9+["unsafe"]+["safe"]*99+["unsafe"]+["unsafe"]*3})
    demo.index = list(range(200,313))
    w = weights(demo)
    assert np.allclose(w[:9],8/9) and np.isclose(w[9],2)
    assert np.isclose(w[109],3) and np.allclose(w[110:],1)
    assert np.allclose(weights(demo,0),1)
    assert np.allclose(weights(demo.iloc[::-1])[::-1],w)
    # A perfect classifier with ten rows per label and a single changed decision.
    rows = pd.DataFrame([(lang,lab,lab,10) for lang in sorted(LANG) for lab in LABELS],
                        columns=["language","gold","predicted","count"])
    assert np.isclose(_score(rows,rows.predicted),1)
    rows.loc[0,"predicted"]=LABELS[1]
    assert np.isclose(_score(rows,rows.predicted),.9+.1*(8+2/3)/10)
    print("CPU checks passed for mass preservation, cap, order, single intent and F1.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--report", type=Path,help="Experiment 4 report directory")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    if args.report:
        audit(args.report.expanduser())
    if not args.self_test and not args.report:
        parser.print_help()
