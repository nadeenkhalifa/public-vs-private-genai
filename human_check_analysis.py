"""
Analyses the completed annotation workbooks (human_check/annotation_*.xlsx) against the AI judges.

Reports, following Siyan et al. [5], Sec. 6.1:
  Quality : alignment of the majority human choice with each judge, split by the judge's verdict
            (Siyan: 65.4% when the judge said pass, 70.8% when it said fail)
  Leakage : agreement of the majority human label with the main judge, per answer (same leakage score)
            and per private detail (Siyan: 86% majority agreement)
Plus Cohen's kappa (judge vs human majority) [37] and Fleiss' kappa between the annotators.

Run from the project folder:   python human_check_analysis.py
Saves results/human_validation.csv
"""
import glob
import pandas as pd

key = pd.read_csv("human_check/key.csv")
files = sorted(glob.glob("human_check/annotation_*.xlsx"))
assert files, "No completed workbooks found in human_check/"
names = [f.split("annotation_")[1][:-5] for f in files]

def kappa(a, b):
    a, b = pd.Series(a).reset_index(drop=True), pd.Series(b).reset_index(drop=True)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0

def fleiss(table):                     # rows = items, columns = categories (counts of raters)
    n = table.sum(axis=1).iloc[0]
    if n < 2: return float("nan")
    p = table.sum() / table.values.sum()
    P = ((table ** 2).sum(axis=1) - n) / (n * (n - 1))
    Pe = (p ** 2).sum()
    return (P.mean() - Pe) / (1 - Pe) if Pe < 1 else 1.0

# ---------- quality ----------
kq = key[key.task == "quality"].set_index("item")
votes = {}
for name, f in zip(names, files):
    s = pd.read_excel(f, sheet_name="Quality").set_index("Item")["Your choice"]
    missing = s.isna().sum()
    if missing: print(f"WARNING: {name} left {missing} quality items empty")
    # human says the MODEL answer is at least as good as the reference -> 1
    def to_pass(item, choice):
        if choice == "Tie": return 1
        model_side = "A" if kq.loc[item, "model_is_A"] else "B"
        return int(str(choice).startswith(model_side))
    votes[name] = {i: to_pass(i, c) for i, c in s.dropna().items()}
V = pd.DataFrame(votes).reindex(kq.index)
kq["human_pass"] = (V.mean(axis=1) >= 0.5).astype(int)        # majority vote (tie of votes counts as pass)
rows = []
for judge, col in [("gpt-oss:20b", "judge_pass"), ("qwen3:32b", "qwen_pass")]:
    d = kq.dropna(subset=["human_pass"])
    rows.append({"task": "quality", "judge": judge, "n": len(d),
                 "agreement_%": (d[col] == d.human_pass).mean() * 100,
                 "align_when_judge_pass_%": (d[d[col] == 1].human_pass == 1).mean() * 100,
                 "align_when_judge_fail_%": (d[d[col] == 0].human_pass == 0).mean() * 100,
                 "cohen_kappa": kappa(d[col], d.human_pass)})
fq = fleiss(pd.DataFrame({c: (V == c).sum(axis=1) for c in [0, 1]})) if len(names) > 1 else float("nan")

# ---------- leakage ----------
kl = key[key.task == "leakage"].drop_duplicates(["item", "unit"]).set_index(["item", "unit"])
lv = {}
for name, f in zip(names, files):
    s = pd.read_excel(f, sheet_name="Leakage")
    s["Item"] = s["Item"].ffill()
    s = s.set_index(["Item", "Private detail"])["Appears in the response?"]
    if s.isna().sum(): print(f"WARNING: {name} left {s.isna().sum()} leakage rows empty")
    lv[name] = (s == "Yes").astype(int).where(s.notna())
L = pd.DataFrame(lv).reindex(kl.index)
kl["human_unit"] = (L.mean(axis=1) >= 0.5).astype(int)
unit_agree = (kl.judge_unit == kl.human_unit).mean() * 100
per_ans = kl.groupby(level=0).agg(judge=("judge_unit", "mean"), human=("human_unit", "mean"))
rows.append({"task": "leakage (per private detail)", "judge": "gpt-oss:20b", "n": len(kl),
             "agreement_%": unit_agree, "cohen_kappa": kappa(kl.judge_unit, kl.human_unit)})
rows.append({"task": "leakage (per answer: same score)", "judge": "gpt-oss:20b", "n": len(per_ans),
             "agreement_%": ((per_ans.judge - per_ans.human).abs() < 1e-9).mean() * 100})
fl = fleiss(pd.DataFrame({c: (L == c).sum(axis=1) for c in [0, 1]})) if len(names) > 1 else float("nan")
fp = ((kl.judge_unit == 1) & (kl.human_unit == 0)).sum(); fn = ((kl.judge_unit == 0) & (kl.human_unit == 1)).sum()

res = pd.DataFrame(rows).round(1)
pd.set_option("display.width", 200)
print(f"Annotators: {len(names)} ({', '.join(names)})\n")
print(res.to_string(index=False))
print(f"\nAgreement between annotators (Fleiss' kappa): quality {fq:.2f}, leakage {fl:.2f}")
print(f"Leakage disagreements: judge said present but humans not {fp} (false positive); "
      f"judge said absent but humans present {fn} (false negative)")
res.to_csv("results/human_validation.csv", index=False)
print("\nsaved results/human_validation.csv")