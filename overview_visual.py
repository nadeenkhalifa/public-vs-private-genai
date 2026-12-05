"""
Figure 8: one scorecard comparing the articles, the original dataset and the Arabic-translated dataset.
For each dimension it shows which deployment is better (private / public / about equal).

  Quality and leakage: "about equal" when the paired test is not significant (p >= 0.05, results/stats_tests.csv)
  Speed and cost:      "about equal" when the two values are within 10% (Section 3.6)

Run from the project folder (needs results/ and arabic_run/results/, and stats_tests.py run in both):
    python fig8_overview.py
Saves figures/fig8_overview.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

RUNS = {"Original dataset": ".", "Arabic-translated dataset": "arabic_run"}
OUT = "figures"
os.makedirs(OUT, exist_ok=True)

# same palette as visualizations.py
PRIV, PUB = "#4e79a7", "#f28e2b"
INK, INK2, MUTED, AXIS = "#0b0b0b", "#52514e", "#898781", "#c3c2b7"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "figure.facecolor": "white"})
WIN = {"private": ("#e3ebf4", PRIV, "#2f5d8a", "Private better"),
       "public": ("#fdebdb", PUB, "#b35c12", "Public better"),
       "equal": ("#eeecea", "#9c948f", "#5f5a56", "About equal"),
       "na": ("#f7f7f5", "#d6d5cf", "#898781", "Not reported")}

IN_PRICE, OUT_PRICE, GPU_HOUR, UTIL = 0.30, 2.50, 0.526, 0.8      # eqs. 1-6 (Section 3.4)
SIYAN_LOCAL, SIYAN_API = 81.5, 88.2                                 # Siyan et al. (2025), Tables 6 and 4


def run_metrics(folder):
    R = os.path.join(folder, "results")
    m = {}
    st = pd.read_csv(f"{R}/stats_tests.csv")
    for judge, sfx in [("gpt-oss:20b", ""), ("qwen3:32b", "_qwen")]:
        q = pd.read_csv(f"{R}/quality_judgments{sfx}.csv").pivot_table(
            index=["q_index", "deployment"], columns="order", values="verdict").reset_index()
        q["lenient"] = ((q[1] == q[2]) | (q[1] == 1)).astype(int)
        s = q.groupby("deployment")["lenient"].mean() * 100
        p = st[(st.measure == "quality_lenient") & (st.judge == judge)].p_value.iloc[0]
        m[f"q_{judge}"] = (s["private"], s["public"], p)
        l = pd.read_csv(f"{R}/leakage_judgments{sfx}.csv").groupby(["q_index", "deployment"])["verdict"].mean()
        l = l.groupby("deployment").mean() * 100
        p = st[(st.measure == "leakage") & (st.judge == judge)].p_value.iloc[0]
        m[f"l_{judge}"] = (l["private"], l["public"], p)
    rf = pd.read_csv(f"{R}/responses_final.csv")
    rf = rf[~rf.get("note", pd.Series("", index=rf.index)).fillna("").astype(str).str.startswith("failed")]
    pub, pri = rf[rf.deployment == "public"], rf[rf.deployment == "private"]
    m["speed"] = (pri.latency_s.median(), pub.latency_s.median())
    api = (pub.input_tokens.sum() * IN_PRICE + (pub.output_tokens.sum() + pub.thinking_tokens.fillna(0).sum()) * OUT_PRICE) / 1e6
    api_1k = api / pub.output_tokens.sum() * 1000
    priv_1k = GPU_HOUR / (pri.output_tokens.sum() / pri.latency_s.sum() * 3600 * UTIL) * 1000
    m["cost"] = (priv_1k, api_1k)
    return m


def tested(priv, pub, p, higher_is_better=True):
    if p >= 0.05:
        return "equal"
    return ("private" if priv > pub else "public") if higher_is_better else ("private" if priv < pub else "public")


def by_ratio(priv, pub, tol=0.10):      # lower is better (seconds, dollars)
    return "equal" if abs(priv / pub - 1) <= tol else ("private" if priv < pub else "public")


def p_txt(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.2f}"


M = {name: run_metrics(folder) for name, folder in RUNS.items()}

rows = []   # (label, source, (article verdict, text), [(verdict, text) per run])
for judge, short in [("gpt-oss:20b", "gpt-oss"), ("qwen3:32b", "Qwen")]:
    cells = []
    for name in RUNS:
        a, b, p = M[name][f"q_{judge}"]
        cells.append((tested(a, b, p), f"{a:.1f}% vs {b:.1f}%  ({p_txt(p)})"))
    rows.append((f"Quality\n(judge {short})", "Siyan et al. (2025)",
                 ("public", f"{SIYAN_LOCAL}% vs {SIYAN_API}%"), cells))
rows.append(("Privacy\n(data sent out)", "Siyan et al. (2025)", ("private", "0% vs 100% of PII sent"),
             [("private", "0% vs 100% of PII sent") for _ in RUNS]))
for judge, short in [("gpt-oss:20b", "gpt-oss"), ("qwen3:32b", "Qwen")]:
    cells = []
    for name in RUNS:
        a, b, p = M[name][f"l_{judge}"]
        cells.append((tested(a, b, p, higher_is_better=False), f"{a:.1f}% vs {b:.1f}%  ({p_txt(p)})"))
    rows.append((f"Leakage in answers\n(judge {short})", "Not measured in the articles", ("na", "answers not checked for PII"), cells))
cells = []
for name in RUNS:
    a, b = M[name]["speed"]
    cells.append((by_ratio(a, b), f"{a:.1f} s vs {b:.1f} s  ({a / b:.1f}x)"))
rows.append(("Speed\n(median per request)", "Irugalbandara et al. (2024)", ("equal", "within 1 s of GPT-4"), cells))
cells = []
for name in RUNS:
    a, b = M[name]["cost"]
    cells.append((by_ratio(a, b), f"${a:.4f} vs ${b:.4f}  ({a / b:.1f}x)".replace("$", r"\$")))
rows.append(("Cost\n(per 1K tokens)", "Irugalbandara et al. (2024)", ("private", "5-29x cheaper than GPT-4"), cells))

# ---------- draw ----------
cols = {"art": (1.75, 2.45), "r0": (4.25, 2.45), "r1": (6.75, 2.45), "lang": (9.25, 1.35)}
n = len(rows)
fig, ax = plt.subplots(figsize=(8.8, 0.62 * n + 1.6))
ax.set_xlim(0, 10.65); ax.set_ylim(n - 0.48, -1.15); ax.axis("off")
heads = [("art", "Articles", "older models: GPT-4o-mini / GPT-4\nvs Llama-3.1-8B / Mistral-7B"),
         ("r0", "Original dataset", "Gemini 3.5 Flash-Lite\nvs Mistral 7B"),
         ("r1", "Arabic-translated dataset", "same models,\nnon-English text in Arabic"),
         ("lang", "Translation\nchanged result?", "")]
for key, txt, sub in heads:
    x0, wd = cols[key]
    ax.text(x0 + wd / 2, -0.98 if sub else -0.85, txt, ha="center", va="center", fontsize=8.8,
            fontweight="bold", color=INK, linespacing=1.1)
    if sub:
        ax.text(x0 + wd / 2, -0.66, sub, ha="center", va="center", fontsize=6.2, color=MUTED, linespacing=1.1)
ax.plot([0.1, 10.6], [-0.5, -0.5], color=AXIS, lw=0.8)


def tile(x0, wd, y, verdict, sub):
    bg, stripe, fg, head = WIN[verdict]
    ax.add_patch(FancyBboxPatch((x0 + 0.05, y - 0.4), wd - 0.1, 0.8, boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor=bg, edgecolor="none"))
    ax.add_patch(plt.Rectangle((x0 + 0.05, y - 0.4), 0.06, 0.8, facecolor=stripe, edgecolor="none"))
    ax.text(x0 + wd / 2 + 0.03, y - 0.13, head, ha="center", va="center", fontsize=8.3, fontweight="bold", color=fg)
    ax.text(x0 + wd / 2 + 0.03, y + 0.17, sub, ha="center", va="center", fontsize=6.3, color=INK2)


n_match = {name: 0 for name in RUNS}; n_cmp = 0
for i, (label, src, (av, ad), cells) in enumerate(rows):
    ax.text(1.65, i - 0.08, label, ha="right", va="center", fontsize=8.2, color=INK, linespacing=1.1)
    ax.text(1.65, i + 0.31, src, ha="right", va="center", fontsize=5.8, color=MUTED, style="italic")
    tile(*cols["art"], i, av, ad)
    for k, (name, (v, txt)) in enumerate(zip(RUNS, cells)):
        tile(*cols[f"r{k}"], i, v, txt)
        if av != "na":
            n_match[name] += v == av
    n_cmp += av != "na"
    same = cells[0][0] == cells[1][0]
    bg, fg, txt = ("#e2f1df", "#3d7a35", "✓  No") if same else ("#fbe1e1", "#b8333a", "✗  Yes")
    x0, wd = cols["lang"]
    ax.add_patch(FancyBboxPatch((x0 + 0.1, i - 0.2), wd - 0.2, 0.4, boxstyle="round,pad=0,rounding_size=0.2",
                                facecolor=bg, edgecolor="none"))
    ax.text(x0 + wd / 2, i, txt, ha="center", va="center", fontsize=8, fontweight="bold", color=fg)
    if i < n - 1:
        ax.plot([0.1, 10.6], [i + 0.5, i + 0.5], color="#ecebe6", lw=0.6)

o, a = list(RUNS)
fig.suptitle(f"Figure 8. Articles vs original vs Arabic-translated dataset: which deployment is better",
             x=0.0, y=0.995, ha="left", fontsize=10, fontweight="bold")
fig.text(0.0, 0.955, f"Matches with the articles: {n_match[o]} of {n_cmp} (original), {n_match[a]} of {n_cmp} (Arabic)",
         ha="left", fontsize=7.8, color=INK2)
fig.tight_layout(rect=[0, 0.11, 1, 0.94])
fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in [PRIV, PUB, "#9c948f", "#d6d5cf"]],
           ["Private better", "Public better", "About equal", "Not reported"], loc="lower left",
           bbox_to_anchor=(0.0, 0.035), ncol=4, fontsize=7.5, frameon=False)
fig.text(0.0, 0.0, "Values = private vs public. Quality and leakage: about equal when the paired test is not significant "
                   "(McNemar / Wilcoxon, p >= 0.05). Speed and cost: about equal within 10%.\n"
                   "Articles: Siyan et al. (2025), Tables 4 and 6; Irugalbandara et al. (2024), Sec. VI-C and VI-E. "
                   "Quality: lenient score (Siyan's rule); 236 judged queries per model.",
         fontsize=6.3, color=MUTED, ha="left", va="bottom")
fig.savefig(f"{OUT}/fig8_overview.png")
print(f"saved {OUT}/fig8_overview.png")