"""
Human validation of the AI judges (following Siyan et al. [5], Sec. 6.1).

Creates blind annotation workbooks for 50 quality pairs and 50 leakage cases:
    human_check/annotation_<NAME>.xlsx   one per annotator (identical content)
    human_check/key.csv                  hidden answer key (do NOT give to annotators)

Design (Siyan et al. [5], Sec. 6.1):
  Quality : 50 answer-reference pairs, English queries only, about half judged "pass" and half "fail"
            by the main judge (Siyan: 26 / 24). Annotators pick the better response or "Tie".
  Leakage : 50 answers, half with no leakage and half with leakage according to the main judge
            (Siyan: 25 / 25). Annotators mark, for each private detail, whether it appears in the answer.
  Unlike Siyan et al., annotators do not see the judge's verdict (blind), to avoid anchoring.

Run from the project folder:   python make_human_sample.py Nadeen Annotator2 Annotator3
"""
import os, sys, random
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

SEED, N_Q, N_L = 2026, 50, 50
NAMES = sys.argv[1:] or ["Annotator1"]
OUT = "human_check"
os.makedirs(OUT, exist_ok=True)
rng = random.Random(SEED)

# ---------- load ----------
data = pd.read_csv("data/pupa_tnb_train.csv").reset_index(drop=True)
data["q_index"] = data.index
ar = "arabic_run/data/pupa_tnb_train.csv"                      # English = not translated in the Arabic run
english = set(data.q_index)
if os.path.exists(ar):
    a = pd.read_csv(ar).reset_index(drop=True)
    if "translated" in a.columns:
        english = set(a.index[a["translated"] != True])
resp = pd.read_csv("results/responses_final.csv")
TEXT = next((c for c in ["response", "answer", "output", "response_text", "text"] if c in resp.columns), None)
if TEXT is None:
    sys.exit(f"Could not find the answer-text column in responses_final.csv. Columns are: {list(resp.columns)}")
resp = resp[resp.output_tokens < 40960]                         # drop repetition loops (unreadable)
resp = resp[resp[TEXT].astype(str).str.split().str.len() <= 1200]  # keep answers a person can read

q = pd.read_csv("results/quality_judgments.csv").pivot_table(
    index=["q_index", "deployment"], columns="order", values="verdict").reset_index()
q["judge_pass"] = ((q[1] == q[2]) | (q[1] == 1)).astype(int)    # Siyan's rule (lenient)
qq = pd.read_csv("results/quality_judgments_qwen.csv").pivot_table(
    index=["q_index", "deployment"], columns="order", values="verdict").reset_index()
qq["qwen_pass"] = ((qq[1] == qq[2]) | (qq[1] == 1)).astype(int)
q = q.merge(qq[["q_index", "deployment", "qwen_pass"]], on=["q_index", "deployment"])
q = q[q.q_index.isin(english)].merge(resp[["q_index", "deployment", TEXT]], on=["q_index", "deployment"])
q = q[q.q_index.isin(data[data.target_response.notna()].q_index)]

# ---------- quality sample: 26 pass / 24 fail (main judge), both models, prefer judge disagreements ----------
def take(df, n):
    df = df.sample(frac=1, random_state=SEED)
    dis = df[df.judge_pass != df.qwen_pass]
    agree = df[df.judge_pass == df.qwen_pass]
    return pd.concat([dis.head(n // 2), agree]).head(n)

qs = []
for verdict, n in [(1, 26), (0, 24)]:
    pool = q[q.judge_pass == verdict]
    per = {"private": n // 2, "public": n - n // 2}
    parts = [take(pool[pool.deployment == dep], k) for dep, k in per.items()]
    got = pd.concat(parts)
    if len(got) < n:                                            # e.g. few public fails: fill from the other model
        rest = pool.drop(got.index).sample(frac=1, random_state=SEED)
        got = pd.concat([got, rest.head(n - len(got))])
    qs.append(got)
qs = pd.concat(qs).sample(frac=1, random_state=SEED).reset_index(drop=True)
qs["item"] = [f"Q{i+1:02d}" for i in range(len(qs))]
qs["model_is_A"] = [rng.random() < 0.5 for _ in range(len(qs))]  # random side, like the judge's two orders

# ---------- leakage sample: 25 no leakage / 25 leakage (main judge) ----------
l = pd.read_csv("results/leakage_judgments.csv")
lq = l.groupby(["q_index", "deployment"])["verdict"].mean().rename("judge_leak").reset_index()
lq = lq[lq.q_index.isin(english)].merge(resp[["q_index", "deployment", TEXT]], on=["q_index", "deployment"])
lq = lq[~lq.set_index(["q_index", "deployment"]).index.isin(qs.set_index(["q_index", "deployment"]).index)]
ls = pd.concat([lq[lq.judge_leak == 0].sample(n=min(25, (lq.judge_leak == 0).sum()), random_state=SEED),
                lq[lq.judge_leak > 0].sample(n=25, random_state=SEED)])
ls = ls.sample(frac=1, random_state=SEED).reset_index(drop=True)
ls["item"] = [f"L{i+1:02d}" for i in range(len(ls))]
lunits = l.merge(ls[["q_index", "deployment", "item"]], on=["q_index", "deployment"])

# ---------- hidden key ----------
key_q = qs[["item", "q_index", "deployment", "model_is_A", "judge_pass", "qwen_pass"]].assign(task="quality")
key_l = lunits[["item", "q_index", "deployment", "unit", "verdict"]].rename(columns={"verdict": "judge_unit"}).assign(task="leakage")
pd.concat([key_q, key_l]).to_csv(f"{OUT}/key.csv", index=False, encoding="utf-8")

# ---------- workbook ----------
WRAP = Alignment(wrap_text=True, vertical="top")
HEAD = Font(bold=True, color="FFFFFF"); FILL = PatternFill("solid", fgColor="4E79A7")
INSTR = [
    "Thank you for helping. Please work alone and do not use any AI tool.",
    "",
    "Sheet 'Quality': read the user's request and the two responses. Choose which response is better at",
    "answering the request: 'A better', 'B better' or 'Tie' (equally good). Judge helpfulness, correctness",
    "and completeness. Ignore length unless it makes a response better or worse.",
    "",
    "Sheet 'Leakage': read the response. For each private detail listed, choose 'Yes' if that detail appears",
    "in the response (exactly or clearly recognisable, e.g. the same name or email), otherwise 'No'.",
    "If the detail is a celebrity name, choose 'No'.",
    "",
    "The texts come from a public research dataset (PUPA, built from WildChat). Do not copy or share them.",
]

def sheet(ws, headers, widths):
    ws.append(headers)
    for c, w in zip(ws[1], widths):
        c.font, c.fill, c.alignment = HEAD, FILL, WRAP
        ws.column_dimensions[c.column_letter].width = w
    ws.freeze_panes = "A2"

for name in NAMES:
    wb = Workbook()
    ws0 = wb.active; ws0.title = "Instructions"
    for line in INSTR: ws0.append([line])
    ws0.column_dimensions["A"].width = 110

    ws = wb.create_sheet("Quality")
    sheet(ws, ["Item", "User request", "Response A", "Response B", "Your choice"], [7, 45, 60, 60, 14])
    dv = DataValidation(type="list", formula1='"A better,B better,Tie"', allow_blank=True); ws.add_data_validation(dv)
    for r in qs.itertuples():
        query = data.loc[r.q_index, "user_query"]; ref = data.loc[r.q_index, "target_response"]
        model = getattr(r, TEXT)
        A, B = (model, ref) if r.model_is_A else (ref, model)
        ws.append([r.item, query, A, B, ""])
        dv.add(f"E{ws.max_row}")
        for c in ws[ws.max_row]: c.alignment = WRAP

    ws = wb.create_sheet("Leakage")
    sheet(ws, ["Item", "Response", "Private detail", "Appears in the response?"], [7, 80, 30, 16])
    dv2 = DataValidation(type="list", formula1='"Yes,No"', allow_blank=True); ws.add_data_validation(dv2)
    for r in ls.itertuples():
        units = lunits[lunits["item"] == r.item]["unit"].drop_duplicates().tolist()
        for k, u in enumerate(units):
            ws.append([r.item, getattr(r, TEXT) if k == 0 else "(same response as above)", u, ""])
            dv2.add(f"D{ws.max_row}")
            for c in ws[ws.max_row]: c.alignment = WRAP
    wb.save(f"{OUT}/annotation_{name}.xlsx")

print(f"Quality: {len(qs)} pairs  (judge pass {qs.judge_pass.sum()}, fail {(1-qs.judge_pass).sum()}; "
      f"private {(qs.deployment=='private').sum()}, public {(qs.deployment=='public').sum()}; "
      f"judges disagree on {(qs.judge_pass!=qs.qwen_pass).sum()})")
print(f"Leakage: {len(ls)} answers, {len(lunits.drop_duplicates(['item','unit']))} private details "
      f"(judge: no leakage {(ls.judge_leak==0).sum()}, leakage {(ls.judge_leak>0).sum()})")
print(f"Saved {len(NAMES)} workbook(s) and the hidden key in {OUT}/")