"""All queries of the experiment in one table, with a drill-down into any query."""
import streamlit as st
from utils import header, choice, dataset_control, kpi_row, page_nav, per_answer, query_detail, category_filter

header("Query Explorer", "Every judged query with both models' results side by side. "
                         "Sort by any column, filter, and click a row to open the full query.")
st.info("The requests shown here contain personal details from the PUPA dataset. Keep this app on your own computer "
        "and avoid sharing screenshots of full requests.",
           icon=":material/shield_lock:")

with st.container(border=True):
    f1, f2, f3 = st.columns([1.1, 2, 2])
    with f1:
        ds = dataset_control("exp")
    df = per_answer(ds)
    J = df[df["judged"]]
    cols = {"q_gpt": "Quality gpt-oss", "q_qwen": "Quality Qwen", "leak_gpt": "Leakage gpt-oss",
            "sem_bleu": "SEM-BLEU", "latency_s": "Time (s)", "output_tokens": "Tokens"}
    cols = {k: v for k, v in cols.items() if k in J}
    wide = J.pivot_table(index=["q_index", "category"], columns="Deployment", values=list(cols)).reset_index()
    wide.columns = ["Query", "Category"] + [f"{cols[m]} · {d}" for m, d in wide.columns[2:]]
    with f2:
        only = st.selectbox("Show", ["All queries", "Models differ in quality (gpt-oss)", "Judges disagree",
                                     "Private passed, public failed", "Public passed, private failed",
                                     "Public leaked more", "Private leaked more"], key="exp_only")
    with f3:
        cats = sorted(wide["Category"].unique())
        sel = category_filter(cats, "exp_cat")
    search = st.text_input("Search the request text", placeholder="e.g. resume, visa, email…", key="exp_q",
                           label_visibility="collapsed")

v = wide[wide["Category"].isin(sel)].copy()
gp, gu = "Quality gpt-oss · Private", "Quality gpt-oss · Public"
lp, lu = "Leakage gpt-oss · Private", "Leakage gpt-oss · Public"
if only == "Models differ in quality (gpt-oss)":
    v = v[v[gp] != v[gu]]
elif only == "Judges disagree" and "Quality Qwen · Private" in v:
    v = v[(v[gp] != v["Quality Qwen · Private"]) | (v[gu] != v["Quality Qwen · Public"])]
elif only == "Private passed, public failed":
    v = v[(v[gp] == 1) & (v[gu] == 0)]
elif only == "Public passed, private failed":
    v = v[(v[gp] == 0) & (v[gu] == 1)]
elif only == "Public leaked more":
    v = v[v[lu] > v[lp]]
elif only == "Private leaked more":
    v = v[v[lp] > v[lu]]
if search:
    from utils import load_queries
    qs = load_queries(ds)
    hit = qs[qs["user_query"].astype(str).str.contains(search, case=False, na=False)]["q_index"]
    v = v[v["Query"].isin(hit)]

sub = J[J["q_index"].isin(v["Query"])]
gpr, gpu = sub[sub.deployment == "private"], sub[sub.deployment == "public"]
pct = lambda s: f"{s.mean() * 100:.1f}%" if len(s) else "–"
kpi_row([("Queries", f"{len(v)}", f"{len(wide)}", "after filters", ("Shown", "Total")),
         ("Quality · gpt-oss", pct(gpr["q_gpt"]), pct(gpu["q_gpt"]), "in the rows shown"),
         ("Leakage · gpt-oss", pct(gpr["leak_gpt"]), pct(gpu["leak_gpt"]), "in the rows shown")])
st.write("")

for c in v.columns:
    if c.startswith("Quality"):
        v[c] = v[c].map({1: "Pass", 0: "Fail"})
    elif c.startswith("Leakage"):
        v[c] = (v[c] * 100).round(0)
cfg = {c: st.column_config.ProgressColumn(c, format="%.0f%%", min_value=0, max_value=100)
       for c in v.columns if c.startswith("Leakage")}
cfg.update({c: st.column_config.NumberColumn(c, format="%.3f") for c in v.columns if c.startswith("SEM-BLEU")})
cfg.update({c: st.column_config.NumberColumn(c, format="%.2f") for c in v.columns if c.startswith("Time")})
try:
    event = st.dataframe(v, hide_index=True, use_container_width=True, height=440, column_config=cfg,
                         on_select="rerun", selection_mode="single-row", key="exp_table")
    rows = event.selection.rows
except (TypeError, AttributeError):
    st.dataframe(v, hide_index=True, use_container_width=True, height=440, column_config=cfg)
    rows = []
st.download_button("Download this table (CSV)", v.to_csv(index=False).encode(), "query_results.csv", "text/csv",
                   icon=":material/download:")

if rows and rows[0] < len(v):
    st.divider()
    query_detail(ds, int(v.iloc[rows[0]]["Query"]))
else:
    st.caption(":material/touch_app: Click the box at the left of a row to open that query.")

page_nav("Query Explorer")
