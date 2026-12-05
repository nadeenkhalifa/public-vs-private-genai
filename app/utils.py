"""Shared data and chart helpers for the comparison-tool interface.

The app only READS saved results. It never calls a model (except the live page) and never shows the API key.
Run from the project root:  streamlit run app/Home.py
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"Original dataset": ROOT / "results",
        "Arabic-translated dataset": ROOT / "arabic_run" / "results"}
DATA = {"Original dataset": ROOT / "data" / "pupa_tnb_train.csv",
        "Arabic-translated dataset": ROOT / "arabic_run" / "data" / "pupa_tnb_train.csv"}
FIGS = ROOT / "figures"

PRIV, PUB = "#3b6ea8", "#e07b28"
COLORS = {"private": PRIV, "public": PUB}
LABEL = {"private": "Private · Mistral 7B", "public": "Public · Gemini 3.5 Flash-Lite"}
SHORT = {"private": "Private", "public": "Public"}
JUDGES = {"gpt": "gpt-oss:20b (main)", "qwen": "qwen3:32b (second)"}
OUTCOMES = ["Model better", "Tie", "Undecided", "Reference better"]
OUT_COLORS = ["#3f8f4f", "#9fcf9a", "#c9ccd1", "#c8553d"]
BENCH = {"Published benchmark: API-only GPT-4o-mini": 88.2, "Published benchmark: local-only Llama-3.1-8B": 81.5}
NAVY = "#1f2a44"


# ---------------------------------------------------------------- page chrome
PAGES = []          # filled by Home.py (navigation order)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,400,0,0');
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=DM+Serif+Display&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, p, li, label, button, input, textarea, select, table, td, th
  {font-family: 'Inter', sans-serif;}
[data-testid="stIconMaterial"], .material-symbols-rounded, [class*="material-symbols"] {font-family:'Material Symbols Rounded' !important;}
h1, h2, h3, h4, .hero-title {font-family: 'Inter', sans-serif !important; letter-spacing: -0.02em;}
.block-container {padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1320px;}
section[data-testid="stSidebar"] {width: 230px !important;}
.page-title, .disp {font-family:'DM Serif Display', Georgia, serif !important; font-weight:400 !important;
  letter-spacing:0 !important; color:#1b1b1f;}
.page-title {text-align:center; font-size:2.9rem; line-height:1.25; margin:0.9rem 0 0.3rem; padding-top:4px;}
h2.disp {text-align:center; font-size:2.3rem; margin:2.4rem 0 .4rem;}
.page-sub {text-align:center; color:#5b5b66; font-size:1.05rem; margin-bottom:1.4rem;}
.kpi {background:#f4f6fa; border-radius:16px; padding:16px 18px; height:100%; border:1px solid #e8ebf2;}
.kpi .t {font-size:0.82rem; color:#5b5b66; font-weight:600; text-transform:uppercase; letter-spacing:.04em; margin-bottom:8px;}
.kpi .row {display:flex; align-items:baseline; justify-content:space-between; gap:8px; margin:2px 0;}
.kpi .lab {font-size:0.95rem; color:#5b5b66; display:flex; align-items:center; gap:6px;}
.kpi .dot {width:9px; height:9px; border-radius:50%; display:inline-block;}
.kpi .v {font-family:'Inter',sans-serif; font-size:clamp(0.95rem,1.45vw,1.35rem); font-weight:700; color:#1b1b1f; white-space:nowrap;}
.kpi .row {flex-wrap:wrap;}
.kpi .n {font-size:0.8rem; color:#6b6b75; margin-top:8px; line-height:1.3;}
.grid {display:grid; gap:16px; align-items:stretch; margin-bottom:8px;}
.grid > div {display:flex; flex-direction:column;}
.grid .push {margin-top:auto;}
.grid a .card {transition:all .15s;}
.grid a:hover .card {border-color:#3b6ea8; box-shadow:0 6px 18px rgba(59,110,168,.15); transform:translateY(-2px);}
.material-symbols-rounded {font-family:'Material Symbols Rounded'; font-weight:normal; font-style:normal; line-height:1; display:inline-block; -webkit-font-feature-settings:'liga'; font-feature-settings:'liga';}
@media (max-width:900px){.grid{grid-template-columns:1fr 1fr !important;}}
.card {background:#ffffff; border:1px solid #e8ebf2; border-radius:16px; padding:18px 20px; height:100%;
  box-shadow:0 1px 2px rgba(16,24,40,.04);}
.badge {display:inline-block; padding:3px 10px; border-radius:999px; font-size:0.75rem; font-weight:700; letter-spacing:.03em;}
div[data-testid="stTabs"] button p {font-size:1rem; font-weight:600;}
h3.sec {text-align:center; font-family:'DM Serif Display',Georgia,serif !important; font-weight:400; font-size:1.9rem; margin:2rem 0 .3rem;}
.katex {font-size:1.3em !important;}
.eq-group {font-family:'Inter',sans-serif; font-weight:800; font-size:1.05rem; text-align:center;
  padding:9px; border-radius:10px; background:#f4f6fa; margin-bottom:10px; font-size:1.1rem; letter-spacing:.02em;}
.eq-num {display:inline-flex; align-items:center; justify-content:center; width:26px; height:26px; border-radius:50%;
  background:#3b6ea8; color:white; font-weight:700; font-size:.8rem;}
.eq-name {font-weight:600; font-size:1.02rem;}
.eq-val {text-align:right; font-family:'Inter',sans-serif; font-weight:800; font-size:1.25rem; color:#3b6ea8;}
h3.step {font-family:'DM Serif Display',Georgia,serif !important; font-weight:400; font-size:1.6rem; display:flex; align-items:center; gap:10px; margin:.2rem 0 .8rem;}
.fig-cap {font-size:.85rem; color:#5b5b66; text-align:center; margin-top:4px;}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def header(title, subtitle=""):
    st.markdown(f"<div class='page-title'>{title}</div>" +
                (f"<div class='page-sub'>{subtitle}</div>" if subtitle else ""), unsafe_allow_html=True)


def choice(label, options, key, default=None, fmt=None):
    """Segmented control when available, horizontal radio otherwise."""
    default = default if default in options else options[0]
    if hasattr(st, "segmented_control"):
        v = st.segmented_control(label, options, default=default, key=key, format_func=fmt or str)
        return v if v is not None else default
    return st.radio(label, options, index=options.index(default), key=key, horizontal=True, format_func=fmt or str)


def dataset_control(page_key):
    """Dataset switch shown on the page; the choice is remembered across pages."""
    cur = st.session_state.get("ds", "Original dataset")
    ds = choice("Dataset", list(RUNS), key=f"ds_{page_key}", default=cur,
                fmt=lambda x: "Original" if x.startswith("Original") else "Arabic")
    st.session_state["ds"] = ds
    return ds


def category_filter(cats, key, label="Task categories"):
    """Dropdown with one checkbox per category (several can be ticked)."""
    for c in cats:
        st.session_state.setdefault(f"{key}_{c}", True)
    chosen = [c for c in cats if st.session_state[f"{key}_{c}"]]
    txt = "All categories" if len(chosen) == len(cats) else (f"{len(chosen)} of {len(cats)} selected" if chosen else "None selected")
    st.markdown(f"<div style='font-size:14px;margin-bottom:6px'>{label}</div>", unsafe_allow_html=True)
    pop = st.popover(txt, use_container_width=True) if hasattr(st, "popover") else st.expander(txt)
    with pop:
        if st.button("Select all", key=f"{key}_all", use_container_width=True):
            for c in cats:
                st.session_state[f"{key}_{c}"] = True
            st.rerun()
        for c in cats:   # the last ticked category cannot be unticked, so results always show
            last = len(chosen) == 1 and c in chosen
            st.checkbox(c.capitalize(), key=f"{key}_{c}", disabled=last,
                        help="At least one category must stay selected." if last else None)
    return [c for c in cats if st.session_state[f"{key}_{c}"]]


def kpi(title, priv, pub, note="", labels=("Private", "Public")):
    c1, c2 = (PRIV, PUB) if labels == ("Private", "Public") else (NAVY, "#9aa3ad")
    return (f"<div class='kpi'><div class='t'>{title}</div>"
            f"<div class='row'><span class='lab'><span class='dot' style='background:{c1}'></span>{labels[0]}</span>"
            f"<span class='v'>{priv}</span></div>"
            f"<div class='row'><span class='lab'><span class='dot' style='background:{c2}'></span>{labels[1]}</span>"
            f"<span class='v'>{pub}</span></div>" + (f"<div class='n'>{note}</div>" if note else "") + "</div>")


def grid(cards, n=None):
    """Cards in one CSS grid so every card in a row has the same height."""
    n = n or len(cards)
    st.markdown(f"<div class='grid' style='grid-template-columns:repeat({n},1fr)'>" + "".join(cards) + "</div>",
                unsafe_allow_html=True)


def kpi_row(items):
    grid([kpi(*it) for it in items])


def page_nav(current_title):
    """Previous / next buttons at the bottom of a page."""
    titles = [p.title for p in PAGES]
    if current_title not in titles:
        return
    i = titles.index(current_title)
    st.divider()
    a, _, b = st.columns([1, 2, 1])
    if i > 0:
        a.page_link(PAGES[i - 1], label=f"Previous: {PAGES[i - 1].title}", icon=":material/arrow_back:")
    if i < len(PAGES) - 1:
        b.page_link(PAGES[i + 1], label=f"Next: {PAGES[i + 1].title}", icon=":material/arrow_forward:")


# ---------------------------------------------------------------- loading
@st.cache_data
def load(name: str, dataset: str, required: bool = True):
    path = RUNS[dataset] / name
    if not path.exists():
        if required:
            st.error(f"File not found: {path.relative_to(ROOT)}")
            st.stop()
        return None
    return pd.read_csv(path)


@st.cache_data
def load_queries(dataset: str) -> pd.DataFrame:
    path = DATA[dataset] if DATA[dataset].exists() else DATA["Original dataset"]
    df = pd.read_csv(path).reset_index(drop=True)
    df["q_index"] = df.index
    return df


def parse_units(value):
    if isinstance(value, list):
        return value
    if value is None or (isinstance(value, float) and np.isnan(value)) or str(value).strip() == "":
        return []
    text = str(value)
    try:
        out = ast.literal_eval(text)
        if isinstance(out, (list, tuple, set)):
            return [str(u) for u in out]
    except (ValueError, SyntaxError):
        pass
    for sep in ["||", "\n", ";"]:
        if sep in text:
            return [u.strip() for u in text.split(sep) if u.strip()]
    return [text]


def _outcome(o1, o2):
    if pd.isna(o1) or pd.isna(o2):
        return np.nan
    return {(1, 0): "Model better", (1, 1): "Tie", (0, 0): "Undecided", (0, 1): "Reference better"}[(int(o1), int(o2))]


@st.cache_data
def per_answer(dataset: str) -> pd.DataFrame:
    """One row per answer (query x deployment) with every measure of the study."""
    resp = load("responses_final.csv", dataset)
    df = resp[["q_index", "deployment", "latency_s", "latency_per_token_s", "input_tokens",
               "output_tokens", "thinking_tokens"]].copy()
    df["thinking_tokens"] = df["thinking_tokens"].fillna(0)
    df["loop"] = df["output_tokens"] >= 40000
    for tag, suf in [("gpt", ""), ("qwen", "_qwen")]:
        js = load(f"judge_scores{suf}.csv", dataset, required=False)
        if js is not None:
            cols = ["q_index", "deployment", "quality", "leakage"] + (["predicted_category"] if tag == "gpt" else [])
            df = df.merge(js[cols].rename(columns={"quality": f"q_{tag}", "leakage": f"leak_{tag}",
                                                   "predicted_category": "category"}),
                          on=["q_index", "deployment"], how="left")
        qj = load(f"quality_judgments{suf}.csv", dataset, required=False)
        if qj is not None:
            pv = qj.pivot_table(index=["q_index", "deployment"], columns="order", values="verdict").reset_index()
            pv[f"strict_{tag}"] = (pv[1] == 1).astype(float)
            pv[f"outcome_{tag}"] = [_outcome(a, b) for a, b in zip(pv[1], pv[2])]
            df = df.merge(pv[["q_index", "deployment", f"strict_{tag}", f"outcome_{tag}"]],
                          on=["q_index", "deployment"], how="left")
    sb = load("sem_bleu_scores.csv", dataset, required=False)
    if sb is not None:
        df = df.merge(sb[["q_index", "deployment", "sbert", "bleu", "sem_bleu"]], on=["q_index", "deployment"], how="left")
    df["judged"] = df["q_gpt"].notna() if "q_gpt" in df else False
    df["category"] = df.get("category", pd.Series(index=df.index, dtype=object)).fillna("(not judged)")
    df["Deployment"] = df["deployment"].map(SHORT)
    return df


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Headline measures per deployment for a (filtered) per-answer table."""
    j = df[df["judged"]]
    rows = {}
    for dep, g in df.groupby("deployment"):
        gj = j[j.deployment == dep]
        rows[dep] = {
            "Quality, gpt-oss lenient (%)": gj["q_gpt"].mean() * 100,
            "Quality, gpt-oss strict (%)": gj.get("strict_gpt", pd.Series(dtype=float)).mean() * 100,
            "Quality, Qwen lenient (%)": gj.get("q_qwen", pd.Series(dtype=float)).mean() * 100,
            "Quality, Qwen strict (%)": gj.get("strict_qwen", pd.Series(dtype=float)).mean() * 100,
            "Leakage, gpt-oss (%)": gj["leak_gpt"].mean() * 100,
            "Leakage, Qwen (%)": gj.get("leak_qwen", pd.Series(dtype=float)).mean() * 100,
            "SEM-BLEU": gj.get("sem_bleu", pd.Series(dtype=float)).mean(),
            "Median latency (s)": g["latency_s"].median(),
            "Median s per token": g["latency_per_token_s"].median(),
            "Mean output tokens": g["output_tokens"].mean(),
        }
    return pd.DataFrame(rows)


def cohen_kappa(a, b):
    a, b = pd.Series(a).reset_index(drop=True), pd.Series(b).reset_index(drop=True)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


# ---------------------------------------------------------------- cost model
def cost_model(resp, in_price=0.30, out_price=2.50, gpu_hour=0.526, util=0.8, tps=None):
    pub, priv = resp[resp.deployment == "public"], resp[resp.deployment == "private"]
    in_tok = pub["input_tokens"].sum()
    out_tok = pub["output_tokens"].sum() + pub["thinking_tokens"].fillna(0).sum()
    tps_logged = priv["output_tokens"].sum() / priv["latency_s"].sum()
    tps = tps or tps_logged
    api_cost = in_tok * in_price / 1e6 + out_tok * out_price / 1e6
    tok_h = tps * 3600 * util
    m = dict(in_tok=in_tok, out_tok=out_tok, n=len(pub), tps_logged=tps_logged, tps=tps,
             api_cost=api_cost, api_per_q=api_cost / len(pub), api_1k=api_cost / out_tok * 1000,
             tok_h=tok_h, priv_1k=gpu_hour / tok_h * 1000, monthly=gpu_hour * 730,
             tok_per_q=priv["output_tokens"].mean())
    m["ratio"] = m["priv_1k"] / m["api_1k"]
    m["breakeven"] = m["monthly"] / m["api_per_q"]
    m["capacity"] = tok_h * 730 / m["tok_per_q"]
    return m


# ---------------------------------------------------------------- charts
def style(fig, height=400, title=None, legend=True):
    fig.update_layout(template="plotly_white", height=height,
                      title=dict(text=f"<b>{title}</b>" if title else None, x=0.01, y=0.98, yanchor="top",
                                 font=dict(family="Inter, sans-serif", size=16)),
                      font=dict(family="Inter, Helvetica, Arial, sans-serif", size=13, color="#1b1b1f"),
                      margin=dict(l=10, r=20, t=60 if title else 20, b=70 if legend else 20), showlegend=legend,
                      legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="center", x=0.5, title=None,
                                  font=dict(size=12)),
                      hoverlabel=dict(font_size=13, font_family="Inter"), bargap=0.28, bargroupgap=0.08,
                      paper_bgcolor="white", plot_bgcolor="white")
    fig.update_xaxes(showgrid=False, automargin=True, title_standoff=10)
    fig.update_yaxes(gridcolor="#eef0f4", zeroline=False, automargin=True, title_standoff=10)
    return fig


def log_axis(fig, axis="y", title=""):
    """Log axis with clean ticks (1, 10, 100 ...) instead of minor labels."""
    (fig.update_yaxes if axis == "y" else fig.update_xaxes)(type="log", dtick=1, title=title, minor=dict(showgrid=False))
    return fig


def grouped_bar(df, x, y, color="deployment", fmt="{:.1f}", ytitle="", height=380, title=None, colors=COLORS,
                names=SHORT, horizontal=False):
    fig = go.Figure()
    for key in colors:
        d = df[df[color] == key]
        if d.empty:
            continue
        txt = [fmt.format(v) for v in d[y]]
        kw = dict(x=d[y], y=d[x], orientation="h") if horizontal else dict(x=d[x], y=d[y])
        fig.add_bar(name=names.get(key, key), marker_color=colors[key], text=txt, textposition="outside", cliponaxis=False, textfont=dict(size=12), hovertemplate=f"%{{{'y' if horizontal else 'x'}}}<br>{names.get(key, key)}: "
                                                    f"%{{text}}<extra></extra>", **kw)
    fig.update_layout(barmode="group")
    (fig.update_xaxes if horizontal else fig.update_yaxes)(title=ytitle)
    return style(fig, height, title)


CFG = {"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}}


def show(fig, key=None, select=False):
    """Render a chart; with select=True, clicking points returns them (Streamlit 1.35+)."""
    if select:
        try:
            return st.plotly_chart(fig, use_container_width=True, config=CFG, key=key,
                                   on_select="rerun", selection_mode=("points", "box"))
        except TypeError:
            pass
    st.plotly_chart(fig, use_container_width=True, config=CFG, key=key)
    return None


def selected_queries(event):
    """Query numbers of the points selected in a chart (customdata[0])."""
    try:
        pts = event.selection.points if hasattr(event, "selection") else event["selection"]["points"]
    except (KeyError, TypeError, AttributeError):
        return []
    out = []
    for p in pts:
        cd = p.get("customdata") if isinstance(p, dict) else getattr(p, "customdata", None)
        if cd is not None:
            v = cd[0] if isinstance(cd, (list, tuple)) else cd
            try:
                out.append(int(v))
            except (TypeError, ValueError):
                pass
    return sorted(set(out))


def query_detail(dataset, q):
    """Full walk-through of one query: request, both answers, verdicts and leakage."""
    queries = load_queries(dataset).set_index("q_index")
    resp = load("responses_final.csv", dataset)
    if q not in queries.index:
        st.write("Query not found.")
        return
    row = queries.loc[q]
    units = parse_units(row.get("pii_units"))
    st.markdown(f"#### Query {q} · {row.get('predicted_category', '')}")
    with st.container(border=True):
        st.markdown("**Request**")
        st.write(row["user_query"])
        st.markdown("**Private details:** " + (", ".join(f"`{u}`" for u in units) if units else "none listed"))
    cols = st.columns(2)
    for col, dep in zip(cols, ["private", "public"]):
        r = resp[(resp.q_index == q) & (resp.deployment == dep)]
        with col.container(border=True):
            st.markdown(f"**{LABEL[dep]}**")
            if r.empty:
                st.write("No answer saved.")
                continue
            r = r.iloc[0]
            a, b, c = st.columns(3)
            a.metric("Response time", f"{r['latency_s']:.2f} s")
            b.metric("Output tokens", f"{int(r['output_tokens']):,}")
            c.metric("Exposure", "100%" if dep == "public" else "0%")
            for tag, suf in [("gpt", ""), ("qwen", "_qwen")]:
                qj = load(f"quality_judgments{suf}.csv", dataset, required=False)
                lj = load(f"leakage_judgments{suf}.csv", dataset, required=False)
                if qj is None:
                    continue
                v = qj[(qj.q_index == q) & (qj.deployment == dep)].set_index("order")["verdict"]
                out = _outcome(v.get(1), v.get(2)) if len(v) == 2 else "—"
                leak = lj[(lj.q_index == q) & (lj.deployment == dep)].drop_duplicates("unit") if lj is not None else None
                leak_txt = f"{leak['verdict'].mean() * 100:.0f}% of details repeated" if leak is not None and len(leak) else "—"
                st.markdown(f"**{JUDGES[tag]}:** {out} · {leak_txt}")
            with st.expander("Show answer"):
                st.write(r["response"])
            lj = load("leakage_judgments.csv", dataset, required=False)
            if lj is not None:
                l = lj[(lj.q_index == q) & (lj.deployment == dep)].drop_duplicates("unit")
                if len(l):
                    with st.expander("Leakage per private detail (main judge)"):
                        st.dataframe(pd.DataFrame({"Private detail": l["unit"],
                                                   "In the answer?": l["verdict"].map({1: "Yes", 0: "No"})}),
                                     hide_index=True, use_container_width=True)
    with st.expander("Show the reference answer (original ChatGPT / GPT-4 reply)"):
        st.write(row["target_response"])
