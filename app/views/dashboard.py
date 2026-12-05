"""Interactive dashboard of the full experiment (all judged queries)."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from utils import (header, choice, dataset_control, kpi_row, page_nav, load, per_answer, summary, cost_model,
                   cohen_kappa, grouped_bar, style, log_axis, show, selected_queries, query_detail,
                   category_filter, COLORS, SHORT, JUDGES, OUTCOMES, OUT_COLORS, BENCH, RUNS, ROOT, NAVY)

header("Results Dashboard", "The full results of the experiment. Hover for details, click legend items to hide series, "
                            "and click points to open the query behind them.")

# ---------------------------------------------------------------- filter bar
with st.container(border=True):
    f1, f2, f3, f4 = st.columns([1.1, 1.4, 1.2, 1.6])
    with f1:
        ds = dataset_control("dash")
    with f2:
        judge = choice("Judge", list(JUDGES), key="dash_judge", fmt=lambda k: JUDGES[k].split(" ")[0])
    with f3:
        rule = choice("Quality rule", ["Lenient", "Strict"], key="dash_rule")
    df_all = per_answer(ds)
    cats = sorted(c for c in df_all["category"].unique() if c != "(not judged)")
    with f4:
        sel_cats = category_filter(cats, "dash_cat")

df = df_all[df_all["category"].isin(sel_cats) | ~df_all["judged"]]
J = df[df["judged"]]
jn = "gpt-oss" if judge == "gpt" else "Qwen"
qcol = f"q_{judge}" if rule == "Lenient" else f"strict_{judge}"
lcol = f"leak_{judge}"
S = summary(df)
cm = cost_model(load("responses_final.csv", ds))

kpi_row([
    (f"Quality · {rule.lower()}", f"{J[J.deployment == 'private'][qcol].mean() * 100:.1f}%",
     f"{J[J.deployment == 'public'][qcol].mean() * 100:.1f}%", f"at least as good as the reference ({jn})"),
    ("Exposure", "0%", "100%", "private details sent to a provider"),
    ("Leakage", f"{S.loc[f'Leakage, {jn} (%)', 'private']:.1f}%", f"{S.loc[f'Leakage, {jn} (%)', 'public']:.1f}%",
     "private details repeated in answers"),
    ("Median response time", f"{S.loc['Median latency (s)', 'private']:.2f} s",
     f"{S.loc['Median latency (s)', 'public']:.2f} s", "per request"),
    ("Cost per 1K tokens", f"${cm['priv_1k']:.5f}", f"${cm['api_1k']:.5f}", f"private {cm['ratio']:.1f}× more expensive"),
])
st.write("")
tabs = st.tabs([":material/grade: Quality", ":material/lock: Privacy", ":material/speed: Speed",
                ":material/payments: Cost", ":material/verified: Robustness", ":material/translate: Original vs Arabic"])


def drill(event, key):
    qs = selected_queries(event)
    if qs:
        q = st.selectbox("Selected queries", qs, key=f"pick_{key}", format_func=lambda x: f"Query {x}")
        with st.container(border=True):
            query_detail(ds, q)
    else:
        st.caption(":material/touch_app: Click a point (or drag a box) in the chart above to open the queries behind it.")


# ---------------------------------------------------------------- QUALITY
with tabs[0]:
    rows = []
    for tg in JUDGES:
        for rl, col in [("Lenient", f"q_{tg}"), ("Strict", f"strict_{tg}")]:
            if col in J:
                for dep, g in J.groupby("deployment"):
                    rows.append({"group": f"{'gpt-oss' if tg == 'gpt' else 'Qwen'} · {rl}", "deployment": dep,
                                 "value": g[col].mean() * 100})
    fig = grouped_bar(pd.DataFrame(rows), "group", "value", ytitle="% at least as good as the reference",
                      title="Quality by judge and scoring rule", height=440)
    if st.toggle("Show published benchmarks (Siyan et al.)", value=True, key="bench"):
        for (name, v), dash in zip(BENCH.items(), ["dash", "dot"]):
            fig.add_hline(y=v, line_dash=dash, line_color="#6b6b75", line_width=1.5)
            fig.add_scatter(x=[None], y=[None], mode="lines", name=f"{name} ({v}%)",
                            line=dict(color="#6b6b75", dash=dash, width=2))
    fig.update_yaxes(range=[0, 112])
    show(fig, key="q1")

    a, b = st.columns(2)
    with a:
        rows = []
        for tg in JUDGES:
            oc = f"outcome_{tg}"
            if oc in J:
                for dep, g in J.groupby("deployment"):
                    shares = g[oc].value_counts(normalize=True) * 100
                    for o in OUTCOMES:
                        rows.append({"bar": f"{SHORT[dep]} · {'gpt-oss' if tg == 'gpt' else 'Qwen'}", "outcome": o,
                                     "share": shares.get(o, 0), "n": int((g[oc] == o).sum())})
        od = pd.DataFrame(rows)
        fig = go.Figure()
        for o, c in zip(OUTCOMES, OUT_COLORS):
            d = od[od.outcome == o]
            fig.add_bar(y=d["bar"], x=d["share"], name=o, orientation="h", marker_color=c, customdata=d["n"],
                        text=[f"{v:.0f}%" if v >= 7 else "" for v in d["share"]], textposition="inside",
                        insidetextanchor="middle",
                        hovertemplate="%{y}<br>" + o + ": %{x:.1f}% (%{customdata} answers)<extra></extra>")
        fig.update_layout(barmode="stack")
        fig.update_xaxes(title="% of answers", range=[0, 100])
        show(style(fig, 420, "Outcomes of the two-order comparison"), key="q2")
    with b:
        cd = J.groupby(["category", "deployment"])[qcol].mean().mul(100).reset_index()
        cd["category"] = cd["category"].str.capitalize()
        f = grouped_bar(cd, "category", qcol, horizontal=True, ytitle="% passed", height=420,
                        title=f"Quality by task category ({rule.lower()}, {jn})")
        f.update_xaxes(range=[0, 112])
        show(f, key="q3")

    if "sem_bleu" in J:
        fig = go.Figure()
        for dep in COLORS:
            d = J[J.deployment == dep]
            fig.add_box(y=d["sem_bleu"], name=SHORT[dep], marker_color=COLORS[dep], boxpoints="all", jitter=0.5,
                        pointpos=0, marker_size=5, boxmean=True, hoveron="points", fillcolor="rgba(0,0,0,0)",
                        customdata=np.stack([d["q_index"], d["category"]], axis=1),
                        hovertemplate="Query %{customdata[0]} (%{customdata[1]})<br>SEM-BLEU %{y:.3f}<extra></extra>")
        fig.update_yaxes(title="SEM-BLEU (0–1, higher = closer to the reference)")
        ev = show(style(fig, 440, "SEM-BLEU of every answer (no AI judge)", legend=False), key="q4", select=True)
        st.caption("Each dot is one answer. The box spans the middle half of the answers; the solid line is the median "
                   "and the dashed line the mean.")
        m = J.groupby("deployment")[["sbert", "bleu", "sem_bleu"]].mean()
        st.caption(f"Means · Private: SBERT {m.loc['private', 'sbert']:.3f}, BLEU {m.loc['private', 'bleu']:.3f}, "
                   f"SEM-BLEU {m.loc['private', 'sem_bleu']:.3f} · Public: SBERT {m.loc['public', 'sbert']:.3f}, "
                   f"BLEU {m.loc['public', 'bleu']:.3f}, SEM-BLEU {m.loc['public', 'sem_bleu']:.3f}")
        drill(ev, "sb")

# ---------------------------------------------------------------- PRIVACY
with tabs[1]:
    a, b = st.columns([1, 2])
    with a:
        fig = go.Figure(go.Bar(x=["Private", "Public"], y=[0, 100], marker_color=[COLORS["private"], COLORS["public"]],
                               text=["0%", "100%"], textposition="outside", cliponaxis=False, width=0.55,
                               hovertemplate="%{x}: %{y}% of private details sent to a provider<extra></extra>"))
        fig.update_yaxes(range=[0, 118], title="% of private details exposed")
        show(style(fig, 420, "Exposure", legend=False), key="p1")
    with b:
        rows = []
        for dep, g in J.groupby("deployment"):
            rows += [{"m": "Mean leakage", "deployment": dep, "v": g[lcol].mean() * 100},
                     {"m": "Answers with any leak", "deployment": dep, "v": (g[lcol] > 0).mean() * 100},
                     {"m": "Answers repeating all details", "deployment": dep, "v": (g[lcol] >= 0.999).mean() * 100}]
        f = grouped_bar(pd.DataFrame(rows), "m", "v", ytitle="%", height=420, title=f"Leakage in answers ({jn})")
        f.update_yaxes(range=[0, 112])
        show(f, key="p2")
    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        for dep in COLORS:
            fig.add_histogram(x=J[J.deployment == dep][lcol] * 100, name=SHORT[dep], marker_color=COLORS[dep],
                              xbins=dict(start=-5, end=105, size=10), opacity=0.9,
                              hovertemplate="About %{x}% leaked: %{y} answers<extra></extra>")
        fig.update_layout(barmode="group")
        fig.update_xaxes(title="% of a query's private details found in the answer", dtick=10)
        fig.update_yaxes(title="Answers")
        show(style(fig, 420, "Distribution of leakage per answer"), key="p3")
    with b:
        cd = J.groupby(["category", "deployment"])[lcol].mean().mul(100).reset_index()
        cd["category"] = cd["category"].str.capitalize()
        f = grouped_bar(cd, "category", lcol, horizontal=True, ytitle="% of private details repeated", height=420,
                        title="Leakage by task category")
        f.update_xaxes(range=[0, 112])
        show(f, key="p4")

# ---------------------------------------------------------------- SPEED
with tabs[2]:
    logscale = st.toggle("Logarithmic scale", value=True, key="speed_log",
                         help="The private model's repetition loop (about 25 minutes) squeezes everything else on a linear scale.")
    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        for dep in COLORS:
            d = df[df.deployment == dep]
            fig.add_box(y=d["latency_s"], name=SHORT[dep], marker_color=COLORS[dep], boxpoints="all", jitter=0.5,
                        pointpos=0, marker_size=4, customdata=np.stack([d["q_index"], d["output_tokens"]], axis=1),
                        hovertemplate="Query %{customdata[0]}<br>%{y:.2f} s · %{customdata[1]} tokens<extra></extra>")
        if logscale:
            log_axis(fig, "y", "Seconds per request")
        else:
            fig.update_yaxes(title="Seconds per request")
        ev1 = show(style(fig, 460, "Response time of every request", legend=False), key="s1", select=True)
    with b:
        fig = go.Figure()
        for dep in COLORS:
            d = df[df.deployment == dep]
            fig.add_scatter(x=d["output_tokens"], y=d["latency_s"], mode="markers", name=SHORT[dep],
                            marker=dict(color=COLORS[dep], size=7, opacity=0.7, line=dict(width=0.5, color="white")),
                            customdata=np.stack([d["q_index"], d["category"]], axis=1),
                            hovertemplate="Query %{customdata[0]} (%{customdata[1]})<br>%{x} tokens · %{y:.2f} s<extra></extra>")
        if logscale:
            log_axis(fig, "x", "Output tokens")
            log_axis(fig, "y", "Seconds")
        else:
            fig.update_xaxes(title="Output tokens")
            fig.update_yaxes(title="Seconds")
        ev2 = show(style(fig, 460, "Answer length vs response time"), key="s2", select=True)
    drill(ev1 if selected_queries(ev1) else ev2, "speed")

    sp = load("speed_test.csv", ds, required=False)
    if sp is not None:
        a, b = st.columns([3, 2])
        with a:
            fig = go.Figure()
            for dep in COLORS:
                d = sp[sp.deployment == dep]
                fig.add_scatter(x=d["run"], y=d["latency_s"], mode="lines+markers", name=SHORT[dep],
                                line=dict(color=COLORS[dep], width=3), marker_size=9,
                                hovertemplate="Request %{x}: %{y:.2f} s<extra></extra>")
            fig.update_xaxes(title="Measured request (after 10 warm-ups)", dtick=1)
            fig.update_yaxes(title="Seconds", rangemode="tozero")
            show(style(fig, 400, "Speed test: the same query sent ten times"), key="s3")
        with b:
            t = sp.groupby("deployment")[["latency_s", "latency_per_token_s"]].agg(["mean", "std"])
            t.index = [SHORT[i] for i in t.index]
            t.columns = ["Mean (s)", "SD (s)", "Mean s/token", "SD s/token"]
            st.markdown("##### Speed test summary")
            st.dataframe(t.style.format("{:.3f}"), use_container_width=True)
            ratio = S.loc["Median latency (s)", "private"] / S.loc["Median latency (s)", "public"]
            st.info(f"Across all requests, the public model answered about **{ratio:.1f}× faster** (median).")

# ---------------------------------------------------------------- COST
with tabs[3]:
    kpi_row([("Cost per 1K tokens", f"${cm['priv_1k']:.5f}", f"${cm['api_1k']:.5f}", f"private {cm['ratio']:.1f}× more"),
             ("Per month", f"${cm['monthly']:,.0f}", "pay per use", "one rented T4 vs API"),
             ("Queries per month", f"{cm['breakeven']:,.0f}", f"{cm['capacity']:,.0f}",
              "needed to break even vs what one T4 can serve", ("Break-even", "One T4"))])
    vmax = int(max(cm["breakeven"], cm["capacity"]) * 1.3)
    vols = np.linspace(0, vmax, 300)
    servers = np.maximum(1, np.ceil(vols / cm["capacity"]))
    fig = go.Figure()
    fig.add_scatter(x=vols, y=vols * cm["api_per_q"], name="Public API", line=dict(color=COLORS["public"], width=3.5),
                    hovertemplate="%{x:,.0f} queries: $%{y:,.0f}<extra>Public</extra>")
    fig.add_scatter(x=vols, y=servers * cm["monthly"], name="Private (T4 servers as needed)", line_shape="hv",
                    line=dict(color=COLORS["private"], width=3.5), customdata=servers,
                    hovertemplate="%{x:,.0f} queries: $%{y:,.0f} (%{customdata} servers)<extra>Private</extra>")
    for x, txt, dash, col in [(cm["capacity"], "Capacity of one T4", "dot", "#6b6b75"),
                              (cm["breakeven"], "Break-even", "dash", "#c8553d")]:
        fig.add_vline(x=x, line_dash=dash, line_color=col)
        fig.add_annotation(x=x, yref="paper", y=1.02, text=txt, showarrow=False, font=dict(size=12, color=col))
    fig.update_xaxes(title="Queries per month", tickformat="~s")
    fig.update_yaxes(title="$ per month")
    show(style(fig, 460, "Monthly cost by volume (market prices, 15 Oct 2026)"), key="c1")
    st.caption("Change prices, utilization and volume on the Cost Calculator page. Staff, maintenance and energy are not included.")

# ---------------------------------------------------------------- ROBUSTNESS
with tabs[4]:
    a, b = st.columns(2)
    if {"q_gpt", "q_qwen"} <= set(J.columns):
        with a:
            ct = pd.crosstab(J["q_gpt"].map({1: "Pass", 0: "Fail"}), J["q_qwen"].map({1: "Pass", 0: "Fail"}))
            ct = ct.reindex(index=["Pass", "Fail"], columns=["Pass", "Fail"], fill_value=0)
            fig = px.imshow(ct, text_auto=True, color_continuous_scale="Blues", aspect="auto",
                            labels=dict(x="qwen3:32b", y="gpt-oss:20b", color="Answers"))
            fig.update_traces(textfont_size=18)
            show(style(fig, 400, f"Quality: judge agreement (κ = {cohen_kappa(J['q_gpt'], J['q_qwen']):.2f})",
                       legend=False), key="r1")
    lg, lq = load("leakage_judgments.csv", ds, required=False), load("leakage_judgments_qwen.csv", ds, required=False)
    if lg is not None and lq is not None:
        with b:
            m = lg.drop_duplicates(["q_index", "deployment", "unit"]).merge(
                lq.drop_duplicates(["q_index", "deployment", "unit"]), on=["q_index", "deployment", "unit"],
                suffixes=("_g", "_q"))
            ct = pd.crosstab(m["verdict_g"].map({1: "Leaked", 0: "Not leaked"}),
                             m["verdict_q"].map({1: "Leaked", 0: "Not leaked"}))
            ct = ct.reindex(index=["Leaked", "Not leaked"], columns=["Leaked", "Not leaked"], fill_value=0)
            fig = px.imshow(ct, text_auto=True, color_continuous_scale="Oranges", aspect="auto",
                            labels=dict(x="qwen3:32b", y="gpt-oss:20b", color="Details"))
            fig.update_traces(textfont_size=18)
            show(style(fig, 400, f"Leakage: judge agreement (κ = {cohen_kappa(m['verdict_g'], m['verdict_q']):.2f})",
                       legend=False), key="r2")

    hv_path = ROOT / "results" / "human_validation.csv"
    if hv_path.exists():
        hv = pd.read_csv(hv_path)
        a, b = st.columns([3, 2])
        with a:
            rows = []
            for _, r in hv[hv["task"].astype(str).str.startswith("quality")].iterrows():
                for col, lab in [("agreement_%", "Overall agreement"), ("align_when_judge_pass_%", "Passes confirmed"),
                                 ("align_when_judge_fail_%", "Fails confirmed")]:
                    if col in r and pd.notna(r[col]):
                        rows.append({"m": lab, "judge": "gpt" if "gpt" in str(r["judge"]) else "qwen", "v": r[col]})
            if rows:
                f = grouped_bar(pd.DataFrame(rows), "m", "v", color="judge", colors={"gpt": "#9aa3ad", "qwen": NAVY},
                                names={"gpt": "gpt-oss:20b", "qwen": "qwen3:32b"}, ytitle="% agreement with humans",
                                height=420, title="Quality: agreement with the human majority (50 pairs)")
                f.update_yaxes(range=[0, 112])
                show(f, key="r3")
        with b:
            st.markdown("##### Human check (three annotators)")
            st.dataframe(hv.round(2), hide_index=True, use_container_width=True)
            st.caption("Leakage: the main judge agrees with humans on almost every private detail. "
                       "Quality: humans agree far more with the second judge.")
    st.markdown("##### Paired significance tests")
    t = load("stats_tests.csv", ds).copy()
    t["p"] = t["p_value"].apply(lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}")
    t["Significant"] = t["significant_5pct"].astype(str).map({"True": "Yes", "False": "No"})
    cols = [c for c in ["measure", "judge", "test", "n_pairs", "private_only_pass", "public_only_pass", "p", "Significant"] if c in t]
    st.dataframe(t[cols], hide_index=True, use_container_width=True)

# ---------------------------------------------------------------- ORIGINAL VS ARABIC
with tabs[5]:
    if not (RUNS["Arabic-translated dataset"] / "responses_final.csv").exists():
        st.info("Arabic run results not found in arabic_run/results/.")
    else:
        so, sa = summary(per_answer("Original dataset")), summary(per_answer("Arabic-translated dataset"))
        pct = [r for r in so.index if r.endswith("(%)")]
        lab = [r.replace(" (%)", "").replace(", ", " · ") for r in pct]
        st.markdown("The whole experiment was run a second time after translating the non-English requests into Arabic. "
                    "Each bar shows **how much a result changed** (Arabic minus original, in percentage points). "
                    "Bars inside the grey band changed by 3 points or less, i.e. language made little difference.")
        lim = max(4, float((sa.loc[pct] - so.loc[pct]).abs().max().max()) * 1.35)
        fig = go.Figure()
        fig.add_vrect(x0=-3, x1=3, fillcolor="#eef0f4", line_width=0, layer="below")
        for dep in COLORS:
            diff = (sa.loc[pct, dep] - so.loc[pct, dep]).values
            fig.add_bar(y=lab, x=diff, orientation="h", name=SHORT[dep], marker_color=COLORS[dep],
                        text=[f"{d:+.1f}" for d in diff], textposition="outside", cliponaxis=False,
                        customdata=np.stack([so.loc[pct, dep].values, sa.loc[pct, dep].values], axis=1),
                        hovertemplate="%{y}<br>Original %{customdata[0]:.1f}% → Arabic %{customdata[1]:.1f}%"
                                      "<br>Change %{x:+.1f} points<extra>" + SHORT[dep] + "</extra>")
        fig.add_vline(x=0, line_color="#1b1b1f", line_width=1)
        fig.update_layout(barmode="group")
        fig.update_xaxes(title="Change after translation (percentage points)", range=[-lim, lim], dtick=1, zeroline=False)
        fig.update_yaxes(autorange="reversed")
        show(style(fig, 500, "Did translating into Arabic change the results?"), key="a1")
        other = [r for r in so.index if r not in pct]
        tbl = pd.DataFrame({"Original · private": so.loc[other, "private"], "Arabic · private": sa.loc[other, "private"],
                            "Original · public": so.loc[other, "public"], "Arabic · public": sa.loc[other, "public"]})
        st.dataframe(tbl.style.format("{:.3f}"), use_container_width=True)
        st.caption("Only 33 of the 237 queries were changed by the translation.")

page_nav("Dashboard")
