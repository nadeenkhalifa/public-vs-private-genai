"""Cost calculator: equations 1-10 laid out step by step."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from utils import header, dataset_control, kpi_row, page_nav, load, cost_model, style, show, COLORS, NAVY

header("Cost Calculator", "What would each option cost you? Adjust the prices, GPU use and monthly volume; "
                          "the starting values are the ones measured in the study.")

left, right = st.columns([1, 2.6], gap="large")
with left:
    with st.container(border=True):
        st.markdown("##### :material/tune: Assumptions")
        ds = dataset_control("cost")
        resp = load("responses_final.csv", ds)
        base = cost_model(resp)
        if st.button("Reset to thesis values", icon=":material/restart_alt:", use_container_width=True):
            for k in ["c_in", "c_out", "c_gpu", "c_util", "c_tps", "c_vol"]:
                st.session_state.pop(k, None)
        in_price = st.number_input("API input price ($ / 1M tokens)", 0.0, 50.0, 0.30, 0.05, key="c_in")
        out_price = st.number_input("API output price ($ / 1M tokens)", 0.0, 100.0, 2.50, 0.10, key="c_out")
        gpu_hour = st.number_input("GPU rental ($ / hour)", 0.05, 20.0, 0.526, 0.01, key="c_gpu")
        util = st.slider("GPU utilization", 0.1, 1.0, 0.80, 0.05, key="c_util")
        tps = st.number_input("Private throughput (tokens / s)", 1.0, 500.0, float(round(base["tps_logged"], 2)), 1.0,
                              format="%.2f", key="c_tps",
                              help=f"Logged in this run: {base['tps_logged']:.2f} tokens/s on one T4")
        volume = st.number_input("Your queries per month", 0, 5_000_000, 50_000, 5_000, key="c_vol")

m = cost_model(resp, in_price, out_price, gpu_hour, util, tps)
servers = max(1, int(np.ceil(volume / m["capacity"])))
with right:
    kpi_row([("Cost per 1K tokens", f"${m['priv_1k']:.5f}", f"${m['api_1k']:.5f}", f"private {m['ratio']:.1f}× public"),
             ("At your volume", f"${servers * m['monthly']:,.0f}", f"${volume * m['api_per_q']:,.0f}",
              f"per month · {servers} server{'s' if servers > 1 else ''}"),
             ("Queries per month", f"{m['breakeven']:,.0f}", f"{m['capacity']:,.0f}",
              "needed to break even vs what one GPU can serve", ("Break-even", "One GPU"))])
    st.write("")
    if m["breakeven"] <= m["capacity"]:
        st.success(f"Private becomes cheaper above **{m['breakeven']:,.0f}** queries per month, which one GPU can handle.",
                   icon=":material/check_circle:")
    else:
        st.error(f"One GPU cannot reach the break-even volume: it would need **{m['breakeven'] / m['capacity']:.1f}×** "
                 "its throughput, so the public API stays cheaper at every volume one GPU can serve.",
                 icon=":material/info:")
    vmax = int(max(m["breakeven"], m["capacity"], volume) * 1.3)
    vols = np.linspace(0, vmax, 300)
    srv = np.maximum(1, np.ceil(vols / m["capacity"]))
    fig = go.Figure()
    fig.add_scatter(x=vols, y=vols * m["api_per_q"], name="Public API", line=dict(color=COLORS["public"], width=3.5),
                    hovertemplate="%{x:,.0f} queries: $%{y:,.0f}<extra>Public</extra>")
    fig.add_scatter(x=vols, y=srv * m["monthly"], name="Private (GPU servers as needed)", line_shape="hv",
                    line=dict(color=COLORS["private"], width=3.5), customdata=srv,
                    hovertemplate="%{x:,.0f} queries: $%{y:,.0f} (%{customdata} servers)<extra>Private</extra>")
    for x, txt, dash, col, y in [(m["capacity"], "One GPU's capacity", "dot", "#6b6b75", 1.03),
                                 (m["breakeven"], "Break-even", "dash", "#c8553d", 1.03),
                                 (volume, "Your volume", "solid", "#3f8f4f", 0.93)]:
        fig.add_vline(x=x, line_dash=dash, line_color=col)
        fig.add_annotation(x=x, yref="paper", y=y, text=txt, showarrow=False, bgcolor="rgba(255,255,255,.85)",
                           font=dict(size=12, color=col))
    fig.update_xaxes(title="Queries per month", tickformat="~s")
    fig.update_yaxes(title="$ per month")
    show(style(fig, 440, "Monthly cost by volume"), key="cost_line")
    st.caption("The private line steps up each time another GPU is needed. Staff, maintenance and energy are not included.")

st.markdown("<h3 class='sec'>The Calculation, Step by Step</h3>", unsafe_allow_html=True)
st.caption(f"Logged in this run: {m['in_tok']:,} input and {m['out_tok']:,} output (+ thinking) tokens for {m['n']} "
           f"public answers; {m['tok_per_q']:.1f} output tokens per private answer on average.")
STEPS = [
    ("Public", [
        (1, "API cost of the run", r"C_{API} = T_{in}\,p_{in} + T_{out}\,p_{out}", f"${m['api_cost']:.4f}"),
        (2, "Cost per query", r"c_q = \dfrac{C_{API}}{n}", f"${m['api_per_q']:.6f}"),
        (3, "Public cost per 1K tokens", r"c_{pub} = \dfrac{C_{API}}{T_{out}} \times 1000", f"${m['api_1k']:.5f}"),
    ]),
    ("Private", [
        (4, "Throughput", r"r = \dfrac{\sum \text{output tokens}}{\sum \text{seconds}}", f"{m['tps']:.2f} tok/s"),
        (5, "Tokens per hour", r"T_h = r \times 3600 \times u", f"{m['tok_h']:,.0f}"),
        (6, "Private cost per 1K tokens", r"c_{priv} = \dfrac{g}{T_h} \times 1000", f"${m['priv_1k']:.5f}"),
    ]),
    ("Comparison", [
        (7, "Cost ratio", r"R = \dfrac{c_{priv}}{c_{pub}}", f"{m['ratio']:.2f}×"),
        (8, "Monthly server cost", r"C_{month} = g \times 730", f"${m['monthly']:,.2f}"),
        (9, "Break-even volume", r"V_{BE} = \dfrac{C_{month}}{c_q}", f"{m['breakeven']:,.0f}"),
        (10, "Capacity of one GPU", r"V_{max} = \dfrac{T_h \times 730}{\bar{t}_q}", f"{m['capacity']:,.0f}"),
    ]),
]
cols = st.columns(3, gap="medium")
GC = {"Public": (COLORS["public"], "Public API"), "Private": (COLORS["private"], "Private server"),
      "Comparison": (NAVY, "Public vs private")}
for col, (group, eqs) in zip(cols, STEPS):
    c, title = GC[group]
    with col:
        st.markdown(f"<div class='eq-group' style='background:{c};color:white'>{title}</div>", unsafe_allow_html=True)
        for num, name, tex, val in eqs:
            with st.container(border=True):
                a, b = st.columns([3, 2])
                a.markdown(f"<span class='eq-num' style='background:{c}'>{num}</span> <span class='eq-name'>{name}</span>",
                           unsafe_allow_html=True)
                b.markdown(f"<div class='eq-val' style='color:{c}'>{val}</div>", unsafe_allow_html=True)
                st.latex(tex)
rows = [("T<sub>in</sub>, T<sub>out</sub>", "input / output (+ thinking) tokens of the public run", f"{m['in_tok']:,} / {m['out_tok']:,}"),
        ("p<sub>in</sub>, p<sub>out</sub>", "API price per 1M input / output tokens", f"${in_price:g} / ${out_price:g}"),
        ("n", "public answers", f"{m['n']}"),
        ("r", "private throughput (tokens per second)", f"{m['tps']:.2f}"),
        ("u", "GPU utilization", f"{util:.0%}"),
        ("g", "GPU rental per hour", f"${gpu_hour:g}"),
        ("t̄<sub>q</sub>", "mean output tokens per private answer", f"{m['tok_per_q']:.1f}"),
        ("730", "hours per month", "")]
with st.expander("Symbols"):
    st.markdown("<table style='width:100%;border-collapse:collapse;font-family:Inter,sans-serif;font-size:.98rem'>"
                "<tr style='background:#f4f6fa'><th style='text-align:left;padding:8px 12px'>Symbol</th>"
                "<th style='text-align:left;padding:8px 12px'>Meaning</th><th style='text-align:left;padding:8px 12px'>Value</th></tr>"
                + "".join(f"<tr style='border-top:1px solid #e8ebf2'><td style='padding:8px 12px;font-weight:600;font-style:italic'>{a}</td>"
                          f"<td style='padding:8px 12px'>{b}</td><td style='padding:8px 12px'>{c}</td></tr>" for a, b, c in rows)
                + "</table>", unsafe_allow_html=True)

page_nav("Cost Calculator")
