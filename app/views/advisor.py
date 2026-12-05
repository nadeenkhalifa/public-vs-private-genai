"""Deployment Advisor: applies the decision framework of the study."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from utils import header, page_nav, load, cost_model, style, show, COLORS, NAVY

header("Deployment Advisor", "Describe your organization and get a deployment recommendation built on the "
                             "measured results and eight decision dimensions.")
ds = st.session_state.get("ds", "Original dataset")

DIMS = pd.DataFrame([
    ("Capability: quality", "Measured", 0.5, "Private at least as good; humans and SEM-BLEU slightly favour it"),
    ("Capability: speed", "Measured", -1, "Public about 5× faster per request"),
    ("Data governance", "Measured", 1, "0% vs 100% exposure; leakage in answers about equal"),
    ("Total cost of ownership", "Measured + literature", -1, "Public 2.6× cheaper per token; no break-even on one GPU"),
    ("Alignment and safety", "Literature", 0, "Trade-off: provider safety tuning vs auditability"),
    ("Integration fit", "Literature", -0.5, "A managed API needs no infrastructure"),
    ("Vendor risk and lock-in", "Literature", 1, "No dependence on one provider's prices and model changes"),
    ("Governance and compliance", "Literature", 1, "Full control over data residency and audit evidence"),
    ("Lifecycle management", "Literature", -1, "The provider handles updates and patching"),
], columns=["Dimension", "Evidence", "Rating", "Reason"])
WORD = {1: "Private", 0.5: "Private (slightly)", 0: "About equal", -0.5: "Public (slightly)", -1: "Public"}

left, right = st.columns([2, 3], gap="large")
with left:
    with st.container(border=True):
        st.markdown("<h3 class='step'><span class='eq-num'>1</span> Your Organization</h3>", unsafe_allow_html=True)
        sensitivity = st.radio("Personal or confidential data in requests", ["Little or none", "Some", "A lot"], index=1,
                               horizontal=True)
        must_stay = st.toggle("Data must not leave the organization (regulation, client contracts)")
        mixed = st.toggle("We have both sensitive and non-sensitive tasks")
        speed = st.toggle("Fast answers are critical (e.g. customer-facing)")
        skills = st.toggle("We have IT staff to run and secure a server", value=True)
        vendor = st.toggle("We are concerned about depending on one provider")
        volume = st.number_input("Expected requests per month", 0, 10_000_000, 20_000, 1_000)

if must_stay or sensitivity == "A lot":
    rec, why = ("Hybrid", "Send sensitive tasks to the private model and other tasks to the public API.") if mixed else \
               ("Private", "Keeping data inside the organization is the deciding factor, at no loss in quality.")
elif vendor and mixed:
    rec, why = "Hybrid", "A self-hosted option for critical processes reduces dependence on one provider."
elif vendor:
    rec, why = "Private or hybrid", "A self-hosted option reduces dependence on one provider's prices and model changes."
else:
    rec, why = "Public", "Without strict data requirements, the public API is faster, cheaper and needs no infrastructure."
color = {"Public": COLORS["public"], "Private": COLORS["private"]}.get(rec, NAVY)

with right:
    st.markdown("<h3 class='step'><span class='eq-num'>2</span> Our Recommendation</h3>", unsafe_allow_html=True)
    st.markdown(f"<div style='background:linear-gradient(135deg,{color},{color}cc);color:white;border-radius:18px;padding:24px 28px;box-shadow:0 8px 24px {color}40;'>"
                f"<div style='font-size:0.9rem;opacity:.85'>Recommended deployment</div>"
                f"<div style='font-family:Inter,sans-serif;font-size:2.3rem;font-weight:800;margin:2px 0 6px'>{rec}</div>"
                f"<div style='font-size:1rem'>{why}</div></div>", unsafe_allow_html=True)
    m = cost_model(load("responses_final.csv", ds))
    servers = max(1, int(np.ceil(volume / m["capacity"])))
    st.write("")
    from utils import kpi
    st.markdown(kpi("Monthly cost at your volume", f"${servers * m['monthly']:,.0f}", f"${volume * m['api_per_q']:,.0f}",
                    f"private: {servers} T4 server{'s' if servers > 1 else ''}, excluding staff"), unsafe_allow_html=True)
    st.write("")
    notes = []
    if rec != "Public":
        if speed:
            notes.append("**Speed:** one T4 answered about 5× slower than the API; plan for stronger hardware.")
        if not skills:
            notes.append("**Skills:** a private model must be run, secured and updated in-house; build or hire these skills first.")
        notes.append("**Security:** restrict access to the server and set an output limit on the model.")
    if rec in ("Public", "Hybrid"):
        notes.append("**Provider terms:** check how the provider uses and stores the data you send.")
    for n in notes:
        st.markdown("- " + n)

st.markdown("<h3 class='step'><span class='eq-num'>3</span> Why: The Eight Dimensions</h3>", unsafe_allow_html=True)
st.markdown("""<div class="card" style="font-size:.95rem;line-height:1.6;margin-bottom:12px">
<b>How the weights work.</b> Each dimension gets a weight from <b>0</b> to <b>5</b> for how much it matters to you:
<b>0</b> = does not matter at all, <b>1</b> = minor, <b>3</b> = important, <b>5</b> = a deciding factor.
The weights start from your answers in step 1. Raise a weight when that dimension drives your decision
(for example, data protection rules for data governance, or a tight budget for cost), and lower it when it hardly
affects you. Each bar is the weight multiplied by which deployment performed better: bars to the
<b style="color:#3b6ea8">right favour private</b>, bars to the <b style="color:#e07b28">left favour public</b>.</div>""",
            unsafe_allow_html=True)
default = {"Data governance": 5 if (must_stay or sensitivity == "A lot") else 3,
           "Governance and compliance": 5 if must_stay else 2, "Capability: speed": 5 if speed else 2,
           "Total cost of ownership": 3, "Vendor risk and lock-in": 4 if vendor else 1,
           "Lifecycle management": 3 if not skills else 1}
HELP = {
    "Capability: quality": "Raise it if answer accuracy is critical (e.g. legal or medical texts).",
    "Capability: speed": "Raise it if users wait for answers in real time (e.g. customer chat).",
    "Data governance": "Raise it if requests contain personal or confidential data.",
    "Total cost of ownership": "Raise it if budget is tight or volumes are high.",
    "Alignment and safety": "Raise it if harmful or off-brand answers would be costly.",
    "Integration fit": "Raise it if you want something running quickly with little IT effort.",
    "Vendor risk and lock-in": "Raise it if depending on one provider's prices and model changes worries you.",
    "Governance and compliance": "Raise it if regulators or clients require audits or data to stay in the country.",
    "Lifecycle management": "Raise it if you lack staff to update, patch and monitor a model.",
}
with st.expander("Adjust the weights (0 = not relevant, 5 = deciding factor)", expanded=True):
    cols = st.columns(3)
    weights = [cols[i % 3].slider(d, 0, 5, default.get(d, 2), key=f"w_{d}", help=HELP.get(d))
               for i, d in enumerate(DIMS["Dimension"])]
DIMS["Weight"] = weights
DIMS["Contribution"] = DIMS["Rating"] * DIMS["Weight"]
score = DIMS["Contribution"].sum() / max(1, DIMS["Weight"].sum())

d = DIMS.sort_values("Contribution")
fig = go.Figure(go.Bar(
    x=d["Contribution"], y=d["Dimension"], orientation="h",
    marker_color=[COLORS["private"] if v > 0 else COLORS["public"] if v < 0 else "#c9ccd1" for v in d["Contribution"]],
    customdata=np.stack([d["Rating"].map(WORD), d["Weight"], d["Reason"], d["Evidence"]], axis=1),
    hovertemplate="<b>%{y}</b><br>Better: %{customdata[0]} · weight %{customdata[1]}<br>%{customdata[2]}"
                  "<br><i>%{customdata[3]}</i><extra></extra>"))
fig.add_vline(x=0, line_color="#1b1b1f", line_width=1)
fig.update_xaxes(title="← favours public · weighted contribution · favours private →", zeroline=False)
lean = "private" if score > 0.15 else "public" if score < -0.15 else "neither side (a hybrid may fit)"
show(style(fig, 440, f"Weighted score {score:+.2f}: leans to {lean}", legend=False), key="adv")
st.caption("Which deployment wins each dimension comes from the study; the weights are your own and do not change the measured results. Hover a bar for the reason.")

page_nav("Deployment Advisor")
