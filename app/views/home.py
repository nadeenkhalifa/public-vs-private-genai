import streamlit as st
from utils import (per_answer, summary, cost_model, load, page_nav, grid, PAGES, PRIV, PUB, NAVY)

ds = st.session_state.get("ds", "Original dataset")
S = summary(per_answer(ds))
cm = cost_model(load("responses_final.csv", ds))
speed = S.loc["Median latency (s)", "private"] / S.loc["Median latency (s)", "public"]

st.markdown(f"""
<div style="background:linear-gradient(120deg,#1f2a44 0%,#2c4a78 55%,#3b6ea8 100%);
  border-radius:24px;padding:56px 48px 48px;color:white;text-align:center;margin-bottom:28px;">
  <div style="font-size:0.85rem;letter-spacing:.18em;text-transform:uppercase;opacity:.8;font-weight:600">
    Bachelor thesis · Business Informatics · German International University</div>
  <div class="hero-title" style="font-family:'DM Serif Display',Georgia,serif;font-size:3.4rem;font-weight:400;line-height:1.15;margin:14px 0 10px">
    Public or private AI?<br><span style="color:#f4a261">Measured, not guessed.</span></div>
  <div style="font-size:1.15rem;opacity:.92;max-width:820px;margin:0 auto">
    237 real business requests containing personal data were sent to a public API model and to a self-hosted model.
    Here is what that means for quality, privacy, speed and cost, and which option fits your organization.</div>
</div>""", unsafe_allow_html=True)

c1, c2, c3 = st.columns([1, 1, 1])
with c1:
    st.page_link(PAGES[2], label="Explore the results", icon=":material/monitoring:", use_container_width=True)
with c2:
    st.page_link(PAGES[6], label="Get a recommendation", icon=":material/explore:", use_container_width=True)
with c3:
    st.page_link(PAGES[1], label="See how it works", icon=":material/account_tree:", use_container_width=True)

st.markdown("<h2 class='disp'>Four Findings</h2>"
            "<p style='text-align:center;color:#5b5b66;margin-top:-4px'>Original dataset · open the Dashboard for the details</p>",
            unsafe_allow_html=True)


def finding(label, big, unit, text, winner):
    color = PRIV if winner.startswith("Private") else PUB if winner.startswith("Public") else NAVY
    return f"""<div class="card" style="text-align:center;border-top:5px solid {color}">
      <div style="font-size:.8rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:#5b5b66">{label}</div>
      <div style="font-family:'Inter';font-size:2.4rem;font-weight:800;color:{color};margin:6px 0 0;white-space:nowrap">{big}</div>
      <div style="font-size:.9rem;color:#5b5b66;margin-bottom:10px">{unit}</div>
      <div style="font-size:.95rem;line-height:1.45">{text}</div>
      <div class="push" style="padding-top:12px"><span class="badge" style="background:{color}1a;color:{color}">Advantage: {winner}</span></div>
    </div>"""


grid([
    finding("Privacy", "0% vs 100%", "of private details sent to a provider",
            "Only the public model sends the data outside. Inside the answers, both repeat about three quarters of the details.",
            "Private"),
    finding("Quality", f"{S.loc['Quality, Qwen strict (%)', 'private']:.1f}% vs {S.loc['Quality, Qwen strict (%)', 'public']:.1f}%",
            "of answers at least as good as the reference",
            "The main AI judge favoured the public model, but human reviewers and a second AI judge slightly favoured the private one.",
            "Private (slightly)"),
    finding("Speed", f"{speed:.0f}× faster", "public, per request (median)",
            f"The public API answered in {S.loc['Median latency (s)', 'public']:.1f} s against "
            f"{S.loc['Median latency (s)', 'private']:.1f} s on one rented T4 GPU.", "Public"),
    finding("Cost", f"{cm['ratio']:.1f}× cheaper", "public, per 1,000 tokens",
            f"One GPU would need {cm['breakeven']:,.0f} queries a month to break even but can only serve {cm['capacity']:,.0f}.",
            "Public"),
])

st.markdown("<h2 class='disp'>The Trade-off in One Sentence</h2>", unsafe_allow_html=True)
st.markdown(f"""<div class="card" style="text-align:center;font-size:1.25rem;line-height:1.6;padding:28px 36px">
  Running the model in-house keeps <b style="color:{PRIV}">all your data inside the organization</b> and gives
  answers that are just as good, but they arrive <b style="color:{PUB}">more slowly and cost more</b>.
  So the more sensitive and regulated your data, the stronger the case for a private model.</div>""",
            unsafe_allow_html=True)

st.markdown("<h2 class='disp'>How the Study Worked</h2>", unsafe_allow_html=True)
steps = [("237", "real requests", "from the PUPA-TNB dataset, each containing personal details"),
         ("2", "deployments", "Gemini 3.5 Flash-Lite via API and Mistral 7B self-hosted on one T4 GPU"),
         ("2 + 3", "AI judges + humans", "two independent AI judges, validated by three human annotators"),
         ("2", "languages", "the whole experiment repeated with the non-English text translated into Arabic")]
grid([f"""<div class="card" style="text-align:center">
      <div style="font-family:'Inter';font-size:2.2rem;font-weight:800;color:{NAVY}">{n}</div>
      <div style="font-weight:700;margin-bottom:6px">{t}</div><div style="color:#5b5b66;font-size:.92rem">{d}</div>
    </div>""" for n, t, d in steps])

st.markdown("<h2 class='disp'>Dig Deeper</h2>", unsafe_allow_html=True)
desc = {"How It Works": ("account_tree", "The five layers of the tool, from data to decision"),
        "Dashboard": ("monitoring", "Every result, interactive and filterable by judge, rule and category"),
        "Query Explorer": ("table_view", "All judged queries side by side, with a drill-down into each one"),
        "Thesis Figures": ("photo_library", "The figures produced for the thesis"),
        "Cost Calculator": ("payments", "Change prices and volume and watch the break-even move"),
        "Deployment Advisor": ("explore", "Describe your organization and get a recommendation"),
        "Live Comparison": ("forum", "Ask both models your own question, live")}
cards = []
for p in PAGES:
    if p.title in desc:
        icon, d = desc[p.title]
        url = getattr(p, "url_path", "") or ""
        cards.append(f"""<a href="/{url}" target="_self" style="text-decoration:none;color:inherit;display:flex">
          <div class="card" style="width:100%"><div style="display:flex;align-items:center;gap:8px;font-weight:700;font-size:1.05rem;color:{NAVY}">
          <span class="material-symbols-rounded" style="font-size:1.3rem;color:{PRIV}">{icon}</span>{p.title}
          <span style="margin-left:auto;color:#9aa3ad">→</span></div>
          <div style="color:#5b5b66;font-size:.92rem;margin-top:8px">{d}</div></div></a>""")
grid(cards, 3)

page_nav("Home")
