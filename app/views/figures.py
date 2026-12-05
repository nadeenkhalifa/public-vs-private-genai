"""Gallery of every figure produced by the experiment scripts (figures/ and arabic_run/figures/)."""
import streamlit as st
from utils import header, choice, page_nav, category_filter, ROOT

header("Thesis Figures", "Every chart produced by the experiment scripts, exactly as they appear in the thesis. "
                         "Open any figure full size or download it.")

# file-name prefix -> (thesis number, caption, group)
CAPTIONS = [
    ("fig4_1_architecture", ("Figure 4.1", "Architecture of the comparison tool", "Method")),
    ("fig_sembleu", ("", "SEM-BLEU scoring procedure", "Method")),
    ("fig1_quality", ("Figure 5.1", "Quality by judge and scoring rule", "Results")),
    ("fig2_outcomes", ("Figure 5.2", "Outcomes of the two-order comparison", "Results")),
    ("fig3_sem_bleu", ("Figure 5.3", "SEM-BLEU of both models", "Results")),
    ("fig5_privacy", ("Figure 5.4", "Exposure and leakage", "Results")),
    ("fig4_speed", ("Figure 5.5", "Response time", "Results")),
    ("fig6_cost", ("Figure 5.6", "Cost per 1,000 tokens and break-even", "Results")),
    ("overview", ("Figure 5.7", "Overview of the trade-off", "Results")),
]
# comparisons with published studies are left out: the Dashboard shows the benchmarks instead
EXCLUDE = ("compar", "article", "literature", "paper", "siyan", "benchmark", "related")


def describe(path):
    stem = path.stem.lower()
    for pre, cap in CAPTIONS:
        if stem.startswith(pre) or pre in stem:
            return cap
    return ("", path.stem.replace("_", " ").capitalize(), "Other")


sources = {"Original dataset": ROOT / "figures", "Arabic-translated dataset": ROOT / "arabic_run" / "figures"}
found = {k: sorted(p for ext in ("png", "jpg", "jpeg", "svg") for p in d.glob(f"*.{ext}")
                   if not any(w in p.stem.lower() for w in EXCLUDE))
            if d.exists() else []
         for k, d in sources.items()}
avail = [k for k, v in found.items() if v]
if not avail:
    st.info("No figures found. Put the PNG files in the project's figures/ folder "
            "(and arabic_run/figures/ for the Arabic run).", icon=":material/image_not_supported:")
    page_nav("Thesis Figures")
    st.stop()

with st.container(border=True):
    a, b, c = st.columns([1.1, 2, 1.3])
    with a:
        src = choice("Run", avail, key="fig_src",
                     fmt=lambda x: "Original" if x.startswith("Original") else "Arabic")
    items = [(p, *describe(p)) for p in found[src]]
    groups = [g for g in ["Method", "Results", "Discussion", "Other"] if any(i[3] == g for i in items)]
    with b:
        sel = category_filter(groups, "fig_grp", "Sections")
    with c:
        ncol = choice("Layout", [1, 2], key="fig_cols", default=2, fmt=lambda n: "1 per row" if n == 1 else "2 per row")

items = sorted([i for i in items if i[3] in sel], key=lambda i: (i[1] == "", i[1], i[2]))
st.caption(f"{len(items)} figure{'s' if len(items) != 1 else ''} · the interactive versions of the results charts "
           "are on the Dashboard.")


@st.dialog("Figure", width="large")
def zoom(path, num, cap):
    st.image(str(path), use_container_width=True)
    st.markdown(f"**{num}** {cap}" if num else cap)


for start in range(0, len(items), ncol):
    cols = st.columns(ncol, gap="medium")
    for col, (path, num, cap, grp) in zip(cols, items[start:start + ncol]):
        with col.container(border=True):
            st.image(str(path), use_container_width=True)
            st.markdown(f"<div class='fig-cap'><b>{num}</b> {cap}</div>" if num else
                        f"<div class='fig-cap'>{cap}</div>", unsafe_allow_html=True)
            x, y = st.columns(2)
            if x.button("Enlarge", key=f"z_{path}", icon=":material/zoom_in:", use_container_width=True):
                zoom(path, num, cap)
            y.download_button("Download", path.read_bytes(), path.name, key=f"d_{path}",
                              icon=":material/download:", use_container_width=True)

page_nav("Thesis Figures")
