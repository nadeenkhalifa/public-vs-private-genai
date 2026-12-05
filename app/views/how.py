import streamlit as st
from utils import header, choice, page_nav

header("How It Works", "A pipeline of five layers connected by saved files, so every stage can be checked or rerun on its own")

LAYERS = [
    ("Data", "#3b6ea8", "What is tested",
     "Loads the 237 PUPA-TNB queries: real user requests containing private details, each with a reference "
     "answer and a list of its private details (PII units). An Arabic-translated version is created for the language check.",
     ["PUPA-TNB dataset (Hugging Face)", "Translation notebook (qwen3:32b, private details locked)"],
     ["pupa_tnb_train.csv"]),
    ("Execution", "#e07b28", "Both models answer the same queries",
     "Sends every query to the public model (Gemini 3.5 Flash-Lite, through Google's API) and to the private model "
     "(Mistral 7B on one T4 GPU, through Ollama) with identical settings. Each answer is saved with its tokens and "
     "response time, and a separate speed test sends one query ten times to each model.",
     ["Notebook “Thesis”", "Gemini API client", "Ollama + Mistral 7B"], ["responses_final.csv", "speed_test.csv"]),
    ("Evaluation", "#6b5bb5", "Quality and privacy are judged",
     "AI judges compare each answer with the reference in both orders (quality) and check whether each private "
     "detail appears in the answer (leakage). A second judge, a second PII extraction and a human check by three "
     "annotators test whether these verdicts can be trusted. All judging runs locally.",
     ["gpt-oss:20b (main judge)", "qwen3:32b (second judge, PII extraction)", "Human-check workbooks"],
     ["quality_judgments.csv", "leakage_judgments.csv", "human_validation.csv"]),
    ("Analysis", "#5f6b73", "Results are calculated",
     "Python scripts calculate SEM-BLEU, the cost model (equations 1–10), agreement between judges and with humans, "
     "paired significance tests, the comparison of the two datasets and the figures.",
     ["sem_bleu.py", "cost.py", "judge_compare.py", "pii_compare.py", "stats_tests.py", "compare_runs.py",
      "visualizations.py"], ["result tables", "stats_tests.csv", "figures"]),
    ("Decision", "#3f8f4f", "Results become a recommendation",
     "The measured results fill three of Ganje's eight dimensions (capability, data governance, total cost of "
     "ownership); the other five come from the literature. The combined picture becomes a recommendation for "
     "typical organizational profiles.", ["Decision framework (Chapter 6)", "Deployment Advisor page"],
     ["recommendation"]),
]

# flow strip
boxes = "".join(
    f"<div style='flex:1;text-align:center'><div style='background:{c};color:white;border-radius:14px;padding:14px 6px;"
    f"font-family:Inter;font-weight:700'>{i + 1} · {n}</div>"
    f"<div style='font-size:.8rem;color:#5b5b66;margin-top:6px'>{sub}</div></div>"
    + ("<div style='align-self:center;font-size:1.6rem;color:#9aa3ab;padding:0 4px 22px'>→</div>" if i < 4 else "")
    for i, (n, c, sub, *_r) in enumerate(LAYERS))
st.markdown(f"<div style='display:flex;gap:4px;margin:6px 0 4px'>{boxes}</div>", unsafe_allow_html=True)
st.markdown("<div style='text-align:center;font-size:.85rem;color:#b35c14;margin-bottom:22px'>"
            "Only the execution layer sends data outside the organization (to the public API). "
            "Judging, PII extraction and translation run locally.</div>", unsafe_allow_html=True)

sel = choice("Choose a layer to see the details", [f"{i + 1} · {l[0]}" for i, l in enumerate(LAYERS)], key="layer")
i = int(sel.split(" ")[0]) - 1
name, color, sub, text, comps, outs = LAYERS[i]
st.markdown(f"""<div class="card" style="border-left:6px solid {color};padding:24px 28px">
  <div style="font-family:'Inter';font-size:1.6rem;font-weight:800">{i + 1} · {name} layer</div>
  <div style="color:{color};font-weight:600;margin-bottom:12px">{sub}</div>
  <div style="font-size:1.02rem;line-height:1.6;margin-bottom:16px">{text}</div>
  <div style="display:flex;gap:40px;flex-wrap:wrap">
    <div><div style="font-weight:700;margin-bottom:6px">Components</div>{"<br>".join(comps)}</div>
    <div><div style="font-weight:700;margin-bottom:6px">Output</div>{"<br>".join(f"<code>{o}</code>" for o in outs)}</div>
  </div></div>""", unsafe_allow_html=True)

page_nav("How It Works")
