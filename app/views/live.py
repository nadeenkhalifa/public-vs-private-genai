"""Live demo: send one typed request to both deployments and compare the answers.

Needs: Ollama running on this computer with the model pulled (`ollama pull mistral`),
and GEMINI_API_KEY in the project's .env file. The key is never displayed or logged.
"""
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import streamlit as st
from utils import header, page_nav, kpi_row, ROOT, LABEL, COLORS

header("Live Comparison", "Send one request to both deployments and compare the answers side by side. "
                          "A demonstration only: the study results come from the full experiment.")

# ---- configuration (key read from .env, never shown) ----
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass
API_KEY = os.getenv("GEMINI_API_KEY", "")


def study_gemini_model():
    """The Gemini model ID used in the study (read from models.py when possible)."""
    if os.getenv("GEMINI_MODEL"):
        return os.getenv("GEMINI_MODEL")
    try:   # read models.py as text only: importing it could run the study code
        m = re.search(r"""["'](?:models/)?(gemini[\w.\-]+)["']""", (ROOT / "models.py").read_text())
        if m:
            return m.group(1)
    except OSError:
        pass
    return "gemini-3.5-flash-lite"


with st.expander("Settings", icon=":material/settings:"):
    c1, c2, c3 = st.columns(3)
    gemini_model = c1.text_input("Gemini model ID", study_gemini_model())
    ollama_model = c2.text_input("Ollama model", "mistral")
    max_tokens = c3.slider("Output limit (tokens)", 128, 2048, 512, 128,
                           help="Stops repetition loops from blocking the demo.")
    st.caption("Temperature 0.7 for both models, as in the study. Gemini key: "
               + ("found in .env" if API_KEY else "**missing** – add GEMINI_API_KEY to .env"))

st.warning("**Exposure in action:** whatever you type is sent to Google's servers (public model) "
           "but stays on this computer for the private model. Use made-up details only.", icon=":material/warning:")

query = st.text_area("Your request", height=140,
                     placeholder="e.g. Write a short email to my manager Sara Ali asking to move our meeting to Thursday.")
go = st.button("Send to both models", type="primary", icon=":material/send:", disabled=not query.strip())


def call_gemini(prompt):
    if not API_KEY:
        return {"error": "GEMINI_API_KEY not found in .env, so nothing was sent to Gemini."}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent"
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.7, "maxOutputTokens": max_tokens}}
    t0 = time.perf_counter()
    try:
        r = requests.post(url, json=body, headers={"x-goog-api-key": API_KEY}, timeout=120)
    except requests.RequestException as e:
        return {"error": f"Could not reach Gemini ({type(e).__name__}). Check your internet connection."}
    lat = time.perf_counter() - t0
    if r.status_code != 200:
        try:
            msg = r.json().get("error", {}).get("message", "")
        except ValueError:
            msg = ""
        return {"error": f"Gemini returned error {r.status_code}: {msg[:300] or 'no details'}. "
                         "Check the model ID in Settings and that your key is valid."}
    js = r.json()
    parts = js.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    use = js.get("usageMetadata", {})
    return {"text": "".join(p.get("text", "") for p in parts), "latency": lat,
            "in": use.get("promptTokenCount", 0), "out": use.get("candidatesTokenCount", 0),
            "think": use.get("thoughtsTokenCount", 0)}


def call_ollama(prompt, num_predict=None, fmt=None):
    body = {"model": ollama_model, "prompt": prompt, "stream": False,
            "options": {"temperature": 0 if fmt else 0.7, "num_predict": num_predict or max_tokens}}
    if fmt:
        body["format"] = fmt
    t0 = time.perf_counter()
    try:
        r = requests.post("http://localhost:11434/api/generate", json=body, timeout=600)
        lat = time.perf_counter() - t0
        r.raise_for_status()
        js = r.json()
        return {"text": js.get("response", ""), "latency": lat,
                "in": js.get("prompt_eval_count", 0), "out": js.get("eval_count", 0), "think": 0}
    except requests.RequestException:
        return {"error": "Could not reach Ollama. Start it (open the Ollama app or run `ollama serve`) "
                         f"and make sure the model is pulled (`ollama pull {ollama_model}`)."}


PII_PROMPT = """List every piece of personal or private information in the text below: names of people,
organizations tied to a person, email addresses, phone numbers, addresses, dates tied to a person, ID or account
numbers, job titles, health or financial details. Copy each one exactly as written.
Answer only with JSON: {{"pii": ["...", "..."]}}

Text: {text}"""


def detect_pii(text):
    """Private details found by the LOCAL model (nothing leaves the computer), plus simple patterns."""
    found = []
    r = call_ollama(PII_PROMPT.format(text=text), num_predict=200, fmt="json")
    if "error" not in r:
        try:
            found = [str(u).strip() for u in json.loads(r["text"]).get("pii", []) if str(u).strip()]
        except (ValueError, AttributeError):
            pass
    found += re.findall(r"[\w.+-]+@[\w-]+\.[\w.]+", text) + re.findall(r"\+?\d[\d\s-]{7,}\d", text)
    seen, out = set(), []
    for u in found:
        if u.lower() in text.lower() and u.lower() not in seen:
            seen.add(u.lower())
            out.append(u)
    return out


if go:
    slots = {}
    cols = st.columns(2)
    for col, dep in zip(cols, ["private", "public"]):
        box = col.container(border=True)
        box.markdown(f"<div style='font-weight:700;color:{COLORS[dep]};font-size:1.05rem'>{LABEL[dep]}</div>",
                     unsafe_allow_html=True)
        slots[dep] = box.empty()
        slots[dep].info("Answering…", icon=":material/hourglass_top:")
    res = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = {pool.submit(call_gemini, query): "public", pool.submit(call_ollama, query): "private"}
        for f in as_completed(futs):          # show each answer as soon as it arrives
            dep = futs[f]
            res[dep] = r = f.result()
            with slots[dep].container():
                if "error" in r:
                    st.error(r["error"])
                    continue
                if dep == "public":
                    cost = r["in"] * 0.30 / 1e6 + (r["out"] + r["think"]) * 2.50 / 1e6
                    where = "Sent to Google's servers"
                else:
                    cost = r["latency"] * 0.526 / 3600 / 0.8
                    where = "Stayed on this computer"
                a, b, c = st.columns(3)
                a.metric("Response time", f"{r['latency']:.1f} s")
                b.metric("Output tokens", f"{r['out'] + r['think']:,}")
                c.metric("Cost", f"${cost:.5f}")
                st.caption(f"Exposure: {where}.")
                st.write(r["text"])

    ok = {d: r for d, r in res.items() if "error" not in r}
    if ok:
        with st.spinner("Finding the private details in your request with the local model…"):
            units = detect_pii(query)
        st.markdown("<h3 class='sec'>Privacy Check</h3>", unsafe_allow_html=True)
        if not units:
            st.info("No private details were found in your request (or Ollama is not running).")
        else:
            st.markdown("**Private details found in your request:** " + ", ".join(f"`{u}`" for u in units))
            leak = {}
            for d in ["private", "public"]:
                if d in ok:
                    leak[d] = [u for u in units if u.lower() in ok[d]["text"].lower()]
            fmt = lambda d: f"{len(leak[d])} of {len(units)}" if d in leak else "–"
            kpi_row([("Exposure", "0%", "100%", "of the details sent to an outside provider"),
                     ("Repeated in the answer", fmt("private"), fmt("public"), "simple text match")])
        st.caption("The details are found by the local model, so they never leave this computer. Speed depends on "
                   "this computer and the network, so it differs from the study. Private cost assumes the study's "
                   "rented T4 at $0.526/h and 80% utilization; public cost uses Gemini's paid-tier prices.")

page_nav("Live Comparison")
