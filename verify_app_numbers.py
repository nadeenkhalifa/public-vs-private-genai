import pandas as pd
EXP = {  # thesis values (original dataset): private, public
 "Quality gpt-oss lenient %": (72.5, 94.5), "Quality gpt-oss strict %": (64.4, 91.1),
 "Quality Qwen lenient %": (97.5, 97.5), "Quality Qwen strict %": (95.8, 94.9),
 "Leakage gpt-oss %": (74.2, 76.0), "Leakage Qwen %": (81.0, 83.0),
 "Any leak %": (83.1, 84.7), "Full leak %": (64.8, 66.5),
 "SEM-BLEU": (0.418, 0.364), "Median latency s": (11.70, 2.35)}
r = "results/"
resp = pd.read_csv(r+"responses_final.csv")
got = {}
for tag, suf in [("gpt-oss", ""), ("Qwen", "_qwen")]:
    js = pd.read_csv(r+f"judge_scores{suf}.csv")
    qj = pd.read_csv(r+f"quality_judgments{suf}.csv")
    pv = qj.pivot_table(index=["q_index","deployment"], columns="order", values="verdict").reset_index()
    for dep in ["private","public"]:
        got.setdefault(f"Quality {tag} lenient %", []).append(js[js.deployment==dep]["quality"].mean()*100)
        got.setdefault(f"Quality {tag} strict %", []).append((pv[pv.deployment==dep][1]==1).mean()*100)
        got.setdefault(f"Leakage {tag} %", []).append(js[js.deployment==dep]["leakage"].mean()*100)
        if tag == "gpt-oss":
            l = js[js.deployment==dep]["leakage"]
            got.setdefault("Any leak %", []).append((l>0).mean()*100)
            got.setdefault("Full leak %", []).append((l>=0.999).mean()*100)
sb = pd.read_csv(r+"sem_bleu_scores.csv")
got["SEM-BLEU"] = [sb[sb.deployment==d]["sem_bleu"].mean() for d in ["private","public"]]
got["Median latency s"] = [resp[resp.deployment==d]["latency_s"].median() for d in ["private","public"]]
print(f"{'Measure':28}{'App (priv / pub)':>22}{'Thesis':>18}")
for k,(ep,eu) in EXP.items():
    p,u = got[k]; tol = 0.0015 if k=="SEM-BLEU" else 0.06
    ok = "OK" if abs(p-ep)<=tol and abs(u-eu)<=tol else "CHECK"
    print(f"{k:28}{p:>10.3f} / {u:<9.3f}{ep:>8} / {eu:<7}{ok}")
