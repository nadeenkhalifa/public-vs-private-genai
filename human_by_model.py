import glob
import pandas as pd

k = pd.read_csv("human_check/key.csv")
k = k[k.task == "quality"].set_index("item")
votes = []
for f in sorted(glob.glob("human_check/annotation_*.xlsx")):
    s = pd.read_excel(f, sheet_name="Quality").set_index("Item")["Your choice"]
    v = {}
    for i, c in s.dropna().items():
        side = "A" if k.loc[i, "model_is_A"] else "B"
        v[i] = 1 if c == "Tie" else int(str(c).startswith(side))
    votes.append(pd.Series(v))
k["human_pass"] = (pd.concat(votes, axis=1).mean(axis=1) >= 0.5).astype(int)
print(k.groupby("deployment")["human_pass"].agg(pairs="count", passed="sum", share="mean"))