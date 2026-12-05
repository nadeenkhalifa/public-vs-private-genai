import glob, pandas as pd
for f in sorted(glob.glob("results/*.csv") + glob.glob("arabic_run/results/*.csv") + ["data/pupa_tnb_train.csv"]):
    try:
        df = pd.read_csv(f, nrows=3)
        print(f"\n{f}  ({len(pd.read_csv(f))} rows)\n  {list(df.columns)}")
    except Exception as e:
        print(f"\n{f}: could not read ({e})")
