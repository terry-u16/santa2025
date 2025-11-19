import pandas as pd

# index 付き CSV を読み込む（1列目が index の場合）
df = pd.read_csv("data/submission.csv", index_col=0)

# index を消して（列としても出さずに）CSV に書き出す
df.to_csv("data/submission.csv", index=False)
