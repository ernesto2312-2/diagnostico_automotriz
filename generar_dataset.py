import pandas as pd
import numpy as np

SEED = 20261122
N_PER_CLASS = 100
rng = np.random.default_rng(SEED)

# El script reproducible usa la tabla de clases/síntomas de catalogo_averias.csv
faults = pd.read_csv("catalogo_averias.csv")
symptoms = pd.read_csv("catalogo_sintomas.csv")
features = symptoms["variable"].tolist()
rows = []

for class_idx, row in faults.iterrows():
    fault = row["diagnosis"]
    for j in range(N_PER_CLASS):
        x = np.zeros(len(features), dtype=int)
        x[2*class_idx] = int(rng.random() < 0.88)
        x[2*class_idx+1] = int(rng.random() < 0.82)
        for k in range(len(features)):
            if k not in (2*class_idx, 2*class_idx+1):
                x[k] = int(rng.random() < 0.025)
        rows.append({
            "case_id": f"CASE-{class_idx+1:02d}-{j+1:03d}",
            **dict(zip(features, x)),
            "diagnosis": fault,
            "data_origin": "synthetic"
        })

df = pd.DataFrame(rows)
df["split"] = ""
for fault in df["diagnosis"].unique():
    idx = df.index[df["diagnosis"] == fault].to_numpy()
    rng.shuffle(idx)
    df.loc[idx[:70], "split"] = "train"
    df.loc[idx[70:85], "split"] = "validation"
    df.loc[idx[85:], "split"] = "test"

df = df[["case_id", "split"] + features + ["diagnosis", "data_origin"]]
df.to_csv("dataset_diagnostico_1500.csv", index=False, encoding="utf-8-sig")
print(df.groupby(["diagnosis", "split"]).size().unstack(fill_value=0))
