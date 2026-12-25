# 2.5 (Extra) Gradient Boosting (`GradientBoostingRegressor`)

Evaluamos `GradientBoostingRegressor` (modelo adicional fuera de los tres obligatorios de §2.2–§2.4) bajo el mismo protocolo `RepeatedKFold 5×5` y con todo el preprocesamiento dentro del `Pipeline` (aunque los árboles son invariantes a escalados monótonos, se conserva `crear_pipeline` para mantener la imputación `ImputadorEscalado` idéntica).

Probamos una rejilla regularizada adaptada a $N = 390$ (`max_depth` bajos, `min_samples_leaf` amplios, `subsample` y `max_features`) sobre `original` (29 vars) y `vif10` (15 vars), y comprobamos la mejor configuración también en `completo` y `sin_exactas`.


```python
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from preprocessing import DataCleaner, crear_pipeline

sns.set_theme(style="whitegrid")
pd.options.display.float_format = "{:.4f}".format

train_df = pd.read_csv("train.csv")
features = [c for c in train_df.columns if c not in ["molecule_id", "pIC50"]]
X = train_df[features].copy()
y = train_df["pIC50"].copy()
ids = train_df["molecule_id"].copy()

with open("resultados/subconjuntos_variables.json", encoding="utf-8") as f:
    subconjuntos = json.load(f)

cols_completo = [
    str(c) for c in DataCleaner(eliminar_duplicadas=False).fit(X).get_feature_names_out()
]
cols_original_pipe = [
    str(c) for c in DataCleaner(eliminar_duplicadas=True).fit(X).get_feature_names_out()
]
assert cols_original_pipe == subconjuntos["original"]

CONJUNTOS = {
    "completo": cols_completo,
    "original": subconjuntos["original"],
    "sin_exactas": subconjuntos["sin_exactas"],
    "vif10": subconjuntos["vif10"],
}

def construir_pipeline(nombre, modelo=None, estandarizar=True):
    if nombre not in CONJUNTOS:
        raise ValueError(f"Conjunto desconocido: {nombre}")
    elim_dup = nombre != "completo"
    prep = crear_pipeline(
        escalador="default" if estandarizar else None,
        eliminar_duplicadas=elim_dup,
    ) if estandarizar is False else crear_pipeline(eliminar_duplicadas=elim_dup)

    pasos = [("prep", prep)]
    if nombre in ("sin_exactas", "vif10"):
        idxs = [CONJUNTOS["original"].index(c) for c in CONJUNTOS[nombre]]
        pasos.append(("seleccion", ColumnTransformer([("keep", "passthrough", idxs)])))
    if modelo is not None:
        pasos.append(("modelo", modelo))
    return Pipeline(pasos)

print(f"Filas: {len(y)} | Variables en train.csv: {X.shape[1]}")
for nombre, lista in CONJUNTOS.items():
    print(f"  {nombre}: {len(lista)} variables")
```

    Filas: 390 | Variables en train.csv: 32
      completo: 32 variables
      original: 29 variables
      sin_exactas: 25 variables
      vif10: 15 variables
    


```python
from itertools import product
from sklearn.ensemble import GradientBoostingRegressor
from evaluation import CV, RANDOM_STATE, evaluar_modelo

LR_FIXED = 0.03
N_EST_GRID = [25, 50, 75, 100, 125, 150, 200, 250, 300, 400]
N_EST_MAX = max(N_EST_GRID)
POS_EST = {n: i for i, n in enumerate(N_EST_GRID)}

MAX_DEPTH_LIST = [1, 2, 3]
MIN_SAMPLES_LEAF_LIST = [5, 12, 20]
SUBSAMPLE_LIST = [0.7, 1.0]
MAX_FEATURES_LIST = ["sqrt", 1.0]

# Precalcular los 25 folds una sola vez para 'original' (sin fuga de datos)
y_arr = y.to_numpy()
folds_idx = list(CV.split(X, y))
n_folds = len(folds_idx)

prep_orig = []
for tr, va in folds_idx:
    prep = construir_pipeline("original", estandarizar=True)
    prep_orig.append((
        prep.fit_transform(X.iloc[tr]),
        y_arr[tr],
        prep.transform(X.iloc[va]),
        y_arr[va],
    ))

def obtener_splits(nombre_conj):
    if nombre_conj == "original":
        return prep_orig
    idxs = [CONJUNTOS["original"].index(c) for c in CONJUNTOS[nombre_conj]]
    return [(X_tr[:, idxs], y_tr, X_va[:, idxs], y_va) for X_tr, y_tr, X_va, y_va in prep_orig]

configs = list(product(MAX_DEPTH_LIST, MIN_SAMPLES_LEAF_LIST, SUBSAMPLE_LIST, MAX_FEATURES_LIST))
filas_grid_gb = []

for nombre_conj in ("original", "vif10"):
    t0 = time.perf_counter()
    splits = obtener_splits(nombre_conj)
    best_so_far = np.inf
    print(f"\nEvaluando {len(configs)} configs × {n_folds} folds en '{nombre_conj}'...", flush=True)

    for c_i, (md, msl, ss, mf) in enumerate(configs, start=1):
        tr_mse = np.empty((len(N_EST_GRID), n_folds))
        va_mse = np.empty((len(N_EST_GRID), n_folds))

        for f_i, (X_tr, y_tr, X_va, y_va) in enumerate(splits):
            m = GradientBoostingRegressor(
                loss="squared_error",
                learning_rate=LR_FIXED,
                n_estimators=N_EST_MAX,
                max_depth=md,
                min_samples_leaf=msl,
                subsample=ss,
                max_features=mf,
                random_state=RANDOM_STATE,
            )
            m.fit(X_tr, y_tr)
            for step, (p_tr, p_va) in enumerate(
                zip(m.staged_predict(X_tr), m.staged_predict(X_va)), start=1
            ):
                if step in POS_EST:
                    e_i = POS_EST[step]
                    tr_mse[e_i, f_i] = np.mean((y_tr - p_tr) ** 2)
                    va_mse[e_i, f_i] = np.mean((y_va - p_va) ** 2)

        for e_i, n_est in enumerate(N_EST_GRID):
            mse_v = float(va_mse[e_i].mean())
            if mse_v < best_so_far:
                best_so_far = mse_v
            filas_grid_gb.append({
                "conjunto": nombre_conj,
                "max_depth": md,
                "min_samples_leaf": msl,
                "subsample": ss,
                "max_features": str(mf),
                "learning_rate": LR_FIXED,
                "n_estimators": n_est,
                "mse_train": float(tr_mse[e_i].mean()),
                "mse_val": mse_v,
                "mse_val_std": float(va_mse[e_i].std()),
            })

        if c_i % 9 == 0 or c_i == len(configs):
            dt = time.perf_counter() - t0
            print(f"  [{c_i}/{len(configs)}] {dt:.1f}s | mejor mse_val hasta ahora = {best_so_far:.4f}", flush=True)

grid_gb_df = pd.DataFrame(filas_grid_gb)

print("\nTop 10 configuraciones GradientBoostingRegressor (RepeatedKFold 5×5):")
display(grid_gb_df.sort_values("mse_val").head(10).reset_index(drop=True))

print("\nMejor configuración por conjunto:")
best_gb_conj = (
    grid_gb_df.loc[grid_gb_df.groupby("conjunto")["mse_val"].idxmin()]
    .sort_values("mse_val")
    .reset_index(drop=True)
)
best_gb_conj["en_borde_n"] = best_gb_conj["n_estimators"].isin([N_EST_GRID[0], N_EST_GRID[-1]])
best_gb_conj["gap_mse"] = best_gb_conj["mse_val"] - best_gb_conj["mse_train"]
display(best_gb_conj)
```

    
    Evaluando 36 configs × 25 folds en 'original'...
      [9/36] 89.1s | mejor mse_val hasta ahora = 1.0620
      [18/36] 192.8s | mejor mse_val hasta ahora = 0.9770
      [27/36] 320.8s | mejor mse_val hasta ahora = 0.9153
      [36/36] 535.9s | mejor mse_val hasta ahora = 0.9153
    
    Evaluando 36 configs × 25 folds en 'vif10'...
      [9/36] 118.6s | mejor mse_val hasta ahora = 1.0741
      [18/36] 240.9s | mejor mse_val hasta ahora = 0.9751
      [27/36] 371.5s | mejor mse_val hasta ahora = 0.9091
      [36/36] 509.4s | mejor mse_val hasta ahora = 0.9091
    
    Top 10 configuraciones GradientBoostingRegressor (RepeatedKFold 5×5):
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>conjunto</th>
      <th>max_depth</th>
      <th>min_samples_leaf</th>
      <th>subsample</th>
      <th>max_features</th>
      <th>learning_rate</th>
      <th>n_estimators</th>
      <th>mse_train</th>
      <th>mse_val</th>
      <th>mse_val_std</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>vif10</td>
      <td>3</td>
      <td>5</td>
      <td>0.7000</td>
      <td>sqrt</td>
      <td>0.0300</td>
      <td>400</td>
      <td>0.3241</td>
      <td>0.9091</td>
      <td>0.1451</td>
    </tr>
    <tr>
      <th>1</th>
      <td>original</td>
      <td>3</td>
      <td>5</td>
      <td>0.7000</td>
      <td>sqrt</td>
      <td>0.0300</td>
      <td>400</td>
      <td>0.2492</td>
      <td>0.9153</td>
      <td>0.1099</td>
    </tr>
    <tr>
      <th>2</th>
      <td>original</td>
      <td>3</td>
      <td>5</td>
      <td>0.7000</td>
      <td>sqrt</td>
      <td>0.0300</td>
      <td>300</td>
      <td>0.3260</td>
      <td>0.9181</td>
      <td>0.1051</td>
    </tr>
    <tr>
      <th>3</th>
      <td>vif10</td>
      <td>3</td>
      <td>5</td>
      <td>0.7000</td>
      <td>1.0</td>
      <td>0.0300</td>
      <td>400</td>
      <td>0.2103</td>
      <td>0.9216</td>
      <td>0.1361</td>
    </tr>
    <tr>
      <th>4</th>
      <td>original</td>
      <td>3</td>
      <td>5</td>
      <td>0.7000</td>
      <td>sqrt</td>
      <td>0.0300</td>
      <td>250</td>
      <td>0.3796</td>
      <td>0.9221</td>
      <td>0.1018</td>
    </tr>
    <tr>
      <th>5</th>
      <td>vif10</td>
      <td>3</td>
      <td>5</td>
      <td>0.7000</td>
      <td>sqrt</td>
      <td>0.0300</td>
      <td>300</td>
      <td>0.4032</td>
      <td>0.9224</td>
      <td>0.1386</td>
    </tr>
    <tr>
      <th>6</th>
      <td>vif10</td>
      <td>3</td>
      <td>5</td>
      <td>0.7000</td>
      <td>1.0</td>
      <td>0.0300</td>
      <td>300</td>
      <td>0.2822</td>
      <td>0.9234</td>
      <td>0.1343</td>
    </tr>
    <tr>
      <th>7</th>
      <td>vif10</td>
      <td>3</td>
      <td>5</td>
      <td>1.0000</td>
      <td>sqrt</td>
      <td>0.0300</td>
      <td>400</td>
      <td>0.3243</td>
      <td>0.9248</td>
      <td>0.1398</td>
    </tr>
    <tr>
      <th>8</th>
      <td>original</td>
      <td>3</td>
      <td>12</td>
      <td>0.7000</td>
      <td>1.0</td>
      <td>0.0300</td>
      <td>400</td>
      <td>0.2316</td>
      <td>0.9253</td>
      <td>0.1258</td>
    </tr>
    <tr>
      <th>9</th>
      <td>original</td>
      <td>3</td>
      <td>12</td>
      <td>0.7000</td>
      <td>1.0</td>
      <td>0.0300</td>
      <td>300</td>
      <td>0.3026</td>
      <td>0.9273</td>
      <td>0.1211</td>
    </tr>
  </tbody>
</table>
</div>


    
    Mejor configuración por conjunto:
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>conjunto</th>
      <th>max_depth</th>
      <th>min_samples_leaf</th>
      <th>subsample</th>
      <th>max_features</th>
      <th>learning_rate</th>
      <th>n_estimators</th>
      <th>mse_train</th>
      <th>mse_val</th>
      <th>mse_val_std</th>
      <th>en_borde_n</th>
      <th>gap_mse</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>vif10</td>
      <td>3</td>
      <td>5</td>
      <td>0.7000</td>
      <td>sqrt</td>
      <td>0.0300</td>
      <td>400</td>
      <td>0.3241</td>
      <td>0.9091</td>
      <td>0.1451</td>
      <td>True</td>
      <td>0.5850</td>
    </tr>
    <tr>
      <th>1</th>
      <td>original</td>
      <td>3</td>
      <td>5</td>
      <td>0.7000</td>
      <td>sqrt</td>
      <td>0.0300</td>
      <td>400</td>
      <td>0.2492</td>
      <td>0.9153</td>
      <td>0.1099</td>
      <td>True</td>
      <td>0.6661</td>
    </tr>
  </tbody>
</table>
</div>



```python
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import KNeighborsRegressor

from evaluation import KF_RESIDUOS, graficar_residuos, guardar_resultados, tabla_iteraciones

def parse_mf(val):
    return "sqrt" if str(val) == "sqrt" else float(val)

def crear_gbr(fila, lr=None, n_est=None):
    return GradientBoostingRegressor(
        loss="squared_error",
        learning_rate=float(fila["learning_rate"]) if lr is None else float(lr),
        n_estimators=int(fila["n_estimators"]) if n_est is None else int(n_est),
        max_depth=int(fila["max_depth"]),
        min_samples_leaf=int(fila["min_samples_leaf"]),
        subsample=float(fila["subsample"]),
        max_features=parse_mf(fila["max_features"]),
        random_state=RANDOM_STATE,
    )

# Referencias de §2.3 y §2.4
res_dummy = evaluar_modelo(
    "DummyRegressor (media)",
    construir_pipeline("original", modelo=DummyRegressor(strategy="mean")),
    X, y,
)
res_ridge = evaluar_modelo(
    "Ridge [vif10] (alpha=21.5)",
    construir_pipeline("vif10", modelo=Ridge(alpha=21.5443)),
    X, y,
)
res_knn = evaluar_modelo(
    "KNN [vif10] (cosine, distance, k=25)",
    construir_pipeline("vif10", modelo=KNeighborsRegressor(n_neighbors=25, weights="distance", metric="cosine")),
    X, y,
)

# Evaluar el ganador de cada conjunto + probar esa misma estructura en 'completo' y 'sin_exactas'
fila_top = best_gb_conj.iloc[0]
resultados_gb = []

for _, row in best_gb_conj.iterrows():
    conj = str(row["conjunto"])
    etq = (
        f"GBR [{conj}] (d={int(row['max_depth'])}, leaf={int(row['min_samples_leaf'])}, "
        f"sub={row['subsample']}, mf={row['max_features']}, lr={row['learning_rate']}, n={int(row['n_estimators'])})"
    )
    res = evaluar_modelo(etq, construir_pipeline(conj, modelo=crear_gbr(row)), X, y)
    resultados_gb.append(res)
    if conj == str(fila_top["conjunto"]):
        print(f"Verificación caché vs. evaluar_modelo ({conj}): |Δ mse_val| = {abs(res['mse_val'] - float(row['mse_val'])):.2e}")

for conj_extra in ("completo", "sin_exactas"):
    etq = (
        f"GBR [{conj_extra}] (d={int(fila_top['max_depth'])}, leaf={int(fila_top['min_samples_leaf'])}, "
        f"sub={fila_top['subsample']}, mf={fila_top['max_features']}, lr={fila_top['learning_rate']}, n={int(fila_top['n_estimators'])})"
    )
    resultados_gb.append(evaluar_modelo(etq, construir_pipeline(conj_extra, modelo=crear_gbr(fila_top)), X, y))

# Comprobar learning_rate alrededor de la mejor estructura
filas_lr = []
for lr_t, n_t in [(0.01, 400), (0.01, 800), (0.02, 400), (0.03, int(fila_top["n_estimators"])), (0.05, 150), (0.05, 250), (0.1, 100)]:
    r_lr = evaluar_modelo(
        f"lr={lr_t}, n={n_t}",
        construir_pipeline(str(fila_top["conjunto"]), modelo=crear_gbr(fila_top, lr=lr_t, n_est=n_t)),
        X, y,
    )
    filas_lr.append({"lr": lr_t, "n_estimators": n_t, "mse_train": r_lr["mse_train"], "mse_val": r_lr["mse_val"], "mse_val_std": r_lr["mse_val_std"]})

ruta_gb = guardar_resultados(resultados_gb, "2_5_gradient_boosting.csv")
print(f"\nResultados GBR guardados en: {ruta_gb}\n")

comp_gb_df = tabla_iteraciones(
    [res_dummy, res_ridge, res_knn] + resultados_gb,
    referencia="DummyRegressor (media)",
)
comp_gb_df["gap_mse"] = comp_gb_df["mse_val"] - comp_gb_df["mse_train"]
comp_gb_df["delta_vs_knn"] = comp_gb_df["mse_val"] - res_knn["mse_val"]
print("Comparativa global — GradientBoostingRegressor vs. KNN [vif10], Ridge [vif10] y Dummy:")
display(comp_gb_df)

print(f"\nChequeo rápido de learning_rate en '{fila_top['conjunto']}' (misma estructura ganadora):")
display(pd.DataFrame(filas_lr).sort_values("mse_val").reset_index(drop=True))

# Curvas train/val frente a n_estimators para la mejor config en 'original' y 'vif10'
fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.4), sharey=True)
for ax, (_, row) in zip(axes, best_gb_conj.iterrows()):
    conj = str(row["conjunto"])
    sub = grid_gb_df[
        (grid_gb_df["conjunto"] == conj)
        & (grid_gb_df["max_depth"] == row["max_depth"])
        & (grid_gb_df["min_samples_leaf"] == row["min_samples_leaf"])
        & (grid_gb_df["subsample"] == row["subsample"])
        & (grid_gb_df["max_features"] == row["max_features"])
    ].sort_values("n_estimators")
    ax.plot(sub["n_estimators"], sub["mse_train"], "--o", color="#2a9d8f", markersize=3.5, label="MSE train")
    ax.plot(sub["n_estimators"], sub["mse_val"], "-o", color="#2b5c8f", markersize=3.5, label="MSE val (CV 5×5)")
    ax.axhline(res_knn["mse_val"], color="#d1495b", linestyle=":", linewidth=1.2, label=f"KNN [vif10] ({res_knn['mse_val']:.3f})")
    ax.axhline(res_ridge["mse_val"], color="#6c757d", linestyle="--", linewidth=1.0, label=f"Ridge [vif10] ({res_ridge['mse_val']:.3f})")
    ax.axvline(int(row["n_estimators"]), color="#e07a5f", linestyle="-.", linewidth=1.0, label=f"n*={int(row['n_estimators'])}")
    ax.set_xlabel("n_estimators")
    ax.set_title(f"GBR [{conj}] (d={int(row['max_depth'])}, leaf={int(row['min_samples_leaf'])}, sub={row['subsample']}, mf={row['max_features']})", fontsize=9.8)
    ax.legend(fontsize=7.6, loc="upper right")
axes[0].set_ylabel("MSE medio (RepeatedKFold 5×5)")
plt.tight_layout(w_pad=2.0)
plt.show()

# Importancias de variables y residuos del mejor GBR
mejor_conj_gb = str(fila_top["conjunto"])
pipe_best_gb = construir_pipeline(mejor_conj_gb, modelo=crear_gbr(fila_top)).fit(X, y)
imp_df = pd.DataFrame({
    "descriptor": CONJUNTOS[mejor_conj_gb],
    "importancia": pipe_best_gb.named_steps["modelo"].feature_importances_,
}).sort_values("importancia", ascending=False).reset_index(drop=True)
print(f"\nTop 10 descriptores por importancia en el mejor GBR [{mejor_conj_gb}]:")
display(imp_df.head(10))

pred_gb_oof = cross_val_predict(construir_pipeline(mejor_conj_gb, modelo=crear_gbr(fila_top)), X, y, cv=KF_RESIDUOS, n_jobs=-1)
idx_m35 = int(np.where(ids.to_numpy() == "MOL_000035")[0][0])
print(f"\nMOL_000035 -> real: {y.iloc[idx_m35]:.4f} | pred: {pred_gb_oof[idx_m35]:.4f} | residuo: {y.iloc[idx_m35] - pred_gb_oof[idx_m35]:.4f} | max |res|: {np.max(np.abs(y.to_numpy() - pred_gb_oof)):.4f}")

graficar_residuos(construir_pipeline(mejor_conj_gb, modelo=crear_gbr(fila_top)), f"GBR [{mejor_conj_gb}] (mejor config)", X, y)
```

    Verificación caché vs. evaluar_modelo (vif10): |Δ mse_val| = 0.00e+00
    
    Resultados GBR guardados en: resultados\2_5_gradient_boosting.csv
    
    Comparativa global — GradientBoostingRegressor vs. KNN [vif10], Ridge [vif10] y Dummy:
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>modelo</th>
      <th>mse_train</th>
      <th>mse_val</th>
      <th>mse_val_std</th>
      <th>mse_val_mediana</th>
      <th>mse_val_iqr</th>
      <th>rmse_train</th>
      <th>rmse_val</th>
      <th>mae_train</th>
      <th>mae_val</th>
      <th>r2_train</th>
      <th>r2_val</th>
      <th>delta_mse_vs_ref</th>
      <th>gap_mse</th>
      <th>delta_vs_knn</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>KNN [vif10] (cosine, distance, k=25)</td>
      <td>0.0001</td>
      <td>0.8673</td>
      <td>0.1102</td>
      <td>0.8266</td>
      <td>0.1538</td>
      <td>0.0115</td>
      <td>0.9295</td>
      <td>0.0013</td>
      <td>0.7153</td>
      <td>0.9999</td>
      <td>0.3010</td>
      <td>-0.4014</td>
      <td>0.8671</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>1</th>
      <td>GBR [vif10] (d=3, leaf=5, sub=0.7, mf=sqrt, lr...</td>
      <td>0.3241</td>
      <td>0.9091</td>
      <td>0.1451</td>
      <td>0.8897</td>
      <td>0.1928</td>
      <td>0.5691</td>
      <td>0.9504</td>
      <td>0.4484</td>
      <td>0.7478</td>
      <td>0.7424</td>
      <td>0.2682</td>
      <td>-0.3596</td>
      <td>0.5850</td>
      <td>0.0418</td>
    </tr>
    <tr>
      <th>2</th>
      <td>GBR [original] (d=3, leaf=5, sub=0.7, mf=sqrt,...</td>
      <td>0.2492</td>
      <td>0.9153</td>
      <td>0.1099</td>
      <td>0.9191</td>
      <td>0.1955</td>
      <td>0.4990</td>
      <td>0.9550</td>
      <td>0.3926</td>
      <td>0.7524</td>
      <td>0.8019</td>
      <td>0.2624</td>
      <td>-0.3533</td>
      <td>0.6661</td>
      <td>0.0481</td>
    </tr>
    <tr>
      <th>3</th>
      <td>GBR [completo] (d=3, leaf=5, sub=0.7, mf=sqrt,...</td>
      <td>0.2435</td>
      <td>0.9440</td>
      <td>0.1187</td>
      <td>0.9364</td>
      <td>0.1700</td>
      <td>0.4934</td>
      <td>0.9697</td>
      <td>0.3878</td>
      <td>0.7694</td>
      <td>0.8064</td>
      <td>0.2394</td>
      <td>-0.3246</td>
      <td>0.7005</td>
      <td>0.0768</td>
    </tr>
    <tr>
      <th>4</th>
      <td>GBR [sin_exactas] (d=3, leaf=5, sub=0.7, mf=sq...</td>
      <td>0.2505</td>
      <td>0.9469</td>
      <td>0.1180</td>
      <td>0.9499</td>
      <td>0.1553</td>
      <td>0.5002</td>
      <td>0.9712</td>
      <td>0.3919</td>
      <td>0.7650</td>
      <td>0.8009</td>
      <td>0.2369</td>
      <td>-0.3218</td>
      <td>0.6964</td>
      <td>0.0796</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Ridge [vif10] (alpha=21.5)</td>
      <td>0.9821</td>
      <td>1.0795</td>
      <td>0.1016</td>
      <td>1.0631</td>
      <td>0.1645</td>
      <td>0.9909</td>
      <td>1.0379</td>
      <td>0.7967</td>
      <td>0.8359</td>
      <td>0.2193</td>
      <td>0.1293</td>
      <td>-0.1891</td>
      <td>0.0974</td>
      <td>0.2123</td>
    </tr>
    <tr>
      <th>6</th>
      <td>DummyRegressor (media)</td>
      <td>1.2582</td>
      <td>1.2686</td>
      <td>0.0844</td>
      <td>1.2493</td>
      <td>0.1148</td>
      <td>1.1216</td>
      <td>1.1257</td>
      <td>0.9129</td>
      <td>0.9164</td>
      <td>0.0000</td>
      <td>-0.0212</td>
      <td>0.0000</td>
      <td>0.0105</td>
      <td>0.4014</td>
    </tr>
  </tbody>
</table>
</div>


    
    Chequeo rápido de learning_rate en 'vif10' (misma estructura ganadora):
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>lr</th>
      <th>n_estimators</th>
      <th>mse_train</th>
      <th>mse_val</th>
      <th>mse_val_std</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.0300</td>
      <td>400</td>
      <td>0.3241</td>
      <td>0.9091</td>
      <td>0.1451</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.0100</td>
      <td>800</td>
      <td>0.4343</td>
      <td>0.9238</td>
      <td>0.1343</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.0500</td>
      <td>250</td>
      <td>0.3147</td>
      <td>0.9244</td>
      <td>0.1475</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.0200</td>
      <td>400</td>
      <td>0.4340</td>
      <td>0.9272</td>
      <td>0.1338</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.1000</td>
      <td>100</td>
      <td>0.3800</td>
      <td>0.9361</td>
      <td>0.1328</td>
    </tr>
    <tr>
      <th>5</th>
      <td>0.0500</td>
      <td>150</td>
      <td>0.4544</td>
      <td>0.9488</td>
      <td>0.1379</td>
    </tr>
    <tr>
      <th>6</th>
      <td>0.0100</td>
      <td>400</td>
      <td>0.6255</td>
      <td>0.9689</td>
      <td>0.1139</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](2_5_modelos_extra_files/2_5_modelos_extra_3_4.png)
    


    
    Top 10 descriptores por importancia en el mejor GBR [vif10]:
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>descriptor</th>
      <th>importancia</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>BalabanJ</td>
      <td>0.1679</td>
    </tr>
    <tr>
      <th>1</th>
      <td>LogP</td>
      <td>0.1267</td>
    </tr>
    <tr>
      <th>2</th>
      <td>TPSA</td>
      <td>0.1099</td>
    </tr>
    <tr>
      <th>3</th>
      <td>FractionCSP3</td>
      <td>0.1025</td>
    </tr>
    <tr>
      <th>4</th>
      <td>HBA</td>
      <td>0.0844</td>
    </tr>
    <tr>
      <th>5</th>
      <td>RotatableBonds</td>
      <td>0.0776</td>
    </tr>
    <tr>
      <th>6</th>
      <td>AtomO</td>
      <td>0.0583</td>
    </tr>
    <tr>
      <th>7</th>
      <td>HBD</td>
      <td>0.0525</td>
    </tr>
    <tr>
      <th>8</th>
      <td>AromaticRings</td>
      <td>0.0507</td>
    </tr>
    <tr>
      <th>9</th>
      <td>AtomS</td>
      <td>0.0434</td>
    </tr>
  </tbody>
</table>
</div>


    
    MOL_000035 -> real: 7.0560 | pred: 6.2768 | residuo: 0.7792 | max |res|: 3.5777
    


    
![png](2_5_modelos_extra_files/2_5_modelos_extra_3_8.png)
    



```python
import warnings
from itertools import product
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, WhiteKernel
from sklearn.svm import SVR

# 1) Ampliar los bordes de GBR (max_depth > 3, leaf < 5, subsample < 0.7, n_est hasta 600)
N_EST_EXT = [200, 300, 400, 500, 600]
POS_EXT = {n: i for i, n in enumerate(N_EST_EXT)}
filas_gbr_ext = []

t0 = time.perf_counter()
print("1/4 Ampliando bordes de GBR...", flush=True)
for conj in ("vif10", "original"):
    splits = obtener_splits(conj)
    for md, msl, ss in product([3, 4, 5], [2, 4], [0.5, 0.7]):
        tr_mse = np.empty((len(N_EST_EXT), n_folds))
        va_mse = np.empty((len(N_EST_EXT), n_folds))
        for f_i, (X_tr, y_tr, X_va, y_va) in enumerate(splits):
            m = GradientBoostingRegressor(
                loss="squared_error", learning_rate=0.03, n_estimators=max(N_EST_EXT),
                max_depth=md, min_samples_leaf=msl, subsample=ss,
                max_features="sqrt", random_state=RANDOM_STATE,
            ).fit(X_tr, y_tr)
            for step, (p_tr, p_va) in enumerate(
                zip(m.staged_predict(X_tr), m.staged_predict(X_va)), start=1
            ):
                if step in POS_EXT:
                    e_i = POS_EXT[step]
                    tr_mse[e_i, f_i] = np.mean((y_tr - p_tr) ** 2)
                    va_mse[e_i, f_i] = np.mean((y_va - p_va) ** 2)
        for e_i, n_est in enumerate(N_EST_EXT):
            filas_gbr_ext.append({
                "familia": "GBR_ext", "conjunto": conj,
                "params": f"d={md}, leaf={msl}, sub={ss}, mf=sqrt, lr=0.03, n={n_est}",
                "cfg": ("GBR", md, msl, ss, n_est),
                "mse_train": float(tr_mse[e_i].mean()),
                "mse_val": float(va_mse[e_i].mean()),
                "mse_val_std": float(va_mse[e_i].std()),
            })
print(f"    listo en {time.perf_counter() - t0:.1f}s", flush=True)

# 2) SVR (RBF)
t0 = time.perf_counter()
print("2/4 Evaluando SVR (RBF)...", flush=True)
filas_svr = []
for conj in ("vif10", "original"):
    splits = obtener_splits(conj)
    for C, gamma, eps in product([0.5, 1.0, 2.0, 5.0, 10.0, 20.0], ["scale", 0.01, 0.03, 0.05, 0.1, 0.2], [0.05, 0.1, 0.2]):
        tr_m, va_m = np.empty(n_folds), np.empty(n_folds)
        for f_i, (X_tr, y_tr, X_va, y_va) in enumerate(splits):
            m = SVR(kernel="rbf", C=C, gamma=gamma, epsilon=eps).fit(X_tr, y_tr)
            tr_m[f_i] = np.mean((y_tr - m.predict(X_tr)) ** 2)
            va_m[f_i] = np.mean((y_va - m.predict(X_va)) ** 2)
        filas_svr.append({
            "familia": "SVR", "conjunto": conj,
            "params": f"C={C}, gamma={gamma}, eps={eps}",
            "cfg": ("SVR", C, gamma, eps),
            "mse_train": float(tr_m.mean()),
            "mse_val": float(va_m.mean()),
            "mse_val_std": float(va_m.std()),
        })
print(f"    listo en {time.perf_counter() - t0:.1f}s", flush=True)

# 3) ExtraTrees y RandomForest
t0 = time.perf_counter()
print("3/4 Evaluando ExtraTrees y RandomForest...", flush=True)
filas_trees = []
for conj in ("vif10", "original"):
    splits = obtener_splits(conj)
    for md, msl, mf in product([None, 12], [1, 2, 3], [0.5, 1.0]):
        tr_m, va_m = np.empty(n_folds), np.empty(n_folds)
        for f_i, (X_tr, y_tr, X_va, y_va) in enumerate(splits):
            m = ExtraTreesRegressor(
                n_estimators=250, max_depth=md, min_samples_leaf=msl,
                max_features=mf, random_state=RANDOM_STATE,
            ).fit(X_tr, y_tr)
            tr_m[f_i] = np.mean((y_tr - m.predict(X_tr)) ** 2)
            va_m[f_i] = np.mean((y_va - m.predict(X_va)) ** 2)
        filas_trees.append({
            "familia": "ExtraTrees", "conjunto": conj,
            "params": f"n=250, d={md}, leaf={msl}, mf={mf}",
            "cfg": ("ET", md, msl, mf),
            "mse_train": float(tr_m.mean()),
            "mse_val": float(va_m.mean()),
            "mse_val_std": float(va_m.std()),
        })
    for md, msl, mf in product([None, 10], [1, 2, 4], ["sqrt", 0.5]):
        tr_m, va_m = np.empty(n_folds), np.empty(n_folds)
        for f_i, (X_tr, y_tr, X_va, y_va) in enumerate(splits):
            m = RandomForestRegressor(
                n_estimators=250, max_depth=md, min_samples_leaf=msl,
                max_features=mf, random_state=RANDOM_STATE,
            ).fit(X_tr, y_tr)
            tr_m[f_i] = np.mean((y_tr - m.predict(X_tr)) ** 2)
            va_m[f_i] = np.mean((y_va - m.predict(X_va)) ** 2)
        filas_trees.append({
            "familia": "RandomForest", "conjunto": conj,
            "params": f"n=250, d={md}, leaf={msl}, mf={mf}",
            "cfg": ("RF", md, msl, mf),
            "mse_train": float(tr_m.mean()),
            "mse_val": float(va_m.mean()),
            "mse_val_std": float(va_m.std()),
        })
print(f"    listo en {time.perf_counter() - t0:.1f}s", flush=True)

# 4) GaussianProcessRegressor (Matern 1.5 / RBF + ruido blanco)
t0 = time.perf_counter()
print("4/4 Evaluando GaussianProcessRegressor...", flush=True)
filas_gpr = []
with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=ConvergenceWarning)
    for conj in ("vif10", "original"):
        splits = obtener_splits(conj)
        for k_name in ("Matern1.5", "RBF"):
            tr_m, va_m = np.empty(n_folds), np.empty(n_folds)
            for f_i, (X_tr, y_tr, X_va, y_va) in enumerate(splits):
                base_k = Matern(nu=1.5) if k_name == "Matern1.5" else RBF()
                kernel = ConstantKernel(1.0) * base_k + WhiteKernel(noise_level=0.5)
                m = GaussianProcessRegressor(
                    kernel=kernel, normalize_y=True,
                    n_restarts_optimizer=1, random_state=RANDOM_STATE,
                ).fit(X_tr, y_tr)
                tr_m[f_i] = np.mean((y_tr - m.predict(X_tr)) ** 2)
                va_m[f_i] = np.mean((y_va - m.predict(X_va)) ** 2)
            filas_gpr.append({
                "familia": "GPR", "conjunto": conj,
                "params": f"{k_name} + WhiteKernel",
                "cfg": ("GPR", k_name),
                "mse_train": float(tr_m.mean()),
                "mse_val": float(va_m.mean()),
                "mse_val_std": float(va_m.std()),
            })
print(f"    listo en {time.perf_counter() - t0:.1f}s\n", flush=True)

# Resumen: mejor de cada familia
extra_df = pd.DataFrame(filas_gbr_ext + filas_svr + filas_trees + filas_gpr)
best_fam_df = (
    extra_df.loc[extra_df.groupby("familia")["mse_val"].idxmin()]
    .sort_values("mse_val")
    .reset_index(drop=True)
)
best_fam_df["gap_mse"] = best_fam_df["mse_val"] - best_fam_df["mse_train"]
best_fam_df["delta_vs_knn"] = best_fam_df["mse_val"] - res_knn["mse_val"]
print(f"Referencia KNN [vif10] (cosine, distance, k=25): mse_val = {res_knn['mse_val']:.4f} ± {res_knn['mse_val_std']:.4f}")
print("\nMejor configuración por familia extra (RepeatedKFold 5×5):")
display(best_fam_df[["familia", "conjunto", "params", "mse_train", "mse_val", "mse_val_std", "gap_mse", "delta_vs_knn"]])

# Comprobación rápida de blends simples (sin optimizar pesos) con KNN [vif10]
def instanciar_cfg(cfg):
    tipo = cfg[0]
    if tipo == "GBR":
        _, md, msl, ss, n_est = cfg
        return GradientBoostingRegressor(
            loss="squared_error", learning_rate=0.03, n_estimators=n_est,
            max_depth=md, min_samples_leaf=msl, subsample=ss,
            max_features="sqrt", random_state=RANDOM_STATE,
        )
    if tipo == "SVR":
        _, C, gamma, eps = cfg
        return SVR(kernel="rbf", C=C, gamma=gamma, epsilon=eps)
    if tipo == "ET":
        _, md, msl, mf = cfg
        return ExtraTreesRegressor(
            n_estimators=250, max_depth=md, min_samples_leaf=msl,
            max_features=mf, random_state=RANDOM_STATE,
        )
    if tipo == "RF":
        _, md, msl, mf = cfg
        return RandomForestRegressor(
            n_estimators=250, max_depth=md, min_samples_leaf=msl,
            max_features=mf, random_state=RANDOM_STATE,
        )
    _, k_name = cfg
    base_k = Matern(nu=1.5) if k_name == "Matern1.5" else RBF()
    return GaussianProcessRegressor(
        kernel=ConstantKernel(1.0) * base_k + WhiteKernel(noise_level=0.5),
        normalize_y=True, n_restarts_optimizer=1, random_state=RANDOM_STATE,
    )

# Predicciones de validación por fold para KNN y el ganador de cada familia
va_preds = {"KNN": []}
splits_vif = obtener_splits("vif10")
for X_tr, y_tr, X_va, y_va in splits_vif:
    m_k = KNeighborsRegressor(n_neighbors=25, weights="distance", metric="cosine").fit(X_tr, y_tr)
    va_preds["KNN"].append(m_k.predict(X_va))

with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=ConvergenceWarning)
    for _, row in best_fam_df.iterrows():
        fam = str(row["familia"])
        splits_f = obtener_splits(str(row["conjunto"]))
        va_preds[fam] = []
        for X_tr, y_tr, X_va, y_va in splits_f:
            va_preds[fam].append(instanciar_cfg(row["cfg"]).fit(X_tr, y_tr).predict(X_va))

def evaluar_blend(etq, lista_fams, pesos=None):
    if pesos is None:
        pesos = [1.0 / len(lista_fams)] * len(lista_fams)
    mses = []
    for f_i, (_, _, _, y_va) in enumerate(splits_vif):
        p = sum(w * va_preds[fam][f_i] for w, fam in zip(pesos, lista_fams))
        mses.append(float(np.mean((y_va - p) ** 2)))
    return {
        "blend": etq,
        "mse_val": float(np.mean(mses)),
        "mse_val_std": float(np.std(mses)),
        "delta_vs_knn": float(np.mean(mses) - res_knn["mse_val"]),
    }

top2_extras = list(best_fam_df["familia"].head(2))
filas_blend = [evaluar_blend("KNN solo (ref)", ["KNN"])]
for fam in best_fam_df["familia"]:
    filas_blend.append(evaluar_blend(f"50% KNN + 50% {fam}", ["KNN", fam]))
filas_blend.append(evaluar_blend(f"Media(KNN, {top2_extras[0]}, {top2_extras[1]})", ["KNN"] + top2_extras))
filas_blend.append(evaluar_blend("Media(todas las familias)", list(va_preds.keys())))

print("\nBlends simples con pesos fijos (RepeatedKFold 5×5, sin optimizar pesos):")
display(pd.DataFrame(filas_blend).sort_values("mse_val").reset_index(drop=True))
```

    1/4 Ampliando bordes de GBR...
        listo en 419.3s
    2/4 Evaluando SVR (RBF)...
        listo en 189.4s
    3/4 Evaluando ExtraTrees y RandomForest...
        listo en 631.8s
    4/4 Evaluando GaussianProcessRegressor...
        listo en 91.2s
    
    Referencia KNN [vif10] (cosine, distance, k=25): mse_val = 0.8673 ± 0.1102
    
    Mejor configuración por familia extra (RepeatedKFold 5×5):
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>familia</th>
      <th>conjunto</th>
      <th>params</th>
      <th>mse_train</th>
      <th>mse_val</th>
      <th>mse_val_std</th>
      <th>gap_mse</th>
      <th>delta_vs_knn</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>ExtraTrees</td>
      <td>vif10</td>
      <td>n=250, d=None, leaf=1, mf=0.5</td>
      <td>0.0001</td>
      <td>0.7877</td>
      <td>0.1029</td>
      <td>0.7876</td>
      <td>-0.0795</td>
    </tr>
    <tr>
      <th>1</th>
      <td>GPR</td>
      <td>vif10</td>
      <td>Matern1.5 + WhiteKernel</td>
      <td>0.0832</td>
      <td>0.8149</td>
      <td>0.0968</td>
      <td>0.7318</td>
      <td>-0.0523</td>
    </tr>
    <tr>
      <th>2</th>
      <td>SVR</td>
      <td>original</td>
      <td>C=2.0, gamma=0.1, eps=0.1</td>
      <td>0.1581</td>
      <td>0.8239</td>
      <td>0.1025</td>
      <td>0.6658</td>
      <td>-0.0434</td>
    </tr>
    <tr>
      <th>3</th>
      <td>RandomForest</td>
      <td>vif10</td>
      <td>n=250, d=None, leaf=1, mf=sqrt</td>
      <td>0.1138</td>
      <td>0.8242</td>
      <td>0.1128</td>
      <td>0.7104</td>
      <td>-0.0431</td>
    </tr>
    <tr>
      <th>4</th>
      <td>GBR_ext</td>
      <td>vif10</td>
      <td>d=5, leaf=2, sub=0.7, mf=sqrt, lr=0.03, n=400</td>
      <td>0.0490</td>
      <td>0.8559</td>
      <td>0.1354</td>
      <td>0.8069</td>
      <td>-0.0114</td>
    </tr>
  </tbody>
</table>
</div>


    
    Blends simples con pesos fijos (RepeatedKFold 5×5, sin optimizar pesos):
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>blend</th>
      <th>mse_val</th>
      <th>mse_val_std</th>
      <th>delta_vs_knn</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Media(todas las familias)</td>
      <td>0.7847</td>
      <td>0.1032</td>
      <td>-0.0826</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Media(KNN, ExtraTrees, GPR)</td>
      <td>0.7927</td>
      <td>0.1010</td>
      <td>-0.0746</td>
    </tr>
    <tr>
      <th>2</th>
      <td>50% KNN + 50% ExtraTrees</td>
      <td>0.7958</td>
      <td>0.1045</td>
      <td>-0.0715</td>
    </tr>
    <tr>
      <th>3</th>
      <td>50% KNN + 50% SVR</td>
      <td>0.8085</td>
      <td>0.1027</td>
      <td>-0.0588</td>
    </tr>
    <tr>
      <th>4</th>
      <td>50% KNN + 50% GBR_ext</td>
      <td>0.8160</td>
      <td>0.1142</td>
      <td>-0.0513</td>
    </tr>
    <tr>
      <th>5</th>
      <td>50% KNN + 50% RandomForest</td>
      <td>0.8194</td>
      <td>0.1069</td>
      <td>-0.0478</td>
    </tr>
    <tr>
      <th>6</th>
      <td>50% KNN + 50% GPR</td>
      <td>0.8207</td>
      <td>0.1013</td>
      <td>-0.0466</td>
    </tr>
    <tr>
      <th>7</th>
      <td>KNN solo (ref)</td>
      <td>0.8673</td>
      <td>0.1102</td>
      <td>0.0000</td>
    </tr>
  </tbody>
</table>
</div>



```python
from sklearn.ensemble import VotingRegressor
from sklearn.model_selection import cross_validate

# 1) Blends instantáneos con las mejores familias (sin incluir KNN ni GBR_ext)
combos_sin_knn = [
    ("ExtraTrees solo (ref)", ["ExtraTrees"]),
    ("Media(ExtraTrees, GPR)", ["ExtraTrees", "GPR"]),
    ("Media(ExtraTrees, SVR)", ["ExtraTrees", "SVR"]),
    ("Media(ExtraTrees, RF)", ["ExtraTrees", "RandomForest"]),
    ("Media(ExtraTrees, GPR, SVR)", ["ExtraTrees", "GPR", "SVR"]),
    ("Media(ExtraTrees, GPR, SVR, RF)", ["ExtraTrees", "GPR", "SVR", "RandomForest"]),
    ("Media(ET, GPR, SVR, KNN)", ["ExtraTrees", "GPR", "SVR", "KNN"]),
]
filas_combos = []
for etq, fams in combos_sin_knn:
    mses = [
        float(np.mean((y_va - np.mean([va_preds[f][f_i] for f in fams], axis=0)) ** 2))
        for f_i, (_, _, _, y_va) in enumerate(splits_vif)
    ]
    filas_combos.append({
        "blend": etq,
        "mse_val": float(np.mean(mses)),
        "mse_val_std": float(np.std(mses)),
        "delta_vs_et": float(np.mean(mses) - float(best_fam_df.loc[best_fam_df["familia"] == "ExtraTrees", "mse_val"].iloc[0])),
    })
print("Blends entre las mejores familias (pesos iguales, RepeatedKFold 5×5):")
display(pd.DataFrame(filas_combos).sort_values("mse_val").reset_index(drop=True))

# 2) Estabilidad de ExtraTrees al subir n_estimators (250 -> 500) y exportación oficial con evaluar_modelo
t0 = time.perf_counter()
res_et_250 = evaluar_modelo(
    "ExtraTrees [vif10] (n=250, d=None, leaf=1, mf=0.5)",
    construir_pipeline("vif10", modelo=ExtraTreesRegressor(
        n_estimators=250, max_depth=None, min_samples_leaf=1, max_features=0.5, random_state=RANDOM_STATE
    )),
    X, y,
)
res_et_500 = evaluar_modelo(
    "ExtraTrees [vif10] (n=500, d=None, leaf=1, mf=0.5)",
    construir_pipeline("vif10", modelo=ExtraTreesRegressor(
        n_estimators=500, max_depth=None, min_samples_leaf=1, max_features=0.5, random_state=RANDOM_STATE
    )),
    X, y,
)
res_gpr = evaluar_modelo(
    "GPR [vif10] (Matern1.5 + WhiteKernel)",
    construir_pipeline("vif10", modelo=GaussianProcessRegressor(
        kernel=ConstantKernel(1.0) * Matern(nu=1.5) + WhiteKernel(noise_level=0.5),
        normalize_y=True, n_restarts_optimizer=1, random_state=RANDOM_STATE,
    )),
    X, y,
)
# Reconstruir los ganadores exactos de SVR, RandomForest y GBR_ext desde best_fam_df
def eval_desde_fam(nombre_fam):
    row = best_fam_df.loc[best_fam_df["familia"] == nombre_fam].iloc[0]
    conj = str(row["conjunto"])
    etq = f"{nombre_fam} [{conj}] ({row['params']})"
    return evaluar_modelo(etq, construir_pipeline(conj, modelo=instanciar_cfg(row["cfg"])), X, y)

res_svr = eval_desde_fam("SVR")
res_rf = eval_desde_fam("RandomForest")
res_gbr = eval_desde_fam("GBR_ext")

resultados_extra = [res_et_250, res_et_500, res_gpr, res_svr, res_rf, res_gbr]
ruta_extra = guardar_resultados(resultados_extra, "2_5_modelos_extra.csv")
print(f"\nEvaluación oficial completada en {time.perf_counter() - t0:.1f}s | guardado en: {ruta_extra}")

comp_extra_df = tabla_iteraciones([res_dummy, res_ridge, res_knn] + resultados_extra, referencia="DummyRegressor (media)")
comp_extra_df["gap_mse"] = comp_extra_df["mse_val"] - comp_extra_df["mse_train"]
display(comp_extra_df)

# 3) Métricas completas de dos ensembles candidatos (VotingRegressor, pesos iguales)
def evaluar_voting(etq, estimadores):
    vr = VotingRegressor(estimadores)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        cv_out = cross_validate(
            vr, X, y, cv=CV, n_jobs=-1, return_train_score=True,
            scoring={"mse": "neg_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"},
        )
    mse_va = -cv_out["test_mse"]
    return {
        "modelo": etq,
        "mse_train": float((-cv_out["train_mse"]).mean()),
        "mse_val": float(mse_va.mean()),
        "mse_val_std": float(mse_va.std()),
        "mse_val_mediana": float(np.median(mse_va)),
        "rmse_val": float(np.sqrt(mse_va).mean()),
        "mae_val": float((-cv_out["test_mae"]).mean()),
        "r2_val": float(cv_out["test_r2"].mean()),
    }

row_svr = best_fam_df.loc[best_fam_df["familia"] == "SVR"].iloc[0]
row_rf = best_fam_df.loc[best_fam_df["familia"] == "RandomForest"].iloc[0]

pipe_et500 = construir_pipeline("vif10", modelo=ExtraTreesRegressor(
    n_estimators=500, max_depth=None, min_samples_leaf=1, max_features=0.5, random_state=RANDOM_STATE
))
pipe_gpr = construir_pipeline("vif10", modelo=GaussianProcessRegressor(
    kernel=ConstantKernel(1.0) * Matern(nu=1.5) + WhiteKernel(noise_level=0.5),
    normalize_y=True, n_restarts_optimizer=1, random_state=RANDOM_STATE,
))
pipe_svr = construir_pipeline(str(row_svr["conjunto"]), modelo=instanciar_cfg(row_svr["cfg"]))
pipe_rf = construir_pipeline(str(row_rf["conjunto"]), modelo=instanciar_cfg(row_rf["cfg"]))

ens_df = pd.DataFrame([
    evaluar_voting("Voting(ET500, GPR, SVR)", [("et", pipe_et500), ("gpr", pipe_gpr), ("svr", pipe_svr)]),
    evaluar_voting("Voting(ET500, GPR, SVR, RF)", [("et", pipe_et500), ("gpr", pipe_gpr), ("svr", pipe_svr), ("rf", pipe_rf)]),
])
print("\nEnsembles VotingRegressor (pesos iguales, RepeatedKFold 5×5):")
display(ens_df.sort_values("mse_val").reset_index(drop=True))
```

    Blends entre las mejores familias (pesos iguales, RepeatedKFold 5×5):
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>blend</th>
      <th>mse_val</th>
      <th>mse_val_std</th>
      <th>delta_vs_et</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Media(ExtraTrees, SVR)</td>
      <td>0.7766</td>
      <td>0.0970</td>
      <td>-0.0112</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Media(ExtraTrees, GPR, SVR, RF)</td>
      <td>0.7813</td>
      <td>0.0989</td>
      <td>-0.0065</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Media(ExtraTrees, GPR, SVR)</td>
      <td>0.7818</td>
      <td>0.0965</td>
      <td>-0.0059</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Media(ExtraTrees, GPR)</td>
      <td>0.7846</td>
      <td>0.0990</td>
      <td>-0.0032</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Media(ET, GPR, SVR, KNN)</td>
      <td>0.7860</td>
      <td>0.0987</td>
      <td>-0.0018</td>
    </tr>
    <tr>
      <th>5</th>
      <td>ExtraTrees solo (ref)</td>
      <td>0.7877</td>
      <td>0.1029</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Media(ExtraTrees, RF)</td>
      <td>0.7904</td>
      <td>0.1067</td>
      <td>0.0027</td>
    </tr>
  </tbody>
</table>
</div>


    
    Evaluación oficial completada en 44.1s | guardado en: resultados\2_5_modelos_extra.csv
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>modelo</th>
      <th>mse_train</th>
      <th>mse_val</th>
      <th>mse_val_std</th>
      <th>mse_val_mediana</th>
      <th>mse_val_iqr</th>
      <th>rmse_train</th>
      <th>rmse_val</th>
      <th>mae_train</th>
      <th>mae_val</th>
      <th>r2_train</th>
      <th>r2_val</th>
      <th>delta_mse_vs_ref</th>
      <th>gap_mse</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>ExtraTrees [vif10] (n=500, d=None, leaf=1, mf=...</td>
      <td>0.0001</td>
      <td>0.7860</td>
      <td>0.1054</td>
      <td>0.7547</td>
      <td>0.1171</td>
      <td>0.0115</td>
      <td>0.8846</td>
      <td>0.0013</td>
      <td>0.6791</td>
      <td>0.9999</td>
      <td>0.3667</td>
      <td>-0.4827</td>
      <td>0.7858</td>
    </tr>
    <tr>
      <th>1</th>
      <td>ExtraTrees [vif10] (n=250, d=None, leaf=1, mf=...</td>
      <td>0.0001</td>
      <td>0.7877</td>
      <td>0.1029</td>
      <td>0.7576</td>
      <td>0.1074</td>
      <td>0.0115</td>
      <td>0.8857</td>
      <td>0.0013</td>
      <td>0.6808</td>
      <td>0.9999</td>
      <td>0.3653</td>
      <td>-0.4809</td>
      <td>0.7876</td>
    </tr>
    <tr>
      <th>2</th>
      <td>GPR [vif10] (Matern1.5 + WhiteKernel)</td>
      <td>0.0832</td>
      <td>0.8149</td>
      <td>0.0968</td>
      <td>0.7958</td>
      <td>0.1135</td>
      <td>0.2848</td>
      <td>0.9012</td>
      <td>0.2174</td>
      <td>0.7011</td>
      <td>0.9339</td>
      <td>0.3433</td>
      <td>-0.4537</td>
      <td>0.7318</td>
    </tr>
    <tr>
      <th>3</th>
      <td>SVR [original] (C=2.0, gamma=0.1, eps=0.1)</td>
      <td>0.1581</td>
      <td>0.8239</td>
      <td>0.1025</td>
      <td>0.8086</td>
      <td>0.1340</td>
      <td>0.3973</td>
      <td>0.9060</td>
      <td>0.2355</td>
      <td>0.6972</td>
      <td>0.8743</td>
      <td>0.3359</td>
      <td>-0.4447</td>
      <td>0.6658</td>
    </tr>
    <tr>
      <th>4</th>
      <td>RandomForest [vif10] (n=250, d=None, leaf=1, m...</td>
      <td>0.1138</td>
      <td>0.8242</td>
      <td>0.1128</td>
      <td>0.7915</td>
      <td>0.1729</td>
      <td>0.3372</td>
      <td>0.9057</td>
      <td>0.2634</td>
      <td>0.7124</td>
      <td>0.9096</td>
      <td>0.3367</td>
      <td>-0.4445</td>
      <td>0.7104</td>
    </tr>
    <tr>
      <th>5</th>
      <td>GBR_ext [vif10] (d=5, leaf=2, sub=0.7, mf=sqrt...</td>
      <td>0.0490</td>
      <td>0.8559</td>
      <td>0.1354</td>
      <td>0.8424</td>
      <td>0.2119</td>
      <td>0.2212</td>
      <td>0.9222</td>
      <td>0.1704</td>
      <td>0.7156</td>
      <td>0.9611</td>
      <td>0.3106</td>
      <td>-0.4127</td>
      <td>0.8069</td>
    </tr>
    <tr>
      <th>6</th>
      <td>KNN [vif10] (cosine, distance, k=25)</td>
      <td>0.0001</td>
      <td>0.8673</td>
      <td>0.1102</td>
      <td>0.8266</td>
      <td>0.1538</td>
      <td>0.0115</td>
      <td>0.9295</td>
      <td>0.0013</td>
      <td>0.7153</td>
      <td>0.9999</td>
      <td>0.3010</td>
      <td>-0.4014</td>
      <td>0.8671</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Ridge [vif10] (alpha=21.5)</td>
      <td>0.9821</td>
      <td>1.0795</td>
      <td>0.1016</td>
      <td>1.0631</td>
      <td>0.1645</td>
      <td>0.9909</td>
      <td>1.0379</td>
      <td>0.7967</td>
      <td>0.8359</td>
      <td>0.2193</td>
      <td>0.1293</td>
      <td>-0.1891</td>
      <td>0.0974</td>
    </tr>
    <tr>
      <th>8</th>
      <td>DummyRegressor (media)</td>
      <td>1.2582</td>
      <td>1.2686</td>
      <td>0.0844</td>
      <td>1.2493</td>
      <td>0.1148</td>
      <td>1.1216</td>
      <td>1.1257</td>
      <td>0.9129</td>
      <td>0.9164</td>
      <td>0.0000</td>
      <td>-0.0212</td>
      <td>0.0000</td>
      <td>0.0105</td>
    </tr>
  </tbody>
</table>
</div>


    
    Ensembles VotingRegressor (pesos iguales, RepeatedKFold 5×5):
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>modelo</th>
      <th>mse_train</th>
      <th>mse_val</th>
      <th>mse_val_std</th>
      <th>mse_val_mediana</th>
      <th>rmse_val</th>
      <th>mae_val</th>
      <th>r2_val</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Voting(ET500, GPR, SVR, RF)</td>
      <td>0.0575</td>
      <td>0.7809</td>
      <td>0.0995</td>
      <td>0.7490</td>
      <td>0.8820</td>
      <td>0.6849</td>
      <td>0.3709</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Voting(ET500, GPR, SVR)</td>
      <td>0.0486</td>
      <td>0.7813</td>
      <td>0.0974</td>
      <td>0.7558</td>
      <td>0.8823</td>
      <td>0.6819</td>
      <td>0.3704</td>
    </tr>
  </tbody>
</table>
</div>



```python
import warnings, time
from itertools import product
from sklearn.preprocessing import normalize
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (ConstantKernel as Ck, Matern, RBF,
                                              RationalQuadratic, WhiteKernel)

def splits_geom(conj, geom):
    s = obtener_splits(conj)
    if geom == "std":
        return s
    return [(normalize(a), b, normalize(c), d) for a, b, c, d in s]

def evalua(make, splits):
    tr, va = np.empty(len(splits)), np.empty(len(splits))
    for i, (Xt, yt, Xv, yv) in enumerate(splits):
        m = make().fit(Xt, yt)
        tr[i] = np.mean((yt - m.predict(Xt)) ** 2)
        va[i] = np.mean((yv - m.predict(Xv)) ** 2)
    return tr.mean(), va.mean(), va.std()

def gp_make(kname):
    base = {"M0.5": Matern(nu=0.5), "M1.5": Matern(nu=1.5), "M2.5": Matern(nu=2.5),
            "RBF": RBF(), "RQ": RationalQuadratic()}[kname]
    return lambda: GaussianProcessRegressor(Ck(1.0) * base + WhiteKernel(0.5),
                                            normalize_y=True, n_restarts_optimizer=1,
                                            random_state=RANDOM_STATE)

filas = []
t0 = time.perf_counter()
with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=ConvergenceWarning)
    for conj, geom in product(("vif10", "original"), ("std", "cos")):
        sp = splits_geom(conj, geom)

        # ExtraTrees (mf más bajo, 500 árboles)
        for mf, msl in product([0.2, 0.3, 0.4, 0.5], [1, 2, 3]):
            r = evalua(lambda: ExtraTreesRegressor(500, max_features=mf, min_samples_leaf=msl,
                                                   random_state=RANDOM_STATE, n_jobs=-1), sp)
            filas.append(("ET", conj, geom, f"mf={mf}, leaf={msl}", *r))

        # SVR (gamma más alto en coseno porque ||x||=1)
        gammas = [0.03, 0.1, 0.3] if geom == "std" else [0.3, 0.5, 1, 2, 5]
        for C, g in product([1, 2, 5, 10, 20, 50], gammas):
            r = evalua(lambda: SVR(C=C, gamma=g, epsilon=0.1), sp)
            filas.append(("SVR", conj, geom, f"C={C}, gamma={g}", *r))

        # GP
        for k in ("M0.5", "M1.5", "M2.5", "RQ", "RBF"):
            r = evalua(gp_make(k), sp)
            filas.append(("GPR", conj, geom, k, *r))
        print(f"{conj}/{geom} listo ({time.perf_counter()-t0:.0f}s)", flush=True)

res1 = pd.DataFrame(filas, columns=["familia", "conjunto", "geom", "params",
                                    "mse_train", "mse_val", "mse_val_std"])
print(f"Ref KNN: {res_knn['mse_val']:.4f}")
display(res1.loc[res1.groupby(["familia", "conjunto", "geom"])["mse_val"].idxmin()]
        .sort_values("mse_val").reset_index(drop=True))
```

    vif10/std listo (268s)
    vif10/cos listo (463s)
    original/std listo (668s)
    original/cos listo (873s)
    Ref KNN: 0.8673
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>familia</th>
      <th>conjunto</th>
      <th>geom</th>
      <th>params</th>
      <th>mse_train</th>
      <th>mse_val</th>
      <th>mse_val_std</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>ET</td>
      <td>vif10</td>
      <td>std</td>
      <td>mf=0.3, leaf=1</td>
      <td>0.0001</td>
      <td>0.7847</td>
      <td>0.0993</td>
    </tr>
    <tr>
      <th>1</th>
      <td>ET</td>
      <td>original</td>
      <td>cos</td>
      <td>mf=0.5, leaf=1</td>
      <td>0.0000</td>
      <td>0.7890</td>
      <td>0.0912</td>
    </tr>
    <tr>
      <th>2</th>
      <td>ET</td>
      <td>original</td>
      <td>std</td>
      <td>mf=0.5, leaf=1</td>
      <td>0.0000</td>
      <td>0.7963</td>
      <td>0.0996</td>
    </tr>
    <tr>
      <th>3</th>
      <td>ET</td>
      <td>vif10</td>
      <td>cos</td>
      <td>mf=0.5, leaf=2</td>
      <td>0.1147</td>
      <td>0.8005</td>
      <td>0.0968</td>
    </tr>
    <tr>
      <th>4</th>
      <td>GPR</td>
      <td>vif10</td>
      <td>std</td>
      <td>M0.5</td>
      <td>0.0382</td>
      <td>0.8124</td>
      <td>0.1000</td>
    </tr>
    <tr>
      <th>5</th>
      <td>GPR</td>
      <td>vif10</td>
      <td>cos</td>
      <td>M0.5</td>
      <td>0.0287</td>
      <td>0.8144</td>
      <td>0.1013</td>
    </tr>
    <tr>
      <th>6</th>
      <td>GPR</td>
      <td>original</td>
      <td>cos</td>
      <td>M0.5</td>
      <td>0.0300</td>
      <td>0.8164</td>
      <td>0.0987</td>
    </tr>
    <tr>
      <th>7</th>
      <td>SVR</td>
      <td>vif10</td>
      <td>std</td>
      <td>C=2, gamma=0.3</td>
      <td>0.0938</td>
      <td>0.8164</td>
      <td>0.0864</td>
    </tr>
    <tr>
      <th>8</th>
      <td>GPR</td>
      <td>original</td>
      <td>std</td>
      <td>M0.5</td>
      <td>0.0393</td>
      <td>0.8182</td>
      <td>0.0975</td>
    </tr>
    <tr>
      <th>9</th>
      <td>SVR</td>
      <td>vif10</td>
      <td>cos</td>
      <td>C=2, gamma=5</td>
      <td>0.0701</td>
      <td>0.8229</td>
      <td>0.0863</td>
    </tr>
    <tr>
      <th>10</th>
      <td>SVR</td>
      <td>original</td>
      <td>std</td>
      <td>C=2, gamma=0.1</td>
      <td>0.1581</td>
      <td>0.8239</td>
      <td>0.1025</td>
    </tr>
    <tr>
      <th>11</th>
      <td>SVR</td>
      <td>original</td>
      <td>cos</td>
      <td>C=2, gamma=5</td>
      <td>0.0720</td>
      <td>0.8417</td>
      <td>0.0849</td>
    </tr>
  </tbody>
</table>
</div>



```python
from sklearn.neighbors import KNeighborsRegressor

def splits_topk(conj, k):
    """Top-k descriptores por importancia de ET, calculada SOLO con el train de cada fold."""
    out = []
    for Xt, yt, Xv, yv in obtener_splits(conj):
        imp = ExtraTreesRegressor(300, max_features=0.5, min_samples_leaf=2,
                                  random_state=RANDOM_STATE, n_jobs=-1).fit(Xt, yt).feature_importances_
        idx = np.argsort(imp)[::-1][:k]
        out.append((Xt[:, idx], yt, Xv[:, idx], yv))
    return out

filas = []
with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=ConvergenceWarning)
    for conj in ("original", "vif10"):
        n_max = obtener_splits(conj)[0][0].shape[1]
        for k in [8, 10, 12, 15, 20, n_max]:
            if k > n_max:
                continue
            sp = splits_topk(conj, k)
            modelos = {
                "ET": lambda: ExtraTreesRegressor(500, max_features=0.5, min_samples_leaf=1,
                                                  random_state=RANDOM_STATE, n_jobs=-1),
                "SVR": lambda: SVR(C=2, gamma="scale", epsilon=0.1),
                "GPR": gp_make("M1.5"),
                "KNN": lambda: KNeighborsRegressor(25, weights="distance", metric="cosine"),
            }
            for nombre, mk in modelos.items():
                r = evalua(mk, sp)
                filas.append((nombre, conj, k, *r))
        print(conj, "listo", flush=True)

res2 = pd.DataFrame(filas, columns=["modelo", "conjunto", "top_k", "mse_train", "mse_val", "mse_val_std"])
display(res2.pivot_table(index=["conjunto", "top_k"], columns="modelo", values="mse_val").round(4))
```

    original listo
    vif10 listo
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>modelo</th>
      <th>ET</th>
      <th>GPR</th>
      <th>KNN</th>
      <th>SVR</th>
    </tr>
    <tr>
      <th>conjunto</th>
      <th>top_k</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th rowspan="6" valign="top">original</th>
      <th>8</th>
      <td>0.9323</td>
      <td>0.8911</td>
      <td>0.9569</td>
      <td>0.9930</td>
    </tr>
    <tr>
      <th>10</th>
      <td>0.8741</td>
      <td>0.8554</td>
      <td>0.9354</td>
      <td>0.9433</td>
    </tr>
    <tr>
      <th>12</th>
      <td>0.8323</td>
      <td>0.8310</td>
      <td>0.9046</td>
      <td>0.9230</td>
    </tr>
    <tr>
      <th>15</th>
      <td>0.8007</td>
      <td>0.8153</td>
      <td>0.9010</td>
      <td>0.9071</td>
    </tr>
    <tr>
      <th>20</th>
      <td>0.7947</td>
      <td>0.8108</td>
      <td>0.9133</td>
      <td>0.8886</td>
    </tr>
    <tr>
      <th>29</th>
      <td>0.7991</td>
      <td>0.8190</td>
      <td>0.9233</td>
      <td>0.8481</td>
    </tr>
    <tr>
      <th rowspan="4" valign="top">vif10</th>
      <th>8</th>
      <td>0.8255</td>
      <td>0.8411</td>
      <td>0.8800</td>
      <td>0.9399</td>
    </tr>
    <tr>
      <th>10</th>
      <td>0.8137</td>
      <td>0.8268</td>
      <td>0.8833</td>
      <td>0.9097</td>
    </tr>
    <tr>
      <th>12</th>
      <td>0.8075</td>
      <td>0.8105</td>
      <td>0.8684</td>
      <td>0.8901</td>
    </tr>
    <tr>
      <th>15</th>
      <td>0.7847</td>
      <td>0.8149</td>
      <td>0.8673</td>
      <td>0.8657</td>
    </tr>
  </tbody>
</table>
</div>



```python
from sklearn.model_selection import RepeatedKFold

SEED_NUEVA = 12345            # semilla distinta a la usada para seleccionar
N_SPLITS, N_REPS = 5, 5

def make_splits_seed(conj, seed):
    cv = RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPS, random_state=seed)
    idxs = None if conj == "original" else [CONJUNTOS["original"].index(c) for c in CONJUNTOS[conj]]
    out = []
    for tr, va in cv.split(X, y_arr):
        prep = construir_pipeline("original", estandarizar=True)
        Xt, Xv = prep.fit_transform(X.iloc[tr]), prep.transform(X.iloc[va])
        if idxs is not None:
            Xt, Xv = Xt[:, idxs], Xv[:, idxs]
        out.append((Xt, y_arr[tr], Xv, y_arr[va], va))
    return out

# (nombre) : (conjunto, geom, factory)  <-- EDITA con tus ganadores
ELEGIDOS = {
    "ET":  ("vif10",    "std", lambda: ExtraTreesRegressor(500, max_features=0.4, min_samples_leaf=1,
                                                           random_state=RANDOM_STATE, n_jobs=-1)),
    "GPR": ("vif10",    "std", gp_make("M1.5")),
    "SVR": ("original", "std", lambda: SVR(C=2, gamma=0.1, epsilon=0.1)),
    "KNN": ("vif10",    "std", lambda: KNeighborsRegressor(25, weights="distance", metric="cosine")),
}

cache = {c: make_splits_seed(c, SEED_NUEVA) for c in {v[0] for v in ELEGIDOS.values()}}

oof = {}   # nombre -> array (N_REPS, n_muestras)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=ConvergenceWarning)
    for nombre, (conj, geom, mk) in ELEGIDOS.items():
        arr = np.full((N_REPS, len(y_arr)), np.nan)
        for f_i, (Xt, yt, Xv, yv, va) in enumerate(cache[conj]):
            if geom == "cos":
                Xt, Xv = normalize(Xt), normalize(Xv)
            arr[f_i // N_SPLITS, va] = mk().fit(Xt, yt).predict(Xv)
        oof[nombre] = arr
        print(nombre, "listo", flush=True)

def mse_rep(p):  # MSE por repetición (cada muestra se predice una vez por repetición)
    return ((y_arr[None, :] - p) ** 2).mean(axis=1)

filas = [(n, mse_rep(p).mean(), mse_rep(p).std()) for n, p in oof.items()]
nombres = list(oof)
media_todos = np.mean([oof[n] for n in nombres], axis=0)
filas.append(("Blend igual (todos)", mse_rep(media_todos).mean(), mse_rep(media_todos).std()))
for n in nombres:
    resto = [m for m in nombres if m != n]
    p = np.mean([oof[m] for m in resto], axis=0)
    filas.append((f"Blend sin {n}", mse_rep(p).mean(), mse_rep(p).std()))
display(pd.DataFrame(filas, columns=["modelo", "mse_val", "std_entre_repeticiones"])
        .sort_values("mse_val").reset_index(drop=True).round(4))

# Correlación de residuos (promediando repeticiones): baja = más diversidad
res_df = pd.DataFrame({n: (y_arr - oof[n].mean(axis=0)) for n in nombres})
print("\nCorrelación de residuos OOF:")
display(res_df.corr().round(3))
```

    ET listo
    GPR listo
    SVR listo
    KNN listo
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>modelo</th>
      <th>mse_val</th>
      <th>std_entre_repeticiones</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Blend sin GPR</td>
      <td>0.7846</td>
      <td>0.0206</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Blend sin KNN</td>
      <td>0.7864</td>
      <td>0.0221</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Blend igual (todos)</td>
      <td>0.7887</td>
      <td>0.0209</td>
    </tr>
    <tr>
      <th>3</th>
      <td>ET</td>
      <td>0.7905</td>
      <td>0.0219</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Blend sin SVR</td>
      <td>0.7950</td>
      <td>0.0198</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Blend sin ET</td>
      <td>0.8053</td>
      <td>0.0218</td>
    </tr>
    <tr>
      <th>6</th>
      <td>GPR</td>
      <td>0.8195</td>
      <td>0.0222</td>
    </tr>
    <tr>
      <th>7</th>
      <td>SVR</td>
      <td>0.8310</td>
      <td>0.0237</td>
    </tr>
    <tr>
      <th>8</th>
      <td>KNN</td>
      <td>0.8623</td>
      <td>0.0210</td>
    </tr>
  </tbody>
</table>
</div>


    
    Correlación de residuos OOF:
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>ET</th>
      <th>GPR</th>
      <th>SVR</th>
      <th>KNN</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>ET</th>
      <td>1.0000</td>
      <td>0.9700</td>
      <td>0.9370</td>
      <td>0.9400</td>
    </tr>
    <tr>
      <th>GPR</th>
      <td>0.9700</td>
      <td>1.0000</td>
      <td>0.9690</td>
      <td>0.9600</td>
    </tr>
    <tr>
      <th>SVR</th>
      <td>0.9370</td>
      <td>0.9690</td>
      <td>1.0000</td>
      <td>0.9270</td>
    </tr>
    <tr>
      <th>KNN</th>
      <td>0.9400</td>
      <td>0.9600</td>
      <td>0.9270</td>
      <td>1.0000</td>
    </tr>
  </tbody>
</table>
</div>



```python
from sklearn.kernel_ridge import KernelRidge
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler

filas = []
for conj in ("vif10", "original"):
    sp = obtener_splits(conj)
    # SVR con gamma ampliado
    for C, g in product([1, 2, 5, 10], [0.3, 0.5, 1.0]):
        filas.append(("SVR", conj, f"C={C}, gamma={g}", *evalua(lambda: SVR(C=C, gamma=g, epsilon=0.1), sp)))
    # Kernel Ridge laplaciano (TransformedTargetRegressor centra y, porque KernelRidge no tiene intercepto)
    for a, g in product([0.1, 0.3, 1.0], [0.003, 0.01, 0.03, 0.1]):
        mk = lambda: TransformedTargetRegressor(
            regressor=KernelRidge(kernel="laplacian", alpha=a, gamma=g), transformer=StandardScaler())
        filas.append(("KRR-lap", conj, f"alpha={a}, gamma={g}", *evalua(mk, sp)))

res1b = pd.DataFrame(filas, columns=["familia", "conjunto", "params", "mse_train", "mse_val", "mse_val_std"])
display(res1b.loc[res1b.groupby(["familia", "conjunto"])["mse_val"].idxmin()]
        .sort_values("mse_val").reset_index(drop=True))
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>familia</th>
      <th>conjunto</th>
      <th>params</th>
      <th>mse_train</th>
      <th>mse_val</th>
      <th>mse_val_std</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>KRR-lap</td>
      <td>original</td>
      <td>alpha=0.1, gamma=0.1</td>
      <td>0.0312</td>
      <td>0.7924</td>
      <td>0.0949</td>
    </tr>
    <tr>
      <th>1</th>
      <td>SVR</td>
      <td>vif10</td>
      <td>C=2, gamma=0.3</td>
      <td>0.0938</td>
      <td>0.8164</td>
      <td>0.0864</td>
    </tr>
    <tr>
      <th>2</th>
      <td>KRR-lap</td>
      <td>vif10</td>
      <td>alpha=0.3, gamma=0.1</td>
      <td>0.1905</td>
      <td>0.8174</td>
      <td>0.1166</td>
    </tr>
    <tr>
      <th>3</th>
      <td>SVR</td>
      <td>original</td>
      <td>C=2, gamma=0.3</td>
      <td>0.0512</td>
      <td>0.8631</td>
      <td>0.0837</td>
    </tr>
  </tbody>
</table>
</div>



```python
import warnings
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.exceptions import ConvergenceWarning

# Modelos finales: todos sobre vif10, hiperparámetros fijados
FINALES = {
    "ET":  lambda: ExtraTreesRegressor(500, max_features=0.3, min_samples_leaf=1,
                                       random_state=RANDOM_STATE, n_jobs=-1),
    "SVR": lambda: SVR(C=2, gamma=0.3, epsilon=0.1),
    "KNN": lambda: KNeighborsRegressor(25, weights="distance", metric="cosine"),
}
CONJ = "vif10"

def oof_para_semilla(splits, n_reps=5, n_splits=5):
    """splits: lista de (Xt, yt, Xv, yv, idx_val). Devuelve dict nombre -> (n_reps, n_muestras)."""
    oof = {n: np.full((n_reps, len(y_arr)), np.nan) for n in FINALES}
    for f_i, (Xt, yt, Xv, yv, va) in enumerate(splits):
        rep = f_i // n_splits
        for nombre, mk in FINALES.items():
            oof[nombre][rep, va] = mk().fit(Xt, yt).predict(Xv)
    return oof

def tabla(oof, etiqueta):
    mse_rep = lambda p: ((y_arr[None, :] - p) ** 2).mean(axis=1)
    filas = [(n, mse_rep(p).mean(), mse_rep(p).std()) for n, p in oof.items()]
    blend = np.mean(list(oof.values()), axis=0)
    filas.append(("BLEND (ET+SVR+KNN)", mse_rep(blend).mean(), mse_rep(blend).std()))
    df = pd.DataFrame(filas, columns=["modelo", "mse_val", "std_entre_repeticiones"]).round(4)
    print(f"\n=== {etiqueta} ===")
    display(df.sort_values("mse_val").reset_index(drop=True))
    return blend

with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=ConvergenceWarning)

    # 1) Semilla original (la usada para seleccionar hiperparámetros): optimista
    from sklearn.model_selection import RepeatedKFold
    sp_orig = []
    cv_orig = list(CV.split(X, y_arr))          # tu CV de siempre
    idxs = [CONJUNTOS["original"].index(c) for c in CONJUNTOS[CONJ]]
    for tr, va in cv_orig:
        prep = construir_pipeline("original", estandarizar=True)
        Xt, Xv = prep.fit_transform(X.iloc[tr]), prep.transform(X.iloc[va])
        sp_orig.append((Xt[:, idxs], y_arr[tr], Xv[:, idxs], y_arr[va], va))
    blend_orig = tabla(oof_para_semilla(sp_orig), "Semilla original (seleccion)")

    # 2) Semilla nueva (no usada para seleccionar): estimación más honesta
    sp_new = make_splits_seed(CONJ, 12345)
    blend_new = tabla(oof_para_semilla(sp_new), "Semilla nueva (12345)")

# Referencia
print(f"\nReferencias: Dummy ~1.27 | Ridge ~1.08 | KNN solo (seleccion) {res_knn['mse_val']:.4f}")
```

    
    === Semilla original (seleccion) ===
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>modelo</th>
      <th>mse_val</th>
      <th>std_entre_repeticiones</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>ET</td>
      <td>0.7847</td>
      <td>0.0229</td>
    </tr>
    <tr>
      <th>1</th>
      <td>BLEND (ET+SVR+KNN)</td>
      <td>0.7882</td>
      <td>0.0212</td>
    </tr>
    <tr>
      <th>2</th>
      <td>SVR</td>
      <td>0.8164</td>
      <td>0.0283</td>
    </tr>
    <tr>
      <th>3</th>
      <td>KNN</td>
      <td>0.8673</td>
      <td>0.0170</td>
    </tr>
  </tbody>
</table>
</div>


    
    === Semilla nueva (12345) ===
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>modelo</th>
      <th>mse_val</th>
      <th>std_entre_repeticiones</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>ET</td>
      <td>0.7889</td>
      <td>0.0223</td>
    </tr>
    <tr>
      <th>1</th>
      <td>BLEND (ET+SVR+KNN)</td>
      <td>0.7924</td>
      <td>0.0213</td>
    </tr>
    <tr>
      <th>2</th>
      <td>SVR</td>
      <td>0.8326</td>
      <td>0.0261</td>
    </tr>
    <tr>
      <th>3</th>
      <td>KNN</td>
      <td>0.8623</td>
      <td>0.0210</td>
    </tr>
  </tbody>
</table>
</div>


    
    Referencias: Dummy ~1.27 | Ridge ~1.08 | KNN solo (seleccion) 0.8673
    


```python
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from preprocessing import DataCleaner, crear_pipeline

# 1) Cargar datos y comprobar si existe sample_submission.csv en la carpeta actual
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

ruta_sample = Path("sample_submission.csv")
tiene_sample = ruta_sample.exists()

if tiene_sample:
    sample_sub = pd.read_csv(ruta_sample)
else:
    csvs_dir = sorted(p.name for p in Path(".").glob("*.csv"))
    print(f"AVISO: No se encontró 'sample_submission.csv'. CSVs en la carpeta actual: {csvs_dir}")
    print("Se usará el orden de 'test.csv' provisionalmente (descarga la plantilla de Kaggle para confirmar el orden antes de la entrega final).\n")
    sample_sub = None

features = [c for c in train_df.columns if c not in ["molecule_id", "pIC50"]]
assert all(c in test_df.columns for c in features), "Faltan columnas de train en test.csv"
assert test_df["molecule_id"].is_unique, "IDs duplicados en test.csv"

if sample_sub is not None:
    assert sample_sub["molecule_id"].is_unique, "IDs duplicados en sample_submission.csv"
    assert set(test_df["molecule_id"]) == set(sample_sub["molecule_id"]), (
        "Los IDs de test y sample_submission no coinciden"
    )

X_train = train_df[features].copy()
y_train = train_df["pIC50"].copy()
X_test = test_df[features].copy()

print(f"train.csv: {X_train.shape[0]} filas × {X_train.shape[1]} variables | NaNs en train: {int(X_train.isna().sum().sum())}")
print(f"test.csv:  {X_test.shape[0]} filas × {X_test.shape[1]} variables | NaNs en test:  {int(X_test.isna().sum().sum())}")

# 2) Verificar el subconjunto vif10 y construir el Pipeline ganador de §2.4
with open("resultados/subconjuntos_variables.json", encoding="utf-8") as f:
    subconjuntos = json.load(f)

cols_original_pipe = [
    str(c) for c in DataCleaner(eliminar_duplicadas=True).fit(X_train).get_feature_names_out()
]
assert cols_original_pipe == subconjuntos["original"], (
    "El orden de columnas tras DataCleaner no coincide con subconjuntos['original']"
)

idxs_vif10 = [subconjuntos["original"].index(c) for c in subconjuntos["vif10"]]
print(f"Subconjunto vif10 verificado: {len(idxs_vif10)} variables")

pipe_knn_final = Pipeline([
    ("prep", crear_pipeline(eliminar_duplicadas=True)),
    ("seleccion", ColumnTransformer([("keep", "passthrough", idxs_vif10)])),
    ("modelo", KNeighborsRegressor(n_neighbors=25, weights="distance", metric="cosine")),
])

# 3) Entrenar SOLO con train.csv (390 filas) y predecir sobre test.csv (98 filas)
pipe_knn_final.fit(X_train, y_train)
pred_test = pipe_knn_final.predict(X_test)

# 4) Construir submission
pred_series = pd.Series(pred_test, index=test_df["molecule_id"], name="pIC50")
if sample_sub is not None:
    submission = sample_sub[["molecule_id"]].copy()
    submission["pIC50"] = submission["molecule_id"].map(pred_series)
    submission = submission[sample_sub.columns]
else:
    submission = test_df[["molecule_id"]].copy()
    submission["pIC50"] = submission["molecule_id"].map(pred_series)

# 5) Validaciones
assert list(submission.columns) == ["molecule_id", "pIC50"], "Se esperaban exactamente ['molecule_id', 'pIC50']"
assert len(submission) == len(test_df), "El número de filas no coincide con test.csv"
if sample_sub is not None:
    assert list(submission.columns) == list(sample_sub.columns), "Las columnas no coinciden con sample_submission.csv"
    assert len(submission) == len(sample_sub), "El número de filas no coincide con sample_submission.csv"
    assert (submission["molecule_id"].to_numpy() == sample_sub["molecule_id"].to_numpy()).all(), (
        "El orden de IDs no coincide con sample_submission.csv"
    )
assert submission["pIC50"].isna().sum() == 0, "Hay valores NaN en las predicciones"
assert np.isfinite(submission["pIC50"].to_numpy(dtype=float)).all(), "Hay valores infinitos en las predicciones"

ruta_sub = "submission_knn_vif10.csv"
submission.to_csv(ruta_sub, index=False)
print(f"\nArchivo validado y guardado correctamente en: {ruta_sub}")

# 6) Comprobación rápida de distribución (train real vs. test predicho)
resumen_dist = pd.DataFrame({
    "y_train_real": y_train.describe(),
    "pIC50_pred_test": submission["pIC50"].describe(),
}).loc[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
display(resumen_dist)

print("\nPrimeras 5 filas del archivo de entrega:")
display(submission.head())
print("Últimas 5 filas del archivo de entrega:")
display(submission.tail())
```

    AVISO: No se encontró 'sample_submission.csv'. CSVs en la carpeta actual: ['test.csv', 'train.csv']
    Se usará el orden de 'test.csv' provisionalmente (descarga la plantilla de Kaggle para confirmar el orden antes de la entrega final).
    
    train.csv: 390 filas × 32 variables | NaNs en train: 620
    test.csv:  98 filas × 32 variables | NaNs en test:  163
    Subconjunto vif10 verificado: 15 variables
    
    Archivo validado y guardado correctamente en: submission_knn_vif10.csv
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>y_train_real</th>
      <th>pIC50_pred_test</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>390.0000</td>
      <td>98.0000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>6.3949</td>
      <td>6.3788</td>
    </tr>
    <tr>
      <th>std</th>
      <td>1.1236</td>
      <td>0.6756</td>
    </tr>
    <tr>
      <th>min</th>
      <td>4.0177</td>
      <td>4.5118</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>5.5686</td>
      <td>6.0959</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>6.3384</td>
      <td>6.4015</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>7.1358</td>
      <td>6.7376</td>
    </tr>
    <tr>
      <th>max</th>
      <td>9.5229</td>
      <td>8.5011</td>
    </tr>
  </tbody>
</table>
</div>


    
    Primeras 5 filas del archivo de entrega:
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>molecule_id</th>
      <th>pIC50</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>MOL_000370</td>
      <td>6.1889</td>
    </tr>
    <tr>
      <th>1</th>
      <td>MOL_000068</td>
      <td>8.2173</td>
    </tr>
    <tr>
      <th>2</th>
      <td>MOL_000318</td>
      <td>6.7020</td>
    </tr>
    <tr>
      <th>3</th>
      <td>MOL_000116</td>
      <td>7.2526</td>
    </tr>
    <tr>
      <th>4</th>
      <td>MOL_000178</td>
      <td>6.1310</td>
    </tr>
  </tbody>
</table>
</div>


    Últimas 5 filas del archivo de entrega:
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>molecule_id</th>
      <th>pIC50</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>93</th>
      <td>MOL_000173</td>
      <td>6.2930</td>
    </tr>
    <tr>
      <th>94</th>
      <td>MOL_000039</td>
      <td>5.4933</td>
    </tr>
    <tr>
      <th>95</th>
      <td>MOL_000095</td>
      <td>5.2683</td>
    </tr>
    <tr>
      <th>96</th>
      <td>MOL_000440</td>
      <td>5.8976</td>
    </tr>
    <tr>
      <th>97</th>
      <td>MOL_000070</td>
      <td>5.9040</td>
    </tr>
  </tbody>
</table>
</div>



```python
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

test = pd.read_csv("test.csv")
sample = pd.read_csv("submission_knn_vif10.csv")   # esquema de referencia
id_col, target_col = sample.columns[0], sample.columns[1]
X_test = test[X.columns]

prep = construir_pipeline("original", estandarizar=True)
Xt_all = prep.fit_transform(X)
Xte_all = prep.transform(X_test)
idx_vif = [CONJUNTOS["original"].index(c) for c in CONJUNTOS["vif10"]]

et = ExtraTreesRegressor(n_estimators=1000, max_features=0.3, min_samples_leaf=1,
                         random_state=RANDOM_STATE, n_jobs=-1)
et.fit(Xt_all[:, idx_vif], y_arr)
pred_final = et.predict(Xte_all[:, idx_vif])

sub = pd.DataFrame({id_col: test[id_col], target_col: pred_final})

assert list(sub.columns) == list(sample.columns)
assert len(sub) == len(sample) and sub[id_col].is_unique
assert set(sub[id_col]) == set(sample[id_col])
assert np.isfinite(sub[target_col]).all()

sub.to_csv("submission_et_vif10.csv", index=False)
print(sub.head())
print(sub[target_col].describe())
```

      molecule_id  pIC50
    0  MOL_000370 6.2250
    1  MOL_000068 7.6095
    2  MOL_000318 6.5374
    3  MOL_000116 7.6227
    4  MOL_000178 6.2335
    count   98.0000
    mean     6.4258
    std      0.7090
    min      4.5118
    25%      6.0363
    50%      6.4495
    75%      6.8006
    max      8.5201
    Name: pIC50, dtype: float64
    


```python
import time, warnings
import numpy as np
import pandas as pd
from itertools import product
from sklearn.ensemble import ExtraTreesRegressor
from evaluation import CV, RANDOM_STATE

# --- Redefinir lo que faltaba ---
y_arr = y.to_numpy()
folds_idx = list(CV.split(X, y))
n_folds = len(folds_idx)

prep_orig = []
for tr, va in folds_idx:
    prep = construir_pipeline("original", estandarizar=True)
    prep_orig.append((
        prep.fit_transform(X.iloc[tr]), y_arr[tr],
        prep.transform(X.iloc[va]), y_arr[va],
    ))

def obtener_splits(nombre_conj):
    if nombre_conj == "original":
        return prep_orig
    idxs = [CONJUNTOS["original"].index(c) for c in CONJUNTOS[nombre_conj]]
    return [(Xt[:, idxs], yt, Xv[:, idxs], yv) for Xt, yt, Xv, yv in prep_orig]

def evalua(make, splits):
    tr, va = np.empty(len(splits)), np.empty(len(splits))
    for i, (Xt, yt, Xv, yv) in enumerate(splits):
        m = make().fit(Xt, yt)
        tr[i] = np.mean((yt - m.predict(Xt)) ** 2)
        va[i] = np.mean((yv - m.predict(Xv)) ** 2)
    return tr.mean(), va.mean(), va.std()

# --- Experimento ET: bootstrap y max_features ---
filas = []
t0 = time.perf_counter()
for conj in ("vif10", "original"):
    sp = obtener_splits(conj)
    for boot, mf, msl in product([False, True], [0.1, 0.15, 0.2, 0.3, 0.4], [1, 2]):
        mk = lambda: ExtraTreesRegressor(
            n_estimators=500, max_features=mf, min_samples_leaf=msl,
            bootstrap=boot, random_state=RANDOM_STATE, n_jobs=-1)
        r = evalua(mk, sp)
        filas.append((conj, boot, mf, msl, *r))
    print(f"{conj} listo ({time.perf_counter()-t0:.0f}s)", flush=True)

res_et = pd.DataFrame(filas, columns=["conjunto", "bootstrap", "max_features",
                                      "min_samples_leaf", "mse_train", "mse_val", "mse_val_std"])
print("Referencia ET actual (vif10, mf=0.3, leaf=1, sin bootstrap): ~0.785-0.789")
display(res_et.sort_values("mse_val").head(10).reset_index(drop=True).round(4))

display(res_et.pivot_table(index="max_features", columns=["conjunto", "bootstrap"],
                           values="mse_val").round(4))
```

    vif10 listo (252s)
    original listo (552s)
    Referencia ET actual (vif10, mf=0.3, leaf=1, sin bootstrap): ~0.785-0.789
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>conjunto</th>
      <th>bootstrap</th>
      <th>max_features</th>
      <th>min_samples_leaf</th>
      <th>mse_train</th>
      <th>mse_val</th>
      <th>mse_val_std</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>vif10</td>
      <td>False</td>
      <td>0.1500</td>
      <td>1</td>
      <td>0.0001</td>
      <td>0.7846</td>
      <td>0.0985</td>
    </tr>
    <tr>
      <th>1</th>
      <td>vif10</td>
      <td>False</td>
      <td>0.3000</td>
      <td>1</td>
      <td>0.0001</td>
      <td>0.7847</td>
      <td>0.0993</td>
    </tr>
    <tr>
      <th>2</th>
      <td>vif10</td>
      <td>False</td>
      <td>0.2000</td>
      <td>1</td>
      <td>0.0001</td>
      <td>0.7860</td>
      <td>0.1016</td>
    </tr>
    <tr>
      <th>3</th>
      <td>vif10</td>
      <td>False</td>
      <td>0.4000</td>
      <td>1</td>
      <td>0.0001</td>
      <td>0.7870</td>
      <td>0.1073</td>
    </tr>
    <tr>
      <th>4</th>
      <td>vif10</td>
      <td>True</td>
      <td>0.3000</td>
      <td>1</td>
      <td>0.1078</td>
      <td>0.7906</td>
      <td>0.0962</td>
    </tr>
    <tr>
      <th>5</th>
      <td>vif10</td>
      <td>False</td>
      <td>0.4000</td>
      <td>2</td>
      <td>0.1678</td>
      <td>0.7915</td>
      <td>0.1015</td>
    </tr>
    <tr>
      <th>6</th>
      <td>vif10</td>
      <td>True</td>
      <td>0.4000</td>
      <td>1</td>
      <td>0.1074</td>
      <td>0.7924</td>
      <td>0.0991</td>
    </tr>
    <tr>
      <th>7</th>
      <td>vif10</td>
      <td>False</td>
      <td>0.1000</td>
      <td>1</td>
      <td>0.0001</td>
      <td>0.7941</td>
      <td>0.0954</td>
    </tr>
    <tr>
      <th>8</th>
      <td>vif10</td>
      <td>True</td>
      <td>0.2000</td>
      <td>1</td>
      <td>0.1083</td>
      <td>0.7955</td>
      <td>0.0953</td>
    </tr>
    <tr>
      <th>9</th>
      <td>original</td>
      <td>False</td>
      <td>0.3000</td>
      <td>1</td>
      <td>0.0000</td>
      <td>0.7977</td>
      <td>0.0937</td>
    </tr>
  </tbody>
</table>
</div>



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead tr th {
        text-align: left;
    }

    .dataframe thead tr:last-of-type th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr>
      <th>conjunto</th>
      <th colspan="2" halign="left">original</th>
      <th colspan="2" halign="left">vif10</th>
    </tr>
    <tr>
      <th>bootstrap</th>
      <th>False</th>
      <th>True</th>
      <th>False</th>
      <th>True</th>
    </tr>
    <tr>
      <th>max_features</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0.1000</th>
      <td>0.8585</td>
      <td>0.8880</td>
      <td>0.9318</td>
      <td>0.9457</td>
    </tr>
    <tr>
      <th>0.1500</th>
      <td>0.8142</td>
      <td>0.8437</td>
      <td>0.8340</td>
      <td>0.8611</td>
    </tr>
    <tr>
      <th>0.2000</th>
      <td>0.8101</td>
      <td>0.8395</td>
      <td>0.8055</td>
      <td>0.8326</td>
    </tr>
    <tr>
      <th>0.3000</th>
      <td>0.8030</td>
      <td>0.8247</td>
      <td>0.7936</td>
      <td>0.8173</td>
    </tr>
    <tr>
      <th>0.4000</th>
      <td>0.7995</td>
      <td>0.8230</td>
      <td>0.7893</td>
      <td>0.8091</td>
    </tr>
  </tbody>
</table>
</div>

