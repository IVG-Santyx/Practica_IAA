# 2.4 Regresión KNN (`KNeighborsRegressor`)

Evaluamos `KNeighborsRegressor` sobre `completo`, `original`, `sin_exactas` y `vif10`.

1. Estandarización antes de medir distancias.
2. Búsqueda de hiperparámetros en los cuatro conjuntos.
3. Efecto de `n_neighbors`, `weights` y la métrica.
4. Comparativa en validación cruzada y exportación (`2_4_knn.csv`).
5. Alta dimensionalidad, `MOL_000035` y residuos.
6. (Extra) KNN sobre PCA (`80%`, `90%` y `95%`).


```python
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from preprocessing import crear_pipeline

sns.set_theme(style="whitegrid")
pd.options.display.float_format = "{:.4f}".format

train_df = pd.read_csv("train.csv")
features = [c for c in train_df.columns if c not in ["molecule_id", "pIC50"]]
X = train_df[features].copy()
y = train_df["pIC50"].copy()
ids = train_df["molecule_id"].copy()

with open("resultados/subconjuntos_variables.json", encoding="utf-8") as f:
    subconjuntos = json.load(f)

CONJUNTOS = {
    "completo": features,
    "original": subconjuntos["original"],
    "sin_exactas": subconjuntos["sin_exactas"],
    "vif10": subconjuntos["vif10"],
}

def construir_pipeline(nombre, modelo=None, estandarizar=True):
    elim_dup = nombre != "completo"
    if estandarizar:
        prep = crear_pipeline(eliminar_duplicadas=elim_dup)
    else:
        prep = crear_pipeline(escalador=None, eliminar_duplicadas=elim_dup)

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
    

## 1. Estandarización antes de medir distancias

En KNN, las distancias suman diferencias sin normalizar: en la euclídea al cuadrado cada descriptor pesa de forma proporcional a su varianza ($\sigma_j^2$), así que las magnitudes grandes (`BertzCT`, `MW`, `ExactMW`) dominan la vecindad. Con `estandarizar=False`, `crear_pipeline(escalador=None)` solo omite el `StandardScaler` previo al modelo, aislando el efecto de escalar sin fuga de datos.


```python
from sklearn.neighbors import KNeighborsRegressor
from evaluation import evaluar_modelo

# 1) Comparativa de rendimiento en 'original' (29 vars) con k=7
filas_esc_knn = []
for weights in ("distance", "uniform"):
    for estandarizar in (True, False):
        etq_esc = "Sí" if estandarizar else "No"
        pipe = construir_pipeline(
            "original",
            modelo=KNeighborsRegressor(n_neighbors=7, weights=weights),
            estandarizar=estandarizar,
        )
        res = evaluar_modelo(f"KNN (k=7, {weights}) | esc={etq_esc}", pipe, X, y)
        filas_esc_knn.append({
            "weights": weights,
            "estandarizar": etq_esc,
            "mse_train": res["mse_train"],
            "mse_val": res["mse_val"],
            "mse_val_std": res["mse_val_std"],
            "rmse_val": res["rmse_val"],
            "mae_val": res["mae_val"],
            "r2_val": res["r2_val"],
        })

print("Efecto de la estandarización en KNN (k=7, métrica euclídea) sobre 'original' (29 vars):")
display(pd.DataFrame(filas_esc_knn))

# 2) Contribución media de cada descriptor a la distancia euclídea² sin escalar
X_orig_raw = construir_pipeline("original", estandarizar=False).fit_transform(X)
stds_orig = np.std(X_orig_raw, axis=0)
vars_orig = stds_orig ** 2
pct_dist2 = 100.0 * vars_orig / vars_orig.sum()

peso_dist_df = pd.DataFrame({
    "descriptor": CONJUNTOS["original"],
    "std_original": stds_orig,
    "%_dist_euclidea2_raw": pct_dist2,
    "%_dist_euclidea2_std": 100.0 / len(CONJUNTOS["original"]),
}).sort_values("%_dist_euclidea2_raw", ascending=False).reset_index(drop=True)

print(f"\nTop 5 descriptores en escala original acaparan el {peso_dist_df['%_dist_euclidea2_raw'].head(5).sum():.2f}% de la distancia euclídea²:")
display(peso_dist_df.head(5))
print("\n5 descriptores con menor aporte en escala original:")
display(peso_dist_df.tail(5))
```

    Efecto de la estandarización en KNN (k=7, métrica euclídea) sobre 'original' (29 vars):
    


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
      <th>weights</th>
      <th>estandarizar</th>
      <th>mse_train</th>
      <th>mse_val</th>
      <th>mse_val_std</th>
      <th>rmse_val</th>
      <th>mae_val</th>
      <th>r2_val</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>distance</td>
      <td>Sí</td>
      <td>0.0000</td>
      <td>0.8930</td>
      <td>0.1193</td>
      <td>0.9430</td>
      <td>0.7175</td>
      <td>0.2803</td>
    </tr>
    <tr>
      <th>1</th>
      <td>distance</td>
      <td>No</td>
      <td>0.0000</td>
      <td>1.1352</td>
      <td>0.1239</td>
      <td>1.0639</td>
      <td>0.8335</td>
      <td>0.0852</td>
    </tr>
    <tr>
      <th>2</th>
      <td>uniform</td>
      <td>Sí</td>
      <td>0.6923</td>
      <td>0.9343</td>
      <td>0.1274</td>
      <td>0.9645</td>
      <td>0.7422</td>
      <td>0.2478</td>
    </tr>
    <tr>
      <th>3</th>
      <td>uniform</td>
      <td>No</td>
      <td>0.8812</td>
      <td>1.1607</td>
      <td>0.1133</td>
      <td>1.0761</td>
      <td>0.8541</td>
      <td>0.0655</td>
    </tr>
  </tbody>
</table>
</div>


    
    Top 5 descriptores en escala original acaparan el 98.59% de la distancia euclídea²:
    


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
      <th>std_original</th>
      <th>%_dist_euclidea2_raw</th>
      <th>%_dist_euclidea2_std</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>BertzCT</td>
      <td>272.1517</td>
      <td>80.8307</td>
      <td>3.4483</td>
    </tr>
    <tr>
      <th>1</th>
      <td>MW</td>
      <td>84.1076</td>
      <td>7.7201</td>
      <td>3.4483</td>
    </tr>
    <tr>
      <th>2</th>
      <td>ExactMW</td>
      <td>84.0243</td>
      <td>7.7049</td>
      <td>3.4483</td>
    </tr>
    <tr>
      <th>3</th>
      <td>LabuteASA</td>
      <td>34.5124</td>
      <td>1.2999</td>
      <td>3.4483</td>
    </tr>
    <tr>
      <th>4</th>
      <td>ValenceElectrons</td>
      <td>30.7242</td>
      <td>1.0302</td>
      <td>3.4483</td>
    </tr>
  </tbody>
</table>
</div>


    
    5 descriptores con menor aporte en escala original:
    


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
      <th>std_original</th>
      <th>%_dist_euclidea2_raw</th>
      <th>%_dist_euclidea2_std</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>24</th>
      <td>SaturatedRings</td>
      <td>0.6157</td>
      <td>0.0004</td>
      <td>3.4483</td>
    </tr>
    <tr>
      <th>25</th>
      <td>AtomS</td>
      <td>0.5230</td>
      <td>0.0003</td>
      <td>3.4483</td>
    </tr>
    <tr>
      <th>26</th>
      <td>AtomCl</td>
      <td>0.4587</td>
      <td>0.0002</td>
      <td>3.4483</td>
    </tr>
    <tr>
      <th>27</th>
      <td>BalabanJ</td>
      <td>0.2792</td>
      <td>0.0001</td>
      <td>3.4483</td>
    </tr>
    <tr>
      <th>28</th>
      <td>FractionCSP3</td>
      <td>0.1609</td>
      <td>0.0000</td>
      <td>3.4483</td>
    </tr>
  </tbody>
</table>
</div>


## 2. Búsqueda de hiperparámetros

Probamos con `GridSearchCV` (`RepeatedKFold 5X5`) las combinaciones de:
- `n_neighbors`: 21 valores entre `1` y `150`.
- `weights`: `uniform` y `distance`.
- `metric`: `euclidean`, `manhattan`, `chebyshev` y `cosine`.


```python
from tempfile import TemporaryDirectory
from sklearn.model_selection import GridSearchCV
from evaluation import CV

K_VALUES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 18, 21, 25, 30, 40, 50, 75, 100, 150]
WEIGHTS_LIST = ["uniform", "distance"]
METRICS_LIST = ["euclidean", "manhattan", "chebyshev", "cosine"]

param_grid = {
    "modelo__n_neighbors": K_VALUES,
    "modelo__weights": WEIGHTS_LIST,
    "modelo__metric": METRICS_LIST,
}

filas_grid_knn = []

with TemporaryDirectory() as cache_dir:
    for nombre_conj in CONJUNTOS:
        pipe = Pipeline(
            construir_pipeline(nombre_conj, modelo=KNeighborsRegressor()).steps,
            memory=cache_dir,
        )
        gs = GridSearchCV(
            pipe,
            param_grid=param_grid,
            cv=CV,
            scoring="neg_mean_squared_error",
            return_train_score=True,
            n_jobs=-1,
            refit=False,
        )
        gs.fit(X, y)

        cv_df = pd.DataFrame(gs.cv_results_)
        filas_grid_knn.append(pd.DataFrame({
            "conjunto": nombre_conj,
            "n_vars": len(CONJUNTOS[nombre_conj]),
            "metric": cv_df["param_modelo__metric"].astype(str),
            "weights": cv_df["param_modelo__weights"].astype(str),
            "k": cv_df["param_modelo__n_neighbors"].astype(int),
            "mse_train": -cv_df["mean_train_score"],
            "mse_val": -cv_df["mean_test_score"],
            "mse_val_std": cv_df["std_test_score"],
        }))

grid_knn_df = pd.concat(filas_grid_knn, ignore_index=True)

# Mejor configuración global por conjunto
idx_best_conj = grid_knn_df.groupby("conjunto")["mse_val"].idxmin()
best_por_conj_df = grid_knn_df.loc[idx_best_conj].sort_values("mse_val").reset_index(drop=True)
best_por_conj_df["en_borde_k"] = best_por_conj_df["k"].isin([K_VALUES[0], K_VALUES[-1]])
best_por_conj_df["gap_mse"] = best_por_conj_df["mse_val"] - best_por_conj_df["mse_train"]

print("Mejor configuración KNN por conjunto (RepeatedKFold 5X5):")
display(best_por_conj_df)

# Mejor k para cada combinación (conjunto, metric, weights)
idx_best_mw = grid_knn_df.groupby(["conjunto", "metric", "weights"])["mse_val"].idxmin()
resumen_mw_df = grid_knn_df.loc[idx_best_mw].sort_values(["conjunto", "mse_val"]).reset_index(drop=True)
print("\nMejor MSE de validación por (conjunto, métrica, weights):")
display(resumen_mw_df)
```

    Mejor configuración KNN por conjunto (RepeatedKFold 5X5):
    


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
      <th>n_vars</th>
      <th>metric</th>
      <th>weights</th>
      <th>k</th>
      <th>mse_train</th>
      <th>mse_val</th>
      <th>mse_val_std</th>
      <th>en_borde_k</th>
      <th>gap_mse</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>vif10</td>
      <td>15</td>
      <td>cosine</td>
      <td>distance</td>
      <td>25</td>
      <td>0.0001</td>
      <td>0.8673</td>
      <td>0.1102</td>
      <td>False</td>
      <td>0.8671</td>
    </tr>
    <tr>
      <th>1</th>
      <td>original</td>
      <td>29</td>
      <td>manhattan</td>
      <td>distance</td>
      <td>8</td>
      <td>0.0000</td>
      <td>0.8841</td>
      <td>0.1291</td>
      <td>False</td>
      <td>0.8841</td>
    </tr>
    <tr>
      <th>2</th>
      <td>completo</td>
      <td>32</td>
      <td>manhattan</td>
      <td>distance</td>
      <td>9</td>
      <td>-0.0000</td>
      <td>0.8871</td>
      <td>0.1257</td>
      <td>False</td>
      <td>0.8871</td>
    </tr>
    <tr>
      <th>3</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>euclidean</td>
      <td>distance</td>
      <td>7</td>
      <td>0.0000</td>
      <td>0.8969</td>
      <td>0.1169</td>
      <td>False</td>
      <td>0.8968</td>
    </tr>
  </tbody>
</table>
</div>


    
    Mejor MSE de validación por (conjunto, métrica, weights):
    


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
      <th>n_vars</th>
      <th>metric</th>
      <th>weights</th>
      <th>k</th>
      <th>mse_train</th>
      <th>mse_val</th>
      <th>mse_val_std</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>completo</td>
      <td>32</td>
      <td>manhattan</td>
      <td>distance</td>
      <td>9</td>
      <td>-0.0000</td>
      <td>0.8871</td>
      <td>0.1257</td>
    </tr>
    <tr>
      <th>1</th>
      <td>completo</td>
      <td>32</td>
      <td>euclidean</td>
      <td>distance</td>
      <td>9</td>
      <td>0.0000</td>
      <td>0.8972</td>
      <td>0.1162</td>
    </tr>
    <tr>
      <th>2</th>
      <td>completo</td>
      <td>32</td>
      <td>cosine</td>
      <td>distance</td>
      <td>9</td>
      <td>0.0000</td>
      <td>0.9114</td>
      <td>0.1313</td>
    </tr>
    <tr>
      <th>3</th>
      <td>completo</td>
      <td>32</td>
      <td>euclidean</td>
      <td>uniform</td>
      <td>9</td>
      <td>0.7442</td>
      <td>0.9398</td>
      <td>0.1176</td>
    </tr>
    <tr>
      <th>4</th>
      <td>completo</td>
      <td>32</td>
      <td>manhattan</td>
      <td>uniform</td>
      <td>7</td>
      <td>0.6988</td>
      <td>0.9417</td>
      <td>0.1391</td>
    </tr>
    <tr>
      <th>5</th>
      <td>completo</td>
      <td>32</td>
      <td>cosine</td>
      <td>uniform</td>
      <td>6</td>
      <td>0.6855</td>
      <td>0.9827</td>
      <td>0.1494</td>
    </tr>
    <tr>
      <th>6</th>
      <td>completo</td>
      <td>32</td>
      <td>chebyshev</td>
      <td>distance</td>
      <td>15</td>
      <td>-0.0000</td>
      <td>0.9859</td>
      <td>0.1117</td>
    </tr>
    <tr>
      <th>7</th>
      <td>completo</td>
      <td>32</td>
      <td>chebyshev</td>
      <td>uniform</td>
      <td>9</td>
      <td>0.8280</td>
      <td>1.0356</td>
      <td>0.1283</td>
    </tr>
    <tr>
      <th>8</th>
      <td>original</td>
      <td>29</td>
      <td>manhattan</td>
      <td>distance</td>
      <td>8</td>
      <td>0.0000</td>
      <td>0.8841</td>
      <td>0.1291</td>
    </tr>
    <tr>
      <th>9</th>
      <td>original</td>
      <td>29</td>
      <td>euclidean</td>
      <td>distance</td>
      <td>9</td>
      <td>0.0000</td>
      <td>0.8879</td>
      <td>0.1155</td>
    </tr>
    <tr>
      <th>10</th>
      <td>original</td>
      <td>29</td>
      <td>cosine</td>
      <td>distance</td>
      <td>9</td>
      <td>0.0000</td>
      <td>0.9030</td>
      <td>0.1275</td>
    </tr>
    <tr>
      <th>11</th>
      <td>original</td>
      <td>29</td>
      <td>euclidean</td>
      <td>uniform</td>
      <td>8</td>
      <td>0.7131</td>
      <td>0.9321</td>
      <td>0.1250</td>
    </tr>
    <tr>
      <th>12</th>
      <td>original</td>
      <td>29</td>
      <td>manhattan</td>
      <td>uniform</td>
      <td>8</td>
      <td>0.7235</td>
      <td>0.9453</td>
      <td>0.1424</td>
    </tr>
    <tr>
      <th>13</th>
      <td>original</td>
      <td>29</td>
      <td>chebyshev</td>
      <td>distance</td>
      <td>21</td>
      <td>0.0000</td>
      <td>0.9700</td>
      <td>0.0893</td>
    </tr>
    <tr>
      <th>14</th>
      <td>original</td>
      <td>29</td>
      <td>cosine</td>
      <td>uniform</td>
      <td>8</td>
      <td>0.7516</td>
      <td>0.9775</td>
      <td>0.1446</td>
    </tr>
    <tr>
      <th>15</th>
      <td>original</td>
      <td>29</td>
      <td>chebyshev</td>
      <td>uniform</td>
      <td>15</td>
      <td>0.9010</td>
      <td>1.0349</td>
      <td>0.1083</td>
    </tr>
    <tr>
      <th>16</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>euclidean</td>
      <td>distance</td>
      <td>7</td>
      <td>0.0000</td>
      <td>0.8969</td>
      <td>0.1169</td>
    </tr>
    <tr>
      <th>17</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>cosine</td>
      <td>distance</td>
      <td>9</td>
      <td>0.0000</td>
      <td>0.8996</td>
      <td>0.1340</td>
    </tr>
    <tr>
      <th>18</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>manhattan</td>
      <td>distance</td>
      <td>9</td>
      <td>0.0000</td>
      <td>0.9062</td>
      <td>0.1352</td>
    </tr>
    <tr>
      <th>19</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>euclidean</td>
      <td>uniform</td>
      <td>7</td>
      <td>0.6999</td>
      <td>0.9425</td>
      <td>0.1252</td>
    </tr>
    <tr>
      <th>20</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>chebyshev</td>
      <td>distance</td>
      <td>15</td>
      <td>0.0000</td>
      <td>0.9693</td>
      <td>0.1085</td>
    </tr>
    <tr>
      <th>21</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>manhattan</td>
      <td>uniform</td>
      <td>5</td>
      <td>0.6297</td>
      <td>0.9706</td>
      <td>0.1469</td>
    </tr>
    <tr>
      <th>22</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>cosine</td>
      <td>uniform</td>
      <td>7</td>
      <td>0.7261</td>
      <td>0.9765</td>
      <td>0.1437</td>
    </tr>
    <tr>
      <th>23</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>chebyshev</td>
      <td>uniform</td>
      <td>15</td>
      <td>0.9001</td>
      <td>1.0327</td>
      <td>0.1059</td>
    </tr>
    <tr>
      <th>24</th>
      <td>vif10</td>
      <td>15</td>
      <td>cosine</td>
      <td>distance</td>
      <td>25</td>
      <td>0.0001</td>
      <td>0.8673</td>
      <td>0.1102</td>
    </tr>
    <tr>
      <th>25</th>
      <td>vif10</td>
      <td>15</td>
      <td>manhattan</td>
      <td>distance</td>
      <td>8</td>
      <td>0.0001</td>
      <td>0.8767</td>
      <td>0.1138</td>
    </tr>
    <tr>
      <th>26</th>
      <td>vif10</td>
      <td>15</td>
      <td>euclidean</td>
      <td>distance</td>
      <td>9</td>
      <td>0.0001</td>
      <td>0.8847</td>
      <td>0.1089</td>
    </tr>
    <tr>
      <th>27</th>
      <td>vif10</td>
      <td>15</td>
      <td>euclidean</td>
      <td>uniform</td>
      <td>8</td>
      <td>0.7262</td>
      <td>0.9365</td>
      <td>0.1165</td>
    </tr>
    <tr>
      <th>28</th>
      <td>vif10</td>
      <td>15</td>
      <td>cosine</td>
      <td>uniform</td>
      <td>6</td>
      <td>0.6796</td>
      <td>0.9401</td>
      <td>0.1208</td>
    </tr>
    <tr>
      <th>29</th>
      <td>vif10</td>
      <td>15</td>
      <td>manhattan</td>
      <td>uniform</td>
      <td>5</td>
      <td>0.6176</td>
      <td>0.9490</td>
      <td>0.1405</td>
    </tr>
    <tr>
      <th>30</th>
      <td>vif10</td>
      <td>15</td>
      <td>chebyshev</td>
      <td>distance</td>
      <td>15</td>
      <td>0.0001</td>
      <td>0.9714</td>
      <td>0.1192</td>
    </tr>
    <tr>
      <th>31</th>
      <td>vif10</td>
      <td>15</td>
      <td>chebyshev</td>
      <td>uniform</td>
      <td>12</td>
      <td>0.8641</td>
      <td>1.0310</td>
      <td>0.1259</td>
    </tr>
  </tbody>
</table>
</div>



```python
etq_mw = resumen_mw_df.assign(
    config=resumen_mw_df["metric"] + " | " + resumen_mw_df["weights"]
)
orden_conj = list(CONJUNTOS)
piv_val = etq_mw.pivot(index="config", columns="conjunto", values="mse_val")[orden_conj]
piv_k = etq_mw.pivot(index="config", columns="conjunto", values="k")[orden_conj]

# Ordenar filas por su MSE medio entre conjuntos
piv_val = piv_val.loc[piv_val.mean(axis=1).sort_values().index]
piv_k = piv_k.loc[piv_val.index]

annot_txt = pd.DataFrame(
    [[f"{piv_val.loc[r, c]:.3f}\n(k={piv_k.loc[r, c]})" for c in orden_conj] for r in piv_val.index],
    index=piv_val.index,
    columns=orden_conj,
)

fig, ax = plt.subplots(figsize=(9.5, 5.2))
sns.heatmap(
    piv_val, ax=ax, annot=annot_txt, fmt="", cmap="viridis_r",
    linewidths=0.6, cbar_kws={"label": "MSE medio de validación (RepeatedKFold 5X5)"},
)
ax.set_title("KNN: mejor MSE de validación (y k óptimo) por métrica, pesos y conjunto")
ax.set_xlabel("Subconjunto de variables")
ax.set_ylabel("Métrica | pesos")
ax.set_xticklabels([f"{c}\n({len(CONJUNTOS[c])} vars)" for c in orden_conj], rotation=0)
plt.tight_layout()
plt.show()
```


    
![png](2_4_knn_files/2_4_knn_6_0.png)
    


## 3. Efecto de `n_neighbors`, `weights` y la métrica

Recorremos `k` de `1` a `150` comparando `uniform` y `distance` en `original` (`manhattan`) y `vif10` (`cosine`).

- **`k` pequeño (sobreajuste):** mucha varianza y error de validación alto (`mse_train ≈ 0` con `k=1`).
- **`k` intermedio:** equilibra sesgo y varianza y minimiza el error de validación.
- **`k` grande (infraajuste):** se acerca a la media global; con `weights="distance"` ocurre más despacio al ponderar por `1/d`.


```python
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge

# Referencias reutilizables en las secciones 4 y 6
res_dummy_knn = evaluar_modelo(
    "DummyRegressor (media)",
    construir_pipeline("original", modelo=DummyRegressor(strategy="mean")),
    X, y,
)
res_ridge_ref = evaluar_modelo(
    "Ridge [vif10] (alpha=21.5)",
    construir_pipeline("vif10", modelo=Ridge(alpha=21.5443)),
    X, y,
)
mse_dummy_ref = res_dummy_knn["mse_val"]
mse_ridge_ref = res_ridge_ref["mse_val"]

# Figura 1: Compromiso sesgo-varianza (train vs. val) para uniform y distance
fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.2), sharex=True, sharey=True)
paneles = [
    ("original", "manhattan", "uniform"),
    ("vif10", "cosine", "uniform"),
    ("original", "manhattan", "distance"),
    ("vif10", "cosine", "distance"),
]

y_max_f1 = 1.55
for ax, (conj, met, w) in zip(axes.flat, paneles):
    sub = grid_knn_df[
        (grid_knn_df["conjunto"] == conj)
        & (grid_knn_df["metric"] == met)
        & (grid_knn_df["weights"] == w)
    ].sort_values("k")
    idx_min = sub["mse_val"].idxmin()
    k_opt = sub.loc[idx_min, "k"]
    mse_opt = sub.loc[idx_min, "mse_val"]
    y_max_f1 = max(y_max_f1, sub["mse_val"].max() + 0.06)

    ax.plot(sub["k"], sub["mse_train"], color="#2a9d8f", linestyle="--", marker="o",
            markersize=3.5, linewidth=1.8, label="MSE train")
    ax.plot(sub["k"], sub["mse_val"], color="#2b5c8f", marker="o",
            markersize=3.5, linewidth=2.0, label="MSE val (CV 5X5)")
    ax.axhline(mse_dummy_ref, color="black", linestyle=":", linewidth=1.0,
               label=f"Dummy ({mse_dummy_ref:.3f})")
    ax.axhline(mse_ridge_ref, color="#6c757d", linestyle="--", linewidth=1.0, alpha=0.85,
               label=f"Ridge [vif10] ({mse_ridge_ref:.3f})")
    ax.axvline(k_opt, color="#d1495b", linestyle="-.", linewidth=1.1)
    ax.scatter([k_opt], [mse_opt], color="#d1495b", s=45, zorder=5)
    ax.annotate(
        f"k*={k_opt}\n({mse_opt:.3f})",
        xy=(k_opt, mse_opt), xytext=(10, -24 if mse_opt > 0.92 else 12),
        textcoords="offset points", fontsize=8.2, color="#d1495b",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#d1495b", alpha=0.85),
    )

    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 25, 50, 100, 150])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_title(f"{conj} ({len(CONJUNTOS[conj])} vars) | {met} | weights='{w}'", fontsize=10.5)
    ax.legend(fontsize=7.6, loc="center right")

axes[0, 0].set_ylim(-0.04, y_max_f1)
axes[0, 0].set_ylabel("MSE medio (RepeatedKFold 5X5)")
axes[1, 0].set_ylabel("MSE medio (RepeatedKFold 5X5)")
axes[1, 0].set_xlabel("n_neighbors (k, escala logarítmica)")
axes[1, 1].set_xlabel("n_neighbors (k, escala logarítmica)")

fig.suptitle("KNN: curvas de entrenamiento y validación frente a n_neighbors", fontsize=12.5)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

# Figura 2: Comparación de las 4 métricas con weights='distance' (zoom de validación)
colores_met = {
    "cosine": "#d1495b",
    "manhattan": "#2b5c8f",
    "euclidean": "#2a9d8f",
    "chebyshev": "#6c757d",
}
fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.6), sharey=True)
for ax, conj in zip(axes, ("original", "vif10")):
    for met in METRICS_LIST:
        sub = grid_knn_df[
            (grid_knn_df["conjunto"] == conj)
            & (grid_knn_df["metric"] == met)
            & (grid_knn_df["weights"] == "distance")
        ].sort_values("k")
        idx_min = sub["mse_val"].idxmin()
        k_opt = sub.loc[idx_min, "k"]
        mse_opt = sub.loc[idx_min, "mse_val"]
        ax.plot(sub["k"], sub["mse_val"], color=colores_met[met], linewidth=1.9,
                marker="o", markersize=3, label=f"{met} (k*={k_opt}, {mse_opt:.3f})")
        ax.scatter([k_opt], [mse_opt], color=colores_met[met], s=42, zorder=5)

    ax.axhline(mse_ridge_ref, color="#495057", linestyle="--", linewidth=1.0,
               label=f"Ridge [vif10] ({mse_ridge_ref:.3f})")
    ax.axhline(mse_dummy_ref, color="black", linestyle=":", linewidth=1.0,
               label=f"Dummy ({mse_dummy_ref:.3f})")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 25, 50, 100, 150])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("n_neighbors (k, escala logarítmica)")
    ax.set_title(f"{conj} ({len(CONJUNTOS[conj])} vars) — weights='distance'", fontsize=10.5)
    ax.legend(fontsize=8, loc="upper right")

axes[0].set_ylim(0.84, 1.32)
axes[0].set_ylabel("MSE medio de validación (zoom [0.84, 1.32])")
fig.suptitle("KNN: efecto de la métrica de distancia sobre la curva de validación", fontsize=12.5)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.show()
```


    
![png](2_4_knn_files/2_4_knn_8_0.png)
    



    
![png](2_4_knn_files/2_4_knn_8_1.png)
    



```python
from sklearn.metrics import pairwise_distances

# 1) Regímenes de k en el mejor modelo (vif10, cosine) para uniform y distance
ks_clave = [1, 3, 5, 8, 12, 18, 25, 50, 100, 150]
tabla_k_vif = grid_knn_df[
    (grid_knn_df["conjunto"] == "vif10")
    & (grid_knn_df["metric"] == "cosine")
    & (grid_knn_df["k"].isin(ks_clave))
].sort_values(["weights", "k"])[
    ["weights", "k", "mse_train", "mse_val", "mse_val_std"]
].assign(gap_mse=lambda df: df["mse_val"] - df["mse_train"]).reset_index(drop=True)

print("Evolución de métricas por régimen de k en 'vif10' (metric='cosine'):")
display(tabla_k_vif)

# 2) Diagnóstico del mse_train > 0 en vif10 (weights='distance')
X_vif_std = construir_pipeline("vif10", estandarizar=True).fit_transform(X)
d_vif = pairwise_distances(X_vif_std, metric="euclidean")
tri_sup = np.triu(np.ones_like(d_vif, dtype=bool), k=1)
ii, jj = np.where((d_vif <= 1e-12) & tri_sup)

print(f"\nPares de moléculas prácticamente idénticas en 'vif10' (d_eucl <= 1e-12): {len(ii)}")
if len(ii) > 0:
    display(pd.DataFrame({
        "mol_1": ids.iloc[ii].to_numpy(),
        "pIC50_1": y.iloc[ii].to_numpy(),
        "mol_2": ids.iloc[jj].to_numpy(),
        "pIC50_2": y.iloc[jj].to_numpy(),
        "diff_pIC50": np.abs(y.iloc[ii].to_numpy() - y.iloc[jj].to_numpy()),
        "dist_eucl_vif10": d_vif[ii, jj],
    }))
```

    Evolución de métricas por régimen de k en 'vif10' (metric='cosine'):
    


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
      <th>weights</th>
      <th>k</th>
      <th>mse_train</th>
      <th>mse_val</th>
      <th>mse_val_std</th>
      <th>gap_mse</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>distance</td>
      <td>1</td>
      <td>0.0003</td>
      <td>1.3735</td>
      <td>0.2310</td>
      <td>1.3732</td>
    </tr>
    <tr>
      <th>1</th>
      <td>distance</td>
      <td>3</td>
      <td>0.0001</td>
      <td>0.9865</td>
      <td>0.1523</td>
      <td>0.9864</td>
    </tr>
    <tr>
      <th>2</th>
      <td>distance</td>
      <td>5</td>
      <td>0.0001</td>
      <td>0.9116</td>
      <td>0.1330</td>
      <td>0.9115</td>
    </tr>
    <tr>
      <th>3</th>
      <td>distance</td>
      <td>8</td>
      <td>0.0001</td>
      <td>0.8863</td>
      <td>0.1216</td>
      <td>0.8862</td>
    </tr>
    <tr>
      <th>4</th>
      <td>distance</td>
      <td>12</td>
      <td>0.0001</td>
      <td>0.8817</td>
      <td>0.1217</td>
      <td>0.8815</td>
    </tr>
    <tr>
      <th>5</th>
      <td>distance</td>
      <td>18</td>
      <td>0.0001</td>
      <td>0.8749</td>
      <td>0.1164</td>
      <td>0.8748</td>
    </tr>
    <tr>
      <th>6</th>
      <td>distance</td>
      <td>25</td>
      <td>0.0001</td>
      <td>0.8673</td>
      <td>0.1102</td>
      <td>0.8671</td>
    </tr>
    <tr>
      <th>7</th>
      <td>distance</td>
      <td>50</td>
      <td>0.0001</td>
      <td>0.8806</td>
      <td>0.1001</td>
      <td>0.8804</td>
    </tr>
    <tr>
      <th>8</th>
      <td>distance</td>
      <td>100</td>
      <td>0.0001</td>
      <td>0.9215</td>
      <td>0.0874</td>
      <td>0.9214</td>
    </tr>
    <tr>
      <th>9</th>
      <td>distance</td>
      <td>150</td>
      <td>0.0001</td>
      <td>0.9509</td>
      <td>0.0842</td>
      <td>0.9508</td>
    </tr>
    <tr>
      <th>10</th>
      <td>uniform</td>
      <td>1</td>
      <td>0.0003</td>
      <td>1.3735</td>
      <td>0.2310</td>
      <td>1.3732</td>
    </tr>
    <tr>
      <th>11</th>
      <td>uniform</td>
      <td>3</td>
      <td>0.4834</td>
      <td>1.0130</td>
      <td>0.1539</td>
      <td>0.5296</td>
    </tr>
    <tr>
      <th>12</th>
      <td>uniform</td>
      <td>5</td>
      <td>0.6359</td>
      <td>0.9547</td>
      <td>0.1305</td>
      <td>0.3188</td>
    </tr>
    <tr>
      <th>13</th>
      <td>uniform</td>
      <td>8</td>
      <td>0.7340</td>
      <td>0.9500</td>
      <td>0.1216</td>
      <td>0.2160</td>
    </tr>
    <tr>
      <th>14</th>
      <td>uniform</td>
      <td>12</td>
      <td>0.8178</td>
      <td>0.9734</td>
      <td>0.1246</td>
      <td>0.1556</td>
    </tr>
    <tr>
      <th>15</th>
      <td>uniform</td>
      <td>18</td>
      <td>0.8919</td>
      <td>1.0077</td>
      <td>0.1164</td>
      <td>0.1158</td>
    </tr>
    <tr>
      <th>16</th>
      <td>uniform</td>
      <td>25</td>
      <td>0.9455</td>
      <td>1.0348</td>
      <td>0.1105</td>
      <td>0.0893</td>
    </tr>
    <tr>
      <th>17</th>
      <td>uniform</td>
      <td>50</td>
      <td>1.0718</td>
      <td>1.1216</td>
      <td>0.0941</td>
      <td>0.0498</td>
    </tr>
    <tr>
      <th>18</th>
      <td>uniform</td>
      <td>100</td>
      <td>1.1645</td>
      <td>1.1907</td>
      <td>0.0822</td>
      <td>0.0262</td>
    </tr>
    <tr>
      <th>19</th>
      <td>uniform</td>
      <td>150</td>
      <td>1.2151</td>
      <td>1.2361</td>
      <td>0.0839</td>
      <td>0.0210</td>
    </tr>
  </tbody>
</table>
</div>


    
    Pares de moléculas prácticamente idénticas en 'vif10' (d_eucl <= 1e-12): 5
    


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
      <th>mol_1</th>
      <th>pIC50_1</th>
      <th>mol_2</th>
      <th>pIC50_2</th>
      <th>diff_pIC50</th>
      <th>dist_eucl_vif10</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>MOL_000043</td>
      <td>4.6778</td>
      <td>MOL_000064</td>
      <td>4.3458</td>
      <td>0.3320</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>1</th>
      <td>MOL_000359</td>
      <td>5.7747</td>
      <td>MOL_000193</td>
      <td>5.8601</td>
      <td>0.0854</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>2</th>
      <td>MOL_000328</td>
      <td>6.4425</td>
      <td>MOL_000467</td>
      <td>6.3063</td>
      <td>0.1362</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>3</th>
      <td>MOL_000348</td>
      <td>4.4089</td>
      <td>MOL_000267</td>
      <td>4.3468</td>
      <td>0.0621</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>4</th>
      <td>MOL_000097</td>
      <td>7.3188</td>
      <td>MOL_000146</td>
      <td>7.3188</td>
      <td>0.0000</td>
      <td>0.0000</td>
    </tr>
  </tbody>
</table>
</div>


## 4. Comparativa en validación cruzada y exportación (`2_4_knn.csv`)

Comparamos la mejor configuración `distance` y la mejor `uniform` de cada conjunto frente a `DummyRegressor` y `Ridge [vif10]` en `RepeatedKFold 5X5`. A `resultados/2_4_knn.csv` solo se exportan los 8 modelos KNN (sin referencias, y con posible optimismo leve por reutilizar la misma CV).


```python
from evaluation import guardar_resultados, tabla_iteraciones

resultados_knn = []
mejores_knn_w = {}
res_knn_map = {}
mse_plot_knn = {c: {} for c in CONJUNTOS}

for nombre_conj in CONJUNTOS:
    for w in ("distance", "uniform"):
        sub_cw = grid_knn_df[
            (grid_knn_df["conjunto"] == nombre_conj)
            & (grid_knn_df["weights"] == w)
        ]
        fila_best = sub_cw.loc[sub_cw["mse_val"].idxmin()]
        met = fila_best["metric"]
        k_opt = int(fila_best["k"])
        mejores_knn_w[(nombre_conj, w)] = {"metric": met, "k": k_opt, "weights": w}

        etq = f"KNN [{nombre_conj}] ({met}, {w}, k={k_opt})"
        pipe = construir_pipeline(
            nombre_conj,
            modelo=KNeighborsRegressor(n_neighbors=k_opt, weights=w, metric=met),
        )
        res = evaluar_modelo(etq, pipe, X, y)
        resultados_knn.append(res)
        res_knn_map[(nombre_conj, w)] = res
        mse_plot_knn[nombre_conj][w] = res["mse_val"]

ruta_knn = guardar_resultados(resultados_knn, "2_4_knn.csv")
print(f"Resultados KNN guardados en: {ruta_knn}\n")

comp_knn_df = tabla_iteraciones(
    [res_dummy_knn, res_ridge_ref] + resultados_knn,
    referencia="DummyRegressor (media)",
)
comp_knn_df["gap_mse"] = comp_knn_df["mse_val"] - comp_knn_df["mse_train"]
comp_knn_df["delta_vs_ridge"] = comp_knn_df["mse_val"] - res_ridge_ref["mse_val"]

print("Comparativa global (RepeatedKFold 5X5) — KNN vs. Ridge [vif10] y DummyRegressor:")
display(comp_knn_df)
```

    Resultados KNN guardados en: resultados\2_4_knn.csv
    
    Comparativa global (RepeatedKFold 5X5) — KNN vs. Ridge [vif10] y DummyRegressor:
    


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
      <th>delta_vs_ridge</th>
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
      <td>-0.2123</td>
    </tr>
    <tr>
      <th>1</th>
      <td>KNN [original] (manhattan, distance, k=8)</td>
      <td>0.0000</td>
      <td>0.8841</td>
      <td>0.1291</td>
      <td>0.8572</td>
      <td>0.1504</td>
      <td>0.0015</td>
      <td>0.9378</td>
      <td>0.0001</td>
      <td>0.7202</td>
      <td>1.0000</td>
      <td>0.2882</td>
      <td>-0.3846</td>
      <td>0.8841</td>
      <td>-0.1955</td>
    </tr>
    <tr>
      <th>2</th>
      <td>KNN [completo] (manhattan, distance, k=9)</td>
      <td>0.0000</td>
      <td>0.8871</td>
      <td>0.1257</td>
      <td>0.8672</td>
      <td>0.1714</td>
      <td>0.0000</td>
      <td>0.9396</td>
      <td>0.0000</td>
      <td>0.7302</td>
      <td>1.0000</td>
      <td>0.2856</td>
      <td>-0.3815</td>
      <td>0.8871</td>
      <td>-0.1924</td>
    </tr>
    <tr>
      <th>3</th>
      <td>KNN [sin_exactas] (euclidean, distance, k=7)</td>
      <td>0.0000</td>
      <td>0.8969</td>
      <td>0.1169</td>
      <td>0.8479</td>
      <td>0.1664</td>
      <td>0.0026</td>
      <td>0.9451</td>
      <td>0.0002</td>
      <td>0.7193</td>
      <td>1.0000</td>
      <td>0.2768</td>
      <td>-0.3718</td>
      <td>0.8968</td>
      <td>-0.1827</td>
    </tr>
    <tr>
      <th>4</th>
      <td>KNN [original] (euclidean, uniform, k=8)</td>
      <td>0.7131</td>
      <td>0.9321</td>
      <td>0.1250</td>
      <td>0.8952</td>
      <td>0.1619</td>
      <td>0.8443</td>
      <td>0.9634</td>
      <td>0.6461</td>
      <td>0.7364</td>
      <td>0.4332</td>
      <td>0.2495</td>
      <td>-0.3365</td>
      <td>0.2190</td>
      <td>-0.1474</td>
    </tr>
    <tr>
      <th>5</th>
      <td>KNN [vif10] (euclidean, uniform, k=8)</td>
      <td>0.7262</td>
      <td>0.9365</td>
      <td>0.1165</td>
      <td>0.9055</td>
      <td>0.1346</td>
      <td>0.8520</td>
      <td>0.9660</td>
      <td>0.6642</td>
      <td>0.7529</td>
      <td>0.4227</td>
      <td>0.2449</td>
      <td>-0.3321</td>
      <td>0.2103</td>
      <td>-0.1430</td>
    </tr>
    <tr>
      <th>6</th>
      <td>KNN [completo] (euclidean, uniform, k=9)</td>
      <td>0.7442</td>
      <td>0.9398</td>
      <td>0.1176</td>
      <td>0.9191</td>
      <td>0.1740</td>
      <td>0.8625</td>
      <td>0.9676</td>
      <td>0.6649</td>
      <td>0.7496</td>
      <td>0.4085</td>
      <td>0.2432</td>
      <td>-0.3289</td>
      <td>0.1956</td>
      <td>-0.1398</td>
    </tr>
    <tr>
      <th>7</th>
      <td>KNN [sin_exactas] (euclidean, uniform, k=7)</td>
      <td>0.6999</td>
      <td>0.9425</td>
      <td>0.1252</td>
      <td>0.9105</td>
      <td>0.1617</td>
      <td>0.8364</td>
      <td>0.9687</td>
      <td>0.6419</td>
      <td>0.7447</td>
      <td>0.4436</td>
      <td>0.2408</td>
      <td>-0.3261</td>
      <td>0.2425</td>
      <td>-0.1370</td>
    </tr>
    <tr>
      <th>8</th>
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
      <td>0.0000</td>
    </tr>
    <tr>
      <th>9</th>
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
      <td>0.1891</td>
    </tr>
  </tbody>
</table>
</div>



```python
ABREV_MET = {"cosine": "cos", "manhattan": "man", "euclidean": "euc", "chebyshev": "che"}

df_plot_knn = pd.DataFrame(mse_plot_knn).T
df_plot_knn.index = [f"{c}\n({len(CONJUNTOS[c])} vars)" for c in CONJUNTOS]

fig, ax = plt.subplots(figsize=(9.6, 4.8))
df_plot_knn.plot(kind="bar", ax=ax, color=["#2b5c8f", "#e07a5f"], width=0.68)

ax.axhline(mse_ridge_ref, color="#495057", linestyle="--", linewidth=1.1, label=f"Ridge [vif10] ({mse_ridge_ref:.3f})")
ax.axhline(mse_dummy_ref, color="black", linestyle=":", linewidth=1.1, label=f"Dummy ({mse_dummy_ref:.3f})")

ax.set_ylim(0.80, 1.33)
ax.set_xticklabels(df_plot_knn.index, rotation=0)
ax.set_xlabel("Subconjunto de variables")
ax.set_ylabel("MSE medio (RepeatedKFold 5X5)")
ax.set_title("KNN: mejor configuración 'distance' vs. 'uniform' por conjunto")
ax.legend(fontsize=8.3, loc="upper right", ncol=2)

for cont, w_name in zip(ax.containers, ("distance", "uniform")):
    for bar, conj in zip(cont, CONJUNTOS):
        h = bar.get_height()
        info = mejores_knn_w[(conj, w_name)]
        ax.text(
            bar.get_x() + bar.get_width() / 2, h + 0.008,
            f"{h:.3f}\n({ABREV_MET[info['metric']]}, k={info['k']})",
            ha="center", va="bottom", fontsize=7.6,
        )

plt.tight_layout()
plt.show()
```


    
![png](2_4_knn_files/2_4_knn_12_0.png)
    


## 5. Alta dimensionalidad y análisis de residuos

Al crecer el número de variables, la muestra (`390` filas frente a `15`–`32` columnas) se vuelve más dispersa y los descriptores redundantes pesan igual que los informativos. Aquí, al pasar a `vif10` bajan `cv_dist` y `contraste_rel_med` porque se eliminan redundancias y extremos, mientras que mejora la separación local (`ratio_d25_d1_med`).

Evaluamos esa geometría por subconjunto y revisamos el rango de predicciones, los residuos y posible heteroscedasticidad en `KF_RESIDUOS`.


```python
def metricas_concentracion(X_std, metric):
    n = X_std.shape[0]
    d = np.maximum(pairwise_distances(X_std, metric=metric), 0.0)
    d_pares = d[np.triu_indices(n, k=1)]

    d_sin_diag = d.copy()
    np.fill_diagonal(d_sin_diag, np.inf)
    d_ord = np.sort(d_sin_diag, axis=1)
    d_k1, d_k25 = d_ord[:, 0], d_ord[:, 24]

    # Mínima distancia estrictamente positiva por fila para evitar división por 0
    d_min_pos = np.min(np.where(d_sin_diag > 1e-12, d_sin_diag, np.inf), axis=1)
    d_max = np.max(d, axis=1)
    mask_k1_pos = d_k1 > 1e-12

    return {
        "n_pares_cero": np.sum(d_pares <= 1e-12),
        "d_min_pos_med": np.median(d_min_pos),
        "d_mediana": np.median(d_pares),
        "d_max_med": np.median(d_max),
        "cv_dist": np.std(d_pares) / np.mean(d_pares),
        "contraste_rel_med": np.median((d_max - d_min_pos) / d_min_pos),
        "ratio_d25_d1_med": np.median(d_k25[mask_k1_pos] / d_k1[mask_k1_pos]),
    }, d_pares

filas_dim = []
dist_norm_plot = {"euclidean": {}, "cosine": {}}

for nombre_conj in CONJUNTOS:
    X_std = construir_pipeline(nombre_conj, estandarizar=True).fit_transform(X)
    for met in ("euclidean", "cosine"):
        info_d, d_pares = metricas_concentracion(X_std, met)
        filas_dim.append({
            "conjunto": nombre_conj,
            "n_vars": X_std.shape[1],
            "metric": met,
            **info_d,
        })
        dist_norm_plot[met][f"{nombre_conj} ({X_std.shape[1]})"] = d_pares / np.median(d_pares)

dim_df = pd.DataFrame(filas_dim).sort_values(["metric", "n_vars"], ascending=[True, False]).reset_index(drop=True)
print("Distribución y contraste de distancias por subconjunto:")
display(dim_df)

# Distribución de distancias normalizadas por su mediana
fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.4))
colores_d = ["#8d99ae", "#2b5c8f", "#e9a03b", "#2a9d8f"]

for ax, met in zip(axes, ("euclidean", "cosine")):
    for (etq, vals), col in zip(dist_norm_plot[met].items(), colores_d):
        sns.kdeplot(vals, ax=ax, color=col, linewidth=1.9, label=etq, clip=(0, 3.0))
    ax.axvline(1.0, color="black", linestyle=":", linewidth=0.9, label="Mediana (=1)")
    ax.set_xlabel("Distancia entre pares / mediana del conjunto")
    ax.set_ylabel("Densidad")
    ax.set_title(f"Concentración de distancias — métrica '{met}'")
    ax.legend(fontsize=8.2)

plt.tight_layout(w_pad=2.4)
plt.show()
```

    Distribución y contraste de distancias por subconjunto:
    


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
      <th>n_vars</th>
      <th>metric</th>
      <th>n_pares_cero</th>
      <th>d_min_pos_med</th>
      <th>d_mediana</th>
      <th>d_max_med</th>
      <th>cv_dist</th>
      <th>contraste_rel_med</th>
      <th>ratio_d25_d1_med</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>completo</td>
      <td>32</td>
      <td>cosine</td>
      <td>0</td>
      <td>0.0631</td>
      <td>1.0147</td>
      <td>1.7873</td>
      <td>0.4082</td>
      <td>27.5855</td>
      <td>5.2187</td>
    </tr>
    <tr>
      <th>1</th>
      <td>original</td>
      <td>29</td>
      <td>cosine</td>
      <td>3</td>
      <td>0.0630</td>
      <td>1.0157</td>
      <td>1.7831</td>
      <td>0.4059</td>
      <td>27.2476</td>
      <td>5.6143</td>
    </tr>
    <tr>
      <th>2</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>cosine</td>
      <td>3</td>
      <td>0.0652</td>
      <td>1.0163</td>
      <td>1.7685</td>
      <td>0.3866</td>
      <td>26.2023</td>
      <td>5.6488</td>
    </tr>
    <tr>
      <th>3</th>
      <td>vif10</td>
      <td>15</td>
      <td>cosine</td>
      <td>5</td>
      <td>0.0629</td>
      <td>1.0214</td>
      <td>1.7248</td>
      <td>0.3538</td>
      <td>26.4462</td>
      <td>6.3831</td>
    </tr>
    <tr>
      <th>4</th>
      <td>completo</td>
      <td>32</td>
      <td>euclidean</td>
      <td>0</td>
      <td>1.8967</td>
      <td>7.2078</td>
      <td>23.5031</td>
      <td>0.3518</td>
      <td>10.9181</td>
      <td>2.2875</td>
    </tr>
    <tr>
      <th>5</th>
      <td>original</td>
      <td>29</td>
      <td>euclidean</td>
      <td>2</td>
      <td>1.7695</td>
      <td>6.9067</td>
      <td>22.2504</td>
      <td>0.3442</td>
      <td>11.1488</td>
      <td>2.3229</td>
    </tr>
    <tr>
      <th>6</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>euclidean</td>
      <td>2</td>
      <td>1.6463</td>
      <td>6.5059</td>
      <td>19.9663</td>
      <td>0.3262</td>
      <td>10.5654</td>
      <td>2.3331</td>
    </tr>
    <tr>
      <th>7</th>
      <td>vif10</td>
      <td>15</td>
      <td>euclidean</td>
      <td>5</td>
      <td>1.2690</td>
      <td>5.2005</td>
      <td>11.8770</td>
      <td>0.2874</td>
      <td>8.1703</td>
      <td>2.4153</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](2_4_knn_files/2_4_knn_14_2.png)
    



```python
from scipy.stats import spearmanr
from sklearn.model_selection import cross_val_predict

from evaluation import KF_RESIDUOS, graficar_residuos

p_best = mejores_knn_w[("vif10", "distance")]
etq_best = f"KNN [vif10] ({p_best['metric']}, distance, k={p_best['k']})"

casos_knn_oof = [
    ("Ridge [vif10] (alpha=21.5)", "vif10", Ridge(alpha=21.5443)),
]
for conj, w in [
    ("vif10", "distance"),
    ("original", "distance"),
    ("completo", "distance"),
    ("vif10", "uniform"),
]:
    p = mejores_knn_w[(conj, w)]
    etq = f"KNN [{conj}] ({p['metric']}, {w}, k={p['k']})"
    mod = KNeighborsRegressor(n_neighbors=p["k"], weights=w, metric=p["metric"])
    casos_knn_oof.append((etq, conj, mod))

filas_oof = []
pred_b, res_b = None, None

for etq, conj, mod in casos_knn_oof:
    pipe = construir_pipeline(conj, modelo=mod)
    pred = cross_val_predict(pipe, X, y, cv=KF_RESIDUOS, n_jobs=-1)
    residuos = y.to_numpy() - pred
    if etq == etq_best:
        pred_b, res_b = pred, residuos

    filas_oof.append({
        "modelo": etq,
        "rango_pred": f"[{pred.min():.2f}, {pred.max():.2f}]",
        "max_abs_residuo": np.max(np.abs(residuos)),
    })

print("Resumen de predicciones y extremos (KF_RESIDUOS):")
display(pd.DataFrame(filas_oof))

# Comprobación cuantitativa de heteroscedasticidad en el mejor KNN
rho_pred, pval_pred = spearmanr(pred_b, np.abs(res_b))
rho_real, pval_real = spearmanr(y.to_numpy(), np.abs(res_b))
print(f"\nCorrelación de Spearman en {etq_best}:")
print(f"  |residuo| vs. pIC50 predicho: rho = {rho_pred:+.4f} (p = {pval_pred:.4f})")
print(f"  |residuo| vs. pIC50 real:     rho = {rho_real:+.4f} (p = {pval_real:.4f})")

df_res_b = pd.DataFrame({"pred": pred_b, "residuo": res_b, "abs_res": np.abs(res_b)})
df_res_b["cuartil_pred"] = pd.qcut(df_res_b["pred"], 4)
print("\nDispersión de residuos por cuartil de predicción:")
display(
    df_res_b.groupby("cuartil_pred", observed=True).agg(
        n=("residuo", "size"),
        media_res=("residuo", "mean"),
        std_res=("residuo", "std"),
        mae=("abs_res", "mean"),
        rmse=("residuo", lambda s: np.sqrt(np.mean(s ** 2))),
    )
)

# Gráficos de residuos (KF_RESIDUOS)
for conj, w in [("vif10", "distance"), ("original", "distance"), ("vif10", "uniform")]:
    p = mejores_knn_w[(conj, w)]
    pipe = construir_pipeline(
        conj,
        modelo=KNeighborsRegressor(n_neighbors=p["k"], weights=w, metric=p["metric"]),
    )
    graficar_residuos(pipe, f"KNN [{conj}] ({p['metric']}, {w}, k={p['k']})", X, y)
```

    Resumen de predicciones y extremos (KF_RESIDUOS):
    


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
      <th>rango_pred</th>
      <th>max_abs_residuo</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Ridge [vif10] (alpha=21.5)</td>
      <td>[4.83, 7.80]</td>
      <td>3.6660</td>
    </tr>
    <tr>
      <th>1</th>
      <td>KNN [vif10] (cosine, distance, k=25)</td>
      <td>[4.35, 8.40]</td>
      <td>3.2472</td>
    </tr>
    <tr>
      <th>2</th>
      <td>KNN [original] (manhattan, distance, k=8)</td>
      <td>[4.35, 8.38]</td>
      <td>3.6477</td>
    </tr>
    <tr>
      <th>3</th>
      <td>KNN [completo] (manhattan, distance, k=9)</td>
      <td>[4.47, 8.32]</td>
      <td>3.5974</td>
    </tr>
    <tr>
      <th>4</th>
      <td>KNN [vif10] (euclidean, uniform, k=8)</td>
      <td>[4.71, 7.74]</td>
      <td>3.8045</td>
    </tr>
  </tbody>
</table>
</div>


    
    Correlación de Spearman en KNN [vif10] (cosine, distance, k=25):
      |residuo| vs. pIC50 predicho: rho = +0.0868 (p = 0.0870)
      |residuo| vs. pIC50 real:     rho = +0.1536 (p = 0.0023)
    
    Dispersión de residuos por cuartil de predicción:
    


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
      <th>n</th>
      <th>media_res</th>
      <th>std_res</th>
      <th>mae</th>
      <th>rmse</th>
    </tr>
    <tr>
      <th>cuartil_pred</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>(4.346, 5.994]</th>
      <td>98</td>
      <td>0.1359</td>
      <td>0.8917</td>
      <td>0.6715</td>
      <td>0.8975</td>
    </tr>
    <tr>
      <th>(5.994, 6.399]</th>
      <td>97</td>
      <td>0.1068</td>
      <td>0.9214</td>
      <td>0.7018</td>
      <td>0.9229</td>
    </tr>
    <tr>
      <th>(6.399, 6.754]</th>
      <td>97</td>
      <td>-0.0026</td>
      <td>0.9538</td>
      <td>0.7377</td>
      <td>0.9489</td>
    </tr>
    <tr>
      <th>(6.754, 8.395]</th>
      <td>98</td>
      <td>0.0784</td>
      <td>1.0148</td>
      <td>0.7980</td>
      <td>1.0126</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](2_4_knn_files/2_4_knn_15_4.png)
    



    
![png](2_4_knn_files/2_4_knn_15_5.png)
    



    
![png](2_4_knn_files/2_4_knn_15_6.png)
    


## 6. (Extra) KNN sobre PCA (`80%`, `90%` y `95%`)

Evaluamos `KNeighborsRegressor` sobre las proyecciones PCA de `original` al `80%`, `90%` y `95%` de varianza explicada para comprobar si reducir dimensión mejora las vecindades frente a `original` y `vif10`. Exportamos los 6 ganadores (`distance` y `uniform` por umbral) a `resultados/2_4_pca.csv`.


```python
from sklearn.decomposition import PCA

umbrales_pca = (0.80, 0.90, 0.95)
filas_grid_pca = []
info_comp_pca = []

with TemporaryDirectory() as cache_dir:
    for u in umbrales_pca:
        pct = int(u * 100)
        etq_u = f"PCA {pct}%"

        pipe = Pipeline(
            crear_pipeline(pca=PCA(n_components=u), modelo=KNeighborsRegressor()).steps,
            memory=cache_dir,
        )
        gs = GridSearchCV(
            pipe,
            param_grid=param_grid,
            cv=CV,
            scoring="neg_mean_squared_error",
            return_train_score=True,
            n_jobs=-1,
            refit=False,
        )
        gs.fit(X, y)

        cv_df = pd.DataFrame(gs.cv_results_)
        filas_grid_pca.append(pd.DataFrame({
            "umbral": etq_u,
            "metric": cv_df["param_modelo__metric"].astype(str),
            "weights": cv_df["param_modelo__weights"].astype(str),
            "k": cv_df["param_modelo__n_neighbors"].astype(int),
            "mse_train": -cv_df["mean_train_score"],
            "mse_val": -cv_df["mean_test_score"],
            "mse_val_std": cv_df["std_test_score"],
        }))

        k_train = crear_pipeline(pca=PCA(n_components=u)).fit(X).named_steps["pca"].n_components_
        info_comp_pca.append({"umbral": etq_u, "k_comp_train": k_train})

grid_pca_knn_df = pd.concat(filas_grid_pca, ignore_index=True)

# Evaluar y exportar los 6 ganadores (distance y uniform X 3 umbrales)
resultados_pca_knn = []
mejores_pca_knn = {}

for u in umbrales_pca:
    pct = int(u * 100)
    etq_u = f"PCA {pct}%"
    for w in ("distance", "uniform"):
        sub_uw = grid_pca_knn_df[
            (grid_pca_knn_df["umbral"] == etq_u) & (grid_pca_knn_df["weights"] == w)
        ]
        fila_b = sub_uw.loc[sub_uw["mse_val"].idxmin()]
        met = fila_b["metric"]
        k_opt = int(fila_b["k"])

        etq = f"KNN [{etq_u}] ({met}, {w}, k={k_opt})"
        pipe_u = crear_pipeline(
            pca=PCA(n_components=u),
            modelo=KNeighborsRegressor(n_neighbors=k_opt, weights=w, metric=met),
        )
        res_u = evaluar_modelo(etq, pipe_u, X, y)
        resultados_pca_knn.append(res_u)
        mejores_pca_knn[(etq_u, w)] = {"metric": met, "k": k_opt, "mse_val": res_u["mse_val"]}

ruta_pca_knn = guardar_resultados(resultados_pca_knn, "2_4_pca.csv")
print(f"Resultados KNN+PCA guardados en: {ruta_pca_knn}\n")

# Referencias (no se exportan a 2_4_pca.csv)
res_ridge_pca95 = evaluar_modelo(
    "Ridge [PCA 95%] (alpha=100)",
    crear_pipeline(pca=PCA(n_components=0.95), modelo=Ridge(alpha=100.0)),
    X, y,
)
refs_pca_knn = [
    res_dummy_knn,
    res_ridge_ref,
    res_ridge_pca95,
    res_knn_map[("vif10", "distance")],
    res_knn_map[("original", "distance")],
]

print("Componentes retenidos por umbral PCA (train completo):")
display(pd.DataFrame(info_comp_pca))

comp_pca_knn_df = tabla_iteraciones(
    refs_pca_knn + resultados_pca_knn, referencia="DummyRegressor (media)"
)
comp_pca_knn_df["gap_mse"] = comp_pca_knn_df["mse_val"] - comp_pca_knn_df["mse_train"]
print("\nComparativa KNN+PCA (80%, 90%, 95%) vs. referencias sin PCA:")
display(comp_pca_knn_df)

# Mejor k por cada (umbral, métrica, weights)
idx_pca_mw = grid_pca_knn_df.groupby(["umbral", "metric", "weights"])["mse_val"].idxmin()
resumen_pca_mw_df = grid_pca_knn_df.loc[idx_pca_mw].sort_values(["umbral", "mse_val"]).reset_index(drop=True)
print("\nMejor MSE de validación por (umbral PCA, métrica, weights):")
display(resumen_pca_mw_df[["umbral", "metric", "weights", "k", "mse_train", "mse_val", "mse_val_std"]])
```

    Resultados KNN+PCA guardados en: resultados\2_4_pca.csv
    
    Componentes retenidos por umbral PCA (train completo):
    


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
      <th>umbral</th>
      <th>k_comp_train</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>PCA 80%</td>
      <td>5</td>
    </tr>
    <tr>
      <th>1</th>
      <td>PCA 90%</td>
      <td>8</td>
    </tr>
    <tr>
      <th>2</th>
      <td>PCA 95%</td>
      <td>10</td>
    </tr>
  </tbody>
</table>
</div>


    
    Comparativa KNN+PCA (80%, 90%, 95%) vs. referencias sin PCA:
    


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
      <th>1</th>
      <td>KNN [original] (manhattan, distance, k=8)</td>
      <td>0.0000</td>
      <td>0.8841</td>
      <td>0.1291</td>
      <td>0.8572</td>
      <td>0.1504</td>
      <td>0.0015</td>
      <td>0.9378</td>
      <td>0.0001</td>
      <td>0.7202</td>
      <td>1.0000</td>
      <td>0.2882</td>
      <td>-0.3846</td>
      <td>0.8841</td>
    </tr>
    <tr>
      <th>2</th>
      <td>KNN [PCA 95%] (euclidean, distance, k=12)</td>
      <td>0.0000</td>
      <td>0.9213</td>
      <td>0.1287</td>
      <td>0.8800</td>
      <td>0.1809</td>
      <td>0.0015</td>
      <td>0.9576</td>
      <td>0.0001</td>
      <td>0.7384</td>
      <td>1.0000</td>
      <td>0.2572</td>
      <td>-0.3474</td>
      <td>0.9213</td>
    </tr>
    <tr>
      <th>3</th>
      <td>KNN [PCA 90%] (cosine, distance, k=15)</td>
      <td>0.0001</td>
      <td>0.9685</td>
      <td>0.1192</td>
      <td>0.9246</td>
      <td>0.1896</td>
      <td>0.0053</td>
      <td>0.9823</td>
      <td>0.0004</td>
      <td>0.7563</td>
      <td>0.9999</td>
      <td>0.2186</td>
      <td>-0.3002</td>
      <td>0.9684</td>
    </tr>
    <tr>
      <th>4</th>
      <td>KNN [PCA 80%] (chebyshev, distance, k=12)</td>
      <td>0.0000</td>
      <td>0.9709</td>
      <td>0.1010</td>
      <td>0.9728</td>
      <td>0.1489</td>
      <td>0.0015</td>
      <td>0.9840</td>
      <td>0.0001</td>
      <td>0.7718</td>
      <td>1.0000</td>
      <td>0.2172</td>
      <td>-0.2977</td>
      <td>0.9709</td>
    </tr>
    <tr>
      <th>5</th>
      <td>KNN [PCA 95%] (euclidean, uniform, k=12)</td>
      <td>0.8208</td>
      <td>0.9777</td>
      <td>0.1319</td>
      <td>0.9405</td>
      <td>0.1762</td>
      <td>0.9058</td>
      <td>0.9866</td>
      <td>0.7025</td>
      <td>0.7701</td>
      <td>0.3476</td>
      <td>0.2125</td>
      <td>-0.2910</td>
      <td>0.1568</td>
    </tr>
    <tr>
      <th>6</th>
      <td>KNN [PCA 90%] (euclidean, uniform, k=12)</td>
      <td>0.8681</td>
      <td>1.0300</td>
      <td>0.1298</td>
      <td>1.0033</td>
      <td>0.1785</td>
      <td>0.9315</td>
      <td>1.0130</td>
      <td>0.7273</td>
      <td>0.7922</td>
      <td>0.3100</td>
      <td>0.1705</td>
      <td>-0.2386</td>
      <td>0.1619</td>
    </tr>
    <tr>
      <th>7</th>
      <td>KNN [PCA 80%] (chebyshev, uniform, k=8)</td>
      <td>0.8068</td>
      <td>1.0461</td>
      <td>0.1142</td>
      <td>1.0310</td>
      <td>0.1619</td>
      <td>0.8981</td>
      <td>1.0213</td>
      <td>0.7054</td>
      <td>0.8053</td>
      <td>0.3587</td>
      <td>0.1566</td>
      <td>-0.2226</td>
      <td>0.2393</td>
    </tr>
    <tr>
      <th>8</th>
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
      <th>9</th>
      <td>Ridge [PCA 95%] (alpha=100)</td>
      <td>1.0731</td>
      <td>1.1441</td>
      <td>0.0935</td>
      <td>1.1414</td>
      <td>0.1267</td>
      <td>1.0358</td>
      <td>1.0687</td>
      <td>0.8391</td>
      <td>0.8675</td>
      <td>0.1470</td>
      <td>0.0780</td>
      <td>-0.1246</td>
      <td>0.0709</td>
    </tr>
    <tr>
      <th>10</th>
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


    
    Mejor MSE de validación por (umbral PCA, métrica, weights):
    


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
      <th>umbral</th>
      <th>metric</th>
      <th>weights</th>
      <th>k</th>
      <th>mse_train</th>
      <th>mse_val</th>
      <th>mse_val_std</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>PCA 80%</td>
      <td>chebyshev</td>
      <td>distance</td>
      <td>12</td>
      <td>0.0000</td>
      <td>0.9709</td>
      <td>0.1010</td>
    </tr>
    <tr>
      <th>1</th>
      <td>PCA 80%</td>
      <td>euclidean</td>
      <td>distance</td>
      <td>15</td>
      <td>0.0000</td>
      <td>0.9721</td>
      <td>0.1153</td>
    </tr>
    <tr>
      <th>2</th>
      <td>PCA 80%</td>
      <td>manhattan</td>
      <td>distance</td>
      <td>10</td>
      <td>0.0000</td>
      <td>0.9800</td>
      <td>0.1231</td>
    </tr>
    <tr>
      <th>3</th>
      <td>PCA 80%</td>
      <td>cosine</td>
      <td>distance</td>
      <td>75</td>
      <td>0.0001</td>
      <td>0.9812</td>
      <td>0.0952</td>
    </tr>
    <tr>
      <th>4</th>
      <td>PCA 80%</td>
      <td>chebyshev</td>
      <td>uniform</td>
      <td>8</td>
      <td>0.8068</td>
      <td>1.0461</td>
      <td>0.1142</td>
    </tr>
    <tr>
      <th>5</th>
      <td>PCA 80%</td>
      <td>manhattan</td>
      <td>uniform</td>
      <td>10</td>
      <td>0.8645</td>
      <td>1.0546</td>
      <td>0.1305</td>
    </tr>
    <tr>
      <th>6</th>
      <td>PCA 80%</td>
      <td>euclidean</td>
      <td>uniform</td>
      <td>12</td>
      <td>0.8969</td>
      <td>1.0587</td>
      <td>0.1335</td>
    </tr>
    <tr>
      <th>7</th>
      <td>PCA 80%</td>
      <td>cosine</td>
      <td>uniform</td>
      <td>7</td>
      <td>0.8085</td>
      <td>1.0884</td>
      <td>0.1469</td>
    </tr>
    <tr>
      <th>8</th>
      <td>PCA 90%</td>
      <td>cosine</td>
      <td>distance</td>
      <td>15</td>
      <td>0.0001</td>
      <td>0.9685</td>
      <td>0.1192</td>
    </tr>
    <tr>
      <th>9</th>
      <td>PCA 90%</td>
      <td>euclidean</td>
      <td>distance</td>
      <td>12</td>
      <td>0.0000</td>
      <td>0.9692</td>
      <td>0.1276</td>
    </tr>
    <tr>
      <th>10</th>
      <td>PCA 90%</td>
      <td>manhattan</td>
      <td>distance</td>
      <td>15</td>
      <td>0.0000</td>
      <td>0.9800</td>
      <td>0.1188</td>
    </tr>
    <tr>
      <th>11</th>
      <td>PCA 90%</td>
      <td>chebyshev</td>
      <td>distance</td>
      <td>18</td>
      <td>0.0000</td>
      <td>0.9803</td>
      <td>0.1044</td>
    </tr>
    <tr>
      <th>12</th>
      <td>PCA 90%</td>
      <td>euclidean</td>
      <td>uniform</td>
      <td>12</td>
      <td>0.8681</td>
      <td>1.0300</td>
      <td>0.1298</td>
    </tr>
    <tr>
      <th>13</th>
      <td>PCA 90%</td>
      <td>cosine</td>
      <td>uniform</td>
      <td>5</td>
      <td>0.6657</td>
      <td>1.0329</td>
      <td>0.1491</td>
    </tr>
    <tr>
      <th>14</th>
      <td>PCA 90%</td>
      <td>manhattan</td>
      <td>uniform</td>
      <td>6</td>
      <td>0.7234</td>
      <td>1.0395</td>
      <td>0.1427</td>
    </tr>
    <tr>
      <th>15</th>
      <td>PCA 90%</td>
      <td>chebyshev</td>
      <td>uniform</td>
      <td>10</td>
      <td>0.8475</td>
      <td>1.0512</td>
      <td>0.1017</td>
    </tr>
    <tr>
      <th>16</th>
      <td>PCA 95%</td>
      <td>euclidean</td>
      <td>distance</td>
      <td>12</td>
      <td>0.0000</td>
      <td>0.9213</td>
      <td>0.1287</td>
    </tr>
    <tr>
      <th>17</th>
      <td>PCA 95%</td>
      <td>cosine</td>
      <td>distance</td>
      <td>15</td>
      <td>0.0001</td>
      <td>0.9228</td>
      <td>0.1244</td>
    </tr>
    <tr>
      <th>18</th>
      <td>PCA 95%</td>
      <td>manhattan</td>
      <td>distance</td>
      <td>9</td>
      <td>0.0000</td>
      <td>0.9353</td>
      <td>0.1137</td>
    </tr>
    <tr>
      <th>19</th>
      <td>PCA 95%</td>
      <td>chebyshev</td>
      <td>distance</td>
      <td>15</td>
      <td>0.0000</td>
      <td>0.9378</td>
      <td>0.1069</td>
    </tr>
    <tr>
      <th>20</th>
      <td>PCA 95%</td>
      <td>euclidean</td>
      <td>uniform</td>
      <td>12</td>
      <td>0.8208</td>
      <td>0.9777</td>
      <td>0.1319</td>
    </tr>
    <tr>
      <th>21</th>
      <td>PCA 95%</td>
      <td>manhattan</td>
      <td>uniform</td>
      <td>9</td>
      <td>0.7772</td>
      <td>0.9896</td>
      <td>0.1146</td>
    </tr>
    <tr>
      <th>22</th>
      <td>PCA 95%</td>
      <td>cosine</td>
      <td>uniform</td>
      <td>4</td>
      <td>0.5691</td>
      <td>0.9948</td>
      <td>0.1636</td>
    </tr>
    <tr>
      <th>23</th>
      <td>PCA 95%</td>
      <td>chebyshev</td>
      <td>uniform</td>
      <td>8</td>
      <td>0.7665</td>
      <td>0.9951</td>
      <td>0.1221</td>
    </tr>
  </tbody>
</table>
</div>



```python
etqs_espacios = ["PCA 80%", "PCA 90%", "PCA 95%", "original", "vif10"]
datos_plot_p = {"distance": [], "uniform": []}
tags_plot_p = {"distance": [], "uniform": []}

for esp in etqs_espacios:
    for w in ("distance", "uniform"):
        if esp.startswith("PCA"):
            info = mejores_pca_knn[(esp, w)]
            val = info["mse_val"]
        else:
            info = mejores_knn_w[(esp, w)]
            val = mse_plot_knn[esp][w]
        datos_plot_p[w].append(val)
        tags_plot_p[w].append(f"{val:.3f}\n({ABREV_MET[info['metric']]}, k={info['k']})")

df_comp_p = pd.DataFrame(datos_plot_p, index=[
    "PCA 80%", "PCA 90%", "PCA 95%", "original\n(29 vars)", "vif10\n(15 vars)"
])

fig, ax = plt.subplots(figsize=(10.5, 4.9))
df_comp_p.plot(kind="bar", ax=ax, color=["#2b5c8f", "#e07a5f"], width=0.68)

mse_rpca = res_ridge_pca95["mse_val"]
ax.axhline(mse_ridge_ref, color="#495057", linestyle="--", linewidth=1.0,
           label=f"Ridge [vif10] ({mse_ridge_ref:.3f})")
ax.axhline(mse_rpca, color="#6c757d", linestyle="-.", linewidth=1.0,
           label=f"Ridge [PCA 95%] ({mse_rpca:.3f})")
ax.axhline(mse_dummy_ref, color="black", linestyle=":", linewidth=1.0,
           label=f"Dummy ({mse_dummy_ref:.3f})")

y_lo = min(0.80, df_comp_p.to_numpy().min() - 0.05)
y_hi = max(mse_dummy_ref + 0.06, df_comp_p.to_numpy().max() + 0.08)
ax.set_ylim(y_lo, y_hi)
ax.set_xticklabels(df_comp_p.index, rotation=0)
ax.set_xlabel("Representación del espacio de descriptores")
ax.set_ylabel("MSE medio (RepeatedKFold 5X5)")
ax.set_title("KNN: efecto de PCA (80%, 90%, 95%) frente a original y vif10")
ax.legend(fontsize=8, loc="upper right", ncol=2)

for cont, w in zip(ax.containers, ("distance", "uniform")):
    for bar, tag in zip(cont, tags_plot_p[w]):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, tag,
                ha="center", va="bottom", fontsize=7.5)

plt.tight_layout()
plt.show()
```


    
![png](2_4_knn_files/2_4_knn_18_0.png)
    

