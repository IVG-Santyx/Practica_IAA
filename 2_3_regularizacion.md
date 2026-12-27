# 2.3 Regularización: Ridge, Lasso y Elastic Net

Evaluamos `Ridge` ($L_2$), `Lasso` ($L_1$) y `ElasticNet` ($L_1 + L_2$) sobre los cuatro conjuntos de variables cargados desde `resultados/subconjuntos_variables.json`:
- `completo`: las 32 variables tras `DataCleaner(eliminar_duplicadas=False)`.
- `original`: las 29 variables tras `DataCleaner()` (sin columnas duplicadas).
- `sin_exactas`: las 25 variables sin redundancias algebraicas exactas / casi exactas.
- `vif10`: las 15 variables tras reducción iterativa por `VIF <= 10`.

**Estructura del cuaderno:**
1. Justificación de la estandarización antes de penalizar.
2. Ajuste de hiperparámetros en los cuatro conjuntos.
3. Caminos de regularización sobre `original` (29 variables).
4. Comparativa en validación cruzada y exportación (`2_3_regularizacion.csv`).
5. Comparación de coeficientes, significado de $w_j = 0$ y análisis de residuos.
6. (Extra) Regularización sobre PCA (`80%`, `90%` y `95%`).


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
    

## 1. Justificación de la estandarización antes de penalizar

Los tres métodos añaden una penalización sobre el tamaño de los coeficientes $w$ (sin penalizar el intercepto $b$):

**Por qué es obligatorio estandarizar (`StandardScaler` dentro del `Pipeline`):**  
Si un descriptor se multiplica por una constante $c$, su coeficiente se divide por $c$ para mantener la misma predicción. En escala original, los descriptores con magnitudes grandes (por ejemplo `BertzCT` o `MW`) necesitan coeficientes muy pequeños y apenas reciben penalización; en cambio, los de magnitud pequeña (como `FractionCSP3`) requieren coeficientes grandes y son penalizados de forma desproporcionada —en $L_1$ la penalización efectiva escala como $1/\sigma_j$ y en $L_2$ como $1/\sigma_j^2$—. Estandarizando dentro de cada fold (sin fuga de datos), la penalización actúa por igual sobre la contribución de cada descriptor por desviación estándar.


```python
import warnings
from sklearn.linear_model import ElasticNet, Lasso, Ridge

from evaluation import RANDOM_STATE, evaluar_modelo

# Desviación estándar de cada descriptor en escala original (tras limpieza e imputación)
X_orig_raw = construir_pipeline("original", estandarizar=False).fit_transform(X)
stds_orig = np.std(X_orig_raw, axis=0)
cols_orig = CONJUNTOS["original"]

orden_std = np.argsort(stds_orig)
idx_extremos = np.concatenate([orden_std[:3], orden_std[-3:]])

modelos_s1 = [
    ("Ridge (alpha=10)", Ridge(alpha=10.0)),
    ("Lasso (alpha=0.1)", Lasso(alpha=0.1, max_iter=20000, random_state=RANDOM_STATE)),
    ("ElasticNet (alpha=0.1, l1=0.5)", ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=20000, random_state=RANDOM_STATE)),
]

filas_esc = []
coefs_esc = {}

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for nombre_m, mod in modelos_s1:
        for estandarizar in (True, False):
            etq_esc = "Sí" if estandarizar else "No"
            pipe = construir_pipeline("original", modelo=mod, estandarizar=estandarizar)
            res = evaluar_modelo(f"{nombre_m} | esc={etq_esc}", pipe, X, y)

            pipe.fit(X, y)
            w = pipe.named_steps["modelo"].coef_.copy()
            w_equiv = w if estandarizar else w * stds_orig
            coefs_esc[(nombre_m, estandarizar)] = w_equiv

            filas_esc.append({
                "modelo": nombre_m,
                "estandarizar": etq_esc,
                "mse_train": res["mse_train"],
                "mse_val": res["mse_val"],
                "mse_val_std": res["mse_val_std"],
                "r2_val": res["r2_val"],
                "n_ceros": np.sum(w == 0.0),
                "n_activas": np.sum(w != 0.0),
                "norma_L2_equiv": np.linalg.norm(w_equiv),
            })

print("Efecto de la estandarización en 'original' (29 vars) con α fija:")
display(pd.DataFrame(filas_esc))

tabla_extremos = pd.DataFrame({
    "descriptor": [cols_orig[i] for i in idx_extremos],
    "std_original": [f"{s:.3g}" for s in stds_orig[idx_extremos]],
    "Lasso_std": coefs_esc[("Lasso (alpha=0.1)", True)][idx_extremos],
    "Lasso_raw_x_std": coefs_esc[("Lasso (alpha=0.1)", False)][idx_extremos],
    "Ridge_std": coefs_esc[("Ridge (alpha=10)", True)][idx_extremos],
    "Ridge_raw_x_std": coefs_esc[("Ridge (alpha=10)", False)][idx_extremos],
})
print("\nDescriptores con menor y mayor escala (contribución equivalente por 1σ):")
display(tabla_extremos)
```

    Efecto de la estandarización en 'original' (29 vars) con α fija:
    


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
      <th>estandarizar</th>
      <th>mse_train</th>
      <th>mse_val</th>
      <th>mse_val_std</th>
      <th>r2_val</th>
      <th>n_ceros</th>
      <th>n_activas</th>
      <th>norma_L2_equiv</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Ridge (alpha=10)</td>
      <td>Sí</td>
      <td>0.9423</td>
      <td>1.0853</td>
      <td>0.1105</td>
      <td>0.1246</td>
      <td>0</td>
      <td>29</td>
      <td>1.0140</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Ridge (alpha=10)</td>
      <td>No</td>
      <td>0.9350</td>
      <td>1.1344</td>
      <td>0.1720</td>
      <td>0.0868</td>
      <td>0</td>
      <td>29</td>
      <td>2.4468</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Lasso (alpha=0.1)</td>
      <td>Sí</td>
      <td>1.1202</td>
      <td>1.1950</td>
      <td>0.0827</td>
      <td>0.0378</td>
      <td>22</td>
      <td>7</td>
      <td>0.1573</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Lasso (alpha=0.1)</td>
      <td>No</td>
      <td>1.0824</td>
      <td>1.1580</td>
      <td>0.0957</td>
      <td>0.0667</td>
      <td>22</td>
      <td>7</td>
      <td>0.7644</td>
    </tr>
    <tr>
      <th>4</th>
      <td>ElasticNet (alpha=0.1, l1=0.5)</td>
      <td>Sí</td>
      <td>1.0526</td>
      <td>1.1394</td>
      <td>0.0849</td>
      <td>0.0820</td>
      <td>17</td>
      <td>12</td>
      <td>0.2983</td>
    </tr>
    <tr>
      <th>5</th>
      <td>ElasticNet (alpha=0.1, l1=0.5)</td>
      <td>No</td>
      <td>1.0462</td>
      <td>1.1530</td>
      <td>0.0978</td>
      <td>0.0703</td>
      <td>15</td>
      <td>14</td>
      <td>1.0138</td>
    </tr>
  </tbody>
</table>
</div>


    
    Descriptores con menor y mayor escala (contribución equivalente por 1σ):
    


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
      <th>Lasso_std</th>
      <th>Lasso_raw_x_std</th>
      <th>Ridge_std</th>
      <th>Ridge_raw_x_std</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>FractionCSP3</td>
      <td>0.161</td>
      <td>0.0456</td>
      <td>0.0000</td>
      <td>0.0670</td>
      <td>-0.0001</td>
    </tr>
    <tr>
      <th>1</th>
      <td>BalabanJ</td>
      <td>0.279</td>
      <td>-0.0346</td>
      <td>-0.0000</td>
      <td>-0.3383</td>
      <td>-0.1243</td>
    </tr>
    <tr>
      <th>2</th>
      <td>AtomCl</td>
      <td>0.459</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>0.1230</td>
      <td>0.0515</td>
    </tr>
    <tr>
      <th>3</th>
      <td>ExactMW</td>
      <td>84</td>
      <td>0.0000</td>
      <td>0.2872</td>
      <td>0.1103</td>
      <td>-0.2456</td>
    </tr>
    <tr>
      <th>4</th>
      <td>MW</td>
      <td>84.1</td>
      <td>0.0000</td>
      <td>0.3682</td>
      <td>0.2062</td>
      <td>0.5677</td>
    </tr>
    <tr>
      <th>5</th>
      <td>BertzCT</td>
      <td>272</td>
      <td>-0.0000</td>
      <td>-0.5136</td>
      <td>-0.1552</td>
      <td>-0.5520</td>
    </tr>
  </tbody>
</table>
</div>


## 2. Ajuste de hiperparámetros (`GridSearchCV`) en los cuatro conjuntos

Optimizamos los hiperparámetros de `Ridge`, `Lasso` y `ElasticNet` sobre los cuatro subconjuntos (`completo`, `original`, `sin_exactas` y `vif10`) mediante `GridSearchCV` con `RepeatedKFold 5×5` (usando `memory` temporal en el `Pipeline` para no recalcular el preprocesamiento en cada combinación):

- **`Ridge`:** `alpha` en `[1e-2, 1e4]` (37 valores en escala logarítmica).
- **`Lasso`:** `alpha` en `[1e-4, 1]` (29 valores en escala logarítmica, `max_iter=15000`).
- **`ElasticNet`:** `alpha` en `[1e-4, 3.16]` (25 valores) y `l1_ratio` en `[0.1, 0.3, 0.5, 0.7, 0.9]` (`max_iter=15000`).

La columna `en_borde` permite detectar si algún óptimo toca los extremos de la rejilla. En `ElasticNet`, los cuatro óptimos tocan `l1_ratio = 0.1` porque la penalización $L_2$ pura (`Ridge`, equivalente a `l1_ratio = 0`) obtiene mejor MSE en todos los conjuntos, por lo que no hace falta ampliar la rejilla hacia valores menores.


```python
from tempfile import TemporaryDirectory
from sklearn.model_selection import GridSearchCV
from evaluation import CV

ALPHAS_RIDGE = np.logspace(-2, 4, 37)    # 0.01 a 10,000
ALPHAS_LASSO = np.logspace(-4, 0, 29)    # 0.0001 a 1.0
ALPHAS_ENET = np.logspace(-4, 0.5, 25)   # 0.0001 a ~3.16
L1_RATIOS = [0.1, 0.3, 0.5, 0.7, 0.9]
MAX_ITER_COORD = 15000

configs_modelos = [
    ("Ridge", Ridge(), {"modelo__alpha": ALPHAS_RIDGE}, ALPHAS_RIDGE),
    (
        "Lasso",
        Lasso(max_iter=MAX_ITER_COORD, random_state=RANDOM_STATE),
        {"modelo__alpha": ALPHAS_LASSO},
        ALPHAS_LASSO,
    ),
    (
        "ElasticNet",
        ElasticNet(max_iter=MAX_ITER_COORD, random_state=RANDOM_STATE),
        {"modelo__alpha": ALPHAS_ENET, "modelo__l1_ratio": L1_RATIOS},
        ALPHAS_ENET,
    ),
]

mejores_reg = {nombre: {} for nombre in CONJUNTOS}
resultados_gs_reg = {nombre: {} for nombre in CONJUNTOS}
filas_gs = []

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    with TemporaryDirectory() as cache_dir:
        for nombre_conj in CONJUNTOS:
            for nombre_mod, modelo_base, param_grid, alphas_grid in configs_modelos:
                pipe = Pipeline(
                    construir_pipeline(nombre_conj, modelo=modelo_base).steps,
                    memory=cache_dir,
                )
                gs = GridSearchCV(
                    pipe,
                    param_grid=param_grid,
                    cv=CV,
                    scoring="neg_mean_squared_error",
                    return_train_score=True,
                    n_jobs=-1,
                    refit=True,
                )
                gs.fit(X, y)
                resultados_gs_reg[nombre_conj][nombre_mod] = gs

                idx_b = gs.best_index_
                best_alpha = gs.best_params_["modelo__alpha"]
                best_l1 = gs.best_params_.get("modelo__l1_ratio", np.nan)

                en_borde = (
                    np.isclose(best_alpha, alphas_grid[0])
                    or np.isclose(best_alpha, alphas_grid[-1])
                )
                if nombre_mod == "ElasticNet":
                    en_borde = en_borde or (best_l1 in (L1_RATIOS[0], L1_RATIOS[-1]))

                est_best = gs.best_estimator_.named_steps["modelo"]
                n_activas = np.sum(est_best.coef_ != 0.0)
                n_iter = getattr(est_best, "n_iter_", None)

                mejores_reg[nombre_conj][nombre_mod] = {
                    "alpha": best_alpha,
                    "l1_ratio": None if np.isnan(best_l1) else best_l1,
                }
                filas_gs.append({
                    "conjunto": nombre_conj,
                    "n_vars": len(CONJUNTOS[nombre_conj]),
                    "modelo": nombre_mod,
                    "alpha": best_alpha,
                    "l1_ratio": best_l1,
                    "mse_train": -gs.cv_results_["mean_train_score"][idx_b],
                    "mse_val": -gs.cv_results_["mean_test_score"][idx_b],
                    "mse_val_std": gs.cv_results_["std_test_score"][idx_b],
                    "n_activas": n_activas,
                    "n_ceros": len(CONJUNTOS[nombre_conj]) - n_activas,
                    "n_iter_fit": n_iter,
                    "en_borde": en_borde,
                })

gs_reg_df = pd.DataFrame(filas_gs).sort_values("mse_val").reset_index(drop=True)
print("Mejores hiperparámetros por conjunto y modelo (RepeatedKFold 5×5):")
display(gs_reg_df)

if gs_reg_df["en_borde"].any():
    print("\nAviso — configuraciones en el borde de la rejilla:")
    display(gs_reg_df[gs_reg_df["en_borde"]][["conjunto", "modelo", "alpha", "l1_ratio", "mse_val"]])
else:
    print("\nNingún óptimo cayó en los bordes de la rejilla.")
```

    Mejores hiperparámetros por conjunto y modelo (RepeatedKFold 5×5):
    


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
      <th>modelo</th>
      <th>alpha</th>
      <th>l1_ratio</th>
      <th>mse_train</th>
      <th>mse_val</th>
      <th>mse_val_std</th>
      <th>n_activas</th>
      <th>n_ceros</th>
      <th>n_iter_fit</th>
      <th>en_borde</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>vif10</td>
      <td>15</td>
      <td>Ridge</td>
      <td>21.5443</td>
      <td>NaN</td>
      <td>0.9821</td>
      <td>1.0795</td>
      <td>0.1016</td>
      <td>15</td>
      <td>0</td>
      <td>NaN</td>
      <td>False</td>
    </tr>
    <tr>
      <th>1</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>Ridge</td>
      <td>6.8129</td>
      <td>NaN</td>
      <td>0.9381</td>
      <td>1.0813</td>
      <td>0.1120</td>
      <td>25</td>
      <td>0</td>
      <td>NaN</td>
      <td>False</td>
    </tr>
    <tr>
      <th>2</th>
      <td>vif10</td>
      <td>15</td>
      <td>ElasticNet</td>
      <td>0.0422</td>
      <td>0.1000</td>
      <td>0.9805</td>
      <td>1.0826</td>
      <td>0.1019</td>
      <td>15</td>
      <td>0</td>
      <td>28.0000</td>
      <td>True</td>
    </tr>
    <tr>
      <th>3</th>
      <td>original</td>
      <td>29</td>
      <td>Ridge</td>
      <td>14.6780</td>
      <td>NaN</td>
      <td>0.9509</td>
      <td>1.0845</td>
      <td>0.1078</td>
      <td>29</td>
      <td>0</td>
      <td>NaN</td>
      <td>False</td>
    </tr>
    <tr>
      <th>4</th>
      <td>completo</td>
      <td>32</td>
      <td>Ridge</td>
      <td>21.5443</td>
      <td>NaN</td>
      <td>0.9587</td>
      <td>1.0864</td>
      <td>0.1076</td>
      <td>32</td>
      <td>0</td>
      <td>NaN</td>
      <td>False</td>
    </tr>
    <tr>
      <th>5</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>ElasticNet</td>
      <td>0.0115</td>
      <td>0.1000</td>
      <td>0.9313</td>
      <td>1.0864</td>
      <td>0.1147</td>
      <td>25</td>
      <td>0</td>
      <td>666.0000</td>
      <td>True</td>
    </tr>
    <tr>
      <th>6</th>
      <td>vif10</td>
      <td>15</td>
      <td>Lasso</td>
      <td>0.0072</td>
      <td>NaN</td>
      <td>0.9768</td>
      <td>1.0885</td>
      <td>0.1043</td>
      <td>15</td>
      <td>0</td>
      <td>36.0000</td>
      <td>False</td>
    </tr>
    <tr>
      <th>7</th>
      <td>original</td>
      <td>29</td>
      <td>ElasticNet</td>
      <td>0.0649</td>
      <td>0.1000</td>
      <td>0.9753</td>
      <td>1.0887</td>
      <td>0.1015</td>
      <td>19</td>
      <td>10</td>
      <td>108.0000</td>
      <td>True</td>
    </tr>
    <tr>
      <th>8</th>
      <td>completo</td>
      <td>32</td>
      <td>ElasticNet</td>
      <td>0.0649</td>
      <td>0.1000</td>
      <td>0.9735</td>
      <td>1.0893</td>
      <td>0.1031</td>
      <td>21</td>
      <td>11</td>
      <td>160.0000</td>
      <td>True</td>
    </tr>
    <tr>
      <th>9</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>Lasso</td>
      <td>0.0193</td>
      <td>NaN</td>
      <td>0.9898</td>
      <td>1.0963</td>
      <td>0.0986</td>
      <td>13</td>
      <td>12</td>
      <td>38.0000</td>
      <td>False</td>
    </tr>
    <tr>
      <th>10</th>
      <td>original</td>
      <td>29</td>
      <td>Lasso</td>
      <td>0.0139</td>
      <td>NaN</td>
      <td>0.9735</td>
      <td>1.0964</td>
      <td>0.1024</td>
      <td>15</td>
      <td>14</td>
      <td>66.0000</td>
      <td>False</td>
    </tr>
    <tr>
      <th>11</th>
      <td>completo</td>
      <td>32</td>
      <td>Lasso</td>
      <td>0.0100</td>
      <td>NaN</td>
      <td>0.9576</td>
      <td>1.0981</td>
      <td>0.1059</td>
      <td>18</td>
      <td>14</td>
      <td>175.0000</td>
      <td>False</td>
    </tr>
  </tbody>
</table>
</div>


    
    Aviso — configuraciones en el borde de la rejilla:
    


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
      <th>modelo</th>
      <th>alpha</th>
      <th>l1_ratio</th>
      <th>mse_val</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2</th>
      <td>vif10</td>
      <td>ElasticNet</td>
      <td>0.0422</td>
      <td>0.1000</td>
      <td>1.0826</td>
    </tr>
    <tr>
      <th>5</th>
      <td>sin_exactas</td>
      <td>ElasticNet</td>
      <td>0.0115</td>
      <td>0.1000</td>
      <td>1.0864</td>
    </tr>
    <tr>
      <th>7</th>
      <td>original</td>
      <td>ElasticNet</td>
      <td>0.0649</td>
      <td>0.1000</td>
      <td>1.0887</td>
    </tr>
    <tr>
      <th>8</th>
      <td>completo</td>
      <td>ElasticNet</td>
      <td>0.0649</td>
      <td>0.1000</td>
      <td>1.0893</td>
    </tr>
  </tbody>
</table>
</div>



```python
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
colores_conj = {
    "completo": "#8d99ae",
    "original": "#2b5c8f",
    "sin_exactas": "#e9a03b",
    "vif10": "#2a9d8f",
}

for ax, nombre_mod in zip(axes, ["Ridge", "Lasso"]):
    for nombre_conj in CONJUNTOS:
        cv_res = resultados_gs_reg[nombre_conj][nombre_mod].cv_results_
        alphas_c = np.array(cv_res["param_modelo__alpha"], dtype=float)
        mse_c = -cv_res["mean_test_score"]
        orden = np.argsort(alphas_c)
        ax.plot(
            alphas_c[orden], mse_c[orden],
            color=colores_conj[nombre_conj], linewidth=1.8,
            label=f"{nombre_conj} ({len(CONJUNTOS[nombre_conj])})",
        )
        b_a = mejores_reg[nombre_conj][nombre_mod]["alpha"]
        b_m = -resultados_gs_reg[nombre_conj][nombre_mod].best_score_
        ax.scatter([b_a], [b_m], color=colores_conj[nombre_conj], s=35, zorder=5)
    ax.set_xscale("log")
    ax.set_ylim(1.05, 1.32)
    ax.set_xlabel("α (escala logarítmica)")
    ax.set_ylabel("MSE medio de validación")
    ax.set_title(f"{nombre_mod}: MSE val vs. α (zoom [1.05, 1.32])")
    ax.legend(fontsize=8)

# Mapa de calor de ElasticNet en 'original'
res_en = pd.DataFrame(resultados_gs_reg["original"]["ElasticNet"].cv_results_)
res_en["alpha"] = res_en["param_modelo__alpha"].astype(float)
res_en["l1_ratio"] = res_en["param_modelo__l1_ratio"].astype(float)
res_en["mse_val"] = -res_en["mean_test_score"]
piv_en = res_en.pivot(index="l1_ratio", columns="alpha", values="mse_val")
piv_en.columns = [f"{a:.2g}" for a in piv_en.columns]

sns.heatmap(
    piv_en, ax=axes[2], cmap="viridis_r", vmin=1.06, vmax=1.28,
    xticklabels=2, cbar_kws={"label": "MSE de validación"},
)
axes[2].set_title("ElasticNet [original]: α × l1_ratio")
axes[2].set_xlabel("α")
axes[2].set_ylabel("l1_ratio (ρ)")
axes[2].tick_params(axis="x", rotation=55, labelsize=7)

plt.tight_layout(w_pad=2.2)
plt.show()
```


    
![png](2_3_regularizacion_files/2_3_regularizacion_6_0.png)
    


## 3. Caminos de regularización sobre `original` (29 variables)

Analizamos en detalle el efecto de la intensidad de regularización ($\alpha$) sobre el conjunto `original` (29 descriptores limpios y estandarizados) para `Ridge`, `ElasticNet` (con el óptimo `l1_ratio=0.1` obtenido en la sección 2) y `Lasso`:

1. **Curvas de error y variables activas:** cómo evolucionan `mse_train`, `mse_val` y el número de coeficientes distintos de cero ($w_j \neq 0$) al aumentar $\alpha$, identificando las zonas de sobreajuste/inestabilidad, el punto óptimo $\alpha^*$ y el infraajuste hacia el `DummyRegressor`.
2. **Trayectorias de coeficientes:** cómo `Ridge` encoge suavemente las variables hacia cero sin anularlas, mientras `Lasso` y `ElasticNet` van apagando descriptores de forma escalonada (selección embebida).
3. **Tabla resumen en puntos representativos de $\alpha$:** valores concretos de error, brecha `gap_mse`, norma $L_2$ y número de ceros.


```python
from sklearn.dummy import DummyRegressor

cols_orig = CONJUNTOS["original"]
X_orig_std = construir_pipeline("original", estandarizar=True).fit_transform(X)

# Se guarda res_dummy para reutilizarlo también en las secciones 4 y 6
res_dummy = evaluar_modelo(
    "DummyRegressor (media)",
    crear_pipeline(modelo=DummyRegressor(strategy="mean")),
    X, y,
)
mse_dummy_orig = res_dummy["mse_val"]

l1_opt_orig = mejores_reg["original"]["ElasticNet"]["l1_ratio"]

def extraer_curva_cv(nombre_mod):
    cv_res = resultados_gs_reg["original"][nombre_mod].cv_results_
    alphas_all = np.array(cv_res["param_modelo__alpha"], dtype=float)
    tr_all = -np.array(cv_res["mean_train_score"], dtype=float)
    va_all = -np.array(cv_res["mean_test_score"], dtype=float)
    if nombre_mod == "ElasticNet":
        l1_all = np.array(cv_res["param_modelo__l1_ratio"], dtype=float)
        mask = np.isclose(l1_all, l1_opt_orig)
        alphas_all, tr_all, va_all = alphas_all[mask], tr_all[mask], va_all[mask]
    orden = np.argsort(alphas_all)
    return alphas_all[orden], tr_all[orden], va_all[orden]

def calcular_caminos_coef(nombre_mod, alphas):
    coefs = np.empty((len(alphas), X_orig_std.shape[1]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if nombre_mod == "Ridge":
            for i, a in enumerate(alphas):
                coefs[i] = Ridge(alpha=a).fit(X_orig_std, y).coef_
        else:
            if nombre_mod == "Lasso":
                m = Lasso(alpha=alphas[-1], max_iter=MAX_ITER_COORD,
                          warm_start=True, random_state=RANDOM_STATE)
            else:
                m = ElasticNet(alpha=alphas[-1], l1_ratio=l1_opt_orig,
                               max_iter=MAX_ITER_COORD, warm_start=True, random_state=RANDOM_STATE)
            for i in range(len(alphas) - 1, -1, -1):
                m.set_params(alpha=alphas[i])
                m.fit(X_orig_std, y)
                coefs[i] = m.coef_
    return coefs

datos_camino = {}
for nombre_mod in ("Ridge", "ElasticNet", "Lasso"):
    alphas_m, tr_m, va_m = extraer_curva_cv(nombre_mod)
    coefs_m = calcular_caminos_coef(nombre_mod, alphas_m)
    n_act_m = np.sum(coefs_m != 0.0, axis=1)
    a_opt = mejores_reg["original"][nombre_mod]["alpha"]
    idx_opt = np.argmin(np.abs(alphas_m - a_opt))
    datos_camino[nombre_mod] = {
        "alphas": alphas_m, "tr": tr_m, "va": va_m,
        "coefs": coefs_m, "n_act": n_act_m,
        "a_opt": a_opt, "idx_opt": idx_opt,
    }

# Figura 1: MSE train/val (arriba) y nº de variables activas (abajo)
titulos_m = {
    "Ridge": "Ridge (L2)",
    "ElasticNet": f"ElasticNet (l1_ratio={l1_opt_orig:g})",
    "Lasso": "Lasso (L1)",
}
fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.2), sharex="col")

for col_i, nombre_mod in enumerate(("Ridge", "ElasticNet", "Lasso")):
    d = datos_camino[nombre_mod]
    ax_e, ax_k = axes[0, col_i], axes[1, col_i]

    ax_e.plot(d["alphas"], d["tr"], color="#2a9d8f", linewidth=1.8, linestyle="--", label="MSE train")
    ax_e.plot(d["alphas"], d["va"], color="#2b5c8f", linewidth=2.0, label="MSE val (CV 5×5)")
    ax_e.axhline(mse_dummy_orig, color="black", linestyle=":", linewidth=1.0, label=f"Dummy ({mse_dummy_orig:.3f})")
    ax_e.axvline(d["a_opt"], color="#d1495b", linestyle="-.", linewidth=1.1, label=f"α* = {d['a_opt']:.3g}")
    ax_e.set_xscale("log")
    ax_e.set_ylim(0.88, 1.31)
    ax_e.set_title(titulos_m[nombre_mod], fontsize=11)
    if col_i == 0:
        ax_e.set_ylabel("MSE medio (zoom [0.88, 1.31])")
    ax_e.legend(fontsize=7.8, loc="upper left")

    ax_k.step(d["alphas"], d["n_act"], where="post", color="#e07a5f", linewidth=2.0)
    ax_k.axvline(d["a_opt"], color="#d1495b", linestyle="-.", linewidth=1.1)
    k_opt = d["n_act"][d["idx_opt"]]
    ax_k.scatter([d["a_opt"]], [k_opt], color="#d1495b", s=38, zorder=5)
    ax_k.annotate(
        f"{k_opt}/{len(cols_orig)} activas",
        xy=(d["a_opt"], k_opt), xytext=(8, 6 if k_opt < 24 else -14),
        textcoords="offset points", fontsize=8.2, color="#d1495b",
    )
    ax_k.set_xscale("log")
    ax_k.set_ylim(-1, len(cols_orig) + 2)
    ax_k.set_yticks([0, 5, 10, 15, 20, 25, len(cols_orig)])
    ax_k.set_xlabel("α (escala logarítmica)")
    if col_i == 0:
        ax_k.set_ylabel("Variables activas (wⱼ ≠ 0)")

fig.suptitle(f"Regularización en 'original' ({len(cols_orig)} vars): compromiso sesgo-varianza y selección de variables", fontsize=12.5)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()
```


    
![png](2_3_regularizacion_files/2_3_regularizacion_8_0.png)
    



```python
fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), sharey=False)
paleta_top = sns.color_palette("tab10", 8)

for ax, nombre_mod in zip(axes, ("Ridge", "ElasticNet", "Lasso")):
    d = datos_camino[nombre_mod]
    coefs = d["coefs"]
    idx_top = np.argsort(np.abs(coefs[d["idx_opt"]]))[::-1][:8]
    set_top = set(idx_top)

    for j in range(coefs.shape[1]):
        if j not in set_top:
            ax.plot(d["alphas"], coefs[:, j], color="#cfd4da", linewidth=0.9, zorder=1)
    for c_i, j in enumerate(idx_top):
        ax.plot(d["alphas"], coefs[:, j], color=paleta_top[c_i], linewidth=1.8,
                label=cols_orig[j], zorder=3)

    ax.axhline(0, color="black", linewidth=0.7, zorder=2)
    ax.axvline(d["a_opt"], color="#d1495b", linestyle="-.", linewidth=1.1, zorder=4)
    ax.set_xscale("log")
    y_lim = 0.6 if nombre_mod == "Ridge" else 0.5
    ax.set_ylim(-y_lim, y_lim)
    ax.set_xlabel("α (escala logarítmica)")
    if ax is axes[0]:
        ax.set_ylabel("Coeficiente (variables estandarizadas)")
    ax.set_title(f"{titulos_m[nombre_mod]} — α* = {d['a_opt']:.3g}", fontsize=10.5)
    ax.legend(fontsize=7.3, ncol=2, loc="lower right" if nombre_mod == "Ridge" else "upper right",
              title="Top 8 |wⱼ| en α*", title_fontsize=7.5)

fig.suptitle("Trayectorias de coeficientes en 'original' (gris: resto de descriptores; zoom vertical)", fontsize=12.5)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.show()

filas_ruta = []
for nombre_mod in ("Ridge", "ElasticNet", "Lasso"):
    d = datos_camino[nombre_mod]
    n_a = len(d["alphas"])
    idxs_clave = [
        ("Muy débil", 0),
        ("Óptima (α*)", d["idx_opt"]),
        ("Moderada", min(d["idx_opt"] + 3, n_a - 1)),
        ("Fuerte", min(d["idx_opt"] + 6, n_a - 1)),
        ("Extrema", n_a - 1),
    ]
    vistos = set()
    for etapa, idx in idxs_clave:
        if idx in vistos:
            continue
        vistos.add(idx)
        w = d["coefs"][idx]
        filas_ruta.append({
            "modelo": nombre_mod,
            "régimen": etapa,
            "alpha": d["alphas"][idx],
            "mse_train": d["tr"][idx],
            "mse_val": d["va"][idx],
            "gap_mse": d["va"][idx] - d["tr"][idx],
            "n_activas": d["n_act"][idx],
            "n_ceros": len(cols_orig) - d["n_act"][idx],
            "norma_L2": np.linalg.norm(w),
        })

print(f"Evolución de métricas y selección de variables en 'original' ({len(cols_orig)} vars):")
display(pd.DataFrame(filas_ruta))
```


    
![png](2_3_regularizacion_files/2_3_regularizacion_9_0.png)
    


    Evolución de métricas y selección de variables en 'original' (29 vars):
    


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
      <th>régimen</th>
      <th>alpha</th>
      <th>mse_train</th>
      <th>mse_val</th>
      <th>gap_mse</th>
      <th>n_activas</th>
      <th>n_ceros</th>
      <th>norma_L2</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Ridge</td>
      <td>Muy débil</td>
      <td>0.0100</td>
      <td>0.8987</td>
      <td>2.2646</td>
      <td>1.3659</td>
      <td>29</td>
      <td>0</td>
      <td>5.1168</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Ridge</td>
      <td>Óptima (α*)</td>
      <td>14.6780</td>
      <td>0.9509</td>
      <td>1.0845</td>
      <td>0.1336</td>
      <td>29</td>
      <td>0</td>
      <td>0.8886</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Ridge</td>
      <td>Moderada</td>
      <td>46.4159</td>
      <td>0.9855</td>
      <td>1.0905</td>
      <td>0.1050</td>
      <td>29</td>
      <td>0</td>
      <td>0.5726</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Ridge</td>
      <td>Fuerte</td>
      <td>146.7799</td>
      <td>1.0330</td>
      <td>1.1111</td>
      <td>0.0782</td>
      <td>29</td>
      <td>0</td>
      <td>0.3472</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Ridge</td>
      <td>Extrema</td>
      <td>10000.0000</td>
      <td>1.2202</td>
      <td>1.2357</td>
      <td>0.0155</td>
      <td>29</td>
      <td>0</td>
      <td>0.0271</td>
    </tr>
    <tr>
      <th>5</th>
      <td>ElasticNet</td>
      <td>Muy débil</td>
      <td>0.0001</td>
      <td>0.8991</td>
      <td>1.8589</td>
      <td>0.9598</td>
      <td>28</td>
      <td>1</td>
      <td>4.7293</td>
    </tr>
    <tr>
      <th>6</th>
      <td>ElasticNet</td>
      <td>Óptima (α*)</td>
      <td>0.0649</td>
      <td>0.9753</td>
      <td>1.0887</td>
      <td>0.1134</td>
      <td>19</td>
      <td>10</td>
      <td>0.5943</td>
    </tr>
    <tr>
      <th>7</th>
      <td>ElasticNet</td>
      <td>Moderada</td>
      <td>0.2371</td>
      <td>1.0373</td>
      <td>1.1199</td>
      <td>0.0826</td>
      <td>15</td>
      <td>14</td>
      <td>0.3195</td>
    </tr>
    <tr>
      <th>8</th>
      <td>ElasticNet</td>
      <td>Fuerte</td>
      <td>0.8660</td>
      <td>1.1388</td>
      <td>1.1881</td>
      <td>0.0493</td>
      <td>12</td>
      <td>17</td>
      <td>0.1120</td>
    </tr>
    <tr>
      <th>9</th>
      <td>ElasticNet</td>
      <td>Extrema</td>
      <td>3.1623</td>
      <td>1.2582</td>
      <td>1.2686</td>
      <td>0.0105</td>
      <td>0</td>
      <td>29</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>10</th>
      <td>Lasso</td>
      <td>Muy débil</td>
      <td>0.0001</td>
      <td>0.8987</td>
      <td>2.6125</td>
      <td>1.7138</td>
      <td>28</td>
      <td>1</td>
      <td>4.9532</td>
    </tr>
    <tr>
      <th>11</th>
      <td>Lasso</td>
      <td>Óptima (α*)</td>
      <td>0.0139</td>
      <td>0.9735</td>
      <td>1.0964</td>
      <td>0.1228</td>
      <td>15</td>
      <td>14</td>
      <td>0.6401</td>
    </tr>
    <tr>
      <th>12</th>
      <td>Lasso</td>
      <td>Moderada</td>
      <td>0.0373</td>
      <td>1.0247</td>
      <td>1.1207</td>
      <td>0.0960</td>
      <td>11</td>
      <td>18</td>
      <td>0.3896</td>
    </tr>
    <tr>
      <th>13</th>
      <td>Lasso</td>
      <td>Fuerte</td>
      <td>0.1000</td>
      <td>1.1202</td>
      <td>1.1950</td>
      <td>0.0749</td>
      <td>7</td>
      <td>22</td>
      <td>0.1573</td>
    </tr>
    <tr>
      <th>14</th>
      <td>Lasso</td>
      <td>Extrema</td>
      <td>1.0000</td>
      <td>1.2582</td>
      <td>1.2686</td>
      <td>0.0105</td>
      <td>0</td>
      <td>29</td>
      <td>0.0000</td>
    </tr>
  </tbody>
</table>
</div>


## 4. Comparativa en validación cruzada y exportación (`2_3_regularizacion.csv`)

Evaluamos los mejores modelos `Ridge`, `ElasticNet` y `Lasso` obtenidos en la sección 2 sobre los cuatro conjuntos con `evaluar_modelo` (`RepeatedKFold 5×5`), comparándolos frente al `DummyRegressor` y a `LinearRegression` sin regularización en cada subconjunto (`delta_vs_lr_conjunto`).

En `resultados/2_3_regularizacion.csv` se exportan únicamente los **12 modelos regularizados** para mantener sin duplicados el registro global de experimentos (teniendo en cuenta el posible optimismo leve por reutilizar la misma `RepeatedKFold 5×5` en el ajuste y la evaluación).


```python
from sklearn.linear_model import LinearRegression

from evaluation import guardar_resultados, tabla_iteraciones

def crear_modelo_optimo(nombre_conj, nombre_mod):
    if nombre_mod == "LinearRegression":
        return LinearRegression()
    p = mejores_reg[nombre_conj][nombre_mod]
    if nombre_mod == "Ridge":
        return Ridge(alpha=p["alpha"])
    if nombre_mod == "ElasticNet":
        return ElasticNet(
            alpha=p["alpha"], l1_ratio=p["l1_ratio"],
            max_iter=MAX_ITER_COORD, random_state=RANDOM_STATE,
        )
    return Lasso(
        alpha=p["alpha"],
        max_iter=MAX_ITER_COORD, random_state=RANDOM_STATE,
    )

def etiqueta_modelo_reg(nombre_conj, nombre_mod):
    p = mejores_reg[nombre_conj][nombre_mod]
    if nombre_mod == "ElasticNet":
        return f"ElasticNet [{nombre_conj}] (alpha={p['alpha']:.3g}, l1={p['l1_ratio']:g})"
    return f"{nombre_mod} [{nombre_conj}] (alpha={p['alpha']:.3g})"

# Referencias: res_dummy viene de la sección 3; LinearRegression en los 4 conjuntos
res_lr_refs = []
lr_mse_por_conj = {}
modelo_a_conj = {"DummyRegressor (media)": None}
mse_plot_s4 = {c: {} for c in CONJUNTOS}

for nombre_conj in CONJUNTOS:
    etq_lr = f"LinearRegression [{nombre_conj}]"
    res_lr = evaluar_modelo(
        etq_lr,
        construir_pipeline(nombre_conj, modelo=LinearRegression()),
        X, y,
    )
    res_lr_refs.append(res_lr)
    lr_mse_por_conj[nombre_conj] = res_lr["mse_val"]
    modelo_a_conj[etq_lr] = nombre_conj
    mse_plot_s4[nombre_conj]["LinearRegression"] = res_lr["mse_val"]

# 12 modelos regularizados (3 métodos x 4 conjuntos)
resultados_reg = []
res_reg_map = {}

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for nombre_conj in CONJUNTOS:
        for nombre_mod in ("Ridge", "ElasticNet", "Lasso"):
            mod = crear_modelo_optimo(nombre_conj, nombre_mod)
            etq = etiqueta_modelo_reg(nombre_conj, nombre_mod)
            res = evaluar_modelo(etq, construir_pipeline(nombre_conj, modelo=mod), X, y)
            resultados_reg.append(res)
            res_reg_map[(nombre_conj, nombre_mod)] = res
            modelo_a_conj[etq] = nombre_conj
            mse_plot_s4[nombre_conj][nombre_mod] = res["mse_val"]

ruta_reg = guardar_resultados(resultados_reg, "2_3_regularizacion.csv")
print(f"Resultados regularización guardados en: {ruta_reg}\n")

comp_reg_df = tabla_iteraciones(
    [res_dummy] + res_lr_refs + resultados_reg,
    referencia="DummyRegressor (media)",
)
comp_reg_df["gap_mse"] = comp_reg_df["mse_val"] - comp_reg_df["mse_train"]
comp_reg_df["delta_vs_lr_conjunto"] = (
    comp_reg_df["mse_val"]
    - comp_reg_df["modelo"].map(modelo_a_conj).map(lr_mse_por_conj)
)

print("Comparativa global (RepeatedKFold 5×5) — regularización vs. LinearRegression:")
display(comp_reg_df)
```

    Resultados regularización guardados en: resultados\2_3_regularizacion.csv
    
    Comparativa global (RepeatedKFold 5×5) — regularización vs. LinearRegression:
    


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
      <th>delta_vs_lr_conjunto</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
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
      <td>-0.0119</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Ridge [sin_exactas] (alpha=6.81)</td>
      <td>0.9381</td>
      <td>1.0813</td>
      <td>0.1120</td>
      <td>1.0792</td>
      <td>0.1782</td>
      <td>0.9685</td>
      <td>1.0384</td>
      <td>0.7781</td>
      <td>0.8353</td>
      <td>0.2543</td>
      <td>0.1278</td>
      <td>-0.1874</td>
      <td>0.1432</td>
      <td>-0.0729</td>
    </tr>
    <tr>
      <th>2</th>
      <td>ElasticNet [vif10] (alpha=0.0422, l1=0.1)</td>
      <td>0.9805</td>
      <td>1.0826</td>
      <td>0.1019</td>
      <td>1.0684</td>
      <td>0.1621</td>
      <td>0.9902</td>
      <td>1.0393</td>
      <td>0.7957</td>
      <td>0.8367</td>
      <td>0.2206</td>
      <td>0.1268</td>
      <td>-0.1860</td>
      <td>0.1021</td>
      <td>-0.0089</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Ridge [original] (alpha=14.7)</td>
      <td>0.9509</td>
      <td>1.0845</td>
      <td>0.1078</td>
      <td>1.0853</td>
      <td>0.1614</td>
      <td>0.9751</td>
      <td>1.0401</td>
      <td>0.7831</td>
      <td>0.8366</td>
      <td>0.2441</td>
      <td>0.1253</td>
      <td>-0.1842</td>
      <td>0.1336</td>
      <td>-1.6015</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Ridge [completo] (alpha=21.5)</td>
      <td>0.9587</td>
      <td>1.0864</td>
      <td>0.1076</td>
      <td>1.0779</td>
      <td>0.1611</td>
      <td>0.9790</td>
      <td>1.0410</td>
      <td>0.7856</td>
      <td>0.8369</td>
      <td>0.2380</td>
      <td>0.1239</td>
      <td>-0.1822</td>
      <td>0.1278</td>
      <td>-1.5498</td>
    </tr>
    <tr>
      <th>5</th>
      <td>ElasticNet [sin_exactas] (alpha=0.0115, l1=0.1)</td>
      <td>0.9313</td>
      <td>1.0864</td>
      <td>0.1147</td>
      <td>1.0933</td>
      <td>0.1811</td>
      <td>0.9649</td>
      <td>1.0408</td>
      <td>0.7753</td>
      <td>0.8368</td>
      <td>0.2597</td>
      <td>0.1236</td>
      <td>-0.1822</td>
      <td>0.1551</td>
      <td>-0.0677</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Lasso [vif10] (alpha=0.0072)</td>
      <td>0.9768</td>
      <td>1.0885</td>
      <td>0.1043</td>
      <td>1.0689</td>
      <td>0.1636</td>
      <td>0.9882</td>
      <td>1.0421</td>
      <td>0.7933</td>
      <td>0.8385</td>
      <td>0.2236</td>
      <td>0.1220</td>
      <td>-0.1802</td>
      <td>0.1117</td>
      <td>-0.0030</td>
    </tr>
    <tr>
      <th>7</th>
      <td>ElasticNet [original] (alpha=0.0649, l1=0.1)</td>
      <td>0.9753</td>
      <td>1.0887</td>
      <td>0.1015</td>
      <td>1.0813</td>
      <td>0.1429</td>
      <td>0.9875</td>
      <td>1.0423</td>
      <td>0.7943</td>
      <td>0.8396</td>
      <td>0.2247</td>
      <td>0.1221</td>
      <td>-0.1800</td>
      <td>0.1134</td>
      <td>-1.5973</td>
    </tr>
    <tr>
      <th>8</th>
      <td>ElasticNet [completo] (alpha=0.0649, l1=0.1)</td>
      <td>0.9735</td>
      <td>1.0893</td>
      <td>0.1031</td>
      <td>1.0833</td>
      <td>0.1417</td>
      <td>0.9866</td>
      <td>1.0425</td>
      <td>0.7929</td>
      <td>0.8394</td>
      <td>0.2261</td>
      <td>0.1216</td>
      <td>-0.1793</td>
      <td>0.1158</td>
      <td>-1.5469</td>
    </tr>
    <tr>
      <th>9</th>
      <td>LinearRegression [vif10]</td>
      <td>0.9737</td>
      <td>1.0915</td>
      <td>0.1099</td>
      <td>1.0722</td>
      <td>0.1807</td>
      <td>0.9867</td>
      <td>1.0434</td>
      <td>0.7914</td>
      <td>0.8392</td>
      <td>0.2260</td>
      <td>0.1194</td>
      <td>-0.1772</td>
      <td>0.1178</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>10</th>
      <td>Lasso [sin_exactas] (alpha=0.0193)</td>
      <td>0.9898</td>
      <td>1.0963</td>
      <td>0.0986</td>
      <td>1.0897</td>
      <td>0.1397</td>
      <td>0.9948</td>
      <td>1.0460</td>
      <td>0.8007</td>
      <td>0.8432</td>
      <td>0.2132</td>
      <td>0.1159</td>
      <td>-0.1723</td>
      <td>0.1065</td>
      <td>-0.0579</td>
    </tr>
    <tr>
      <th>11</th>
      <td>Lasso [original] (alpha=0.0139)</td>
      <td>0.9735</td>
      <td>1.0964</td>
      <td>0.1024</td>
      <td>1.0904</td>
      <td>0.1353</td>
      <td>0.9866</td>
      <td>1.0459</td>
      <td>0.7934</td>
      <td>0.8424</td>
      <td>0.2261</td>
      <td>0.1159</td>
      <td>-0.1723</td>
      <td>0.1228</td>
      <td>-1.5896</td>
    </tr>
    <tr>
      <th>12</th>
      <td>Lasso [completo] (alpha=0.01)</td>
      <td>0.9576</td>
      <td>1.0981</td>
      <td>0.1059</td>
      <td>1.0890</td>
      <td>0.1472</td>
      <td>0.9785</td>
      <td>1.0467</td>
      <td>0.7854</td>
      <td>0.8414</td>
      <td>0.2388</td>
      <td>0.1145</td>
      <td>-0.1705</td>
      <td>0.1405</td>
      <td>-1.5380</td>
    </tr>
    <tr>
      <th>13</th>
      <td>LinearRegression [sin_exactas]</td>
      <td>0.9122</td>
      <td>1.1542</td>
      <td>0.1592</td>
      <td>1.1745</td>
      <td>0.1695</td>
      <td>0.9550</td>
      <td>1.0717</td>
      <td>0.7676</td>
      <td>0.8533</td>
      <td>0.2748</td>
      <td>0.0694</td>
      <td>-0.1145</td>
      <td>0.2419</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>14</th>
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
      <td>NaN</td>
    </tr>
    <tr>
      <th>15</th>
      <td>LinearRegression [completo]</td>
      <td>0.8929</td>
      <td>2.6362</td>
      <td>3.0479</td>
      <td>1.2209</td>
      <td>0.2399</td>
      <td>0.9448</td>
      <td>1.4397</td>
      <td>0.7561</td>
      <td>0.9145</td>
      <td>0.2903</td>
      <td>-1.0705</td>
      <td>1.3675</td>
      <td>1.7432</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>16</th>
      <td>LinearRegression [original]</td>
      <td>0.8986</td>
      <td>2.6859</td>
      <td>3.1866</td>
      <td>1.2157</td>
      <td>0.2711</td>
      <td>0.9478</td>
      <td>1.4454</td>
      <td>0.7607</td>
      <td>0.9111</td>
      <td>0.2857</td>
      <td>-1.1061</td>
      <td>1.4173</td>
      <td>1.7873</td>
      <td>0.0000</td>
    </tr>
  </tbody>
</table>
</div>



```python
etiquetas_x = [f"{c}\n({len(CONJUNTOS[c])} vars)" for c in CONJUNTOS]
df_plot_s4 = pd.DataFrame(mse_plot_s4).T
df_plot_s4.index = etiquetas_x

colores_m = ["#6c757d", "#2b5c8f", "#2a9d8f", "#e07a5f"]
mse_d = res_dummy["mse_val"]

vals_zoom = df_plot_s4.to_numpy().ravel()
vals_zoom = vals_zoom[vals_zoom <= mse_d + 0.05]
y_lo = 1.05
y_hi = max(mse_d, vals_zoom.max()) + 0.06

fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))

# Panel 1: escala completa (solo etiquetamos barras > 1.35 para no rozar la línea Dummy)
df_plot_s4.plot(kind="bar", ax=axes[0], color=colores_m, width=0.78)
axes[0].axhline(mse_d, color="black", linestyle="--", linewidth=1.0, label=f"Dummy ({mse_d:.3f})")
axes[0].set_ylim(0, max(df_plot_s4.to_numpy().max(), mse_d) * 1.15)
axes[0].set_xticklabels(df_plot_s4.index, rotation=0)
axes[0].set_xlabel("Subconjunto de variables")
axes[0].set_ylabel("MSE medio (RepeatedKFold 5X5)")
axes[0].set_title("MSE de validación — escala completa")
axes[0].legend(fontsize=8, loc="upper right")
for cont in axes[0].containers:
    for bar in cont:
        h = bar.get_height()
        if h > 1.35:
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.05, f"{h:.3f}",
                         ha="center", va="bottom", fontsize=7.5)

# Panel 2: zoom con etiquetas en todas las barras
df_plot_s4.plot(kind="bar", ax=axes[1], color=colores_m, width=0.78)
axes[1].axhline(mse_d, color="black", linestyle="--", linewidth=1.0, label=f"Dummy ({mse_d:.3f})")
axes[1].set_ylim(y_lo, y_hi)
axes[1].set_xticklabels(df_plot_s4.index, rotation=0)
axes[1].set_xlabel("Subconjunto de variables")
axes[1].set_ylabel("MSE medio (RepeatedKFold 5X5)")
axes[1].set_title(f"MSE de validación — zoom [{y_lo:.2f}, {y_hi:.2f}]")
axes[1].legend(fontsize=8, loc="upper right")
offset = (y_hi - y_lo) * 0.015
for cont in axes[1].containers:
    for bar in cont:
        h = bar.get_height()
        xp = bar.get_x() + bar.get_width() / 2
        if h > y_hi:
            axes[1].text(xp, y_hi - (y_hi - y_lo) * 0.03, f"↑ {h:.3f}",
                         ha="center", va="top", fontsize=7, color="white",
                         bbox=dict(boxstyle="round,pad=0.15", facecolor="#495057", edgecolor="none"))
        else:
            axes[1].text(xp, h + offset, f"{h:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)

plt.tight_layout(w_pad=2.4)
plt.show()
```


    
![png](2_3_regularizacion_files/2_3_regularizacion_12_0.png)
    


## 5. Comparación de coeficientes, significado de $w_j = 0$

Comparamos los coeficientes ajustados sobre `train.csv` entre `LinearRegression`, `Ridge`, `ElasticNet` y `Lasso` en **`original` (29 variables)** y **`vif10` (15 variables)**, y comprobamos la estabilidad de la selección de variables en los 25 *folds* de `RepeatedKFold 5X5` (manteniendo fijos los hiperparámetros óptimos de la sección 2).

### ¿Qué implica que el coeficiente de una variable sea exactamente cero ($w_j = 0$)?

- **En la predicción:** la variable $x_j$ queda **excluida del modelo lineal** ($\hat{y}$ no varía al cambiar $x_j$). Esto ocurre en `Lasso` y `ElasticNet` debido a la geometría de la penalización $L_1$, que presenta vértices sobre los ejes y empuja los coeficientes pequeños a cero exacto; en cambio, `Ridge` ($L_2$) solo encoge de forma suave sin anular ningún peso.
- **No implica necesariamente que el descriptor sea irrelevante:** en presencia de multicolinealidad (como ocurre en `original`), un cero significa que la variable resulta **redundante una vez incluidas las demás** o que su aporte lineal neto no supera el umbral de penalización $\alpha$ —por ejemplo, `AtomN` (`corr_pIC50 = 0.2189`) y `HeteroAtoms` (`0.2168`) quedan anuladas en el `100%` y `92%` de los *folds* por `Lasso`—. De dos descriptores muy correlacionados, `Lasso` tiende a conservar uno y anular el otro (decisión que puede cambiar entre particiones), mientras que `ElasticNet` favorece retener grupos correlacionados y `Ridge` reparte el peso entre ambos. De hecho, en `vif10`, donde ya no hay multicolinealidad fuerte, ni `Lasso` ni `ElasticNet` necesitan anular ninguna variable en su óptimo.
- **Beneficio y riesgo:** obtener ceros produce modelos más compactos (*dispersos*) e interpretables, pero si $\alpha$ crece demasiado o se eliminan variables complementarias que sí aportaban señal en conjunto, aumenta el sesgo y empeora el error de validación (como vimos al comparar `Lasso` frente a `Ridge`).


```python
from sklearn.model_selection import cross_val_predict, cross_validate

from evaluation import KF_RESIDUOS, graficar_residuos

NOMBRES_M = ["LinearRegression", "Ridge", "ElasticNet", "Lasso"]

def obtener_coefs_conjunto(nombre_conj):
    cols = CONJUNTOS[nombre_conj]
    coefs_dict = {}
    resumen = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for m_name in NOMBRES_M:
            pipe = construir_pipeline(nombre_conj, modelo=crear_modelo_optimo(nombre_conj, m_name))
            pipe.fit(X, y)
            est = pipe.named_steps["modelo"]
            w = np.where(est.coef_ == 0.0, 0.0, est.coef_)
            coefs_dict[m_name] = w
            resumen.append({
                "conjunto": nombre_conj,
                "modelo": m_name,
                "intercepto": est.intercept_,
                "n_activas": np.sum(w != 0.0),
                "n_ceros": np.sum(w == 0.0),
                "norma_L1": np.sum(np.abs(w)),
                "norma_L2": np.linalg.norm(w),
                "max_abs_coef": np.max(np.abs(w)),
            })
    df_c = pd.DataFrame(coefs_dict, index=cols)
    df_c.index.name = "descriptor"
    return df_c, pd.DataFrame(resumen)

coefs_orig_df, resumen_orig = obtener_coefs_conjunto("original")
coefs_vif_df, resumen_vif = obtener_coefs_conjunto("vif10")

# Correlación marginal de Pearson con pIC50 en 'original' (reutilizando X_orig_std de la sección 3)
coefs_orig_df["corr_pIC50"] = np.corrcoef(X_orig_std.T, y)[-1, :-1]

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for col_pct, mod_name in (("%_cero_ENet_CV", "ElasticNet"), ("%_cero_Lasso_CV", "Lasso")):
        pipe_cv = construir_pipeline("original", modelo=crear_modelo_optimo("original", mod_name))
        res_cv = cross_validate(pipe_cv, X, y, cv=CV, return_estimator=True, n_jobs=-1)
        coefs_cv = np.array([e.named_steps["modelo"].coef_ for e in res_cv["estimator"]])
        coefs_orig_df[col_pct] = 100.0 * np.mean(coefs_cv == 0.0, axis=0)

print("Resumen de magnitud y dispersión de coeficientes (train completo):")
display(pd.concat([resumen_orig, resumen_vif], ignore_index=True))

print("\nCoeficientes en 'original' (29 vars, ordenados por |Ridge|) y % de folds con w=0:")
display(coefs_orig_df.sort_values("Ridge", key=np.abs, ascending=False))

print("\nDescriptores anulados (w=0) por Lasso o ElasticNet en 'original' (train completo):")
mask_cero = (coefs_orig_df["Lasso"] == 0.0) | (coefs_orig_df["ElasticNet"] == 0.0)
display(
    coefs_orig_df.loc[mask_cero, ["corr_pIC50", "Ridge", "ElasticNet", "Lasso", "%_cero_ENet_CV", "%_cero_Lasso_CV"]]
    .sort_values("%_cero_Lasso_CV", ascending=False)
)

print("\nCoeficientes en 'vif10' (15 vars, ordenados por |LinearRegression|):")
display(coefs_vif_df.sort_values("LinearRegression", key=np.abs, ascending=False))
```

    Resumen de magnitud y dispersión de coeficientes (train completo):
    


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
      <th>modelo</th>
      <th>intercepto</th>
      <th>n_activas</th>
      <th>n_ceros</th>
      <th>norma_L1</th>
      <th>norma_L2</th>
      <th>max_abs_coef</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>original</td>
      <td>LinearRegression</td>
      <td>6.3949</td>
      <td>29</td>
      <td>0</td>
      <td>18.9865</td>
      <td>5.2807</td>
      <td>3.1814</td>
    </tr>
    <tr>
      <th>1</th>
      <td>original</td>
      <td>Ridge</td>
      <td>6.3949</td>
      <td>29</td>
      <td>0</td>
      <td>4.1186</td>
      <td>0.8886</td>
      <td>0.3413</td>
    </tr>
    <tr>
      <th>2</th>
      <td>original</td>
      <td>ElasticNet</td>
      <td>6.3949</td>
      <td>19</td>
      <td>10</td>
      <td>2.2006</td>
      <td>0.5944</td>
      <td>0.2638</td>
    </tr>
    <tr>
      <th>3</th>
      <td>original</td>
      <td>Lasso</td>
      <td>6.3949</td>
      <td>15</td>
      <td>14</td>
      <td>2.1652</td>
      <td>0.6402</td>
      <td>0.3075</td>
    </tr>
    <tr>
      <th>4</th>
      <td>vif10</td>
      <td>LinearRegression</td>
      <td>6.3949</td>
      <td>15</td>
      <td>0</td>
      <td>2.7656</td>
      <td>0.8150</td>
      <td>0.3632</td>
    </tr>
    <tr>
      <th>5</th>
      <td>vif10</td>
      <td>Ridge</td>
      <td>6.3949</td>
      <td>15</td>
      <td>0</td>
      <td>2.2198</td>
      <td>0.6478</td>
      <td>0.2912</td>
    </tr>
    <tr>
      <th>6</th>
      <td>vif10</td>
      <td>ElasticNet</td>
      <td>6.3949</td>
      <td>15</td>
      <td>0</td>
      <td>2.1508</td>
      <td>0.6374</td>
      <td>0.2922</td>
    </tr>
    <tr>
      <th>7</th>
      <td>vif10</td>
      <td>Lasso</td>
      <td>6.3949</td>
      <td>15</td>
      <td>0</td>
      <td>2.3225</td>
      <td>0.7001</td>
      <td>0.3275</td>
    </tr>
  </tbody>
</table>
</div>


    
    Coeficientes en 'original' (29 vars, ordenados por |Ridge|) y % de folds con w=0:
    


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
      <th>LinearRegression</th>
      <th>Ridge</th>
      <th>ElasticNet</th>
      <th>Lasso</th>
      <th>corr_pIC50</th>
      <th>%_cero_ENet_CV</th>
      <th>%_cero_Lasso_CV</th>
    </tr>
    <tr>
      <th>descriptor</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>HBD</th>
      <td>0.7262</td>
      <td>0.3413</td>
      <td>0.2157</td>
      <td>0.2175</td>
      <td>0.1605</td>
      <td>0.0000</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>BalabanJ</th>
      <td>-0.3532</td>
      <td>-0.3209</td>
      <td>-0.2638</td>
      <td>-0.3075</td>
      <td>-0.2184</td>
      <td>0.0000</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>HBA</th>
      <td>0.3761</td>
      <td>0.2833</td>
      <td>0.2079</td>
      <td>0.2410</td>
      <td>0.2302</td>
      <td>0.0000</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>SaturatedRings</th>
      <td>-0.3439</td>
      <td>-0.2253</td>
      <td>-0.1555</td>
      <td>-0.1759</td>
      <td>0.1760</td>
      <td>0.0000</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>AtomO</th>
      <td>-0.4774</td>
      <td>-0.2237</td>
      <td>-0.1816</td>
      <td>-0.1961</td>
      <td>-0.0714</td>
      <td>0.0000</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>RotatableBonds</th>
      <td>-0.3474</td>
      <td>-0.2227</td>
      <td>-0.1548</td>
      <td>-0.1672</td>
      <td>0.0666</td>
      <td>0.0000</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>NOCount</th>
      <td>0.2390</td>
      <td>-0.1984</td>
      <td>-0.1012</td>
      <td>-0.0935</td>
      <td>0.1655</td>
      <td>0.0000</td>
      <td>20.0000</td>
    </tr>
    <tr>
      <th>AtomS</th>
      <td>0.2749</td>
      <td>0.1891</td>
      <td>0.1863</td>
      <td>0.1896</td>
      <td>0.1720</td>
      <td>0.0000</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>LogP</th>
      <td>-0.3633</td>
      <td>-0.1887</td>
      <td>-0.1090</td>
      <td>-0.0875</td>
      <td>-0.0429</td>
      <td>0.0000</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>AliphaticRings</th>
      <td>0.2769</td>
      <td>0.1746</td>
      <td>0.1461</td>
      <td>0.1525</td>
      <td>0.2121</td>
      <td>0.0000</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>MW</th>
      <td>0.9680</td>
      <td>0.1629</td>
      <td>0.0601</td>
      <td>0.0000</td>
      <td>0.1808</td>
      <td>0.0000</td>
      <td>56.0000</td>
    </tr>
    <tr>
      <th>NHOHCount</th>
      <td>-0.7736</td>
      <td>-0.1573</td>
      <td>-0.0095</td>
      <td>0.0000</td>
      <td>0.1289</td>
      <td>32.0000</td>
      <td>68.0000</td>
    </tr>
    <tr>
      <th>HeteroAtoms</th>
      <td>-2.5837</td>
      <td>-0.1441</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>0.2168</td>
      <td>64.0000</td>
      <td>92.0000</td>
    </tr>
    <tr>
      <th>BertzCT</th>
      <td>-0.3414</td>
      <td>-0.1320</td>
      <td>-0.0606</td>
      <td>0.0000</td>
      <td>0.0431</td>
      <td>4.0000</td>
      <td>72.0000</td>
    </tr>
    <tr>
      <th>TPSA</th>
      <td>0.7481</td>
      <td>0.1245</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>0.1443</td>
      <td>64.0000</td>
      <td>100.0000</td>
    </tr>
    <tr>
      <th>AromaticRings</th>
      <td>-0.0044</td>
      <td>-0.1234</td>
      <td>-0.1113</td>
      <td>-0.1525</td>
      <td>-0.0746</td>
      <td>0.0000</td>
      <td>4.0000</td>
    </tr>
    <tr>
      <th>AtomCl</th>
      <td>0.2071</td>
      <td>0.1162</td>
      <td>0.0959</td>
      <td>0.0996</td>
      <td>0.0851</td>
      <td>0.0000</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>AromaticHeterocycles</th>
      <td>0.2650</td>
      <td>0.1155</td>
      <td>0.0208</td>
      <td>0.0020</td>
      <td>0.0660</td>
      <td>20.0000</td>
      <td>48.0000</td>
    </tr>
    <tr>
      <th>LabuteASA</th>
      <td>1.9232</td>
      <td>0.1014</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>0.1654</td>
      <td>64.0000</td>
      <td>96.0000</td>
    </tr>
    <tr>
      <th>ExactMW</th>
      <td>-0.3747</td>
      <td>0.1007</td>
      <td>0.0296</td>
      <td>0.0000</td>
      <td>0.1821</td>
      <td>16.0000</td>
      <td>100.0000</td>
    </tr>
    <tr>
      <th>Heterocycles</th>
      <td>-0.2734</td>
      <td>-0.0827</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>0.1160</td>
      <td>60.0000</td>
      <td>88.0000</td>
    </tr>
    <tr>
      <th>AtomF</th>
      <td>0.4881</td>
      <td>0.0712</td>
      <td>0.0347</td>
      <td>0.0297</td>
      <td>0.0272</td>
      <td>4.0000</td>
      <td>16.0000</td>
    </tr>
    <tr>
      <th>MR</th>
      <td>-0.2241</td>
      <td>-0.0686</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>0.1421</td>
      <td>80.0000</td>
      <td>100.0000</td>
    </tr>
    <tr>
      <th>FractionCSP3</th>
      <td>-0.0349</td>
      <td>0.0662</td>
      <td>0.0563</td>
      <td>0.0530</td>
      <td>0.2231</td>
      <td>8.0000</td>
      <td>36.0000</td>
    </tr>
    <tr>
      <th>HeavyAtoms</th>
      <td>1.3128</td>
      <td>-0.0648</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>0.1462</td>
      <td>52.0000</td>
      <td>88.0000</td>
    </tr>
    <tr>
      <th>ValenceElectrons</th>
      <td>1.0658</td>
      <td>0.0622</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>0.1679</td>
      <td>88.0000</td>
      <td>96.0000</td>
    </tr>
    <tr>
      <th>AtomN</th>
      <td>-0.2565</td>
      <td>-0.0340</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>0.2189</td>
      <td>96.0000</td>
      <td>100.0000</td>
    </tr>
    <tr>
      <th>Rings</th>
      <td>0.1819</td>
      <td>0.0210</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>0.0840</td>
      <td>100.0000</td>
      <td>100.0000</td>
    </tr>
    <tr>
      <th>AtomC</th>
      <td>-3.1814</td>
      <td>-0.0018</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>0.0792</td>
      <td>76.0000</td>
      <td>100.0000</td>
    </tr>
  </tbody>
</table>
</div>


    
    Descriptores anulados (w=0) por Lasso o ElasticNet en 'original' (train completo):
    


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
      <th>corr_pIC50</th>
      <th>Ridge</th>
      <th>ElasticNet</th>
      <th>Lasso</th>
      <th>%_cero_ENet_CV</th>
      <th>%_cero_Lasso_CV</th>
    </tr>
    <tr>
      <th>descriptor</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Rings</th>
      <td>0.0840</td>
      <td>0.0210</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>100.0000</td>
      <td>100.0000</td>
    </tr>
    <tr>
      <th>AtomC</th>
      <td>0.0792</td>
      <td>-0.0018</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>76.0000</td>
      <td>100.0000</td>
    </tr>
    <tr>
      <th>ExactMW</th>
      <td>0.1821</td>
      <td>0.1007</td>
      <td>0.0296</td>
      <td>0.0000</td>
      <td>16.0000</td>
      <td>100.0000</td>
    </tr>
    <tr>
      <th>TPSA</th>
      <td>0.1443</td>
      <td>0.1245</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>64.0000</td>
      <td>100.0000</td>
    </tr>
    <tr>
      <th>MR</th>
      <td>0.1421</td>
      <td>-0.0686</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>80.0000</td>
      <td>100.0000</td>
    </tr>
    <tr>
      <th>AtomN</th>
      <td>0.2189</td>
      <td>-0.0340</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>96.0000</td>
      <td>100.0000</td>
    </tr>
    <tr>
      <th>LabuteASA</th>
      <td>0.1654</td>
      <td>0.1014</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>64.0000</td>
      <td>96.0000</td>
    </tr>
    <tr>
      <th>ValenceElectrons</th>
      <td>0.1679</td>
      <td>0.0622</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>88.0000</td>
      <td>96.0000</td>
    </tr>
    <tr>
      <th>HeteroAtoms</th>
      <td>0.2168</td>
      <td>-0.1441</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>64.0000</td>
      <td>92.0000</td>
    </tr>
    <tr>
      <th>Heterocycles</th>
      <td>0.1160</td>
      <td>-0.0827</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>60.0000</td>
      <td>88.0000</td>
    </tr>
    <tr>
      <th>HeavyAtoms</th>
      <td>0.1462</td>
      <td>-0.0648</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>52.0000</td>
      <td>88.0000</td>
    </tr>
    <tr>
      <th>BertzCT</th>
      <td>0.0431</td>
      <td>-0.1320</td>
      <td>-0.0606</td>
      <td>0.0000</td>
      <td>4.0000</td>
      <td>72.0000</td>
    </tr>
    <tr>
      <th>NHOHCount</th>
      <td>0.1289</td>
      <td>-0.1573</td>
      <td>-0.0095</td>
      <td>0.0000</td>
      <td>32.0000</td>
      <td>68.0000</td>
    </tr>
    <tr>
      <th>MW</th>
      <td>0.1808</td>
      <td>0.1629</td>
      <td>0.0601</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>56.0000</td>
    </tr>
  </tbody>
</table>
</div>


    
    Coeficientes en 'vif10' (15 vars, ordenados por |LinearRegression|):
    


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
      <th>LinearRegression</th>
      <th>Ridge</th>
      <th>ElasticNet</th>
      <th>Lasso</th>
    </tr>
    <tr>
      <th>descriptor</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>BalabanJ</th>
      <td>-0.3632</td>
      <td>-0.2912</td>
      <td>-0.2922</td>
      <td>-0.3275</td>
    </tr>
    <tr>
      <th>HBD</th>
      <td>0.3126</td>
      <td>0.2400</td>
      <td>0.2298</td>
      <td>0.2487</td>
    </tr>
    <tr>
      <th>SaturatedRings</th>
      <td>-0.2840</td>
      <td>-0.1955</td>
      <td>-0.1886</td>
      <td>-0.2225</td>
    </tr>
    <tr>
      <th>HBA</th>
      <td>0.2831</td>
      <td>0.2051</td>
      <td>0.1987</td>
      <td>0.2241</td>
    </tr>
    <tr>
      <th>RotatableBonds</th>
      <td>-0.2339</td>
      <td>-0.1778</td>
      <td>-0.1784</td>
      <td>-0.2056</td>
    </tr>
    <tr>
      <th>AtomS</th>
      <td>0.2247</td>
      <td>0.2116</td>
      <td>0.2081</td>
      <td>0.2107</td>
    </tr>
    <tr>
      <th>AtomO</th>
      <td>-0.2165</td>
      <td>-0.2041</td>
      <td>-0.2103</td>
      <td>-0.2253</td>
    </tr>
    <tr>
      <th>AromaticRings</th>
      <td>-0.2100</td>
      <td>-0.1593</td>
      <td>-0.1635</td>
      <td>-0.1933</td>
    </tr>
    <tr>
      <th>AliphaticRings</th>
      <td>0.1871</td>
      <td>0.1575</td>
      <td>0.1532</td>
      <td>0.1619</td>
    </tr>
    <tr>
      <th>TPSA</th>
      <td>-0.1363</td>
      <td>-0.0587</td>
      <td>-0.0386</td>
      <td>-0.0461</td>
    </tr>
    <tr>
      <th>AtomCl</th>
      <td>0.1023</td>
      <td>0.1038</td>
      <td>0.1003</td>
      <td>0.0958</td>
    </tr>
    <tr>
      <th>LogP</th>
      <td>-0.0921</td>
      <td>-0.0897</td>
      <td>-0.0820</td>
      <td>-0.0738</td>
    </tr>
    <tr>
      <th>FractionCSP3</th>
      <td>0.0505</td>
      <td>0.0637</td>
      <td>0.0587</td>
      <td>0.0489</td>
    </tr>
    <tr>
      <th>AtomF</th>
      <td>0.0424</td>
      <td>0.0469</td>
      <td>0.0417</td>
      <td>0.0349</td>
    </tr>
    <tr>
      <th>AromaticHeterocycles</th>
      <td>0.0269</td>
      <td>0.0149</td>
      <td>0.0067</td>
      <td>0.0037</td>
    </tr>
  </tbody>
</table>
</div>



```python

```


    
![png](2_3_regularizacion_files/2_3_regularizacion_15_0.png)
    



```python
fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.6))

# Panel 1: 'original' sin LinearRegression para no aplastar la escala (AtomC = -3.18)
df_plot_orig = coefs_orig_df[["Ridge", "ElasticNet", "Lasso"]].sort_values(
    "Ridge", key=np.abs, ascending=False
)
df_plot_orig.plot(
    kind="barh", ax=axes[0], width=0.78,
    color=["#2b5c8f", "#2a9d8f", "#e07a5f"],
)
axes[0].invert_yaxis()
axes[0].axvline(0, color="black", linewidth=0.8)
axes[0].set_title("original (29 vars) — sin LinearRegression por escala")
axes[0].set_xlabel("Coeficiente estandarizado")
axes[0].set_ylabel("")
axes[0].legend(fontsize=8.5)

# Panel 2: 'vif10' con los 4 modelos (escala comparable)
df_plot_vif = coefs_vif_df[NOMBRES_M].sort_values(
    "LinearRegression", key=np.abs, ascending=False
)
df_plot_vif.plot(
    kind="barh", ax=axes[1], width=0.78,
    color=["#6c757d", "#2b5c8f", "#2a9d8f", "#e07a5f"],
)
axes[1].invert_yaxis()
axes[1].axvline(0, color="black", linewidth=0.8)
axes[1].set_title("vif10 (15 vars) — los 4 modelos")
axes[1].set_xlabel("Coeficiente estandarizado")
axes[1].set_ylabel("")
axes[1].legend(fontsize=8.5)

fig.suptitle("Comparación de coeficientes estandarizados (train completo)", fontsize=12.5)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()
```


    
![png](2_3_regularizacion_files/2_3_regularizacion_16_0.png)
    


## 6. (Extra) Regularización sobre PCA (`80%`, `90%` y `95%`)

Para mantener la coherencia con lo indicado en la sección 1.6 del preprocesamiento (evaluar el efecto de `pca` en todos los modelos), probamos `Ridge`, `ElasticNet` y `Lasso` sobre las proyecciones PCA de `original` al **80%**, **90%** y **95%** de varianza explicada mediante `crear_pipeline(pca=PCA(n_components=u), ...)`.

Esta comprobación es independiente del análisis principal de selección de variables de las secciones 3 y 5, ya que sobre componentes principales un coeficiente cero anula una combinación lineal ortogonal de los 29 descriptores y no una variable molecular concreta.


```python
from sklearn.decomposition import PCA

umbrales_pca = (0.80, 0.90, 0.95)

resultados_pca_reg = []
refs_pca_reg = [
    res_dummy,
    res_reg_map[("vif10", "Ridge")],
    res_reg_map[("original", "Ridge")],
]

info_pca_reg = []
coefs_pca95 = {}

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    with TemporaryDirectory() as cache_dir:
        for u in umbrales_pca:
            pct = int(u * 100)

            # Referencia lineal sin regularizar en este umbral (no se exporta a 2_3_pca.csv)
            refs_pca_reg.append(
                evaluar_modelo(
                    f"LinearRegression [PCA {pct}%]",
                    crear_pipeline(pca=PCA(n_components=u), modelo=LinearRegression()),
                    X, y,
                )
            )

            for nombre_mod, modelo_base, param_grid, _ in configs_modelos:
                pipe_gs = Pipeline(
                    crear_pipeline(pca=PCA(n_components=u), modelo=modelo_base).steps,
                    memory=cache_dir,
                )
                gs_u = GridSearchCV(
                    pipe_gs,
                    param_grid=param_grid,
                    cv=CV,
                    scoring="neg_mean_squared_error",
                    n_jobs=-1,
                    refit=True,
                )
                gs_u.fit(X, y)

                best_a = gs_u.best_params_["modelo__alpha"]
                best_l1 = gs_u.best_params_.get("modelo__l1_ratio")
                if nombre_mod == "ElasticNet":
                    etq = f"ElasticNet [PCA {pct}%] (alpha={best_a:.3g}, l1={best_l1:g})"
                else:
                    etq = f"{nombre_mod} [PCA {pct}%] (alpha={best_a:.3g})"

                # Pipeline sin ruta temporal de memory para evaluar de forma limpia
                pipe_eval = Pipeline(gs_u.best_estimator_.steps)
                res_u = evaluar_modelo(etq, pipe_eval, X, y)
                resultados_pca_reg.append(res_u)

                est_u = gs_u.best_estimator_.named_steps["modelo"]
                w_u = np.where(est_u.coef_ == 0.0, 0.0, est_u.coef_)
                info_pca_reg.append({
                    "modelo": etq,
                    "k_train": gs_u.best_estimator_.named_steps["pca"].n_components_,
                    "n_activas": np.sum(w_u != 0.0),
                    "n_ceros": np.sum(w_u == 0.0),
                    "mse_val": res_u["mse_val"],
                })
                if pct == 95:
                    coefs_pca95[nombre_mod] = w_u

ruta_pca_reg = guardar_resultados(resultados_pca_reg, "2_3_pca.csv")
print(f"Resultados PCA regularizados guardados en: {ruta_pca_reg}\n")

print("Comparativa regularización + PCA (80%, 90%, 95%) vs. referencias sin PCA:")
comp_pca_reg_df = tabla_iteraciones(refs_pca_reg + resultados_pca_reg, referencia="DummyRegressor (media)")
comp_pca_reg_df["gap_mse"] = comp_pca_reg_df["mse_val"] - comp_pca_reg_df["mse_train"]
display(comp_pca_reg_df)

print("\nComponentes retenidos y activos (ajuste en train completo):")
display(pd.DataFrame(info_pca_reg).sort_values("mse_val").reset_index(drop=True))

print("\nCoeficientes en PCA 95% (para ver qué componentes apaga Lasso/ElasticNet):")
n_pc95 = len(next(iter(coefs_pca95.values())))
display(pd.DataFrame(coefs_pca95, index=[f"PC{i+1}" for i in range(n_pc95)]))
```

    Resultados PCA regularizados guardados en: resultados\2_3_pca.csv
    
    Comparativa regularización + PCA (80%, 90%, 95%) vs. referencias sin PCA:
    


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
      <th>1</th>
      <td>Ridge [original] (alpha=14.7)</td>
      <td>0.9509</td>
      <td>1.0845</td>
      <td>0.1078</td>
      <td>1.0853</td>
      <td>0.1614</td>
      <td>0.9751</td>
      <td>1.0401</td>
      <td>0.7831</td>
      <td>0.8366</td>
      <td>0.2441</td>
      <td>0.1253</td>
      <td>-0.1842</td>
      <td>0.1336</td>
    </tr>
    <tr>
      <th>2</th>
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
      <th>3</th>
      <td>ElasticNet [PCA 95%] (alpha=0.154, l1=0.1)</td>
      <td>1.0712</td>
      <td>1.1460</td>
      <td>0.0939</td>
      <td>1.1369</td>
      <td>0.1147</td>
      <td>1.0349</td>
      <td>1.0696</td>
      <td>0.8377</td>
      <td>0.8677</td>
      <td>0.1486</td>
      <td>0.0764</td>
      <td>-0.1227</td>
      <td>0.0748</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Lasso [PCA 95%] (alpha=0.0518)</td>
      <td>1.0810</td>
      <td>1.1464</td>
      <td>0.0906</td>
      <td>1.1282</td>
      <td>0.1134</td>
      <td>1.0397</td>
      <td>1.0699</td>
      <td>0.8415</td>
      <td>0.8669</td>
      <td>0.1407</td>
      <td>0.0762</td>
      <td>-0.1222</td>
      <td>0.0654</td>
    </tr>
    <tr>
      <th>5</th>
      <td>LinearRegression [PCA 95%]</td>
      <td>1.0649</td>
      <td>1.1506</td>
      <td>0.1045</td>
      <td>1.1375</td>
      <td>0.1833</td>
      <td>1.0319</td>
      <td>1.0715</td>
      <td>0.8333</td>
      <td>0.8680</td>
      <td>0.1535</td>
      <td>0.0722</td>
      <td>-0.1181</td>
      <td>0.0857</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Ridge [PCA 80%] (alpha=316)</td>
      <td>1.1476</td>
      <td>1.1885</td>
      <td>0.0888</td>
      <td>1.1556</td>
      <td>0.0899</td>
      <td>1.0712</td>
      <td>1.0894</td>
      <td>0.8711</td>
      <td>0.8867</td>
      <td>0.0878</td>
      <td>0.0428</td>
      <td>-0.0802</td>
      <td>0.0409</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Ridge [PCA 90%] (alpha=464)</td>
      <td>1.1434</td>
      <td>1.1903</td>
      <td>0.0861</td>
      <td>1.1611</td>
      <td>0.0764</td>
      <td>1.0693</td>
      <td>1.0903</td>
      <td>0.8677</td>
      <td>0.8858</td>
      <td>0.0911</td>
      <td>0.0414</td>
      <td>-0.0783</td>
      <td>0.0469</td>
    </tr>
    <tr>
      <th>8</th>
      <td>ElasticNet [PCA 80%] (alpha=0.365, l1=0.1)</td>
      <td>1.1471</td>
      <td>1.1906</td>
      <td>0.0895</td>
      <td>1.1535</td>
      <td>0.0912</td>
      <td>1.0710</td>
      <td>1.0904</td>
      <td>0.8714</td>
      <td>0.8880</td>
      <td>0.0883</td>
      <td>0.0411</td>
      <td>-0.0781</td>
      <td>0.0435</td>
    </tr>
    <tr>
      <th>9</th>
      <td>Lasso [PCA 80%] (alpha=0.0373)</td>
      <td>1.1446</td>
      <td>1.1920</td>
      <td>0.0912</td>
      <td>1.1606</td>
      <td>0.1047</td>
      <td>1.0698</td>
      <td>1.0910</td>
      <td>0.8714</td>
      <td>0.8899</td>
      <td>0.0902</td>
      <td>0.0399</td>
      <td>-0.0766</td>
      <td>0.0474</td>
    </tr>
    <tr>
      <th>10</th>
      <td>LinearRegression [PCA 80%]</td>
      <td>1.1422</td>
      <td>1.1948</td>
      <td>0.0949</td>
      <td>1.1723</td>
      <td>0.1157</td>
      <td>1.0687</td>
      <td>1.0922</td>
      <td>0.8720</td>
      <td>0.8938</td>
      <td>0.0921</td>
      <td>0.0373</td>
      <td>-0.0738</td>
      <td>0.0527</td>
    </tr>
    <tr>
      <th>11</th>
      <td>ElasticNet [PCA 90%] (alpha=0.562, l1=0.1)</td>
      <td>1.1472</td>
      <td>1.1954</td>
      <td>0.0859</td>
      <td>1.1637</td>
      <td>0.0766</td>
      <td>1.0710</td>
      <td>1.0927</td>
      <td>0.8697</td>
      <td>0.8882</td>
      <td>0.0882</td>
      <td>0.0374</td>
      <td>-0.0733</td>
      <td>0.0482</td>
    </tr>
    <tr>
      <th>12</th>
      <td>Lasso [PCA 90%] (alpha=0.072)</td>
      <td>1.1455</td>
      <td>1.1979</td>
      <td>0.0864</td>
      <td>1.1600</td>
      <td>0.0898</td>
      <td>1.0702</td>
      <td>1.0938</td>
      <td>0.8697</td>
      <td>0.8899</td>
      <td>0.0895</td>
      <td>0.0353</td>
      <td>-0.0708</td>
      <td>0.0523</td>
    </tr>
    <tr>
      <th>13</th>
      <td>LinearRegression [PCA 90%]</td>
      <td>1.1300</td>
      <td>1.2065</td>
      <td>0.0907</td>
      <td>1.1925</td>
      <td>0.1170</td>
      <td>1.0630</td>
      <td>1.0977</td>
      <td>0.8640</td>
      <td>0.8951</td>
      <td>0.1018</td>
      <td>0.0278</td>
      <td>-0.0621</td>
      <td>0.0765</td>
    </tr>
    <tr>
      <th>14</th>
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


    
    Componentes retenidos y activos (ajuste en train completo):
    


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
      <th>k_train</th>
      <th>n_activas</th>
      <th>n_ceros</th>
      <th>mse_val</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Ridge [PCA 95%] (alpha=100)</td>
      <td>10</td>
      <td>10</td>
      <td>0</td>
      <td>1.1441</td>
    </tr>
    <tr>
      <th>1</th>
      <td>ElasticNet [PCA 95%] (alpha=0.154, l1=0.1)</td>
      <td>10</td>
      <td>10</td>
      <td>0</td>
      <td>1.1460</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Lasso [PCA 95%] (alpha=0.0518)</td>
      <td>10</td>
      <td>8</td>
      <td>2</td>
      <td>1.1464</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Ridge [PCA 80%] (alpha=316)</td>
      <td>5</td>
      <td>5</td>
      <td>0</td>
      <td>1.1885</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Ridge [PCA 90%] (alpha=464)</td>
      <td>8</td>
      <td>8</td>
      <td>0</td>
      <td>1.1903</td>
    </tr>
    <tr>
      <th>5</th>
      <td>ElasticNet [PCA 80%] (alpha=0.365, l1=0.1)</td>
      <td>5</td>
      <td>5</td>
      <td>0</td>
      <td>1.1906</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Lasso [PCA 80%] (alpha=0.0373)</td>
      <td>5</td>
      <td>4</td>
      <td>1</td>
      <td>1.1920</td>
    </tr>
    <tr>
      <th>7</th>
      <td>ElasticNet [PCA 90%] (alpha=0.562, l1=0.1)</td>
      <td>8</td>
      <td>6</td>
      <td>2</td>
      <td>1.1954</td>
    </tr>
    <tr>
      <th>8</th>
      <td>Lasso [PCA 90%] (alpha=0.072)</td>
      <td>8</td>
      <td>4</td>
      <td>4</td>
      <td>1.1979</td>
    </tr>
  </tbody>
</table>
</div>


    
    Coeficientes en PCA 95% (para ver qué componentes apaga Lasso/ElasticNet):
    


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
      <th>Ridge</th>
      <th>Lasso</th>
      <th>ElasticNet</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>PC1</th>
      <td>0.0619</td>
      <td>0.0590</td>
      <td>0.0613</td>
    </tr>
    <tr>
      <th>PC2</th>
      <td>0.0360</td>
      <td>0.0259</td>
      <td>0.0334</td>
    </tr>
    <tr>
      <th>PC3</th>
      <td>0.0932</td>
      <td>0.0843</td>
      <td>0.0919</td>
    </tr>
    <tr>
      <th>PC4</th>
      <td>0.0923</td>
      <td>0.0798</td>
      <td>0.0904</td>
    </tr>
    <tr>
      <th>PC5</th>
      <td>-0.0203</td>
      <td>0.0000</td>
      <td>-0.0127</td>
    </tr>
    <tr>
      <th>PC6</th>
      <td>0.0364</td>
      <td>0.0016</td>
      <td>0.0282</td>
    </tr>
    <tr>
      <th>PC7</th>
      <td>0.0405</td>
      <td>0.0045</td>
      <td>0.0322</td>
    </tr>
    <tr>
      <th>PC8</th>
      <td>0.0590</td>
      <td>0.0201</td>
      <td>0.0512</td>
    </tr>
    <tr>
      <th>PC9</th>
      <td>0.2183</td>
      <td>0.2241</td>
      <td>0.2304</td>
    </tr>
    <tr>
      <th>PC10</th>
      <td>-0.0517</td>
      <td>0.0000</td>
      <td>-0.0353</td>
    </tr>
  </tbody>
</table>
</div>

