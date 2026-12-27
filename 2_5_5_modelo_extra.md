# 2.5 (Extra) Regresión con `ExtraTreesRegressor` y justificación

Este cuaderno documenta de forma limpia y reproducible la selección, ajuste y diagnóstico de **`ExtraTreesRegressor`** como modelo adicional a los tres obligatorios de las secciones 2.2–2.4.

De acuerdo con las normas de la competición de Kaggle (puntos 3.3 y 6.1–6.3), el uso de librerías estándar adicionales está permitido siempre que: (i) no se empleen datos externos ni etiquetas de `test.csv`, (ii) todo el preprocesamiento y la selección se realicen dentro del `Pipeline` en validación cruzada únicamente sobre `train.csv` (390 moléculas), y (iii) se reporten MSE, RMSE, MAE y $R^2$ bajo el mismo protocolo `RepeatedKFold 5×5`.

**Estructura del cuaderno:**
1. Justificación de la elección: comparativa entre familias no lineales.
2. Ajuste sistemático de `ExtraTreesRegressor` con `GridSearchCV`.
3. Convergencia en `n_estimators` y estabilidad frente a la semilla.
4. Evaluación formal y exportación (`resultados/2_5_extratrees.csv`).
5. Interpretabilidad (MDI vs. *Permutation Importance*), residuos y heteroscedasticidad.
6. Conclusiones y nota metodológica sobre optimismo en CV.


```python
import json
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, cross_val_predict, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from scipy.stats import spearmanr

from preprocessing import DataCleaner, crear_pipeline
from evaluation import (
    CV,
    KF_RESIDUOS,
    RANDOM_STATE,
    evaluar_modelo,
    graficar_residuos,
    guardar_resultados,
    tabla_iteraciones,
)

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
assert cols_original_pipe == subconjuntos["original"], (
    "El orden de columnas tras DataCleaner no coincide con subconjuntos['original']"
)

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
    prep = (
        crear_pipeline(eliminar_duplicadas=elim_dup)
        if estandarizar
        else crear_pipeline(escalador=None, eliminar_duplicadas=elim_dup)
    )
    pasos = [("prep", prep)]
    if nombre in ("sin_exactas", "vif10"):
        idxs = [CONJUNTOS["original"].index(c) for c in CONJUNTOS[nombre]]
        pasos.append(("seleccion", ColumnTransformer([("keep", "passthrough", idxs)])))
    if modelo is not None:
        pasos.append(("modelo", modelo))
    return Pipeline(pasos)

print(f"Filas: {len(y)} | Variables en train.csv: {X.shape[1]} | RANDOM_STATE = {RANDOM_STATE}")
for nombre, lista in CONJUNTOS.items():
    print(f"  {nombre}: {len(lista)} variables")
```

    Filas: 390 | Variables en train.csv: 32 | RANDOM_STATE = 42
      completo: 32 variables
      original: 29 variables
      sin_exactas: 25 variables
      vif10: 15 variables
    

## 1. Justificación de la elección: comparativa entre familias no lineales

En una exploración previa con la misma validación cruzada (`RepeatedKFold 5×5`) se evaluaron cuatro familias no lineales adicionales adecuadas: `GradientBoostingRegressor` (`GBR`), `RandomForestRegressor`, `SVR` (núcleo RBF) y `ExtraTreesRegressor`.

Aquí reproducimos únicamente el mejor representante de cada familia junto con las referencias obligatorias (`DummyRegressor`, `Ridge [vif10]` y `KNN [vif10]`) para dejar trazabilidad completa del criterio de selección. Se mantiene `StandardScaler` dentro de `crear_pipeline` en todos los casos: es imprescindible para `KNN` y `SVR`, para modelos basados en árboles (no altera el orden de valores ni la lógica de partición), garantizando además que `ImputadorEscalado` se ajuste sin fuga de datos dentro de cada *fold*.


```python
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

# Mejor representante de cada familia adicional (n_jobs=1 interno para evitar sobre-suscripción con CV)
familias_rep = [
    (
        "ExtraTrees [vif10] (n=250, d=None, leaf=1, mf=0.5)",
        "vif10",
        ExtraTreesRegressor(n_estimators=250, max_depth=None, min_samples_leaf=1, max_features=0.5, random_state=RANDOM_STATE, n_jobs=1),
    ),
    (
        "SVR [original] (RBF, C=2.0, gamma=0.1, eps=0.1)",
        "original",
        SVR(kernel="rbf", C=2.0, gamma=0.1, epsilon=0.1),
    ),
    (
        "RandomForest [vif10] (n=250, d=None, leaf=1, mf=sqrt)",
        "vif10",
        RandomForestRegressor(n_estimators=250, max_depth=None, min_samples_leaf=1, max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1),
    ),
    (
        "GBR [vif10] (d=5, leaf=2, sub=0.7, mf=sqrt, lr=0.03, n=400)",
        "vif10",
        GradientBoostingRegressor(
            loss="squared_error", learning_rate=0.03, n_estimators=400,
            max_depth=5, min_samples_leaf=2, subsample=0.7, max_features="sqrt",
            random_state=RANDOM_STATE,
        ),
    ),
]

t0 = time.perf_counter()
resultados_fam = [
    evaluar_modelo(etq, construir_pipeline(conj, modelo=mod), X, y)
    for etq, conj, mod in familias_rep
]

ruta_fam = guardar_resultados(resultados_fam, "2_5_familias_extra.csv")
print(f"Evaluación completada en {time.perf_counter() - t0:.1f}s | Guardado en: {ruta_fam}\n")

comp_fam_df = tabla_iteraciones(
    [res_dummy, res_ridge, res_knn] + resultados_fam,
    referencia="DummyRegressor (media)",
)
comp_fam_df["gap_mse"] = comp_fam_df["mse_val"] - comp_fam_df["mse_train"]
comp_fam_df["delta_vs_knn"] = comp_fam_df["mse_val"] - res_knn["mse_val"]
print("Comparativa entre familias (RepeatedKFold 5×5):")
display(comp_fam_df)

# Gráfico comparativo MSE medio ± std entre folds
df_plot_fam = comp_fam_df.sort_values("mse_val", ascending=True).reset_index(drop=True)
colores_bar = [
    "#2a9d8f" if "ExtraTrees" in m else
    ("#2b5c8f" if any(k in m for k in ("SVR", "RandomForest", "GBR")) else "#8d99ae")
    for m in df_plot_fam["modelo"]
]

fig, ax = plt.subplots(figsize=(10.8, 4.7))
ax.barh(
    df_plot_fam["modelo"], df_plot_fam["mse_val"],
    xerr=df_plot_fam["mse_val_std"], color=colores_bar, alpha=0.9,
    ecolor="#333333", capsize=3.5, height=0.62,
)
ax.invert_yaxis()
ax.axvline(res_knn["mse_val"], color="#d1495b", linestyle="--", linewidth=1.1, label=f"KNN [vif10] ({res_knn['mse_val']:.3f})")
ax.axvline(res_ridge["mse_val"], color="#6c757d", linestyle="-.", linewidth=1.0, label=f"Ridge [vif10] ({res_ridge['mse_val']:.3f})")

x_max_bar = float((df_plot_fam["mse_val"] + df_plot_fam["mse_val_std"]).max())
ax.set_xlim(0.60, x_max_bar + 0.30)
ax.set_xlabel("MSE medio de validación ± desviación estándar (RepeatedKFold 5×5)")
ax.set_ylabel("Modelo")
ax.set_title("Comparativa entre modelos obligatorios y representantes adicionales")
ax.legend(fontsize=8.2, loc="upper right")

for i, row in df_plot_fam.iterrows():
    ax.text(
        row["mse_val"] + row["mse_val_std"] + 0.014, i,
        f"{row['mse_val']:.4f} (R²={row['r2_val']:.3f})",
        va="center", fontsize=8.0,
    )

plt.tight_layout()
plt.show()
```

    Evaluación completada en 7.0s | Guardado en: resultados\2_5_familias_extra.csv
    
    Comparativa entre familias (RepeatedKFold 5×5):
    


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
      <td>-0.0795</td>
    </tr>
    <tr>
      <th>1</th>
      <td>SVR [original] (RBF, C=2.0, gamma=0.1, eps=0.1)</td>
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
      <td>-0.0434</td>
    </tr>
    <tr>
      <th>2</th>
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
      <td>-0.0431</td>
    </tr>
    <tr>
      <th>3</th>
      <td>GBR [vif10] (d=5, leaf=2, sub=0.7, mf=sqrt, lr...</td>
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
      <td>-0.0114</td>
    </tr>
    <tr>
      <th>4</th>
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



    
![png](2_5_5_modelo_extra_files/2_5_5_modelo_extra_3_2.png)
    

