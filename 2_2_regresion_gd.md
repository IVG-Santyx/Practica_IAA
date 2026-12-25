# 2.2 Model 1: regresión lineal propia con descenso del gradiente

Evaluamos los experimentos sobre los cuatro conjuntos de variables definidos para el proyecto:
- `completo`: todas las variables tras `DataCleaner(eliminar_duplicadas=False)`.
- `original`: salida de `DataCleaner()` (sin las columnas duplicadas).
- `sin_exactas`: subconjunto sin redundancias algebraicas exactas / casi exactas.
- `vif10`: subconjunto tras reducción iterativa por `VIF <= 10`.

Las listas de `original`, `sin_exactas` y `vif10` se cargan desde `resultados/subconjuntos_variables.json`.

**Estructura del cuaderno:**
1. Efecto de la estandarización y la tasa de aprendizaje.
2. Efecto del tamaño del lote (`batch_size`).
3. Ajuste de hiperparámetros con `GridSearchCV`.
4. Evaluación comparativa en validación cruzada (`RepeatedKFold 5×5`).
5. Comparación de coeficientes, predicciones y residuos.


```python
import json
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
    

## 1. Efecto de la estandarización y la tasa de aprendizaje

Comparamos la convergencia (MSE de entrenamiento por época, *full-batch*) con `StandardScaler` y en escala original (`escalador=None`) en los cuatro conjuntos de variables, probando distintas tasas de aprendizaje.

En ambos casos la imputación (`ImputadorEscalado`) calcula las distancias sobre datos estandarizados y devuelve los valores en su escala correspondiente, aislando así el efecto del escalado únicamente sobre el descenso del gradiente.

En la tabla, `mse_epoca_1` corresponde al MSE al final de la primera época (tras la primera actualización de pesos), y los ejes verticales de los gráficos están limitados para poder apreciar las curvas que no divergen.


```python
from linear_gd import LinearRegressionGD

def fmt_valor(val):
    if not np.isfinite(val):
        return "inf"
    if abs(val) >= 1000:
        return f"{val:.2e}"
    return f"{val:.3f}"

def calcular_estabilidad(X_mat):
    X_d = np.column_stack([np.ones(len(X_mat)), X_mat])
    sv = np.linalg.svd(X_d, compute_uv=False)
    lr_max = len(X_mat) / (sv[0] ** 2)
    cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else np.inf
    return float(lr_max), cond

N_ITER_EXP = 500
lrs_std = [0.001, 0.01, 0.05, 0.15]
lrs_raw = [1e-8, 1e-7, 5e-7, 1e-5, 0.01]  # incluye 0.01 para contrastar directamente con escalado
Y_LIM_STD = (0.5, 10.0)
Y_LIM_RAW = (0.5, 50.0)

fig, axes = plt.subplots(
    len(CONJUNTOS), 2, figsize=(13.5, 3.6 * len(CONJUNTOS)), sharex=True
)
filas_teo = []
filas_exp = []

for i, nombre in enumerate(CONJUNTOS):
    n_vars = len(CONJUNTOS[nombre])
    X_std_c = construir_pipeline(nombre, estandarizar=True).fit_transform(X)
    X_raw_c = construir_pipeline(nombre, estandarizar=False).fit_transform(X)

    config_escalado = [
        (axes[i, 0], X_std_c, lrs_std, "Sí (StandardScaler)", Y_LIM_STD),
        (axes[i, 1], X_raw_c, lrs_raw, "No (escala original)", Y_LIM_RAW),
    ]

    for ax, X_mat, lrs, etq_esc, ylim in config_escalado:
        lr_max_teo, cond_xd = calcular_estabilidad(X_mat)
        filas_teo.append({
            "conjunto": nombre,
            "n_vars": n_vars,
            "escalado": etq_esc,
            "cond_Xd": cond_xd,
            "lr_max_teorico": lr_max_teo,
        })

        for lr in lrs:
            modelo = LinearRegressionGD(lr=lr, n_iter=N_ITER_EXP, batch_size=None)
            with np.errstate(over="ignore", invalid="ignore"):
                modelo.fit(X_mat, y)

            mse_ep1 = modelo.cost_[0] if modelo.cost_ else np.nan
            mse_fin = modelo.cost_[-1] if (modelo.cost_ and not modelo.diverged_) else np.nan

            if modelo.diverged_:
                estado = "diverge (overflow)"
            elif np.isfinite(mse_fin) and mse_fin > mse_ep1:
                estado = f"diverge ({fmt_valor(mse_fin)})"
            else:
                estado = f"final={fmt_valor(mse_fin)}"

            if modelo.cost_:
                epocas = np.arange(1, len(modelo.cost_) + 1)
                ax.plot(epocas, modelo.cost_, label=f"lr={lr:.3g} ({estado})")
            else:
                ax.plot([], [], label=f"lr={lr:.3g} ({estado})")

            filas_exp.append({
                "conjunto": nombre,
                "n_vars": n_vars,
                "escalado": etq_esc,
                "lr": float(lr),
                "lr_max_teorico": lr_max_teo,
                "epocas_completadas": modelo.n_iter_,
                "diverge": bool(modelo.diverged_ or (np.isfinite(mse_fin) and mse_fin > mse_ep1)),
                "mse_epoca_1": mse_ep1,
                "mse_final": mse_fin,
            })

        ax.set_title(
            f"{nombre} ({n_vars} vars) — {etq_esc} (Y ≤ {ylim[1]:.0f})",
            fontsize=10.5,
        )
        ax.set_ylabel("MSE (entrenamiento)")
        ax.set_ylim(*ylim)
        ax.legend(fontsize=8, loc="upper right")

axes[-1, 0].set_xlabel("Época")
axes[-1, 1].set_xlabel("Época")
plt.tight_layout(w_pad=2.5, h_pad=2.0)
plt.show()

print("Estabilidad teórica de la matriz de diseño [1, X]:")
teo_df = pd.DataFrame(filas_teo)
display(teo_df.assign(
    cond_Xd=teo_df["cond_Xd"].map("{:.2e}".format),
    lr_max_teorico=teo_df["lr_max_teorico"].map("{:.2e}".format),
))

print("Resumen de experimentos por tasa de aprendizaje:")
res_esc_df = pd.DataFrame(filas_exp)
display(res_esc_df.assign(
    lr=res_esc_df["lr"].map("{:.3g}".format),
    lr_max_teorico=res_esc_df["lr_max_teorico"].map("{:.2e}".format),
    mse_epoca_1=res_esc_df["mse_epoca_1"].map(lambda v: "NaN" if pd.isna(v) else fmt_valor(v)),
    mse_final=res_esc_df["mse_final"].map(lambda v: "NaN" if pd.isna(v) else fmt_valor(v)),
))
```


    
![png](2_2_regresion_gd_files/2_2_regresion_gd_3_0.png)
    


    Estabilidad teórica de la matriz de diseño [1, X]:
    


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
      <th>escalado</th>
      <th>cond_Xd</th>
      <th>lr_max_teorico</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>completo</td>
      <td>32</td>
      <td>Sí (StandardScaler)</td>
      <td>2.88e+16</td>
      <td>7.45e-02</td>
    </tr>
    <tr>
      <th>1</th>
      <td>completo</td>
      <td>32</td>
      <td>No (escala original)</td>
      <td>1.15e+18</td>
      <td>5.67e-07</td>
    </tr>
    <tr>
      <th>2</th>
      <td>original</td>
      <td>29</td>
      <td>Sí (StandardScaler)</td>
      <td>2.08e+16</td>
      <td>8.31e-02</td>
    </tr>
    <tr>
      <th>3</th>
      <td>original</td>
      <td>29</td>
      <td>No (escala original)</td>
      <td>1.15e+18</td>
      <td>5.69e-07</td>
    </tr>
    <tr>
      <th>4</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>Sí (StandardScaler)</td>
      <td>9.53e+01</td>
      <td>1.09e-01</td>
    </tr>
    <tr>
      <th>5</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>No (escala original)</td>
      <td>4.08e+04</td>
      <td>6.33e-07</td>
    </tr>
    <tr>
      <th>6</th>
      <td>vif10</td>
      <td>15</td>
      <td>Sí (StandardScaler)</td>
      <td>6.57e+00</td>
      <td>2.77e-01</td>
    </tr>
    <tr>
      <th>7</th>
      <td>vif10</td>
      <td>15</td>
      <td>No (escala original)</td>
      <td>1.94e+03</td>
      <td>1.04e-04</td>
    </tr>
  </tbody>
</table>
</div>


    Resumen de experimentos por tasa de aprendizaje:
    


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
      <th>escalado</th>
      <th>lr</th>
      <th>lr_max_teorico</th>
      <th>epocas_completadas</th>
      <th>diverge</th>
      <th>mse_epoca_1</th>
      <th>mse_final</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>completo</td>
      <td>32</td>
      <td>Sí (StandardScaler)</td>
      <td>0.001</td>
      <td>7.45e-02</td>
      <td>500</td>
      <td>False</td>
      <td>41.987</td>
      <td>6.584</td>
    </tr>
    <tr>
      <th>1</th>
      <td>completo</td>
      <td>32</td>
      <td>Sí (StandardScaler)</td>
      <td>0.01</td>
      <td>7.45e-02</td>
      <td>500</td>
      <td>False</td>
      <td>40.502</td>
      <td>0.972</td>
    </tr>
    <tr>
      <th>2</th>
      <td>completo</td>
      <td>32</td>
      <td>Sí (StandardScaler)</td>
      <td>0.05</td>
      <td>7.45e-02</td>
      <td>500</td>
      <td>False</td>
      <td>34.294</td>
      <td>0.941</td>
    </tr>
    <tr>
      <th>3</th>
      <td>completo</td>
      <td>32</td>
      <td>Sí (StandardScaler)</td>
      <td>0.15</td>
      <td>7.45e-02</td>
      <td>319</td>
      <td>True</td>
      <td>21.579</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>4</th>
      <td>completo</td>
      <td>32</td>
      <td>No (escala original)</td>
      <td>1e-08</td>
      <td>5.67e-07</td>
      <td>500</td>
      <td>False</td>
      <td>39.438</td>
      <td>2.915</td>
    </tr>
    <tr>
      <th>5</th>
      <td>completo</td>
      <td>32</td>
      <td>No (escala original)</td>
      <td>1e-07</td>
      <td>5.67e-07</td>
      <td>500</td>
      <td>False</td>
      <td>19.389</td>
      <td>2.458</td>
    </tr>
    <tr>
      <th>6</th>
      <td>completo</td>
      <td>32</td>
      <td>No (escala original)</td>
      <td>5e-07</td>
      <td>5.67e-07</td>
      <td>500</td>
      <td>False</td>
      <td>25.910</td>
      <td>2.186</td>
    </tr>
    <tr>
      <th>7</th>
      <td>completo</td>
      <td>32</td>
      <td>No (escala original)</td>
      <td>1e-05</td>
      <td>5.67e-07</td>
      <td>99</td>
      <td>True</td>
      <td>4.61e+04</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>8</th>
      <td>completo</td>
      <td>32</td>
      <td>No (escala original)</td>
      <td>0.01</td>
      <td>5.67e-07</td>
      <td>33</td>
      <td>True</td>
      <td>4.88e+10</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>9</th>
      <td>original</td>
      <td>29</td>
      <td>Sí (StandardScaler)</td>
      <td>0.001</td>
      <td>8.31e-02</td>
      <td>500</td>
      <td>False</td>
      <td>41.987</td>
      <td>6.586</td>
    </tr>
    <tr>
      <th>10</th>
      <td>original</td>
      <td>29</td>
      <td>Sí (StandardScaler)</td>
      <td>0.01</td>
      <td>8.31e-02</td>
      <td>500</td>
      <td>False</td>
      <td>40.504</td>
      <td>0.973</td>
    </tr>
    <tr>
      <th>11</th>
      <td>original</td>
      <td>29</td>
      <td>Sí (StandardScaler)</td>
      <td>0.05</td>
      <td>8.31e-02</td>
      <td>500</td>
      <td>False</td>
      <td>34.293</td>
      <td>0.941</td>
    </tr>
    <tr>
      <th>12</th>
      <td>original</td>
      <td>29</td>
      <td>Sí (StandardScaler)</td>
      <td>0.15</td>
      <td>8.31e-02</td>
      <td>368</td>
      <td>True</td>
      <td>21.479</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>13</th>
      <td>original</td>
      <td>29</td>
      <td>No (escala original)</td>
      <td>1e-08</td>
      <td>5.69e-07</td>
      <td>500</td>
      <td>False</td>
      <td>39.453</td>
      <td>2.928</td>
    </tr>
    <tr>
      <th>14</th>
      <td>original</td>
      <td>29</td>
      <td>No (escala original)</td>
      <td>1e-07</td>
      <td>5.69e-07</td>
      <td>500</td>
      <td>False</td>
      <td>19.485</td>
      <td>2.497</td>
    </tr>
    <tr>
      <th>15</th>
      <td>original</td>
      <td>29</td>
      <td>No (escala original)</td>
      <td>5e-07</td>
      <td>5.69e-07</td>
      <td>500</td>
      <td>False</td>
      <td>25.377</td>
      <td>2.232</td>
    </tr>
    <tr>
      <th>16</th>
      <td>original</td>
      <td>29</td>
      <td>No (escala original)</td>
      <td>1e-05</td>
      <td>5.69e-07</td>
      <td>99</td>
      <td>True</td>
      <td>4.56e+04</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>17</th>
      <td>original</td>
      <td>29</td>
      <td>No (escala original)</td>
      <td>0.01</td>
      <td>5.69e-07</td>
      <td>33</td>
      <td>True</td>
      <td>4.83e+10</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>18</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>Sí (StandardScaler)</td>
      <td>0.001</td>
      <td>1.09e-01</td>
      <td>500</td>
      <td>False</td>
      <td>41.988</td>
      <td>6.588</td>
    </tr>
    <tr>
      <th>19</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>Sí (StandardScaler)</td>
      <td>0.01</td>
      <td>1.09e-01</td>
      <td>500</td>
      <td>False</td>
      <td>40.508</td>
      <td>0.977</td>
    </tr>
    <tr>
      <th>20</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>Sí (StandardScaler)</td>
      <td>0.05</td>
      <td>1.09e-01</td>
      <td>500</td>
      <td>False</td>
      <td>34.289</td>
      <td>0.942</td>
    </tr>
    <tr>
      <th>21</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>Sí (StandardScaler)</td>
      <td>0.15</td>
      <td>1.09e-01</td>
      <td>500</td>
      <td>True</td>
      <td>21.310</td>
      <td>1.35e+242</td>
    </tr>
    <tr>
      <th>22</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>No (escala original)</td>
      <td>1e-08</td>
      <td>6.33e-07</td>
      <td>500</td>
      <td>False</td>
      <td>39.726</td>
      <td>3.066</td>
    </tr>
    <tr>
      <th>23</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>No (escala original)</td>
      <td>1e-07</td>
      <td>6.33e-07</td>
      <td>500</td>
      <td>False</td>
      <td>21.386</td>
      <td>2.651</td>
    </tr>
    <tr>
      <th>24</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>No (escala original)</td>
      <td>5e-07</td>
      <td>6.33e-07</td>
      <td>500</td>
      <td>False</td>
      <td>16.256</td>
      <td>2.228</td>
    </tr>
    <tr>
      <th>25</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>No (escala original)</td>
      <td>1e-05</td>
      <td>6.33e-07</td>
      <td>102</td>
      <td>True</td>
      <td>3.65e+04</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>26</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>No (escala original)</td>
      <td>0.01</td>
      <td>6.33e-07</td>
      <td>33</td>
      <td>True</td>
      <td>3.90e+10</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>27</th>
      <td>vif10</td>
      <td>15</td>
      <td>Sí (StandardScaler)</td>
      <td>0.001</td>
      <td>2.77e-01</td>
      <td>500</td>
      <td>False</td>
      <td>41.989</td>
      <td>6.590</td>
    </tr>
    <tr>
      <th>28</th>
      <td>vif10</td>
      <td>15</td>
      <td>Sí (StandardScaler)</td>
      <td>0.01</td>
      <td>2.77e-01</td>
      <td>500</td>
      <td>False</td>
      <td>40.518</td>
      <td>0.987</td>
    </tr>
    <tr>
      <th>29</th>
      <td>vif10</td>
      <td>15</td>
      <td>Sí (StandardScaler)</td>
      <td>0.05</td>
      <td>2.77e-01</td>
      <td>500</td>
      <td>False</td>
      <td>34.313</td>
      <td>0.983</td>
    </tr>
    <tr>
      <th>30</th>
      <td>vif10</td>
      <td>15</td>
      <td>Sí (StandardScaler)</td>
      <td>0.15</td>
      <td>2.77e-01</td>
      <td>500</td>
      <td>False</td>
      <td>21.158</td>
      <td>0.983</td>
    </tr>
    <tr>
      <th>31</th>
      <td>vif10</td>
      <td>15</td>
      <td>No (escala original)</td>
      <td>1e-08</td>
      <td>1.04e-04</td>
      <td>500</td>
      <td>False</td>
      <td>42.139</td>
      <td>35.435</td>
    </tr>
    <tr>
      <th>32</th>
      <td>vif10</td>
      <td>15</td>
      <td>No (escala original)</td>
      <td>1e-07</td>
      <td>1.04e-04</td>
      <td>500</td>
      <td>False</td>
      <td>42.007</td>
      <td>9.283</td>
    </tr>
    <tr>
      <th>33</th>
      <td>vif10</td>
      <td>15</td>
      <td>No (escala original)</td>
      <td>5e-07</td>
      <td>1.04e-04</td>
      <td>500</td>
      <td>False</td>
      <td>41.419</td>
      <td>3.616</td>
    </tr>
    <tr>
      <th>34</th>
      <td>vif10</td>
      <td>15</td>
      <td>No (escala original)</td>
      <td>1e-05</td>
      <td>1.04e-04</td>
      <td>500</td>
      <td>False</td>
      <td>28.804</td>
      <td>3.484</td>
    </tr>
    <tr>
      <th>35</th>
      <td>vif10</td>
      <td>15</td>
      <td>No (escala original)</td>
      <td>0.01</td>
      <td>1.04e-04</td>
      <td>66</td>
      <td>True</td>
      <td>1.40e+06</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>
</div>


## 2. Efecto del tamaño del lote (`batch_size`)

Evaluamos `LinearRegressionGD` sobre los cuatro conjuntos estandarizados comparando SGD (`batch_size=1`), *mini-batch* (`16`, `32`, `64`) y *full-batch*  con una misma tasa de aprendizaje (`lr=0.01`) durante un número fijo de épocas.

Como el número de actualizaciones de pesos por época varía drásticamente entre `batch_size=1` y *full-batch*, añadimos `batch_size=1` con una tasa menor (`lr=0.001`) para contrastar el efecto del tamaño de paso en las oscilaciones del entrenamiento. En la tabla se reportan también las actualizaciones totales y la desviación estándar del MSE en las últimas 20 épocas (`std_ultimas_20`).


```python
import time

from evaluation import RANDOM_STATE

N_ITER_BATCH = 200
VENTANA_FIN = 50
VENTANA_STD = 20
Y_LIM_FULL = (0.8, 4.0)
Y_LIM_FIN = (0.85, 1.6)

# (batch_size, lr)
configs_batch = [
    (1, 0.01),
    (1, 0.001),
    (16, 0.01),
    (32, 0.01),
    (64, 0.01),
    (None, 0.01),
]

fig, axes = plt.subplots(
    len(CONJUNTOS), 2, figsize=(13.5, 3.6 * len(CONJUNTOS))
)
filas_batch = []

for i, nombre in enumerate(CONJUNTOS):
    n_vars = len(CONJUNTOS[nombre])
    X_std_c = construir_pipeline(nombre, estandarizar=True).fit_transform(X)
    n_muestras = len(X_std_c)

    for bs, lr in configs_batch:
        t0 = time.perf_counter()
        modelo = LinearRegressionGD(
            lr=lr, n_iter=N_ITER_BATCH, batch_size=bs, random_state=RANDOM_STATE
        )
        with np.errstate(over="ignore", invalid="ignore"):
            modelo.fit(X_std_c, y)
        duracion = time.perf_counter() - t0

        pasos_ep = 1 if bs is None else int(np.ceil(n_muestras / bs))
        mse_fin = modelo.cost_[-1] if (modelo.cost_ and not modelo.diverged_) else np.nan
        diverge = bool(modelo.diverged_ or not np.isfinite(mse_fin) or mse_fin > 1e4)
        std_ult = (
            float(np.std(modelo.cost_[-VENTANA_STD:]))
            if (not diverge and len(modelo.cost_) >= VENTANA_STD)
            else np.nan
        )

        etq_bs = f"full-batch ({n_muestras})" if bs is None else f"bs={bs}"
        estado = "diverge" if diverge else fmt_valor(mse_fin)
        etiqueta = f"{etq_bs}, lr={lr:.3g} ({estado})"

        if modelo.cost_:
            epocas = np.arange(1, len(modelo.cost_) + 1)
            axes[i, 0].plot(epocas, modelo.cost_, label=etiqueta, alpha=0.85)
            axes[i, 1].plot(epocas, modelo.cost_, label=etiqueta, alpha=0.85)
        else:
            axes[i, 0].plot([], [], label=etiqueta)
            axes[i, 1].plot([], [], label=etiqueta)

        filas_batch.append({
            "conjunto": nombre,
            "n_vars": n_vars,
            "batch_size": "full-batch" if bs is None else bs,
            "lr": float(lr),
            "pasos_por_epoca": pasos_ep,
            "actualizaciones_totales": pasos_ep * modelo.n_iter_,
            "diverge": diverge,
            "mse_final_train": mse_fin,
            "std_ultimas_20": std_ult,
            "tiempo_s": round(duracion, 3),
        })

    axes[i, 0].set_title(
        f"{nombre} ({n_vars} vars) — Épocas 1–{N_ITER_BATCH} (Y en [{Y_LIM_FULL[0]}, {Y_LIM_FULL[1]}])",
        fontsize=10.5,
    )
    axes[i, 0].set_ylabel("MSE (entrenamiento)")
    axes[i, 0].set_ylim(*Y_LIM_FULL)
    axes[i, 0].legend(fontsize=7.8, loc="upper right")

    axes[i, 1].set_title(
        f"{nombre} ({n_vars} vars) — Últimas {VENTANA_FIN} épocas (Y en [{Y_LIM_FIN[0]}, {Y_LIM_FIN[1]}])",
        fontsize=10.5,
    )
    axes[i, 1].set_xlim(N_ITER_BATCH - VENTANA_FIN, N_ITER_BATCH)
    axes[i, 1].set_ylim(*Y_LIM_FIN)
    axes[i, 1].legend(fontsize=7.8, loc="upper right")

axes[-1, 0].set_xlabel("Época")
axes[-1, 1].set_xlabel("Época")
plt.tight_layout(w_pad=2.5, h_pad=2.0)
plt.show()

batch_df = pd.DataFrame(filas_batch)
display(batch_df.assign(lr=batch_df["lr"].map("{:.3g}".format)))
```


    
![png](2_2_regresion_gd_files/2_2_regresion_gd_5_0.png)
    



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
      <th>batch_size</th>
      <th>lr</th>
      <th>pasos_por_epoca</th>
      <th>actualizaciones_totales</th>
      <th>diverge</th>
      <th>mse_final_train</th>
      <th>std_ultimas_20</th>
      <th>tiempo_s</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>completo</td>
      <td>32</td>
      <td>1</td>
      <td>0.01</td>
      <td>390</td>
      <td>78000</td>
      <td>False</td>
      <td>1.2027</td>
      <td>0.5276</td>
      <td>1.2280</td>
    </tr>
    <tr>
      <th>1</th>
      <td>completo</td>
      <td>32</td>
      <td>1</td>
      <td>0.001</td>
      <td>390</td>
      <td>78000</td>
      <td>False</td>
      <td>0.9541</td>
      <td>0.0201</td>
      <td>1.1330</td>
    </tr>
    <tr>
      <th>2</th>
      <td>completo</td>
      <td>32</td>
      <td>16</td>
      <td>0.01</td>
      <td>25</td>
      <td>5000</td>
      <td>False</td>
      <td>0.9459</td>
      <td>0.0237</td>
      <td>0.0800</td>
    </tr>
    <tr>
      <th>3</th>
      <td>completo</td>
      <td>32</td>
      <td>32</td>
      <td>0.01</td>
      <td>13</td>
      <td>2600</td>
      <td>False</td>
      <td>0.9454</td>
      <td>0.0174</td>
      <td>0.0470</td>
    </tr>
    <tr>
      <th>4</th>
      <td>completo</td>
      <td>32</td>
      <td>64</td>
      <td>0.01</td>
      <td>7</td>
      <td>1400</td>
      <td>False</td>
      <td>0.9545</td>
      <td>0.0159</td>
      <td>0.0310</td>
    </tr>
    <tr>
      <th>5</th>
      <td>completo</td>
      <td>32</td>
      <td>full-batch</td>
      <td>0.01</td>
      <td>1</td>
      <td>200</td>
      <td>False</td>
      <td>1.0135</td>
      <td>0.0055</td>
      <td>0.0040</td>
    </tr>
    <tr>
      <th>6</th>
      <td>original</td>
      <td>29</td>
      <td>1</td>
      <td>0.01</td>
      <td>390</td>
      <td>78000</td>
      <td>False</td>
      <td>1.1908</td>
      <td>0.4625</td>
      <td>1.1980</td>
    </tr>
    <tr>
      <th>7</th>
      <td>original</td>
      <td>29</td>
      <td>1</td>
      <td>0.001</td>
      <td>390</td>
      <td>78000</td>
      <td>False</td>
      <td>0.9547</td>
      <td>0.0174</td>
      <td>1.3080</td>
    </tr>
    <tr>
      <th>8</th>
      <td>original</td>
      <td>29</td>
      <td>16</td>
      <td>0.01</td>
      <td>25</td>
      <td>5000</td>
      <td>False</td>
      <td>0.9461</td>
      <td>0.0186</td>
      <td>0.1490</td>
    </tr>
    <tr>
      <th>9</th>
      <td>original</td>
      <td>29</td>
      <td>32</td>
      <td>0.01</td>
      <td>13</td>
      <td>2600</td>
      <td>False</td>
      <td>0.9448</td>
      <td>0.0129</td>
      <td>0.0600</td>
    </tr>
    <tr>
      <th>10</th>
      <td>original</td>
      <td>29</td>
      <td>64</td>
      <td>0.01</td>
      <td>7</td>
      <td>1400</td>
      <td>False</td>
      <td>0.9544</td>
      <td>0.0119</td>
      <td>0.0250</td>
    </tr>
    <tr>
      <th>11</th>
      <td>original</td>
      <td>29</td>
      <td>full-batch</td>
      <td>0.01</td>
      <td>1</td>
      <td>200</td>
      <td>False</td>
      <td>1.0149</td>
      <td>0.0055</td>
      <td>0.0080</td>
    </tr>
    <tr>
      <th>12</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>1</td>
      <td>0.01</td>
      <td>390</td>
      <td>78000</td>
      <td>False</td>
      <td>1.1392</td>
      <td>0.2340</td>
      <td>1.4260</td>
    </tr>
    <tr>
      <th>13</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>1</td>
      <td>0.001</td>
      <td>390</td>
      <td>78000</td>
      <td>False</td>
      <td>0.9452</td>
      <td>0.0104</td>
      <td>1.2110</td>
    </tr>
    <tr>
      <th>14</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>16</td>
      <td>0.01</td>
      <td>25</td>
      <td>5000</td>
      <td>False</td>
      <td>0.9402</td>
      <td>0.0105</td>
      <td>0.1500</td>
    </tr>
    <tr>
      <th>15</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>32</td>
      <td>0.01</td>
      <td>13</td>
      <td>2600</td>
      <td>False</td>
      <td>0.9442</td>
      <td>0.0073</td>
      <td>0.0620</td>
    </tr>
    <tr>
      <th>16</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>64</td>
      <td>0.01</td>
      <td>7</td>
      <td>1400</td>
      <td>False</td>
      <td>0.9566</td>
      <td>0.0073</td>
      <td>0.0310</td>
    </tr>
    <tr>
      <th>17</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>full-batch</td>
      <td>0.01</td>
      <td>1</td>
      <td>200</td>
      <td>False</td>
      <td>1.0182</td>
      <td>0.0055</td>
      <td>0.0060</td>
    </tr>
    <tr>
      <th>18</th>
      <td>vif10</td>
      <td>15</td>
      <td>1</td>
      <td>0.01</td>
      <td>390</td>
      <td>78000</td>
      <td>False</td>
      <td>1.1467</td>
      <td>0.0766</td>
      <td>1.1620</td>
    </tr>
    <tr>
      <th>19</th>
      <td>vif10</td>
      <td>15</td>
      <td>1</td>
      <td>0.001</td>
      <td>390</td>
      <td>78000</td>
      <td>False</td>
      <td>0.9870</td>
      <td>0.0016</td>
      <td>1.1670</td>
    </tr>
    <tr>
      <th>20</th>
      <td>vif10</td>
      <td>15</td>
      <td>16</td>
      <td>0.01</td>
      <td>25</td>
      <td>5000</td>
      <td>False</td>
      <td>0.9850</td>
      <td>0.0014</td>
      <td>0.1780</td>
    </tr>
    <tr>
      <th>21</th>
      <td>vif10</td>
      <td>15</td>
      <td>32</td>
      <td>0.01</td>
      <td>13</td>
      <td>2600</td>
      <td>False</td>
      <td>0.9847</td>
      <td>0.0014</td>
      <td>0.1190</td>
    </tr>
    <tr>
      <th>22</th>
      <td>vif10</td>
      <td>15</td>
      <td>64</td>
      <td>0.01</td>
      <td>7</td>
      <td>1400</td>
      <td>False</td>
      <td>0.9862</td>
      <td>0.0017</td>
      <td>0.0730</td>
    </tr>
    <tr>
      <th>23</th>
      <td>vif10</td>
      <td>15</td>
      <td>full-batch</td>
      <td>0.01</td>
      <td>1</td>
      <td>200</td>
      <td>False</td>
      <td>1.0168</td>
      <td>0.0054</td>
      <td>0.0080</td>
    </tr>
  </tbody>
</table>
</div>


## 3. Ajuste de hiperparámetros con `GridSearchCV`

Buscamos de forma sistemática la mejor combinación de hiperparámetros de `LinearRegressionGD` en cada uno de los cuatro conjuntos de variables, integrando el preprocesamiento y la selección de columnas dentro del `Pipeline` y usando la misma validación cruzada `CV` (`RepeatedKFold 5×5`) con la métrica `neg_mean_squared_error` (alineada con el MSE objetivo).

Realizamos dos búsquedas por conjunto para conservar la mejor configuración de cada modalidad:
- **Full-batch (`batch_size=None`):** `lr` en `[0.01, 0.05, 0.1]` y `n_iter` en `[500, 1000, 2000, 4000]`.
- **Mini-batch:** `batch_size` en `[16, 32, 64]`, `lr` en `[0.001, 0.005, 0.01, 0.02]` y `n_iter` en `[200, 500]`.

Se excluye `batch_size=1` del grid por su elevado coste temporal y oscilación en el gradiente. Las configuraciones que divergen en algún fold se descartan mediante `error_score=np.nan`.

> **Nota sobre optimismo en la estimación:** como la siguiente sección evalúa las configuraciones seleccionadas sobre esta misma `RepeatedKFold 5×5`, el error de validación resultante puede ser ligeramente optimista. La validación cruzada anidada (*nested CV*) reduce este sesgo separando el bucle interno (elección de hiperparámetros) del bucle externo (evaluación del rendimiento); no se implementa aquí por coste computacional, pero se considera al interpretar las diferencias pequeñas entre modelos.


```python
import warnings
from sklearn.exceptions import FitFailedWarning
from sklearn.model_selection import GridSearchCV
from evaluation import CV, RANDOM_STATE
UMBRAL_DIV_GRID = 1e4

grid_full = {
    "modelo__batch_size": [None],
    "modelo__lr": [0.01, 0.05, 0.1],
    "modelo__n_iter": [500, 1000, 2000, 4000],
}
grid_mini = {
    "modelo__batch_size": [16, 32, 64],
    "modelo__lr": [0.001, 0.005, 0.01, 0.02],
    "modelo__n_iter": [200, 500],
}

def extraer_params_modelo(best_params):
    return {
        "batch_size": None if best_params["modelo__batch_size"] is None else int(best_params["modelo__batch_size"]),
        "lr": float(best_params["modelo__lr"]),
        "n_iter": int(best_params["modelo__n_iter"]),
    }

def dibujar_heatmap_mse(ax, tabla_mse, titulo, xlabel, ylabel):
    vals = tabla_mse.to_numpy(dtype=float)
    mask_ok = np.isfinite(vals) & (vals <= UMBRAL_DIV_GRID)
    color_vals = np.where(mask_ok, vals, np.nan)
    annot_vals = np.where(
        mask_ok,
        np.vectorize(lambda v: fmt_valor(v) if np.isfinite(v) else "div")(vals),
        "div",
    )

    ax.set_facecolor("#e5e7eb")
    if np.any(mask_ok):
        vmin = float(np.nanmin(color_vals))
        vmax = min(float(np.nanmax(color_vals)), vmin + 0.35)
        if vmax <= vmin:
            vmax = vmin + 0.1
    else:
        vmin, vmax = 0.0, 1.0

    sns.heatmap(
        color_vals,
        ax=ax,
        cmap="YlGnBu_r",
        vmin=vmin,
        vmax=vmax,
        annot=annot_vals,
        fmt="",
        annot_kws={"size": 8},
        linewidths=0.5,
        linecolor="white",
        cbar=False,
        xticklabels=[f"{c:g}" for c in tabla_mse.columns],
        yticklabels=[str(i) for i in tabla_mse.index],
    )
    ax.set_title(titulo, fontsize=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

mejores_params = {}
resultados_gs_full = {}
resultados_gs_mini = {}
filas_resumen = []

with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=FitFailedWarning)
    warnings.simplefilter("ignore", category=UserWarning)
    warnings.simplefilter("ignore", category=RuntimeWarning)

    for nombre in CONJUNTOS:
        n_vars = len(CONJUNTOS[nombre])
        mejores_params[nombre] = {}

        for modalidad, grid, contenedor in [
            ("full-batch", grid_full, resultados_gs_full),
            ("mini-batch", grid_mini, resultados_gs_mini),
        ]:
            pipe = construir_pipeline(
                nombre, modelo=LinearRegressionGD(random_state=RANDOM_STATE)
            )
            gs = GridSearchCV(
                pipe,
                param_grid=grid,
                cv=CV,
                scoring="neg_mean_squared_error",
                return_train_score=True,
                error_score=np.nan,
                n_jobs=-1,
                refit=True,
            )
            gs.fit(X, y)

            cv_df = pd.DataFrame(gs.cv_results_)
            mses_val = -cv_df["mean_test_score"].to_numpy(dtype=float)
            n_fallidas = int(np.sum((~np.isfinite(mses_val)) | (mses_val > UMBRAL_DIV_GRID)))
            idx = gs.best_index_
            params = extraer_params_modelo(gs.best_params_)

            mejores_params[nombre][modalidad] = params
            contenedor[nombre] = cv_df

            filas_resumen.append({
                "conjunto": nombre,
                "n_vars": n_vars,
                "modalidad": modalidad,
                "batch_size": "full-batch" if params["batch_size"] is None else params["batch_size"],
                "lr": params["lr"],
                "n_iter": params["n_iter"],
                "mse_train_cv": float(-cv_df.loc[idx, "mean_train_score"]),
                "mse_val_cv": float(-cv_df.loc[idx, "mean_test_score"]),
                "mse_val_std": float(cv_df.loc[idx, "std_test_score"]),
                "configs_fallidas": n_fallidas,
                "total_configs": len(cv_df),
            })

resumen_gs_df = pd.DataFrame(filas_resumen)
print("Mejores configuraciones encontradas por GridSearchCV (RepeatedKFold 5×5):")
display(resumen_gs_df.assign(lr=resumen_gs_df["lr"].map("{:.3g}".format)))

# Heatmaps para full-batch (n_iter x lr)
fig_f, axes_f = plt.subplots(1, len(CONJUNTOS), figsize=(15.5, 3.6))
for j, nombre in enumerate(CONJUNTOS):
    df_c = resultados_gs_full[nombre].copy()
    df_c["mse_val"] = -df_c["mean_test_score"].astype(float)
    df_c["n_iter"] = df_c["param_modelo__n_iter"].astype(int)
    df_c["lr"] = df_c["param_modelo__lr"].astype(float)
    piv = df_c.pivot(index="n_iter", columns="lr", values="mse_val")
    dibujar_heatmap_mse(
        axes_f[j],
        piv,
        f"{nombre} ({len(CONJUNTOS[nombre])} vars) — full-batch",
        "lr",
        "n_iter" if j == 0 else "",
    )
fig_f.suptitle("MSE de validación en GridSearchCV — full-batch ('div' = diverge / MSE > 1e4)", y=1.03)
plt.tight_layout()
plt.show()

# Heatmaps para mini-batch (batch_size x lr, una fila por n_iter)
n_iters_mini = grid_mini["modelo__n_iter"]
fig_m, axes_m = plt.subplots(len(n_iters_mini), len(CONJUNTOS), figsize=(15.5, 3.2 * len(n_iters_mini)))
for r, n_it in enumerate(n_iters_mini):
    for j, nombre in enumerate(CONJUNTOS):
        df_c = resultados_gs_mini[nombre].copy()
        df_c["n_iter"] = df_c["param_modelo__n_iter"].astype(int)
        df_c = df_c[df_c["n_iter"] == n_it]
        df_c["mse_val"] = -df_c["mean_test_score"].astype(float)
        df_c["batch_size"] = df_c["param_modelo__batch_size"].astype(int)
        df_c["lr"] = df_c["param_modelo__lr"].astype(float)
        piv = df_c.pivot(index="batch_size", columns="lr", values="mse_val")
        dibujar_heatmap_mse(
            axes_m[r, j],
            piv,
            f"{nombre} ({len(CONJUNTOS[nombre])} vars) — n_iter={n_it}",
            "lr" if r == len(n_iters_mini) - 1 else "",
            "batch_size" if j == 0 else "",
        )
fig_m.suptitle("MSE de validación en GridSearchCV — mini-batch ('div' = diverge / MSE > 1e4)", y=1.02)
plt.tight_layout()
plt.show()
```

    Mejores configuraciones encontradas por GridSearchCV (RepeatedKFold 5×5):
    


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
      <th>modalidad</th>
      <th>batch_size</th>
      <th>lr</th>
      <th>n_iter</th>
      <th>mse_train_cv</th>
      <th>mse_val_cv</th>
      <th>mse_val_std</th>
      <th>configs_fallidas</th>
      <th>total_configs</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>completo</td>
      <td>32</td>
      <td>full-batch</td>
      <td>full-batch</td>
      <td>0.01</td>
      <td>500</td>
      <td>0.9584</td>
      <td>1.0923</td>
      <td>0.1130</td>
      <td>4</td>
      <td>12</td>
    </tr>
    <tr>
      <th>1</th>
      <td>completo</td>
      <td>32</td>
      <td>mini-batch</td>
      <td>32</td>
      <td>0.001</td>
      <td>500</td>
      <td>0.9584</td>
      <td>1.0923</td>
      <td>0.1129</td>
      <td>0</td>
      <td>24</td>
    </tr>
    <tr>
      <th>2</th>
      <td>original</td>
      <td>29</td>
      <td>full-batch</td>
      <td>full-batch</td>
      <td>0.01</td>
      <td>500</td>
      <td>0.9606</td>
      <td>1.0908</td>
      <td>0.1102</td>
      <td>4</td>
      <td>12</td>
    </tr>
    <tr>
      <th>3</th>
      <td>original</td>
      <td>29</td>
      <td>mini-batch</td>
      <td>32</td>
      <td>0.001</td>
      <td>500</td>
      <td>0.9606</td>
      <td>1.0908</td>
      <td>0.1101</td>
      <td>0</td>
      <td>24</td>
    </tr>
    <tr>
      <th>4</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>full-batch</td>
      <td>full-batch</td>
      <td>0.01</td>
      <td>2000</td>
      <td>0.9327</td>
      <td>1.0891</td>
      <td>0.1185</td>
      <td>0</td>
      <td>12</td>
    </tr>
    <tr>
      <th>5</th>
      <td>sin_exactas</td>
      <td>25</td>
      <td>mini-batch</td>
      <td>64</td>
      <td>0.005</td>
      <td>500</td>
      <td>0.9424</td>
      <td>1.0893</td>
      <td>0.1144</td>
      <td>0</td>
      <td>24</td>
    </tr>
    <tr>
      <th>6</th>
      <td>vif10</td>
      <td>15</td>
      <td>full-batch</td>
      <td>full-batch</td>
      <td>0.01</td>
      <td>500</td>
      <td>0.9775</td>
      <td>1.0824</td>
      <td>0.1073</td>
      <td>0</td>
      <td>12</td>
    </tr>
    <tr>
      <th>7</th>
      <td>vif10</td>
      <td>15</td>
      <td>mini-batch</td>
      <td>16</td>
      <td>0.001</td>
      <td>200</td>
      <td>0.9802</td>
      <td>1.0821</td>
      <td>0.1060</td>
      <td>0</td>
      <td>24</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](2_2_regresion_gd_files/2_2_regresion_gd_7_2.png)
    



    
![png](2_2_regresion_gd_files/2_2_regresion_gd_7_3.png)
    


## 4. Evaluación comparativa en validación cruzada (`RepeatedKFold 5×5`)

Evaluamos con las métricas completas de `evaluation.py` (MSE, RMSE, MAE y R² en entrenamiento y validación) la línea base `DummyRegressor(strategy="mean")` y, en cada uno de los cuatro conjuntos de variables:
- `LinearRegression` de scikit-learn (solución exacta).
- El mejor `LinearRegressionGD` *full-batch* seleccionado en la sección 3.
- El mejor `LinearRegressionGD` *mini-batch* seleccionado en la sección 3.


```python
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from evaluation import evaluar_modelo, guardar_resultados, tabla_iteraciones

res_dummy = evaluar_modelo(
    "DummyRegressor (media)",
    construir_pipeline("original", modelo=DummyRegressor(strategy="mean")),
    X, y,
)
mse_dummy = res_dummy["mse_val"]

resultados_gd = []
filas_comp = [res_dummy]
mse_plot = {}
delta_vs_lr = {}

for nombre in CONJUNTOS:
    res_lr = evaluar_modelo(
        f"LinearRegression [{nombre}]",
        construir_pipeline(nombre, modelo=LinearRegression()),
        X, y,
    )
    filas_comp.append(res_lr)
    mse_lr = res_lr["mse_val"]
    delta_vs_lr[res_lr["modelo"]] = 0.0
    mse_plot[nombre] = {"LinearRegression": mse_lr}

    for modalidad in ("full-batch", "mini-batch"):
        p = mejores_params[nombre][modalidad]
        etq_bs = "full-batch" if p["batch_size"] is None else f"bs={p['batch_size']}"
        pipe_gd = construir_pipeline(
            nombre,
            modelo=LinearRegressionGD(
                lr=p["lr"],
                n_iter=p["n_iter"],
                batch_size=p["batch_size"],
                random_state=RANDOM_STATE,
            ),
        )
        res_gd = evaluar_modelo(
            f"GD [{nombre}] ({etq_bs}, lr={p['lr']:g}, {p['n_iter']} ep)",
            pipe_gd, X, y,
        )
        resultados_gd.append(res_gd)
        filas_comp.append(res_gd)
        delta_vs_lr[res_gd["modelo"]] = res_gd["mse_val"] - mse_lr
        mse_plot[nombre][f"GD {modalidad}"] = res_gd["mse_val"]

ruta_csv = guardar_resultados(resultados_gd, "2_2_gd.csv")
print(f"Resultados de LinearRegressionGD guardados en: {ruta_csv}")

comp_cv_df = tabla_iteraciones(filas_comp, referencia="DummyRegressor (media)")
comp_cv_df["gap_mse"] = comp_cv_df["mse_val"] - comp_cv_df["mse_train"]
comp_cv_df["delta_vs_lr_conjunto"] = comp_cv_df["modelo"].map(delta_vs_lr)
display(comp_cv_df)
```

    Resultados de LinearRegressionGD guardados en: resultados\2_2_gd.csv
    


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
      <td>GD [vif10] (bs=16, lr=0.001, 200 ep)</td>
      <td>0.9802</td>
      <td>1.0821</td>
      <td>0.1060</td>
      <td>1.0679</td>
      <td>0.1900</td>
      <td>0.9900</td>
      <td>1.0390</td>
      <td>0.7942</td>
      <td>0.8355</td>
      <td>0.2209</td>
      <td>0.1270</td>
      <td>-0.1866</td>
      <td>0.1019</td>
      <td>-0.0094</td>
    </tr>
    <tr>
      <th>1</th>
      <td>GD [vif10] (full-batch, lr=0.01, 500 ep)</td>
      <td>0.9775</td>
      <td>1.0824</td>
      <td>0.1073</td>
      <td>1.0656</td>
      <td>0.1886</td>
      <td>0.9886</td>
      <td>1.0391</td>
      <td>0.7928</td>
      <td>0.8353</td>
      <td>0.2230</td>
      <td>0.1267</td>
      <td>-0.1863</td>
      <td>0.1049</td>
      <td>-0.0091</td>
    </tr>
    <tr>
      <th>2</th>
      <td>GD [sin_exactas] (full-batch, lr=0.01, 2000 ep)</td>
      <td>0.9327</td>
      <td>1.0891</td>
      <td>0.1185</td>
      <td>1.0799</td>
      <td>0.1714</td>
      <td>0.9657</td>
      <td>1.0420</td>
      <td>0.7757</td>
      <td>0.8381</td>
      <td>0.2586</td>
      <td>0.1215</td>
      <td>-0.1796</td>
      <td>0.1564</td>
      <td>-0.0651</td>
    </tr>
    <tr>
      <th>3</th>
      <td>GD [sin_exactas] (bs=64, lr=0.005, 500 ep)</td>
      <td>0.9424</td>
      <td>1.0893</td>
      <td>0.1144</td>
      <td>1.0781</td>
      <td>0.1764</td>
      <td>0.9707</td>
      <td>1.0422</td>
      <td>0.7795</td>
      <td>0.8383</td>
      <td>0.2509</td>
      <td>0.1213</td>
      <td>-0.1793</td>
      <td>0.1469</td>
      <td>-0.0648</td>
    </tr>
    <tr>
      <th>4</th>
      <td>GD [original] (bs=32, lr=0.001, 500 ep)</td>
      <td>0.9606</td>
      <td>1.0908</td>
      <td>0.1101</td>
      <td>1.0836</td>
      <td>0.1777</td>
      <td>0.9800</td>
      <td>1.0431</td>
      <td>0.7859</td>
      <td>0.8379</td>
      <td>0.2364</td>
      <td>0.1201</td>
      <td>-0.1779</td>
      <td>0.1301</td>
      <td>-1.5952</td>
    </tr>
    <tr>
      <th>5</th>
      <td>GD [original] (full-batch, lr=0.01, 500 ep)</td>
      <td>0.9606</td>
      <td>1.0908</td>
      <td>0.1102</td>
      <td>1.0837</td>
      <td>0.1751</td>
      <td>0.9800</td>
      <td>1.0431</td>
      <td>0.7859</td>
      <td>0.8379</td>
      <td>0.2364</td>
      <td>0.1201</td>
      <td>-0.1778</td>
      <td>0.1302</td>
      <td>-1.5951</td>
    </tr>
    <tr>
      <th>6</th>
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
      <th>7</th>
      <td>GD [completo] (bs=32, lr=0.001, 500 ep)</td>
      <td>0.9584</td>
      <td>1.0923</td>
      <td>0.1129</td>
      <td>1.0900</td>
      <td>0.1788</td>
      <td>0.9789</td>
      <td>1.0437</td>
      <td>0.7841</td>
      <td>0.8376</td>
      <td>0.2381</td>
      <td>0.1189</td>
      <td>-0.1764</td>
      <td>0.1338</td>
      <td>-1.5439</td>
    </tr>
    <tr>
      <th>8</th>
      <td>GD [completo] (full-batch, lr=0.01, 500 ep)</td>
      <td>0.9584</td>
      <td>1.0923</td>
      <td>0.1130</td>
      <td>1.0886</td>
      <td>0.1761</td>
      <td>0.9789</td>
      <td>1.0437</td>
      <td>0.7841</td>
      <td>0.8376</td>
      <td>0.2382</td>
      <td>0.1189</td>
      <td>-0.1764</td>
      <td>0.1339</td>
      <td>-1.5439</td>
    </tr>
    <tr>
      <th>9</th>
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
      <td>NaN</td>
    </tr>
    <tr>
      <th>11</th>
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
      <th>12</th>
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
df_plot = pd.DataFrame(mse_plot).T
colores = ["#6c757d", "#2b5c8f", "#e07a5f"]
etiquetas_x = [f"{c}\n({len(CONJUNTOS[c])} vars)" for c in df_plot.index]

vals_zoom = df_plot.to_numpy().ravel()
vals_zoom = vals_zoom[vals_zoom <= mse_dummy + 0.15]
y_lo = float(vals_zoom.min()) - 0.03
y_hi = float(max(mse_dummy, vals_zoom.max())) + 0.04

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

for ax, titulo, ylim, en_zoom in [
    (axes[0], "MSE de validación — escala completa", (0, max(df_plot.to_numpy().max(), mse_dummy) * 1.18), False),
    (axes[1], f"MSE de validación — zoom [{y_lo:.2f}, {y_hi:.2f}]", (y_lo, y_hi), True),
]:
    df_plot.plot(kind="bar", ax=ax, color=colores, width=0.75)
    ax.axhline(mse_dummy, color="black", linestyle="--", linewidth=1, label=f"Dummy ({mse_dummy:.3f})")
    ax.set_ylim(*ylim)
    ax.set_title(titulo, fontsize=10.5)
    ax.set_xticklabels(etiquetas_x, rotation=0)
    ax.set_ylabel("MSE medio (RepeatedKFold 5×5)")
    ax.legend(fontsize=8, loc="upper right")

    offset = (ylim[1] - ylim[0]) * 0.015
    for cont in ax.containers:
        for bar in cont:
            h = bar.get_height()
            xp = bar.get_x() + bar.get_width() / 2
            if en_zoom and h > y_hi:
                ax.text(
                    xp, y_hi - (y_hi - y_lo) * 0.03, f"↑ {fmt_valor(h)}",
                    ha="center", va="top", fontsize=7, color="white",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="#495057", edgecolor="none"),
                )
            else:
                ax.text(xp, h + offset, fmt_valor(h), ha="center", va="bottom", fontsize=7)

plt.tight_layout(w_pad=2.5)
plt.show()
```


    
![png](2_2_regresion_gd_files/2_2_regresion_gd_10_0.png)
    


## 5. Comparación de coeficientes, predicciones y residuos

Comparamos los coeficientes ajustados sobre todo `train.csv` y las predicciones fuera de muestra (`cross_val_predict` con `KF_RESIDUOS`) entre `LinearRegressionGD` (*full-batch*) y `LinearRegression` de scikit-learn en los cuatro conjuntos.

Dado que los hiperparámetros óptimos de la sección 3 actúan como parada temprana (*early stopping*), incluimos además una verificación de convergencia sobre `vif10` (`lr=0.05`, `n_iter=3000`) para comprobar que `LinearRegressionGD` converge al mismo mínimo exacto de OLS cuando se deja entrenar hasta el final. Por último, analizamos los residuos con `graficar_residuos`.


```python
from sklearn.model_selection import cross_val_predict

from evaluation import KF_RESIDUOS, graficar_residuos

def comparar_gd_lr(nombre, params_gd, etiqueta=None):
    pipe_gd = construir_pipeline(
        nombre,
        modelo=LinearRegressionGD(
            lr=params_gd["lr"],
            n_iter=params_gd["n_iter"],
            batch_size=params_gd["batch_size"],
            random_state=RANDOM_STATE,
        ),
    )
    pipe_lr = construir_pipeline(nombre, modelo=LinearRegression())

    pipe_gd.fit(X, y)
    pipe_lr.fit(X, y)
    m_gd = pipe_gd.named_steps["modelo"]
    m_lr = pipe_lr.named_steps["modelo"]

    pred_gd = cross_val_predict(pipe_gd, X, y, cv=KF_RESIDUOS, n_jobs=-1)
    pred_lr = cross_val_predict(pipe_lr, X, y, cv=KF_RESIDUOS, n_jobs=-1)
    dif_pred = np.abs(pred_gd - pred_lr)

    fila = {
        "caso": etiqueta or f"{nombre} (mejor full-batch)",
        "n_vars": len(CONJUNTOS[nombre]),
        "dif_intercepto": float(abs(m_gd.intercept_ - m_lr.intercept_)),
        "max_dif_coef": float(np.max(np.abs(m_gd.coef_ - m_lr.coef_))),
        "corr_coef": float(np.corrcoef(m_gd.coef_, m_lr.coef_)[0, 1]),
        "dif_media_pred": float(dif_pred.mean()),
        "dif_max_pred": float(dif_pred.max()),
        "corr_pred": float(np.corrcoef(pred_gd, pred_lr)[0, 1]),
    }
    coefs = pd.DataFrame({
        "descriptor": CONJUNTOS[nombre],
        "coef_GD": m_gd.coef_,
        "coef_sklearn": m_lr.coef_,
        "dif_abs": np.abs(m_gd.coef_ - m_lr.coef_),
    })
    preds = pd.DataFrame({
        "molecule_id": ids,
        "y_real": y,
        "pred_GD": pred_gd,
        "pred_sklearn": pred_lr,
        "dif_abs": dif_pred,
    }).sort_values("dif_abs", ascending=False)
    return fila, coefs, preds

filas_comp_mod = []
coefs_por_conj = {}
preds_por_conj = {}

for nombre in CONJUNTOS:
    fila, coefs, preds = comparar_gd_lr(nombre, mejores_params[nombre]["full-batch"])
    filas_comp_mod.append(fila)
    coefs_por_conj[nombre] = coefs
    preds_por_conj[nombre] = preds

params_conv = {"batch_size": None, "lr": 0.05, "n_iter": 3000}
fila_conv, coefs_vif_conv, preds_vif_conv = comparar_gd_lr(
    "vif10", params_conv, etiqueta="vif10 (convergido: lr=0.05, 3000 ep)"
)
filas_comp_mod.append(fila_conv)

comp_res_df = pd.DataFrame(filas_comp_mod)
print("Comparación GD vs. LinearRegression (coeficientes y predicciones OOF):")
display(comp_res_df)

print(
    f"Verificación exacta en vif10 (lr=0.05, 3000 ep) -> "
    f"dif_intercepto={fila_conv['dif_intercepto']:.2e} | "
    f"max_dif_coef={fila_conv['max_dif_coef']:.2e} | "
    f"dif_max_pred={fila_conv['dif_max_pred']:.2e}"
)

print("\nMayores discrepancias de predicción en 'original' (29 vars):")
display(preds_por_conj["original"].head(5))

print("Mayores discrepancias de predicción en 'vif10' (mejor full-batch vs. OLS):")
display(preds_por_conj["vif10"].head(5))
```

    Comparación GD vs. LinearRegression (coeficientes y predicciones OOF):
    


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
      <th>caso</th>
      <th>n_vars</th>
      <th>dif_intercepto</th>
      <th>max_dif_coef</th>
      <th>corr_coef</th>
      <th>dif_media_pred</th>
      <th>dif_max_pred</th>
      <th>corr_pred</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>completo (mejor full-batch)</td>
      <td>32</td>
      <td>0.0003</td>
      <td>3.1952</td>
      <td>0.2932</td>
      <td>0.2633</td>
      <td>23.9403</td>
      <td>0.4747</td>
    </tr>
    <tr>
      <th>1</th>
      <td>original (mejor full-batch)</td>
      <td>29</td>
      <td>0.0003</td>
      <td>3.1783</td>
      <td>0.3076</td>
      <td>0.2639</td>
      <td>25.7760</td>
      <td>0.4500</td>
    </tr>
    <tr>
      <th>2</th>
      <td>sin_exactas (mejor full-batch)</td>
      <td>25</td>
      <td>0.0000</td>
      <td>1.1280</td>
      <td>0.7374</td>
      <td>0.1218</td>
      <td>4.0830</td>
      <td>0.9174</td>
    </tr>
    <tr>
      <th>3</th>
      <td>vif10 (mejor full-batch)</td>
      <td>15</td>
      <td>0.0003</td>
      <td>0.0860</td>
      <td>0.9867</td>
      <td>0.0530</td>
      <td>0.5287</td>
      <td>0.9932</td>
    </tr>
    <tr>
      <th>4</th>
      <td>vif10 (convergido: lr=0.05, 3000 ep)</td>
      <td>15</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>1.0000</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>1.0000</td>
    </tr>
  </tbody>
</table>
</div>


    Verificación exacta en vif10 (lr=0.05, 3000 ep) -> dif_intercepto=4.44e-15 | max_dif_coef=2.36e-12 | dif_max_pred=5.84e-10
    
    Mayores discrepancias de predicción en 'original' (29 vars):
    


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
      <th>y_real</th>
      <th>pred_GD</th>
      <th>pred_sklearn</th>
      <th>dif_abs</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>182</th>
      <td>MOL_000035</td>
      <td>7.0560</td>
      <td>5.7082</td>
      <td>-20.0678</td>
      <td>25.7760</td>
    </tr>
    <tr>
      <th>281</th>
      <td>MOL_000365</td>
      <td>5.9431</td>
      <td>6.8013</td>
      <td>5.7090</td>
      <td>1.0923</td>
    </tr>
    <tr>
      <th>361</th>
      <td>MOL_000016</td>
      <td>6.7959</td>
      <td>5.8654</td>
      <td>6.7992</td>
      <td>0.9338</td>
    </tr>
    <tr>
      <th>128</th>
      <td>MOL_000351</td>
      <td>6.0000</td>
      <td>6.5470</td>
      <td>7.4146</td>
      <td>0.8677</td>
    </tr>
    <tr>
      <th>55</th>
      <td>MOL_000103</td>
      <td>5.6128</td>
      <td>6.7040</td>
      <td>7.4902</td>
      <td>0.7862</td>
    </tr>
  </tbody>
</table>
</div>


    Mayores discrepancias de predicción en 'vif10' (mejor full-batch vs. OLS):
    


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
      <th>y_real</th>
      <th>pred_GD</th>
      <th>pred_sklearn</th>
      <th>dif_abs</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>182</th>
      <td>MOL_000035</td>
      <td>7.0560</td>
      <td>5.9185</td>
      <td>5.3899</td>
      <td>0.5287</td>
    </tr>
    <tr>
      <th>174</th>
      <td>MOL_000303</td>
      <td>6.0655</td>
      <td>6.3320</td>
      <td>6.5442</td>
      <td>0.2122</td>
    </tr>
    <tr>
      <th>221</th>
      <td>MOL_000488</td>
      <td>5.5346</td>
      <td>5.5775</td>
      <td>5.3866</td>
      <td>0.1909</td>
    </tr>
    <tr>
      <th>55</th>
      <td>MOL_000103</td>
      <td>5.6128</td>
      <td>6.5169</td>
      <td>6.7075</td>
      <td>0.1906</td>
    </tr>
    <tr>
      <th>335</th>
      <td>MOL_000352</td>
      <td>7.0555</td>
      <td>6.6646</td>
      <td>6.8507</td>
      <td>0.1861</td>
    </tr>
  </tbody>
</table>
</div>



```python
fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.8))

# Panel 1: original (29 vars) — inestabilidad de OLS vs. GD óptimo
c_orig = coefs_por_conj["original"].sort_values("coef_sklearn")
y_o = np.arange(len(c_orig))
h = 0.38
axes[0].barh(y_o - h / 2, c_orig["coef_sklearn"], height=h, label="LinearRegression (sklearn)", color="#6c757d")
axes[0].barh(y_o + h / 2, c_orig["coef_GD"], height=h, label="GD mejor (full-batch)", color="#2b5c8f")
axes[0].set_yticks(y_o)
axes[0].set_yticklabels(c_orig["descriptor"], fontsize=8.5)
axes[0].axvline(0, color="black", linewidth=0.8)
axes[0].set_xlabel("Coeficiente (variables estandarizadas)")
axes[0].set_ylabel("Descriptor molecular")
axes[0].set_title("original (29 vars): inestabilidad OLS vs. GD")
axes[0].legend(fontsize=8.5)

# Panel 2: vif10 (15 vars) — OLS vs. GD convergido vs. GD óptimo (early stopping)
c_vif = coefs_por_conj["vif10"].merge(
    coefs_vif_conv[["descriptor", "coef_GD"]].rename(columns={"coef_GD": "coef_GD_conv"}),
    on="descriptor",
).sort_values("coef_sklearn")
y_v = np.arange(len(c_vif))
h3 = 0.26
axes[1].barh(y_v - h3, c_vif["coef_sklearn"], height=h3, label="LinearRegression (sklearn)", color="#6c757d")
axes[1].barh(y_v, c_vif["coef_GD_conv"], height=h3, label="GD convergido (lr=0.05, 3000 ep)", color="#2a9d8f")
axes[1].barh(y_v + h3, c_vif["coef_GD"], height=h3, label="GD mejor (early stopping)", color="#2b5c8f")
axes[1].set_yticks(y_v)
axes[1].set_yticklabels(c_vif["descriptor"], fontsize=9)
axes[1].axvline(0, color="black", linewidth=0.8)
axes[1].set_xlabel("Coeficiente (variables estandarizadas)")
axes[1].set_ylabel("Descriptor molecular")
axes[1].set_title("vif10 (15 vars): equivalencia con OLS y encogimiento")
axes[1].legend(fontsize=8.5)

plt.tight_layout(w_pad=2.5)
plt.show()
```


    
![png](2_2_regresion_gd_files/2_2_regresion_gd_13_0.png)
    



```python
p_win = mejores_params["vif10"]["mini-batch"]
etq_win = f"GD [vif10] (bs={p_win['batch_size']}, lr={p_win['lr']:g}, {p_win['n_iter']} ep)"

pipe_gd_win = construir_pipeline(
    "vif10",
    modelo=LinearRegressionGD(
        lr=p_win["lr"],
        n_iter=p_win["n_iter"],
        batch_size=p_win["batch_size"],
        random_state=RANDOM_STATE,
    ),
)

graficar_residuos(pipe_gd_win, etq_win, X, y)
graficar_residuos(construir_pipeline("vif10", modelo=LinearRegression()), "LinearRegression [vif10]", X, y)
graficar_residuos(construir_pipeline("original", modelo=LinearRegression()), "LinearRegression [original]", X, y)
```


    
![png](2_2_regresion_gd_files/2_2_regresion_gd_14_0.png)
    



    
![png](2_2_regresion_gd_files/2_2_regresion_gd_14_1.png)
    



    
![png](2_2_regresion_gd_files/2_2_regresion_gd_14_2.png)
    


## 6. (Extra) Evaluación de PCA sobre `original` (80%, 90% y 95%)

En la sección 1.6 del preprocesamiento se comprobó que, sobre las 29 variables limpias y estandarizadas de `original`, se necesitan **5**, **8** y **10** componentes principales para retener el **80%**, **90%** y **95%** de la varianza explicada, respectivamente.

Aquí evaluamos si esa reducción dimensional no supervisada aporta valor predictivo en los modelos lineales (`LinearRegression` y `LinearRegressionGD` *full-batch*), frente a `original` sin PCA y a la selección manual `vif10`.


```python
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, cross_validate

from evaluation import CV, evaluar_modelo, guardar_resultados, tabla_iteraciones
from preprocessing import crear_pipeline

# Referencias sin PCA (solo para comparar en la tabla y el gráfico)
res_dummy_pca = evaluar_modelo(
    "DummyRegressor (media)",
    crear_pipeline(modelo=DummyRegressor(strategy="mean")),
    X, y,
)
res_lr_orig_pca = evaluar_modelo(
    "LinearRegression [original]",
    crear_pipeline(modelo=LinearRegression()),
    X, y,
)
res_lr_vif_pca = evaluar_modelo(
    "LinearRegression [vif10]",
    construir_pipeline("vif10", modelo=LinearRegression()),
    X, y,
)

def evaluar_gd_ref(nombre):
    p = mejores_params[nombre]["full-batch"]
    return evaluar_modelo(
        f"GD [{nombre}] (full-batch, lr={p['lr']:g}, {p['n_iter']} ep)",
        construir_pipeline(
            nombre,
            modelo=LinearRegressionGD(
                lr=p["lr"], n_iter=p["n_iter"],
                batch_size=None, random_state=RANDOM_STATE,
            ),
        ),
        X, y,
    )

res_gd_orig_pca = evaluar_gd_ref("original")
res_gd_vif_pca = evaluar_gd_ref("vif10")

resultados_pca = []
filas_comp_pca = [
    res_dummy_pca, res_lr_orig_pca, res_gd_orig_pca,
    res_lr_vif_pca, res_gd_vif_pca,
]
filas_k = []
mse_pca_plot = {
    "original\n(29 vars)": {
        "LinearRegression": res_lr_orig_pca["mse_val"],
        "GD full-batch": res_gd_orig_pca["mse_val"],
    },
    "vif10\n(15 vars)": {
        "LinearRegression": res_lr_vif_pca["mse_val"],
        "GD full-batch": res_gd_vif_pca["mse_val"],
    },
}


grid_gd_pca = {
    "modelo__lr": [0.005, 0.01, 0.05],
    "modelo__n_iter": [200, 500, 1000, 2000],
}

for u in (0.80, 0.90, 0.95):
    pct = int(u * 100)

    # 1) PCA + LinearRegression
    pipe_lr_pca = crear_pipeline(pca=PCA(n_components=u), modelo=LinearRegression())
    cv_est = cross_validate(pipe_lr_pca, X, y, cv=CV, return_estimator=True, n_jobs=-1)
    ks = [int(e.named_steps["pca"].n_components_) for e in cv_est["estimator"]]
    filas_k.append({
        "varianza_objetivo": f"{pct}%",
        "k_cv_media": float(np.mean(ks)),
        "k_cv_min_max": f"{min(ks)}–{max(ks)}",
    })

    res_pca_lr = evaluar_modelo(f"LinearRegression [PCA {pct}%]", pipe_lr_pca, X, y)
    resultados_pca.append(res_pca_lr)
    filas_comp_pca.append(res_pca_lr)

    # 2) PCA + LinearRegressionGD (full-batch)
    pipe_gd_base = crear_pipeline(
        pca=PCA(n_components=u),
        modelo=LinearRegressionGD(batch_size=None, random_state=RANDOM_STATE),
    )
    gs_pca = GridSearchCV(
        pipe_gd_base,
        param_grid=grid_gd_pca,
        cv=CV,
        scoring="neg_mean_squared_error",
        error_score=np.nan,
        n_jobs=-1,
    )
    gs_pca.fit(X, y)
    best_lr = float(gs_pca.best_params_["modelo__lr"])
    best_it = int(gs_pca.best_params_["modelo__n_iter"])

    pipe_gd_pca = crear_pipeline(
        pca=PCA(n_components=u),
        modelo=LinearRegressionGD(
            lr=best_lr, n_iter=best_it, batch_size=None, random_state=RANDOM_STATE,
        ),
    )
    res_pca_gd = evaluar_modelo(
        f"GD [PCA {pct}%] (full-batch, lr={best_lr:g}, {best_it} ep)",
        pipe_gd_pca, X, y,
    )
    resultados_pca.append(res_pca_gd)
    filas_comp_pca.append(res_pca_gd)

    mse_pca_plot[f"PCA {pct}%\n(~{round(np.mean(ks))} comp.)"] = {
        "LinearRegression": res_pca_lr["mse_val"],
        "GD full-batch": res_pca_gd["mse_val"],
    }

ruta_pca = guardar_resultados(resultados_pca, "2_2_pca.csv")
print(f"Resultados PCA guardados en: {ruta_pca}\n")

print("Componentes retenidos por fold en CV (RepeatedKFold 5×5):")
display(pd.DataFrame(filas_k))

print("\nComparativa PCA (80%, 90%, 95%) vs. 'original' y 'vif10' sin PCA:")
comp_pca_df = tabla_iteraciones(filas_comp_pca, referencia="DummyRegressor (media)")
comp_pca_df["gap_mse"] = comp_pca_df["mse_val"] - comp_pca_df["mse_train"]
display(comp_pca_df)
```

    Resultados PCA guardados en: resultados\2_2_pca.csv
    
    Componentes retenidos por fold en CV (RepeatedKFold 5×5):
    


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
      <th>varianza_objetivo</th>
      <th>k_cv_media</th>
      <th>k_cv_min_max</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>80%</td>
      <td>5.4400</td>
      <td>5–6</td>
    </tr>
    <tr>
      <th>1</th>
      <td>90%</td>
      <td>8.0000</td>
      <td>8–8</td>
    </tr>
    <tr>
      <th>2</th>
      <td>95%</td>
      <td>10.0000</td>
      <td>10–10</td>
    </tr>
  </tbody>
</table>
</div>


    
    Comparativa PCA (80%, 90%, 95%) vs. 'original' y 'vif10' sin PCA:
    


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
      <td>GD [vif10] (full-batch, lr=0.01, 500 ep)</td>
      <td>0.9775</td>
      <td>1.0824</td>
      <td>0.1073</td>
      <td>1.0656</td>
      <td>0.1886</td>
      <td>0.9886</td>
      <td>1.0391</td>
      <td>0.7928</td>
      <td>0.8353</td>
      <td>0.2230</td>
      <td>0.1267</td>
      <td>-0.1863</td>
      <td>0.1049</td>
    </tr>
    <tr>
      <th>1</th>
      <td>GD [original] (full-batch, lr=0.01, 500 ep)</td>
      <td>0.9606</td>
      <td>1.0908</td>
      <td>0.1102</td>
      <td>1.0837</td>
      <td>0.1751</td>
      <td>0.9800</td>
      <td>1.0431</td>
      <td>0.7859</td>
      <td>0.8379</td>
      <td>0.2364</td>
      <td>0.1201</td>
      <td>-0.1778</td>
      <td>0.1302</td>
    </tr>
    <tr>
      <th>2</th>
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
    </tr>
    <tr>
      <th>3</th>
      <td>GD [PCA 95%] (full-batch, lr=0.005, 1000 ep)</td>
      <td>1.0649</td>
      <td>1.1504</td>
      <td>0.1045</td>
      <td>1.1371</td>
      <td>0.1830</td>
      <td>1.0319</td>
      <td>1.0715</td>
      <td>0.8333</td>
      <td>0.8679</td>
      <td>0.1535</td>
      <td>0.0723</td>
      <td>-0.1182</td>
      <td>0.0855</td>
    </tr>
    <tr>
      <th>4</th>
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
      <th>5</th>
      <td>GD [PCA 80%] (full-batch, lr=0.05, 500 ep)</td>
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
      <th>6</th>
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
      <th>7</th>
      <td>GD [PCA 90%] (full-batch, lr=0.005, 1000 ep)</td>
      <td>1.1300</td>
      <td>1.2065</td>
      <td>0.0907</td>
      <td>1.1924</td>
      <td>0.1171</td>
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
      <th>8</th>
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
    </tr>
    <tr>
      <th>10</th>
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
    </tr>
  </tbody>
</table>
</div>



```python
df_pca_plot = pd.DataFrame(mse_pca_plot).T
mse_d = res_dummy_pca["mse_val"]

vals_zoom = df_pca_plot.to_numpy().ravel()
vals_zoom = vals_zoom[vals_zoom <= mse_d + 0.15]
y_lo = float(vals_zoom.min()) - 0.03
y_hi = float(max(mse_d, vals_zoom.max())) + 0.04

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))

for ax, titulo, ylim, en_zoom in [
    (axes[0], "MSE de validación — escala completa", (0, max(df_pca_plot.to_numpy().max(), mse_d) * 1.18), False),
    (axes[1], f"MSE de validación — zoom [{y_lo:.2f}, {y_hi:.2f}]", (y_lo, y_hi), True),
]:
    df_pca_plot.plot(kind="bar", ax=ax, color=["#6c757d", "#2b5c8f"], width=0.72)
    ax.axhline(mse_d, color="black", linestyle="--", linewidth=1, label=f"Dummy ({mse_d:.3f})")
    ax.set_ylim(*ylim)
    ax.set_title(titulo, fontsize=10.5)
    ax.set_xticklabels(df_pca_plot.index, rotation=0)
    ax.set_xlabel("Conjunto / transformación")
    ax.set_ylabel("MSE medio (RepeatedKFold 5×5)")
    ax.legend(fontsize=8, loc="upper right")

    offset = (ylim[1] - ylim[0]) * 0.015
    for cont in ax.containers:
        for bar in cont:
            h = bar.get_height()
            xp = bar.get_x() + bar.get_width() / 2
            if en_zoom and h > y_hi:
                ax.text(
                    xp, y_hi - (y_hi - y_lo) * 0.03, f"↑ {h:.3f}",
                    ha="center", va="top", fontsize=7.5, color="white",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="#495057", edgecolor="none"),
                )
            else:
                ax.text(xp, h + offset, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

plt.tight_layout(w_pad=2.5)
plt.show()
```


    
![png](2_2_regresion_gd_files/2_2_regresion_gd_17_0.png)
    

