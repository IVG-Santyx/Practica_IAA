# 2.2 Model 1: regresión lineal propia con descenso del gradiente

La clase `LinearRegressionGD` (en `linear_gd.py`) adapta la implementación del Laboratorio 7 para ser compatible con `scikit-learn` (`BaseEstimator`, `RegressorMixin`), normalizar el gradiente por el tamaño del lote (MSE) y soportar descenso del gradiente por lotes (*full-batch*) y por minilotes (*mini-batch* / SGD).


```python
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_predict

from preprocessing import crear_pipeline
from evaluation import (
    CV,
    KF_RESIDUOS,
    RANDOM_STATE,
    evaluar_modelo,
    graficar_residuos,
    guardar_resultados,
    tabla_iteraciones,
)
from linear_gd import LinearRegressionGD

sns.set_theme(style="whitegrid")

train_df = pd.read_csv("train.csv")
features = [c for c in train_df.columns if c not in ["molecule_id", "pIC50"]]
X = train_df[features].copy()
y = train_df["pIC50"].copy()
ids = train_df["molecule_id"].copy()
```

## Efecto de la estandarización y la tasa de aprendizaje

Comparamos la convergencia (MSE de entrenamiento por época) **con** `StandardScaler` (`crear_pipeline()`) frente a **sin** estandarización (`crear_pipeline(escalador=None)`), probando varias tasas de aprendizaje.


```python
N_ITER_EXP = 500

# Preparamos dos vistas de train: estandarizada y en escala original
pipe_std = crear_pipeline()
X_std = pipe_std.fit_transform(X)
cols_modelo = list(pipe_std.named_steps["limpieza"].get_feature_names_out())

pipe_raw = crear_pipeline(escalador=None)
X_raw = pipe_raw.fit_transform(X)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

# Con estandarización
lrs_std = [0.001, 0.01, 0.05, 0.15]
res_std = []
for lr in lrs_std:
    modelo = LinearRegressionGD(lr=lr, n_iter=N_ITER_EXP, batch_size=None)
    modelo.fit(X_std, y)
    epocas = np.arange(1, len(modelo.cost_) + 1)
    etiqueta = f"lr={lr}" + (" (diverge)" if modelo.diverged_ else f" (final={modelo.cost_[-1]:.3f})")
    axes[0].plot(epocas, modelo.cost_, label=etiqueta)
    res_std.append({
        "escalado": "Sí (StandardScaler)",
        "lr": lr,
        "epocas_completadas": modelo.n_iter_,
        "diverge": modelo.diverged_,
        "mse_inicial": modelo.cost_[0] if modelo.cost_ else np.nan,
        "mse_final": modelo.cost_[-1] if (modelo.cost_ and not modelo.diverged_) else np.nan,
    })

axes[0].set_title("Convergencia CON estandarización")
axes[0].set_xlabel("Época")
axes[0].set_ylabel("MSE (entrenamiento)")
axes[0].set_ylim(0.5, 5.0)
axes[0].legend()

# Sin estandarización
lrs_raw = [1e-8, 1e-7, 5e-7, 1e-5]
res_raw = []
for lr in lrs_raw:
    modelo = LinearRegressionGD(lr=lr, n_iter=N_ITER_EXP, batch_size=None)
    modelo.fit(X_raw, y)
    epocas = np.arange(1, len(modelo.cost_) + 1)
    etiqueta = f"lr={lr:.0e}" + (" (diverge)" if modelo.diverged_ else f" (final={modelo.cost_[-1]:.3f})")
    axes[1].plot(epocas, modelo.cost_, label=etiqueta)
    res_raw.append({
        "escalado": "No (escala original)",
        "lr": lr,
        "epocas_completadas": modelo.n_iter_,
        "diverge": modelo.diverged_,
        "mse_inicial": modelo.cost_[0] if modelo.cost_ else np.nan,
        "mse_final": modelo.cost_[-1] if (modelo.cost_ and not modelo.diverged_) else np.nan,
    })

axes[1].set_title("Convergencia SIN estandarización")
axes[1].set_xlabel("Época")
axes[1].set_ylabel("MSE (entrenamiento)")
axes[1].set_ylim(0.5, 50.0)
axes[1].legend()

plt.tight_layout()
plt.show()

display(pd.DataFrame(res_std + res_raw))
```

    c:\Users\santi\Desktop\clases\IAA\.venv\Lib\site-packages\numpy\_core\_methods.py:132: RuntimeWarning: overflow encountered in reduce
      ret = umr_sum(arr, axis, dtype, out, keepdims, where=where)
    c:\Users\santi\Desktop\clases\IAA\Lliurable Laboratori\linear_gd.py:62: RuntimeWarning: overflow encountered in square
      return float(np.mean(errors ** 2))
    


    
![png](2_2_regresion_gd_files/2_2_regresion_gd_3_1.png)
    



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
      <th>escalado</th>
      <th>lr</th>
      <th>epocas_completadas</th>
      <th>diverge</th>
      <th>mse_inicial</th>
      <th>mse_final</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Sí (StandardScaler)</td>
      <td>1.000000e-03</td>
      <td>500</td>
      <td>False</td>
      <td>41.987278</td>
      <td>6.586376</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Sí (StandardScaler)</td>
      <td>1.000000e-02</td>
      <td>500</td>
      <td>False</td>
      <td>40.504233</td>
      <td>0.973340</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Sí (StandardScaler)</td>
      <td>5.000000e-02</td>
      <td>500</td>
      <td>False</td>
      <td>34.292945</td>
      <td>0.940660</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Sí (StandardScaler)</td>
      <td>1.500000e-01</td>
      <td>368</td>
      <td>True</td>
      <td>21.479177</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>4</th>
      <td>No (escala original)</td>
      <td>1.000000e-08</td>
      <td>500</td>
      <td>False</td>
      <td>39.451994</td>
      <td>2.921862</td>
    </tr>
    <tr>
      <th>5</th>
      <td>No (escala original)</td>
      <td>1.000000e-07</td>
      <td>500</td>
      <td>False</td>
      <td>19.480323</td>
      <td>2.498222</td>
    </tr>
    <tr>
      <th>6</th>
      <td>No (escala original)</td>
      <td>5.000000e-07</td>
      <td>500</td>
      <td>False</td>
      <td>25.371996</td>
      <td>2.231188</td>
    </tr>
    <tr>
      <th>7</th>
      <td>No (escala original)</td>
      <td>1.000000e-05</td>
      <td>99</td>
      <td>True</td>
      <td>45585.045358</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>
</div>


## Efecto del tamaño del lote (`batch_size`)

Sobre los datos estandarizados y con una tasa de aprendizaje fija, comparamos SGD (`batch_size=1`), *mini-batch* (`16`, `32`, `64`) y *full-batch* (`None`).


```python
N_ITER_BATCH = 200
LR_BATCH = 0.01
batch_sizes = [1, 16, 32, 64, None]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
filas_batch = []

for bs in batch_sizes:
    t0 = time.perf_counter()
    modelo = LinearRegressionGD(
        lr=LR_BATCH, n_iter=N_ITER_BATCH, batch_size=bs, random_state=RANDOM_STATE
    )
    modelo.fit(X_std, y)
    duracion = time.perf_counter() - t0

    nombre = "full-batch (390)" if bs is None else f"batch_size={bs}"
    epocas = np.arange(1, len(modelo.cost_) + 1)
    axes[0].plot(epocas, modelo.cost_, label=nombre, alpha=0.85)
    axes[1].plot(epocas, modelo.cost_, label=nombre, alpha=0.85)

    filas_batch.append({
        "batch_size": "full-batch" if bs is None else bs,
        "pasos_por_epoca": 1 if bs is None else int(np.ceil(len(X_std) / bs)),
        "diverge": modelo.diverged_,
        "mse_final_train": modelo.cost_[-1] if (modelo.cost_ and not modelo.diverged_) else np.nan,
        "tiempo_s": round(duracion, 3),
    })

axes[0].set_title(f"Convergencia por tamaño de lote (lr={LR_BATCH})")
axes[0].set_xlabel("Época")
axes[0].set_ylabel("MSE (entrenamiento)")
axes[0].legend()

axes[1].set_title("Detalle (primeras 50 épocas)")
axes[1].set_xlabel("Época")
axes[1].set_ylabel("MSE (entrenamiento)")
axes[1].set_xlim(1, 50)
axes[1].set_ylim(0.8, 3.0)
axes[1].legend()

plt.tight_layout()
plt.show()

display(pd.DataFrame(filas_batch))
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
      <th>batch_size</th>
      <th>pasos_por_epoca</th>
      <th>diverge</th>
      <th>mse_final_train</th>
      <th>tiempo_s</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>390</td>
      <td>False</td>
      <td>1.190837</td>
      <td>1.220</td>
    </tr>
    <tr>
      <th>1</th>
      <td>16</td>
      <td>25</td>
      <td>False</td>
      <td>0.946144</td>
      <td>0.117</td>
    </tr>
    <tr>
      <th>2</th>
      <td>32</td>
      <td>13</td>
      <td>False</td>
      <td>0.944835</td>
      <td>0.049</td>
    </tr>
    <tr>
      <th>3</th>
      <td>64</td>
      <td>7</td>
      <td>False</td>
      <td>0.954429</td>
      <td>0.033</td>
    </tr>
    <tr>
      <th>4</th>
      <td>full-batch</td>
      <td>1</td>
      <td>False</td>
      <td>1.014865</td>
      <td>0.004</td>
    </tr>
  </tbody>
</table>
</div>


## Evaluación con validación cruzada (`RepeatedKFold 5×5`) y comparación con `LinearRegression`

Evaluamos las configuraciones de `LinearRegressionGD` con el mismo protocolo de 2.1 y guardamos los resultados en `resultados/2_2_gd.csv`.


```python
pipe_gd_full = crear_pipeline(
    modelo=LinearRegressionGD(lr=0.05, n_iter=2000, batch_size=None, random_state=RANDOM_STATE)
)
pipe_gd_mini = crear_pipeline(
    modelo=LinearRegressionGD(lr=0.01, n_iter=500, batch_size=32, random_state=RANDOM_STATE)
)
pipe_lr = crear_pipeline(modelo=LinearRegression())

resultados_gd = [
    evaluar_modelo("LinearRegressionGD (full-batch, lr=0.05, 2000 ep)", pipe_gd_full, X, y),
    evaluar_modelo("LinearRegressionGD (mini-batch=32, lr=0.01, 500 ep)", pipe_gd_mini, X, y),
]

guardar_resultados(resultados_gd, "2_2_gd.csv")

base_df = pd.read_csv("resultados/2_1_base.csv")
todos = pd.concat([base_df, pd.DataFrame(resultados_gd)], ignore_index=True)
display(tabla_iteraciones(todos))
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
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>LinearRegressionGD (mini-batch=32, lr=0.01, 50...</td>
      <td>0.922543</td>
      <td>1.110876</td>
      <td>0.127347</td>
      <td>1.138893</td>
      <td>0.146558</td>
      <td>0.960385</td>
      <td>1.052178</td>
      <td>0.771134</td>
      <td>0.843601</td>
      <td>0.266663</td>
      <td>0.103774</td>
      <td>-1.575066</td>
    </tr>
    <tr>
      <th>1</th>
      <td>LinearRegressionGD (full-batch, lr=0.05, 2000 ep)</td>
      <td>0.914366</td>
      <td>1.115560</td>
      <td>0.133532</td>
      <td>1.138976</td>
      <td>0.171649</td>
      <td>0.956111</td>
      <td>1.054213</td>
      <td>0.766141</td>
      <td>0.842633</td>
      <td>0.273156</td>
      <td>0.100084</td>
      <td>-1.570382</td>
    </tr>
    <tr>
      <th>2</th>
      <td>DummyRegressor (media)</td>
      <td>1.258175</td>
      <td>1.268639</td>
      <td>0.084421</td>
      <td>1.249314</td>
      <td>0.114839</td>
      <td>1.121646</td>
      <td>1.125720</td>
      <td>0.912898</td>
      <td>0.916440</td>
      <td>0.000000</td>
      <td>-0.021155</td>
      <td>-1.417303</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Referencia: LinearRegression (base)</td>
      <td>0.898608</td>
      <td>2.685942</td>
      <td>3.186647</td>
      <td>1.215731</td>
      <td>0.271060</td>
      <td>0.947802</td>
      <td>1.445438</td>
      <td>0.760690</td>
      <td>0.911138</td>
      <td>0.285710</td>
      <td>-1.106107</td>
      <td>0.000000</td>
    </tr>
  </tbody>
</table>
</div>


## Comparación de coeficientes, predicciones y residuos

Comparamos los pesos ajustados sobre todo `train` estandarizado y las predicciones fuera de muestra (`cross_val_predict` con el mismo `KF_RESIDUOS` de 2.1).


```python
pipe_gd_full.fit(X, y)
pipe_lr.fit(X, y)

m_gd = pipe_gd_full.named_steps["modelo"]
m_lr = pipe_lr.named_steps["modelo"]

print(f"Intercepto -> GD: {m_gd.intercept_:.4f} | sklearn: {m_lr.intercept_:.4f} | dif: {m_gd.intercept_ - m_lr.intercept_:.4f}")

comp_coefs = pd.DataFrame({
    "descriptor": cols_modelo,
    "coef_GD": m_gd.coef_,
    "coef_sklearn": m_lr.coef_,
    "dif_abs": np.abs(m_gd.coef_ - m_lr.coef_),
}).sort_values("dif_abs", ascending=False)

display(comp_coefs)

fig, ax = plt.subplots(figsize=(10, 6.5))
orden = comp_coefs.sort_values("coef_sklearn")
pos = np.arange(len(orden))
h = 0.38
ax.barh(pos - h/2, orden["coef_sklearn"], height=h, label="LinearRegression (sklearn)", color="#2b5c8f")
ax.barh(pos + h/2, orden["coef_GD"], height=h, label="LinearRegressionGD (full-batch)", color="#e07a5f")
ax.set_yticks(pos)
ax.set_yticklabels(orden["descriptor"])
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Coeficiente (variables estandarizadas)")
ax.set_title("Comparación de coeficientes: GD propio vs. LinearRegression")
ax.legend()
plt.tight_layout()
plt.show()

pred_gd = cross_val_predict(pipe_gd_full, X, y, cv=KF_RESIDUOS, n_jobs=-1)
pred_lr = cross_val_predict(pipe_lr, X, y, cv=KF_RESIDUOS, n_jobs=-1)
dif_pred = pd.DataFrame({
    "molecule_id": ids,
    "y_real": y,
    "pred_GD": pred_gd,
    "pred_sklearn": pred_lr,
    "dif_abs": np.abs(pred_gd - pred_lr),
}).sort_values("dif_abs", ascending=False)

print(f"Dif. media abs predicciones: {dif_pred['dif_abs'].mean():.4f}")
print(f"Dif. máx abs predicciones:   {dif_pred['dif_abs'].max():.4f}")
print(f"Correlación entre preds:     {np.corrcoef(pred_gd, pred_lr)[0, 1]:.4f}")
display(dif_pred.head(5))

graficar_residuos(pipe_gd_full, "LinearRegressionGD (full-batch)", X, y)
```

    Intercepto -> GD: 6.3949 | sklearn: 6.3949 | dif: -0.0000
    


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
      <th>coef_GD</th>
      <th>coef_sklearn</th>
      <th>dif_abs</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>4</th>
      <td>AtomC</td>
      <td>-0.240953</td>
      <td>-3.181418</td>
      <td>2.940464</td>
    </tr>
    <tr>
      <th>2</th>
      <td>HeteroAtoms</td>
      <td>-0.599429</td>
      <td>-2.583697</td>
      <td>1.984268</td>
    </tr>
    <tr>
      <th>28</th>
      <td>LabuteASA</td>
      <td>0.355049</td>
      <td>1.923238</td>
      <td>1.568189</td>
    </tr>
    <tr>
      <th>27</th>
      <td>HeavyAtoms</td>
      <td>0.040931</td>
      <td>1.312795</td>
      <td>1.271864</td>
    </tr>
    <tr>
      <th>5</th>
      <td>ValenceElectrons</td>
      <td>0.418661</td>
      <td>1.065786</td>
      <td>0.647125</td>
    </tr>
    <tr>
      <th>3</th>
      <td>NOCount</td>
      <td>-0.362638</td>
      <td>0.239023</td>
      <td>0.601662</td>
    </tr>
    <tr>
      <th>8</th>
      <td>ExactMW</td>
      <td>0.048605</td>
      <td>-0.374728</td>
      <td>0.423333</td>
    </tr>
    <tr>
      <th>21</th>
      <td>MW</td>
      <td>0.570472</td>
      <td>0.968000</td>
      <td>0.397527</td>
    </tr>
    <tr>
      <th>12</th>
      <td>AtomF</td>
      <td>0.146970</td>
      <td>0.488091</td>
      <td>0.341121</td>
    </tr>
    <tr>
      <th>7</th>
      <td>TPSA</td>
      <td>0.513288</td>
      <td>0.748093</td>
      <td>0.234805</td>
    </tr>
    <tr>
      <th>22</th>
      <td>NHOHCount</td>
      <td>-0.586484</td>
      <td>-0.773564</td>
      <td>0.187079</td>
    </tr>
    <tr>
      <th>14</th>
      <td>AtomN</td>
      <td>-0.124721</td>
      <td>-0.256474</td>
      <td>0.131753</td>
    </tr>
    <tr>
      <th>20</th>
      <td>AtomO</td>
      <td>-0.354426</td>
      <td>-0.477389</td>
      <td>0.122963</td>
    </tr>
    <tr>
      <th>15</th>
      <td>MR</td>
      <td>-0.313645</td>
      <td>-0.224135</td>
      <td>0.089510</td>
    </tr>
    <tr>
      <th>6</th>
      <td>HBD</td>
      <td>0.642532</td>
      <td>0.726165</td>
      <td>0.083633</td>
    </tr>
    <tr>
      <th>1</th>
      <td>FractionCSP3</td>
      <td>0.047405</td>
      <td>-0.034885</td>
      <td>0.082290</td>
    </tr>
    <tr>
      <th>0</th>
      <td>Rings</td>
      <td>0.103810</td>
      <td>0.181945</td>
      <td>0.078134</td>
    </tr>
    <tr>
      <th>9</th>
      <td>AtomS</td>
      <td>0.202583</td>
      <td>0.274919</td>
      <td>0.072335</td>
    </tr>
    <tr>
      <th>16</th>
      <td>BertzCT</td>
      <td>-0.400560</td>
      <td>-0.341442</td>
      <td>0.059117</td>
    </tr>
    <tr>
      <th>24</th>
      <td>AromaticRings</td>
      <td>-0.059944</td>
      <td>-0.004377</td>
      <td>0.055567</td>
    </tr>
    <tr>
      <th>11</th>
      <td>AliphaticRings</td>
      <td>0.224732</td>
      <td>0.276933</td>
      <td>0.052201</td>
    </tr>
    <tr>
      <th>25</th>
      <td>AtomCl</td>
      <td>0.158229</td>
      <td>0.207131</td>
      <td>0.048902</td>
    </tr>
    <tr>
      <th>13</th>
      <td>SaturatedRings</td>
      <td>-0.309317</td>
      <td>-0.343919</td>
      <td>0.034602</td>
    </tr>
    <tr>
      <th>18</th>
      <td>AromaticHeterocycles</td>
      <td>0.291009</td>
      <td>0.265006</td>
      <td>0.026003</td>
    </tr>
    <tr>
      <th>17</th>
      <td>LogP</td>
      <td>-0.344761</td>
      <td>-0.363297</td>
      <td>0.018536</td>
    </tr>
    <tr>
      <th>10</th>
      <td>HBA</td>
      <td>0.383158</td>
      <td>0.376069</td>
      <td>0.007089</td>
    </tr>
    <tr>
      <th>26</th>
      <td>RotatableBonds</td>
      <td>-0.353256</td>
      <td>-0.347441</td>
      <td>0.005815</td>
    </tr>
    <tr>
      <th>23</th>
      <td>Heterocycles</td>
      <td>-0.274889</td>
      <td>-0.273358</td>
      <td>0.001531</td>
    </tr>
    <tr>
      <th>19</th>
      <td>BalabanJ</td>
      <td>-0.354645</td>
      <td>-0.353151</td>
      <td>0.001494</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](2_2_regresion_gd_files/2_2_regresion_gd_9_2.png)
    


    Dif. media abs predicciones: 0.1274
    Dif. máx abs predicciones:   25.9474
    Correlación entre preds:     0.4587
    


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
      <td>7.056011</td>
      <td>5.879570</td>
      <td>-20.067803</td>
      <td>25.947373</td>
    </tr>
    <tr>
      <th>361</th>
      <td>MOL_000016</td>
      <td>6.795880</td>
      <td>5.991231</td>
      <td>6.799212</td>
      <td>0.807981</td>
    </tr>
    <tr>
      <th>285</th>
      <td>MOL_000191</td>
      <td>5.552842</td>
      <td>5.466176</td>
      <td>6.230509</td>
      <td>0.764333</td>
    </tr>
    <tr>
      <th>281</th>
      <td>MOL_000365</td>
      <td>5.943095</td>
      <td>6.420834</td>
      <td>5.709001</td>
      <td>0.711833</td>
    </tr>
    <tr>
      <th>190</th>
      <td>MOL_000469</td>
      <td>9.096910</td>
      <td>5.704379</td>
      <td>6.279724</td>
      <td>0.575345</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](2_2_regresion_gd_files/2_2_regresion_gd_9_5.png)
    

