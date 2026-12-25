# Selección y análisis de variables

Análisis de las 29 variables obtenidas tras `DataCleaner` (provenientes de las 32 originales después del preprocesamiento previo).

El objetivo es definir y evaluar subconjuntos de variables sin usar `pIC50` como criterio de selección, para evitar fuga de datos.

**Estructura del cuaderno:**
1. Auditoría inicial y dispersión de los descriptores (solo `X`).
2. Multicolinealidad y reducción iterativa de variables (solo `X`).
3. Diagnóstico interpretativo con OLS (sin filtrar variables).
4. Validación cruzada comparando `DummyRegressor` y `LinearRegression`.
5. Exportación de los subconjuntos resultantes.


```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing import DataCleaner, crear_pipeline

sns.set_theme(style="whitegrid")
pd.options.display.float_format = "{:.4f}".format

train_df = pd.read_csv("train.csv")
features = [c for c in train_df.columns if c not in ["molecule_id", "pIC50"]]
X_raw = train_df[features].copy()
y = train_df["pIC50"].values.astype(float)

df_clean = DataCleaner().fit_transform(X_raw)

pipe_prep = crear_pipeline()
X_std = pipe_prep.fit_transform(X_raw)
cols = [str(c) for c in pipe_prep.named_steps["limpieza"].get_feature_names_out()]
df_std = pd.DataFrame(X_std, columns=cols)

print(f"Filas: {len(y)} | Variables tras DataCleaner: {len(cols)}")
```

    Filas: 390 | Variables tras DataCleaner: 29
    

## 1. Auditoría inicial y dispersión química (solo `X`)

Antes de estudiar correlaciones, revisamos en los datos limpios sin imputar (`df_clean`) los valores ausentes, la existencia de variables constantes y la proporción de ceros.

Una alta frecuencia de ceros no implica necesariamente ruido: en descriptores moleculares puede reflejar grupos funcionales poco frecuentes pero relevantes, por lo que no se eliminan variables únicamente por este criterio.


```python
filas_disp = []
for col in cols:
    s = df_clean[col].dropna()
    filas_disp.append({
        "variable": col,
        "n_validos": int(s.shape[0]),
        "n_nulos": int(df_clean[col].isna().sum()),
        "%_ceros": (s == 0).mean() * 100.0,
        "n_unicos": int(s.nunique()),
        "min": float(s.min()),
        "mediana": float(s.median()),
        "max": float(s.max()),
        "std": float(s.std()),
    })

disp_df = pd.DataFrame(filas_disp).sort_values("%_ceros", ascending=False).reset_index(drop=True)
display(disp_df)

constantes = disp_df.loc[disp_df["n_unicos"] <= 1, "variable"].tolist()
print(f"Variables constantes (n_unicos <= 1): {constantes}")

disp_ceros = disp_df[disp_df["%_ceros"] > 0].sort_values("%_ceros", ascending=True)
if not disp_ceros.empty:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.barh(disp_ceros["variable"], disp_ceros["%_ceros"], color="#457b9d")
    ax.set_xlabel("Porcentaje de moléculas con valor cero (%)")
    ax.set_ylabel("Descriptor molecular")
    ax.set_title("Frecuencia de ceros en descriptores dispersos (sin nulos)")
    ax.set_xlim(0, 100)
    for idx, (_, fila) in enumerate(disp_ceros.iterrows()):
        ax.text(fila["%_ceros"] + 1.0, idx, f"{fila['%_ceros']:.1f}%", va="center", fontsize=8.5)
    plt.tight_layout()
    plt.show()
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
      <th>variable</th>
      <th>n_validos</th>
      <th>n_nulos</th>
      <th>%_ceros</th>
      <th>n_unicos</th>
      <th>min</th>
      <th>mediana</th>
      <th>max</th>
      <th>std</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>AtomF</td>
      <td>373</td>
      <td>17</td>
      <td>84.7185</td>
      <td>6</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>5.0000</td>
      <td>0.8397</td>
    </tr>
    <tr>
      <th>1</th>
      <td>AtomS</td>
      <td>374</td>
      <td>16</td>
      <td>79.9465</td>
      <td>3</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>2.0000</td>
      <td>0.5264</td>
    </tr>
    <tr>
      <th>2</th>
      <td>AtomCl</td>
      <td>367</td>
      <td>23</td>
      <td>78.7466</td>
      <td>3</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>2.0000</td>
      <td>0.4655</td>
    </tr>
    <tr>
      <th>3</th>
      <td>SaturatedRings</td>
      <td>373</td>
      <td>17</td>
      <td>46.6488</td>
      <td>3</td>
      <td>0.0000</td>
      <td>1.0000</td>
      <td>2.0000</td>
      <td>0.6202</td>
    </tr>
    <tr>
      <th>4</th>
      <td>AliphaticRings</td>
      <td>390</td>
      <td>0</td>
      <td>36.4103</td>
      <td>4</td>
      <td>0.0000</td>
      <td>1.0000</td>
      <td>3.0000</td>
      <td>0.7379</td>
    </tr>
    <tr>
      <th>5</th>
      <td>AtomO</td>
      <td>389</td>
      <td>1</td>
      <td>14.1388</td>
      <td>8</td>
      <td>0.0000</td>
      <td>2.0000</td>
      <td>7.0000</td>
      <td>1.3843</td>
    </tr>
    <tr>
      <th>6</th>
      <td>FractionCSP3</td>
      <td>376</td>
      <td>14</td>
      <td>10.1064</td>
      <td>109</td>
      <td>0.0000</td>
      <td>0.2679</td>
      <td>0.7143</td>
      <td>0.1625</td>
    </tr>
    <tr>
      <th>7</th>
      <td>HBD</td>
      <td>365</td>
      <td>25</td>
      <td>2.4658</td>
      <td>7</td>
      <td>0.0000</td>
      <td>2.0000</td>
      <td>6.0000</td>
      <td>1.1009</td>
    </tr>
    <tr>
      <th>8</th>
      <td>NHOHCount</td>
      <td>371</td>
      <td>19</td>
      <td>2.4259</td>
      <td>9</td>
      <td>0.0000</td>
      <td>2.0000</td>
      <td>8.0000</td>
      <td>1.3275</td>
    </tr>
    <tr>
      <th>9</th>
      <td>AromaticHeterocycles</td>
      <td>364</td>
      <td>26</td>
      <td>1.3736</td>
      <td>5</td>
      <td>0.0000</td>
      <td>2.0000</td>
      <td>4.0000</td>
      <td>0.9209</td>
    </tr>
    <tr>
      <th>10</th>
      <td>Heterocycles</td>
      <td>374</td>
      <td>16</td>
      <td>0.8021</td>
      <td>7</td>
      <td>0.0000</td>
      <td>2.0000</td>
      <td>6.0000</td>
      <td>1.1423</td>
    </tr>
    <tr>
      <th>11</th>
      <td>RotatableBonds</td>
      <td>373</td>
      <td>17</td>
      <td>0.5362</td>
      <td>15</td>
      <td>0.0000</td>
      <td>5.0000</td>
      <td>15.0000</td>
      <td>2.3886</td>
    </tr>
    <tr>
      <th>12</th>
      <td>AtomN</td>
      <td>388</td>
      <td>2</td>
      <td>0.5155</td>
      <td>12</td>
      <td>0.0000</td>
      <td>5.0000</td>
      <td>12.0000</td>
      <td>1.8611</td>
    </tr>
    <tr>
      <th>13</th>
      <td>HBA</td>
      <td>369</td>
      <td>21</td>
      <td>0.0000</td>
      <td>11</td>
      <td>1.0000</td>
      <td>6.0000</td>
      <td>12.0000</td>
      <td>1.7491</td>
    </tr>
    <tr>
      <th>14</th>
      <td>ValenceElectrons</td>
      <td>373</td>
      <td>17</td>
      <td>0.0000</td>
      <td>66</td>
      <td>78.0000</td>
      <td>160.0000</td>
      <td>312.0000</td>
      <td>30.6629</td>
    </tr>
    <tr>
      <th>15</th>
      <td>TPSA</td>
      <td>388</td>
      <td>2</td>
      <td>0.0000</td>
      <td>279</td>
      <td>37.3000</td>
      <td>92.1300</td>
      <td>195.3200</td>
      <td>25.8391</td>
    </tr>
    <tr>
      <th>16</th>
      <td>ExactMW</td>
      <td>371</td>
      <td>19</td>
      <td>0.0000</td>
      <td>328</td>
      <td>210.0905</td>
      <td>424.2012</td>
      <td>884.2213</td>
      <td>84.9460</td>
    </tr>
    <tr>
      <th>17</th>
      <td>Rings</td>
      <td>390</td>
      <td>0</td>
      <td>0.0000</td>
      <td>9</td>
      <td>1.0000</td>
      <td>4.0000</td>
      <td>12.0000</td>
      <td>1.1025</td>
    </tr>
    <tr>
      <th>18</th>
      <td>HeteroAtoms</td>
      <td>388</td>
      <td>2</td>
      <td>0.0000</td>
      <td>13</td>
      <td>3.0000</td>
      <td>8.0000</td>
      <td>15.0000</td>
      <td>2.1216</td>
    </tr>
    <tr>
      <th>19</th>
      <td>NOCount</td>
      <td>389</td>
      <td>1</td>
      <td>0.0000</td>
      <td>12</td>
      <td>2.0000</td>
      <td>7.0000</td>
      <td>14.0000</td>
      <td>1.8414</td>
    </tr>
    <tr>
      <th>20</th>
      <td>AtomC</td>
      <td>389</td>
      <td>1</td>
      <td>0.0000</td>
      <td>24</td>
      <td>10.0000</td>
      <td>21.0000</td>
      <td>49.0000</td>
      <td>4.6464</td>
    </tr>
    <tr>
      <th>21</th>
      <td>BalabanJ</td>
      <td>374</td>
      <td>16</td>
      <td>0.0000</td>
      <td>327</td>
      <td>0.8946</td>
      <td>1.5702</td>
      <td>2.4060</td>
      <td>0.2809</td>
    </tr>
    <tr>
      <th>22</th>
      <td>LogP</td>
      <td>387</td>
      <td>3</td>
      <td>0.0000</td>
      <td>361</td>
      <td>-0.3049</td>
      <td>3.7373</td>
      <td>8.3164</td>
      <td>1.1441</td>
    </tr>
    <tr>
      <th>23</th>
      <td>MR</td>
      <td>367</td>
      <td>23</td>
      <td>0.0000</td>
      <td>339</td>
      <td>60.9064</td>
      <td>115.8842</td>
      <td>250.0570</td>
      <td>22.9926</td>
    </tr>
    <tr>
      <th>24</th>
      <td>BertzCT</td>
      <td>378</td>
      <td>12</td>
      <td>0.0000</td>
      <td>348</td>
      <td>505.4968</td>
      <td>1078.8837</td>
      <td>3353.4706</td>
      <td>274.4287</td>
    </tr>
    <tr>
      <th>25</th>
      <td>AromaticRings</td>
      <td>390</td>
      <td>0</td>
      <td>0.0000</td>
      <td>6</td>
      <td>1.0000</td>
      <td>3.0000</td>
      <td>10.0000</td>
      <td>0.8571</td>
    </tr>
    <tr>
      <th>26</th>
      <td>MW</td>
      <td>390</td>
      <td>0</td>
      <td>0.0000</td>
      <td>344</td>
      <td>210.2400</td>
      <td>425.8640</td>
      <td>885.0110</td>
      <td>84.2156</td>
    </tr>
    <tr>
      <th>27</th>
      <td>HeavyAtoms</td>
      <td>387</td>
      <td>3</td>
      <td>0.0000</td>
      <td>28</td>
      <td>16.0000</td>
      <td>30.0000</td>
      <td>45.0000</td>
      <td>5.5482</td>
    </tr>
    <tr>
      <th>28</th>
      <td>LabuteASA</td>
      <td>371</td>
      <td>19</td>
      <td>0.0000</td>
      <td>344</td>
      <td>91.3782</td>
      <td>180.2831</td>
      <td>377.9057</td>
      <td>34.8922</td>
    </tr>
  </tbody>
</table>
</div>


    Variables constantes (n_unicos <= 1): []
    


    
![png](2_1_1_seleccion_variables_files/2_1_1_seleccion_variables_3_2.png)
    


## 2. Multicolinealidad y reducción iterativa de variables 

El **Factor de Inflación de la Varianza (VIF)** mide qué tan bien se puede predecir cada descriptor a partir del resto. Valores `> 10` indican multicolinealidad fuerte e `∞` indica dependencia lineal exacta. 

Las identidades exactas (`DataCleaner.SUMAS_EXACTAS`) y la comparación `MW` vs `ExactMW` se comprueban sobre `df_clean` (solo filas sin nulos). En `df_std`, la imputación con `KNNImputer` puede alterar levemente la suma en las filas que tuvieron valores ausentes, convirtiendo un VIF infinito en un valor muy alto pero finito.


```python
from sklearn.linear_model import LinearRegression

def calcular_vif(df):
    filas = []
    vals = df.values
    nombres = [str(c) for c in df.columns]
    for i, col in enumerate(nombres):
        otras = np.delete(vals, i, axis=1)
        objetivo = vals[:, i]
        r2 = LinearRegression().fit(otras, objetivo).score(otras, objetivo)
        vif = np.inf if r2 >= 1.0 - 1e-12 else 1.0 / (1.0 - r2)
        filas.append({"variable": col, "r2_con_otras": r2, "vif": vif})
    return pd.DataFrame(filas).sort_values("vif", ascending=False).reset_index(drop=True)

def numero_condicion(df):
    sv = np.linalg.svd(df.values, compute_uv=False)
    return float(sv[-1]), (float(sv[0] / sv[-1]) if sv[-1] > 0 else np.inf)

print("Identidades algebraicas exactas tras DataCleaner (filas no nulas):")
for total, a, b in DataCleaner.SUMAS_EXACTAS:
    sub = df_clean[[total, a, b]].dropna()
    err_max = (sub[total] - (sub[a] + sub[b])).abs().max()
    print(f"  {total} = {a} + {b} | n={len(sub)}, error máx = {err_max:.6f}")

sub_mw = df_clean[["MW", "ExactMW"]].dropna()
print(
    f"  MW vs ExactMW | n={len(sub_mw)}, r={sub_mw['MW'].corr(sub_mw['ExactMW']):.6f}, "
    f"dif media={(sub_mw['MW'] - sub_mw['ExactMW']).mean():.4f} Da"
)

vif_29 = calcular_vif(df_std)
sv_min_29, cond_29 = numero_condicion(df_std)
print(f"\n{len(cols)} variables -> valor singular mín: {sv_min_29:.6f} | número de condición: {cond_29:.2e}")
display(vif_29)
```

    Identidades algebraicas exactas tras DataCleaner (filas no nulas):
      HeavyAtoms = AtomC + HeteroAtoms | n=387, error máx = 0.000000
      NOCount = AtomN + AtomO | n=388, error máx = 0.000000
      Rings = AromaticRings + AliphaticRings | n=390, error máx = 0.000000
      MW vs ExactMW | n=371, r=0.999995, dif media=0.4355 Da
    
    29 variables -> valor singular mín: 0.000000 | número de condición: 3.99e+15
    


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
      <th>variable</th>
      <th>r2_con_otras</th>
      <th>vif</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Rings</td>
      <td>1.0000</td>
      <td>inf</td>
    </tr>
    <tr>
      <th>1</th>
      <td>AliphaticRings</td>
      <td>1.0000</td>
      <td>inf</td>
    </tr>
    <tr>
      <th>2</th>
      <td>AromaticRings</td>
      <td>1.0000</td>
      <td>inf</td>
    </tr>
    <tr>
      <th>3</th>
      <td>AtomC</td>
      <td>0.9988</td>
      <td>809.4723</td>
    </tr>
    <tr>
      <th>4</th>
      <td>NOCount</td>
      <td>0.9986</td>
      <td>728.7520</td>
    </tr>
    <tr>
      <th>5</th>
      <td>LabuteASA</td>
      <td>0.9986</td>
      <td>700.6282</td>
    </tr>
    <tr>
      <th>6</th>
      <td>AtomN</td>
      <td>0.9983</td>
      <td>588.2789</td>
    </tr>
    <tr>
      <th>7</th>
      <td>HeteroAtoms</td>
      <td>0.9975</td>
      <td>400.0368</td>
    </tr>
    <tr>
      <th>8</th>
      <td>MW</td>
      <td>0.9973</td>
      <td>377.0835</td>
    </tr>
    <tr>
      <th>9</th>
      <td>AtomO</td>
      <td>0.9970</td>
      <td>332.4660</td>
    </tr>
    <tr>
      <th>10</th>
      <td>ExactMW</td>
      <td>0.9956</td>
      <td>225.9203</td>
    </tr>
    <tr>
      <th>11</th>
      <td>MR</td>
      <td>0.9953</td>
      <td>211.6122</td>
    </tr>
    <tr>
      <th>12</th>
      <td>ValenceElectrons</td>
      <td>0.9948</td>
      <td>193.6177</td>
    </tr>
    <tr>
      <th>13</th>
      <td>HeavyAtoms</td>
      <td>0.9942</td>
      <td>172.0157</td>
    </tr>
    <tr>
      <th>14</th>
      <td>BertzCT</td>
      <td>0.9846</td>
      <td>65.1261</td>
    </tr>
    <tr>
      <th>15</th>
      <td>TPSA</td>
      <td>0.9750</td>
      <td>40.0375</td>
    </tr>
    <tr>
      <th>16</th>
      <td>AtomF</td>
      <td>0.9626</td>
      <td>26.7090</td>
    </tr>
    <tr>
      <th>17</th>
      <td>NHOHCount</td>
      <td>0.9575</td>
      <td>23.5504</td>
    </tr>
    <tr>
      <th>18</th>
      <td>Heterocycles</td>
      <td>0.9321</td>
      <td>14.7237</td>
    </tr>
    <tr>
      <th>19</th>
      <td>AromaticHeterocycles</td>
      <td>0.9212</td>
      <td>12.6953</td>
    </tr>
    <tr>
      <th>20</th>
      <td>HBD</td>
      <td>0.9101</td>
      <td>11.1227</td>
    </tr>
    <tr>
      <th>21</th>
      <td>AtomS</td>
      <td>0.9024</td>
      <td>10.2486</td>
    </tr>
    <tr>
      <th>22</th>
      <td>FractionCSP3</td>
      <td>0.8759</td>
      <td>8.0597</td>
    </tr>
    <tr>
      <th>23</th>
      <td>HBA</td>
      <td>0.8693</td>
      <td>7.6531</td>
    </tr>
    <tr>
      <th>24</th>
      <td>AtomCl</td>
      <td>0.8615</td>
      <td>7.2186</td>
    </tr>
    <tr>
      <th>25</th>
      <td>BalabanJ</td>
      <td>0.8480</td>
      <td>6.5805</td>
    </tr>
    <tr>
      <th>26</th>
      <td>RotatableBonds</td>
      <td>0.8337</td>
      <td>6.0125</td>
    </tr>
    <tr>
      <th>27</th>
      <td>LogP</td>
      <td>0.8216</td>
      <td>5.6056</td>
    </tr>
    <tr>
      <th>28</th>
      <td>SaturatedRings</td>
      <td>0.7992</td>
      <td>4.9806</td>
    </tr>
  </tbody>
</table>
</div>



```python
# En cada suma exacta se elimina el total para conservar los componentes, y ExactMW frente a MW
REDUNDANTES_EXACTAS = ["Rings", "NOCount", "HeavyAtoms", "ExactMW"]

cur = df_std.copy()
historial_4 = []
for col in REDUNDANTES_EXACTAS:
    cur = cur.drop(columns=[col])
    vt = calcular_vif(cur)
    _, cond = numero_condicion(cur)
    historial_4.append({
        "eliminada": col,
        "n_vars": cur.shape[1],
        "cond": cond,
        "max_vif": vt.loc[0, "vif"],
        "var_max_vif": vt.loc[0, "variable"],
    })

df_25 = cur.copy()
cols_25 = [str(c) for c in df_25.columns]
display(pd.DataFrame(historial_4))

corr_25 = df_25.corr()
pares = [
    {"var_1": cols_25[i], "var_2": cols_25[j], "pearson_r": corr_25.iloc[i, j]}
    for i in range(len(cols_25))
    for j in range(i + 1, len(cols_25))
    if abs(corr_25.iloc[i, j]) >= 0.85
]
if pares:
    display(pd.DataFrame(pares).sort_values("pearson_r", key=abs, ascending=False).reset_index(drop=True))

mask = np.triu(np.ones_like(corr_25, dtype=bool))
fig, ax = plt.subplots(figsize=(12.5, 10))
sns.heatmap(
    corr_25,
    mask=mask,
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    annot=True,
    fmt=".1f",
    annot_kws={"size": 6.5},
    linewidths=0.3,
    cbar_kws={"label": "Correlación de Pearson (r)"},
    ax=ax,
)
ax.set_xlabel("Descriptor molecular")
ax.set_ylabel("Descriptor molecular")
ax.set_title(f"Matriz de correlaciones de Pearson ({len(cols_25)} variables)")
plt.xticks(rotation=45, ha="right", fontsize=8.5)
plt.yticks(rotation=0, fontsize=8.5)
plt.tight_layout()
plt.show()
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
      <th>eliminada</th>
      <th>n_vars</th>
      <th>cond</th>
      <th>max_vif</th>
      <th>var_max_vif</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Rings</td>
      <td>28</td>
      <td>137.8440</td>
      <td>809.4723</td>
      <td>AtomC</td>
    </tr>
    <tr>
      <th>1</th>
      <td>NOCount</td>
      <td>27</td>
      <td>130.8147</td>
      <td>805.1548</td>
      <td>AtomC</td>
    </tr>
    <tr>
      <th>2</th>
      <td>HeavyAtoms</td>
      <td>26</td>
      <td>103.7188</td>
      <td>636.5353</td>
      <td>LabuteASA</td>
    </tr>
    <tr>
      <th>3</th>
      <td>ExactMW</td>
      <td>25</td>
      <td>95.3038</td>
      <td>634.5946</td>
      <td>LabuteASA</td>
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

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>var_1</th>
      <th>var_2</th>
      <th>pearson_r</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>ValenceElectrons</td>
      <td>LabuteASA</td>
      <td>0.9855</td>
    </tr>
    <tr>
      <th>1</th>
      <td>MR</td>
      <td>LabuteASA</td>
      <td>0.9853</td>
    </tr>
    <tr>
      <th>2</th>
      <td>MW</td>
      <td>LabuteASA</td>
      <td>0.9825</td>
    </tr>
    <tr>
      <th>3</th>
      <td>ValenceElectrons</td>
      <td>MW</td>
      <td>0.9739</td>
    </tr>
    <tr>
      <th>4</th>
      <td>AtomC</td>
      <td>MR</td>
      <td>0.9627</td>
    </tr>
    <tr>
      <th>5</th>
      <td>ValenceElectrons</td>
      <td>MR</td>
      <td>0.9627</td>
    </tr>
    <tr>
      <th>6</th>
      <td>MR</td>
      <td>MW</td>
      <td>0.9507</td>
    </tr>
    <tr>
      <th>7</th>
      <td>AtomC</td>
      <td>LabuteASA</td>
      <td>0.9366</td>
    </tr>
    <tr>
      <th>8</th>
      <td>HBD</td>
      <td>NHOHCount</td>
      <td>0.9175</td>
    </tr>
    <tr>
      <th>9</th>
      <td>AtomC</td>
      <td>ValenceElectrons</td>
      <td>0.9086</td>
    </tr>
    <tr>
      <th>10</th>
      <td>AtomC</td>
      <td>MW</td>
      <td>0.8753</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](2_1_1_seleccion_variables_files/2_1_1_seleccion_variables_6_2.png)
    



```python
df_vif10 = df_25.copy()
eliminadas_vif = []
while True:
    vt = calcular_vif(df_vif10)
    if vt.loc[0, "vif"] <= 10.0:
        break
    peor = str(vt.loc[0, "variable"])
    eliminadas_vif.append({"eliminada": peor, "vif_al_eliminar": float(vt.loc[0, "vif"])})
    df_vif10 = df_vif10.drop(columns=[peor])

cols_vif10 = [str(c) for c in df_vif10.columns]
vif_25 = calcular_vif(df_25)
vif_vif10 = calcular_vif(df_vif10)
_, cond_25 = numero_condicion(df_25)
_, cond_vif10 = numero_condicion(df_vif10)

print(f"Eliminadas iterativamente para lograr VIF <= 10 ({len(eliminadas_vif)}):")
display(pd.DataFrame(eliminadas_vif))

print(
    f"Número de condición -> {len(cols)} vars: {cond_29:.2e} | "
    f"{len(cols_25)} vars: {cond_25:.2f} | {len(cols_vif10)} vars: {cond_vif10:.2f}"
)
print(f"Variables finales ({len(cols_vif10)}): {cols_vif10}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))

axes[0].barh(vif_25["variable"][::-1], vif_25["vif"][::-1], color="#e07a5f")
axes[0].axvline(10, color="black", linestyle="--", linewidth=1, label="VIF = 10")
axes[0].set_xscale("log")
axes[0].set_xlabel("VIF (escala logarítmica)")
axes[0].set_ylabel("Descriptor molecular")
axes[0].set_title(f"VIF con {len(cols_25)} variables")
axes[0].legend()

axes[1].barh(vif_vif10["variable"][::-1], vif_vif10["vif"][::-1], color="#2b5c8f")
axes[1].axvline(10, color="black", linestyle="--", linewidth=1, label="VIF = 10")
axes[1].set_xlabel("VIF")
axes[1].set_ylabel("Descriptor molecular")
axes[1].set_title(f"VIF con {len(cols_vif10)} variables (corte VIF ≤ 10)")
axes[1].set_xlim(0, 11)
axes[1].legend()

plt.tight_layout()
plt.show()
```

    Eliminadas iterativamente para lograr VIF <= 10 (10):
    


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
      <th>eliminada</th>
      <th>vif_al_eliminar</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>LabuteASA</td>
      <td>634.5946</td>
    </tr>
    <tr>
      <th>1</th>
      <td>AtomC</td>
      <td>208.3604</td>
    </tr>
    <tr>
      <th>2</th>
      <td>MR</td>
      <td>118.3386</td>
    </tr>
    <tr>
      <th>3</th>
      <td>AtomN</td>
      <td>88.5386</td>
    </tr>
    <tr>
      <th>4</th>
      <td>ValenceElectrons</td>
      <td>66.5909</td>
    </tr>
    <tr>
      <th>5</th>
      <td>BertzCT</td>
      <td>37.5357</td>
    </tr>
    <tr>
      <th>6</th>
      <td>HeteroAtoms</td>
      <td>26.2879</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Heterocycles</td>
      <td>12.8085</td>
    </tr>
    <tr>
      <th>8</th>
      <td>NHOHCount</td>
      <td>11.9029</td>
    </tr>
    <tr>
      <th>9</th>
      <td>MW</td>
      <td>11.6070</td>
    </tr>
  </tbody>
</table>
</div>


    Número de condición -> 29 vars: 3.99e+15 | 25 vars: 95.30 | 15 vars: 6.57
    Variables finales (15): ['FractionCSP3', 'HBD', 'TPSA', 'AtomS', 'HBA', 'AliphaticRings', 'AtomF', 'SaturatedRings', 'LogP', 'AromaticHeterocycles', 'BalabanJ', 'AtomO', 'AromaticRings', 'AtomCl', 'RotatableBonds']
    


    
![png](2_1_1_seleccion_variables_files/2_1_1_seleccion_variables_7_3.png)
    


## 3. Diagnóstico interpretativo con OLS (sin filtrar variables)

Ajustamos **Mínimos Cuadrados Ordinarios (OLS)** —equivalente a `LinearRegression`— sobre `df_25` y `df_vif10` para comparar cómo cambian los coeficientes estandarizados, sus errores estándar (`std_err`) y el `R²` ajustado al reducir la multicolinealidad.

Los valores `p_val` se muestran únicamente con fines descriptivos e interpretativos: **no se utilizan para seleccionar ni descartar variables**, evitando fuga de datos respecto a `pIC50`. Al trabajar sobre descriptores estandarizados, cada `coef` estima el cambio en `pIC50` por cada desviación estándar adicional de la variable manteniendo las demás fijas.


```python
from scipy import stats

def resumen_ols(df_X, y_vec):
    n, p = df_X.shape
    Xd = np.column_stack([np.ones(n), df_X.values])
    beta = np.linalg.lstsq(Xd, y_vec, rcond=None)[0]
    resid = y_vec - Xd @ beta
    dof = n - p - 1
    s2 = float((resid @ resid) / dof)
    cov = s2 * np.linalg.inv(Xd.T @ Xd)
    se = np.sqrt(np.diag(cov))
    t_vals = beta / se
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), dof)
    r2 = float(1.0 - (resid @ resid) / np.sum((y_vec - y_vec.mean()) ** 2))
    r2_adj = float(1.0 - (1.0 - r2) * (n - 1) / dof)
    tabla = pd.DataFrame({
        "variable": ["(intercept)"] + [str(c) for c in df_X.columns],
        "coef": beta,
        "std_err": se,
        "t": t_vals,
        "p_val": p_vals,
    })
    return tabla, r2, r2_adj, float(np.sqrt(s2))

ols_sin_ex, r2_sin_ex, r2adj_sin_ex, rse_sin_ex = resumen_ols(df_25, y)
ols_vif10, r2_vif10, r2adj_vif10, rse_vif10 = resumen_ols(df_vif10, y)

n_sin_ex = len(cols_25)
n_vif = len(cols_vif10)
max_se_sin_ex = ols_sin_ex.loc[ols_sin_ex["variable"] != "(intercept)", "std_err"].max()
max_se_vif = ols_vif10.loc[ols_vif10["variable"] != "(intercept)", "std_err"].max()

print(
    f"OLS ({n_sin_ex} vars) -> R²={r2_sin_ex:.4f} | R² ajustado={r2adj_sin_ex:.4f} | "
    f"RSE={rse_sin_ex:.4f} | max std_err (sin intercepto)={max_se_sin_ex:.4f}"
)
print(
    f"OLS ({n_vif} vars) -> R²={r2_vif10:.4f} | R² ajustado={r2adj_vif10:.4f} | "
    f"RSE={rse_vif10:.4f} | max std_err (sin intercepto)={max_se_vif:.4f}"
)

comp_ols = (
    ols_sin_ex.merge(ols_vif10, on="variable", how="left", suffixes=("_sin_exactas", "_vif10"))
    .sort_values("p_val_vif10", na_position="last")
    .reset_index(drop=True)
)
display(comp_ols[[
    "variable",
    "coef_sin_exactas", "std_err_sin_exactas", "p_val_sin_exactas",
    "coef_vif10", "std_err_vif10", "p_val_vif10",
]])

ols_plot = comp_ols[(comp_ols["variable"] != "(intercept)") & (comp_ols["coef_vif10"].notna())].copy()
ols_plot = ols_plot.sort_values("coef_vif10", key=abs, ascending=True).reset_index(drop=True)
y_pos = np.arange(len(ols_plot))

fig, ax = plt.subplots(figsize=(10, 6.2))
ax.errorbar(
    ols_plot["coef_sin_exactas"], y_pos + 0.16, xerr=ols_plot["std_err_sin_exactas"],
    fmt="s", color="#e07a5f", capsize=3, markersize=5.5,
    label=f"OLS {n_sin_ex} variables (±1 EE)"
)
ax.errorbar(
    ols_plot["coef_vif10"], y_pos - 0.16, xerr=ols_plot["std_err_vif10"],
    fmt="o", color="#2b5c8f", capsize=3, markersize=5.5,
    label=f"OLS {n_vif} variables (±1 EE)"
)
ax.axvline(0, color="black", linestyle="--", linewidth=0.9)
ax.set_yticks(y_pos)
ax.set_yticklabels(ols_plot["variable"])
ax.set_xlabel("Coeficiente estandarizado (± error estándar)")
ax.set_ylabel("Descriptor molecular")
ax.set_title(f"Coeficientes OLS en las variables comunes ({n_sin_ex} vs. {n_vif})")
ax.legend()
plt.tight_layout()
plt.show()
```

    OLS (25 vars) -> R²=0.2635 | R² ajustado=0.2129 | RSE=0.9968 | max std_err (sin intercepto)=1.2716
    OLS (15 vars) -> R²=0.2190 | R² ajustado=0.1877 | RSE=1.0127 | max std_err (sin intercepto)=0.1336
    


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
      <th>variable</th>
      <th>coef_sin_exactas</th>
      <th>std_err_sin_exactas</th>
      <th>p_val_sin_exactas</th>
      <th>coef_vif10</th>
      <th>std_err_vif10</th>
      <th>p_val_vif10</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>(intercept)</td>
      <td>6.3949</td>
      <td>0.0505</td>
      <td>0.0000</td>
      <td>6.3949</td>
      <td>0.0513</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>1</th>
      <td>BalabanJ</td>
      <td>-0.3731</td>
      <td>0.1275</td>
      <td>0.0036</td>
      <td>-0.3632</td>
      <td>0.0946</td>
      <td>0.0001</td>
    </tr>
    <tr>
      <th>2</th>
      <td>AtomS</td>
      <td>0.1504</td>
      <td>0.1367</td>
      <td>0.2718</td>
      <td>0.2247</td>
      <td>0.0623</td>
      <td>0.0004</td>
    </tr>
    <tr>
      <th>3</th>
      <td>HBD</td>
      <td>0.6774</td>
      <td>0.1662</td>
      <td>0.0001</td>
      <td>0.3126</td>
      <td>0.0889</td>
      <td>0.0005</td>
    </tr>
    <tr>
      <th>4</th>
      <td>SaturatedRings</td>
      <td>-0.3055</td>
      <td>0.1111</td>
      <td>0.0063</td>
      <td>-0.2840</td>
      <td>0.0993</td>
      <td>0.0045</td>
    </tr>
    <tr>
      <th>5</th>
      <td>AtomO</td>
      <td>-0.6632</td>
      <td>0.3984</td>
      <td>0.0969</td>
      <td>-0.2165</td>
      <td>0.0806</td>
      <td>0.0075</td>
    </tr>
    <tr>
      <th>6</th>
      <td>HBA</td>
      <td>0.3705</td>
      <td>0.1394</td>
      <td>0.0082</td>
      <td>0.2831</td>
      <td>0.1096</td>
      <td>0.0102</td>
    </tr>
    <tr>
      <th>7</th>
      <td>RotatableBonds</td>
      <td>-0.3694</td>
      <td>0.1220</td>
      <td>0.0026</td>
      <td>-0.2339</td>
      <td>0.1026</td>
      <td>0.0232</td>
    </tr>
    <tr>
      <th>8</th>
      <td>AromaticRings</td>
      <td>0.0235</td>
      <td>0.2622</td>
      <td>0.9288</td>
      <td>-0.2100</td>
      <td>0.1039</td>
      <td>0.0439</td>
    </tr>
    <tr>
      <th>9</th>
      <td>AtomCl</td>
      <td>0.1074</td>
      <td>0.1191</td>
      <td>0.3678</td>
      <td>0.1023</td>
      <td>0.0581</td>
      <td>0.0793</td>
    </tr>
    <tr>
      <th>10</th>
      <td>AliphaticRings</td>
      <td>0.3169</td>
      <td>0.1748</td>
      <td>0.0706</td>
      <td>0.1871</td>
      <td>0.1074</td>
      <td>0.0824</td>
    </tr>
    <tr>
      <th>11</th>
      <td>LogP</td>
      <td>-0.3564</td>
      <td>0.1188</td>
      <td>0.0029</td>
      <td>-0.0921</td>
      <td>0.0833</td>
      <td>0.2695</td>
    </tr>
    <tr>
      <th>12</th>
      <td>TPSA</td>
      <td>0.5538</td>
      <td>0.3006</td>
      <td>0.0662</td>
      <td>-0.1363</td>
      <td>0.1336</td>
      <td>0.3084</td>
    </tr>
    <tr>
      <th>13</th>
      <td>AtomF</td>
      <td>0.1578</td>
      <td>0.1841</td>
      <td>0.3919</td>
      <td>0.0424</td>
      <td>0.0552</td>
      <td>0.4421</td>
    </tr>
    <tr>
      <th>14</th>
      <td>FractionCSP3</td>
      <td>-0.0247</td>
      <td>0.1428</td>
      <td>0.8627</td>
      <td>0.0505</td>
      <td>0.1106</td>
      <td>0.6480</td>
    </tr>
    <tr>
      <th>15</th>
      <td>AromaticHeterocycles</td>
      <td>0.3266</td>
      <td>0.1771</td>
      <td>0.0660</td>
      <td>0.0269</td>
      <td>0.0796</td>
      <td>0.7362</td>
    </tr>
    <tr>
      <th>16</th>
      <td>HeteroAtoms</td>
      <td>-0.9010</td>
      <td>0.4936</td>
      <td>0.0688</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>17</th>
      <td>AtomC</td>
      <td>-1.1148</td>
      <td>0.9734</td>
      <td>0.2528</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>18</th>
      <td>ValenceElectrons</td>
      <td>0.8651</td>
      <td>0.6827</td>
      <td>0.2059</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>19</th>
      <td>AtomN</td>
      <td>-0.5650</td>
      <td>0.5150</td>
      <td>0.2733</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>20</th>
      <td>MR</td>
      <td>-0.2859</td>
      <td>0.7313</td>
      <td>0.6960</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>21</th>
      <td>BertzCT</td>
      <td>-0.3655</td>
      <td>0.4068</td>
      <td>0.3696</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>22</th>
      <td>MW</td>
      <td>0.3991</td>
      <td>0.6429</td>
      <td>0.5351</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>23</th>
      <td>NHOHCount</td>
      <td>-0.6340</td>
      <td>0.2326</td>
      <td>0.0067</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>24</th>
      <td>Heterocycles</td>
      <td>-0.3051</td>
      <td>0.1929</td>
      <td>0.1146</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>25</th>
      <td>LabuteASA</td>
      <td>1.2003</td>
      <td>1.2716</td>
      <td>0.3458</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](2_1_1_seleccion_variables_files/2_1_1_seleccion_variables_9_2.png)
    


## 4. Validación cruzada: `DummyRegressor` vs `LinearRegression`

Evaluamos las configuraciones ajustando el preprocesamiento (`DataCleaner → StandardScaler → KNNImputer → StandardScaler`) **estrictamente dentro de cada fold de entrenamiento** de `CV` (`RepeatedKFold 5×5` definida en `evaluation.py`).

- **Línea base:** `DummyRegressor(strategy="mean")`, que predice siempre la media de `pIC50` de entrenamiento de cada fold.
- **Modelo lineal:** `LinearRegression()` sin regularización sobre las variables completas tras `DataCleaner` (`cols`), sin redundancias exactas (`cols_25`) y con el corte `VIF ≤ 10` (`cols_vif10`).
- **Métricas (entrenamiento y validación):**
  - **MSE:** error cuadrático medio (métrica objetivo de Kaggle).
  - **RMSE:** raíz del MSE, en unidades de `pIC50`.
  - **MAE:** error absoluto medio, menos sensible a extremos.
  - **R²:** proporción de varianza explicada respecto a predecir la media.

Esta evaluación sirve para comprobar si la decision tomada ve mejoria al momento de predecir en un modelo lineal simple; los modelos regularizados y `KNN` se evalúan por separado en sus respectivos cuadernos.


```python
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from evaluation import CV

def evaluar_metricas(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }

col_to_idx = {c: i for i, c in enumerate(cols)}

folds_prep = []
for tr, va in CV.split(X_raw, y):
    p = crear_pipeline()
    folds_prep.append((p.fit_transform(X_raw.iloc[tr]), p.transform(X_raw.iloc[va]), y[tr], y[va]))

nombre_lr_todas = f"LR - {len(cols)} (post-DataCleaner)"
configuraciones = [
    ("Referencia (Dummy: media)", None),
    (nombre_lr_todas, cols),
    (f"LR - {len(cols_25)} (sin redundancias exactas)", cols_25),
    (f"LR - {len(cols_vif10)} (VIF ≤ 10)", cols_vif10),
]

filas_cv = []
for nombre, lista_vars in configuraciones:
    res_tr = {"MSE": [], "RMSE": [], "MAE": [], "R2": []}
    res_va = {"MSE": [], "RMSE": [], "MAE": [], "R2": []}

    for Xtr, Xva, ytr, yva in folds_prep:
        if lista_vars is None:
            modelo = DummyRegressor(strategy="mean").fit(Xtr, ytr)
            pred_tr = modelo.predict(Xtr)
            pred_va = modelo.predict(Xva)
        else:
            idxs = [col_to_idx[c] for c in lista_vars]
            Xt, Xv = Xtr[:, idxs], Xva[:, idxs]
            modelo = LinearRegression().fit(Xt, ytr)
            pred_tr = modelo.predict(Xt)
            pred_va = modelo.predict(Xv)

        m_tr = evaluar_metricas(ytr, pred_tr)
        m_va = evaluar_metricas(yva, pred_va)
        for k in res_tr:
            res_tr[k].append(m_tr[k])
            res_va[k].append(m_va[k])

    filas_cv.append({
        "configuracion": nombre,
        "n_vars": 0 if lista_vars is None else len(lista_vars),
        "tr_MSE": np.mean(res_tr["MSE"]),
        "va_MSE": np.mean(res_va["MSE"]),
        "va_MSE_std": np.std(res_va["MSE"]),
        "tr_RMSE": np.mean(res_tr["RMSE"]),
        "va_RMSE": np.mean(res_va["RMSE"]),
        "tr_MAE": np.mean(res_tr["MAE"]),
        "va_MAE": np.mean(res_va["MAE"]),
        "tr_R2": np.mean(res_tr["R2"]),
        "va_R2": np.mean(res_va["R2"]),
        "gap_MSE (va-tr)": np.mean(res_va["MSE"]) - np.mean(res_tr["MSE"]),
    })

comp_df = pd.DataFrame(filas_cv)
print(f"Validación cruzada ({len(folds_prep)} folds) — entrenamiento vs. validación:")
display(comp_df)

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.1, 1.2]})
ancho = 0.36

x_all = np.arange(len(comp_df))
axes[0].bar(x_all - ancho / 2, comp_df["tr_MSE"], width=ancho, color="#a8dadc", label="Entrenamiento")
axes[0].bar(x_all + ancho / 2, comp_df["va_MSE"], width=ancho, color="#2b5c8f", label="Validación")

max_all = max(comp_df["tr_MSE"].max(), comp_df["va_MSE"].max())
axes[0].set_ylim(0, max_all * 1.25)
axes[0].set_xticks(x_all)
axes[0].set_xticklabels(comp_df["configuracion"], rotation=18, ha="right", fontsize=8.5)
axes[0].set_ylabel("MSE medio")
axes[0].set_xlabel("Configuración del modelo")
axes[0].set_title("Escala completa (todas las configuraciones)")
axes[0].legend()

for i, fila in comp_df.iterrows():
    axes[0].text(i - ancho / 2, fila["tr_MSE"] + max_all * 0.02, f"{fila['tr_MSE']:.3f}", ha="center", va="bottom", fontsize=7.5)
    axes[0].text(i + ancho / 2, fila["va_MSE"] + max_all * 0.02, f"{fila['va_MSE']:.3f}\n(±{fila['va_MSE_std']:.2f})", ha="center", va="bottom", fontsize=7.2)

zoom_df = comp_df[comp_df["configuracion"] != nombre_lr_todas].reset_index(drop=True)
x_zoom = np.arange(len(zoom_df))
axes[1].bar(x_zoom - ancho / 2, zoom_df["tr_MSE"], width=ancho, color="#a8dadc", label="Entrenamiento")
axes[1].bar(x_zoom + ancho / 2, zoom_df["va_MSE"], width=ancho, color="#2b5c8f", label="Validación")

vals_zoom = np.concatenate([zoom_df["tr_MSE"].values, zoom_df["va_MSE"].values])
y_lo = max(0.0, vals_zoom.min() * 0.90)
y_hi = vals_zoom.max() * 1.15
axes[1].set_ylim(y_lo, y_hi)
axes[1].set_xticks(x_zoom)
axes[1].set_xticklabels(zoom_df["configuracion"], rotation=18, ha="right", fontsize=8.5)
axes[1].set_ylabel("MSE medio")
axes[1].set_xlabel("Configuración del modelo")
axes[1].set_title("Zoom: Dummy vs. subconjuntos reducidos")
axes[1].legend()

for i, fila in zoom_df.iterrows():
    axes[1].text(i - ancho / 2, fila["tr_MSE"] + (y_hi - y_lo) * 0.015, f"{fila['tr_MSE']:.3f}", ha="center", va="bottom", fontsize=8)
    axes[1].text(i + ancho / 2, fila["va_MSE"] + (y_hi - y_lo) * 0.015, f"{fila['va_MSE']:.3f}\n(±{fila['va_MSE_std']:.2f})", ha="center", va="bottom", fontsize=7.5)

plt.tight_layout()
plt.show()
```

    Validación cruzada (25 folds) — entrenamiento vs. validación:
    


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
      <th>configuracion</th>
      <th>n_vars</th>
      <th>tr_MSE</th>
      <th>va_MSE</th>
      <th>va_MSE_std</th>
      <th>tr_RMSE</th>
      <th>va_RMSE</th>
      <th>tr_MAE</th>
      <th>va_MAE</th>
      <th>tr_R2</th>
      <th>va_R2</th>
      <th>gap_MSE (va-tr)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Referencia (Dummy: media)</td>
      <td>0</td>
      <td>1.2582</td>
      <td>1.2686</td>
      <td>0.0844</td>
      <td>1.1216</td>
      <td>1.1257</td>
      <td>0.9129</td>
      <td>0.9164</td>
      <td>0.0000</td>
      <td>-0.0212</td>
      <td>0.0105</td>
    </tr>
    <tr>
      <th>1</th>
      <td>LR - 29 (post-DataCleaner)</td>
      <td>29</td>
      <td>0.8986</td>
      <td>2.6859</td>
      <td>3.1866</td>
      <td>0.9478</td>
      <td>1.4454</td>
      <td>0.7607</td>
      <td>0.9111</td>
      <td>0.2857</td>
      <td>-1.1061</td>
      <td>1.7873</td>
    </tr>
    <tr>
      <th>2</th>
      <td>LR - 25 (sin redundancias exactas)</td>
      <td>25</td>
      <td>0.9122</td>
      <td>1.1542</td>
      <td>0.1592</td>
      <td>0.9550</td>
      <td>1.0717</td>
      <td>0.7676</td>
      <td>0.8533</td>
      <td>0.2748</td>
      <td>0.0694</td>
      <td>0.2419</td>
    </tr>
    <tr>
      <th>3</th>
      <td>LR - 15 (VIF ≤ 10)</td>
      <td>15</td>
      <td>0.9737</td>
      <td>1.0915</td>
      <td>0.1099</td>
      <td>0.9867</td>
      <td>1.0434</td>
      <td>0.7914</td>
      <td>0.8392</td>
      <td>0.2260</td>
      <td>0.1194</td>
      <td>0.1178</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](2_1_1_seleccion_variables_files/2_1_1_seleccion_variables_11_2.png)
    


## 5. Exportación de los subconjuntos de variables

Guardamos las listas resultantes en `resultados/subconjuntos_variables.json` para reutilizarlas desde los notebooks de cada modelo sin duplicar código ni interferir con la lectura de archivos `*.csv`.

La clave `"original"` conserva el orden exacto de salida de `crear_pipeline()`, necesario para mapear cada descriptor a su índice de columna dentro de otros pipelines.


```python
import json
from pathlib import Path

assert set(cols_vif10).issubset(set(cols_25)) and set(cols_25).issubset(set(cols))
assert all(isinstance(c, str) for c in cols + cols_25 + cols_vif10)

salida = {
    "original": cols,
    "sin_exactas": cols_25,
    "vif10": cols_vif10,
}

texto_json = json.dumps(salida, ensure_ascii=False, indent=2)
ruta_json = Path("resultados/subconjuntos_variables.json")
ruta_json.parent.mkdir(exist_ok=True)
ruta_json.write_text(texto_json, encoding="utf-8")

print(f"Guardado en: {ruta_json}\n")
print(texto_json)
```

    Guardado en: resultados\subconjuntos_variables.json
    
    {
      "original": [
        "Rings",
        "FractionCSP3",
        "HeteroAtoms",
        "NOCount",
        "AtomC",
        "ValenceElectrons",
        "HBD",
        "TPSA",
        "ExactMW",
        "AtomS",
        "HBA",
        "AliphaticRings",
        "AtomF",
        "SaturatedRings",
        "AtomN",
        "MR",
        "BertzCT",
        "LogP",
        "AromaticHeterocycles",
        "BalabanJ",
        "AtomO",
        "MW",
        "NHOHCount",
        "Heterocycles",
        "AromaticRings",
        "AtomCl",
        "RotatableBonds",
        "HeavyAtoms",
        "LabuteASA"
      ],
      "sin_exactas": [
        "FractionCSP3",
        "HeteroAtoms",
        "AtomC",
        "ValenceElectrons",
        "HBD",
        "TPSA",
        "AtomS",
        "HBA",
        "AliphaticRings",
        "AtomF",
        "SaturatedRings",
        "AtomN",
        "MR",
        "BertzCT",
        "LogP",
        "AromaticHeterocycles",
        "BalabanJ",
        "AtomO",
        "MW",
        "NHOHCount",
        "Heterocycles",
        "AromaticRings",
        "AtomCl",
        "RotatableBonds",
        "LabuteASA"
      ],
      "vif10": [
        "FractionCSP3",
        "HBD",
        "TPSA",
        "AtomS",
        "HBA",
        "AliphaticRings",
        "AtomF",
        "SaturatedRings",
        "LogP",
        "AromaticHeterocycles",
        "BalabanJ",
        "AtomO",
        "AromaticRings",
        "AtomCl",
        "RotatableBonds"
      ]
    }
    
