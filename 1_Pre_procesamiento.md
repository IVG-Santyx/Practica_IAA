# Preprocesamiento de datos

Carga de datos, análisis exploratorio y definición del pipeline de preprocesamiento.
`DataCleaner` y `crear_pipeline` están en `preprocessing.py`.


```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.experimental import enable_iterative_imputer  
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import RepeatedKFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import PowerTransformer

from preprocessing import DataCleaner, crear_pipeline

RANDOM_STATE = 42
UMBRAL_CORR = 0.90   # |correlación| a partir de la cual dos descriptores se consideran redundantes
K_TUKEY = 3          # un valor es extremo si queda a más de K_TUKEY * IQR de los cuartiles
Z_MAX = 3            # umbral de |z-score| usado como contraste del criterio de Tukey
CV = RepeatedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE)

sns.set_theme(style="whitegrid")
pd.options.display.float_format = "{:.3f}".format
pd.options.display.max_columns = 50
```

    c:\Users\santi\Desktop\clases\IAA\.venv\Lib\site-packages\sklearn\experimental\enable_iterative_imputer.py:18: UserWarning: Since version 1.10, it is not needed to import enable_iterative_imputer anymore. IterativeImputer is now stable and can be normally imported from sklearn.impute.
      warnings.warn(
    


```python
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

features = [c for c in train_df.columns if c not in ["molecule_id", "pIC50"]]
X = train_df[features].copy()
y = train_df["pIC50"].copy()
X_test = test_df[features].copy()
datasets = {"train": X, "test": X_test}

print(f"train: {train_df.shape}, test: {test_df.shape}")
```

    train: (390, 34), test: (98, 33)
    

## 1.1 Estadística descriptiva

Estadísticos de pIC50 y de los descriptores sin modificar: valores válidos y nulos, media, desviación estándar, cuartiles, IQR y asimetría.


```python
def resumir(df):
    q1, q3 = df.quantile(0.25), df.quantile(0.75)
    return pd.DataFrame({
        "n_validos": df.count(),
        "nulos": df.isna().sum(),
        "%_nulos": df.isna().mean() * 100,
        "media": df.mean(),
        "desv_est": df.std(),
        "min": df.min(),
        "q1": q1,
        "mediana": df.median(),
        "q3": q3,
        "max": df.max(),
        "iqr": q3 - q1,
        "asimetria": df.skew(),
    })


print("pIC50:")
display(resumir(y.to_frame("pIC50")).T)
print("Descriptores:")
display(resumir(X))
```

    pIC50:
    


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
      <th>pIC50</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>n_validos</th>
      <td>390.000</td>
    </tr>
    <tr>
      <th>nulos</th>
      <td>0.000</td>
    </tr>
    <tr>
      <th>%_nulos</th>
      <td>0.000</td>
    </tr>
    <tr>
      <th>media</th>
      <td>6.395</td>
    </tr>
    <tr>
      <th>desv_est</th>
      <td>1.124</td>
    </tr>
    <tr>
      <th>min</th>
      <td>4.018</td>
    </tr>
    <tr>
      <th>q1</th>
      <td>5.569</td>
    </tr>
    <tr>
      <th>mediana</th>
      <td>6.338</td>
    </tr>
    <tr>
      <th>q3</th>
      <td>7.136</td>
    </tr>
    <tr>
      <th>max</th>
      <td>9.523</td>
    </tr>
    <tr>
      <th>iqr</th>
      <td>1.567</td>
    </tr>
    <tr>
      <th>asimetria</th>
      <td>0.226</td>
    </tr>
  </tbody>
</table>
</div>


    Descriptores:
    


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
      <th>n_validos</th>
      <th>nulos</th>
      <th>%_nulos</th>
      <th>media</th>
      <th>desv_est</th>
      <th>min</th>
      <th>q1</th>
      <th>mediana</th>
      <th>q3</th>
      <th>max</th>
      <th>iqr</th>
      <th>asimetria</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Rings</th>
      <td>369</td>
      <td>21</td>
      <td>5.385</td>
      <td>4.157</td>
      <td>1.119</td>
      <td>1.000</td>
      <td>3.000</td>
      <td>4.000</td>
      <td>5.000</td>
      <td>12.000</td>
      <td>2.000</td>
      <td>1.266</td>
    </tr>
    <tr>
      <th>SlogP_VSA8</th>
      <td>376</td>
      <td>14</td>
      <td>3.590</td>
      <td>3.815</td>
      <td>1.212</td>
      <td>-0.293</td>
      <td>3.085</td>
      <td>3.920</td>
      <td>4.516</td>
      <td>8.840</td>
      <td>1.431</td>
      <td>-0.062</td>
    </tr>
    <tr>
      <th>FractionCSP3</th>
      <td>376</td>
      <td>14</td>
      <td>3.590</td>
      <td>0.277</td>
      <td>0.163</td>
      <td>0.000</td>
      <td>0.167</td>
      <td>0.268</td>
      <td>0.400</td>
      <td>0.714</td>
      <td>0.233</td>
      <td>0.027</td>
    </tr>
    <tr>
      <th>PEOE_VSA4</th>
      <td>373</td>
      <td>17</td>
      <td>4.359</td>
      <td>93.458</td>
      <td>26.077</td>
      <td>34.343</td>
      <td>74.969</td>
      <td>91.378</td>
      <td>105.756</td>
      <td>195.295</td>
      <td>30.787</td>
      <td>0.761</td>
    </tr>
    <tr>
      <th>HeteroAtoms</th>
      <td>368</td>
      <td>22</td>
      <td>5.641</td>
      <td>8.247</td>
      <td>2.133</td>
      <td>3.000</td>
      <td>7.000</td>
      <td>8.000</td>
      <td>10.000</td>
      <td>15.000</td>
      <td>3.000</td>
      <td>0.316</td>
    </tr>
    <tr>
      <th>NOCount</th>
      <td>371</td>
      <td>19</td>
      <td>4.872</td>
      <td>7.434</td>
      <td>1.842</td>
      <td>2.000</td>
      <td>6.000</td>
      <td>7.000</td>
      <td>9.000</td>
      <td>14.000</td>
      <td>3.000</td>
      <td>0.132</td>
    </tr>
    <tr>
      <th>AtomC</th>
      <td>370</td>
      <td>20</td>
      <td>5.128</td>
      <td>21.400</td>
      <td>4.636</td>
      <td>10.000</td>
      <td>18.000</td>
      <td>21.000</td>
      <td>25.000</td>
      <td>49.000</td>
      <td>7.000</td>
      <td>0.413</td>
    </tr>
    <tr>
      <th>ValenceElectrons</th>
      <td>373</td>
      <td>17</td>
      <td>4.359</td>
      <td>152.595</td>
      <td>30.663</td>
      <td>78.000</td>
      <td>134.000</td>
      <td>160.000</td>
      <td>172.000</td>
      <td>312.000</td>
      <td>38.000</td>
      <td>-0.092</td>
    </tr>
    <tr>
      <th>HBD</th>
      <td>365</td>
      <td>25</td>
      <td>6.410</td>
      <td>2.195</td>
      <td>1.101</td>
      <td>0.000</td>
      <td>1.000</td>
      <td>2.000</td>
      <td>3.000</td>
      <td>6.000</td>
      <td>2.000</td>
      <td>0.453</td>
    </tr>
    <tr>
      <th>TPSA</th>
      <td>373</td>
      <td>17</td>
      <td>4.359</td>
      <td>94.919</td>
      <td>36.116</td>
      <td>37.300</td>
      <td>74.350</td>
      <td>92.190</td>
      <td>105.610</td>
      <td>580.320</td>
      <td>31.260</td>
      <td>6.781</td>
    </tr>
    <tr>
      <th>ExactMW</th>
      <td>371</td>
      <td>19</td>
      <td>4.872</td>
      <td>412.915</td>
      <td>84.946</td>
      <td>210.091</td>
      <td>357.136</td>
      <td>424.201</td>
      <td>465.724</td>
      <td>884.221</td>
      <td>108.589</td>
      <td>0.123</td>
    </tr>
    <tr>
      <th>HeavyAtomMolWt</th>
      <td>369</td>
      <td>21</td>
      <td>5.385</td>
      <td>4.129</td>
      <td>0.849</td>
      <td>2.102</td>
      <td>3.569</td>
      <td>4.275</td>
      <td>4.656</td>
      <td>8.850</td>
      <td>1.087</td>
      <td>0.118</td>
    </tr>
    <tr>
      <th>AtomS</th>
      <td>374</td>
      <td>16</td>
      <td>4.103</td>
      <td>0.246</td>
      <td>0.526</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>2.000</td>
      <td>0.000</td>
      <td>2.072</td>
    </tr>
    <tr>
      <th>HBA</th>
      <td>369</td>
      <td>21</td>
      <td>5.385</td>
      <td>5.683</td>
      <td>1.749</td>
      <td>1.000</td>
      <td>4.000</td>
      <td>6.000</td>
      <td>7.000</td>
      <td>12.000</td>
      <td>3.000</td>
      <td>0.196</td>
    </tr>
    <tr>
      <th>AliphaticRings</th>
      <td>371</td>
      <td>19</td>
      <td>4.872</td>
      <td>0.811</td>
      <td>0.744</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>1.000</td>
      <td>1.000</td>
      <td>3.000</td>
      <td>1.000</td>
      <td>0.715</td>
    </tr>
    <tr>
      <th>AtomF</th>
      <td>373</td>
      <td>17</td>
      <td>4.359</td>
      <td>0.314</td>
      <td>0.840</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>5.000</td>
      <td>0.000</td>
      <td>2.888</td>
    </tr>
    <tr>
      <th>SaturatedRings</th>
      <td>373</td>
      <td>17</td>
      <td>4.359</td>
      <td>0.606</td>
      <td>0.620</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>1.000</td>
      <td>1.000</td>
      <td>2.000</td>
      <td>1.000</td>
      <td>0.510</td>
    </tr>
    <tr>
      <th>AtomN</th>
      <td>371</td>
      <td>19</td>
      <td>4.872</td>
      <td>5.447</td>
      <td>1.864</td>
      <td>0.000</td>
      <td>4.000</td>
      <td>5.000</td>
      <td>7.000</td>
      <td>12.000</td>
      <td>3.000</td>
      <td>-0.110</td>
    </tr>
    <tr>
      <th>MR</th>
      <td>367</td>
      <td>23</td>
      <td>5.897</td>
      <td>114.956</td>
      <td>22.993</td>
      <td>60.906</td>
      <td>99.407</td>
      <td>115.884</td>
      <td>130.835</td>
      <td>250.057</td>
      <td>31.428</td>
      <td>0.349</td>
    </tr>
    <tr>
      <th>BertzCT</th>
      <td>378</td>
      <td>12</td>
      <td>3.077</td>
      <td>1116.320</td>
      <td>274.429</td>
      <td>505.497</td>
      <td>941.396</td>
      <td>1078.884</td>
      <td>1285.512</td>
      <td>3353.471</td>
      <td>344.116</td>
      <td>1.628</td>
    </tr>
    <tr>
      <th>LogP</th>
      <td>368</td>
      <td>22</td>
      <td>5.641</td>
      <td>3.721</td>
      <td>1.556</td>
      <td>-0.305</td>
      <td>2.985</td>
      <td>3.745</td>
      <td>4.293</td>
      <td>19.592</td>
      <td>1.309</td>
      <td>4.280</td>
    </tr>
    <tr>
      <th>AromaticHeterocycles</th>
      <td>364</td>
      <td>26</td>
      <td>6.667</td>
      <td>1.978</td>
      <td>0.921</td>
      <td>0.000</td>
      <td>1.000</td>
      <td>2.000</td>
      <td>3.000</td>
      <td>4.000</td>
      <td>2.000</td>
      <td>0.448</td>
    </tr>
    <tr>
      <th>BalabanJ</th>
      <td>374</td>
      <td>16</td>
      <td>4.103</td>
      <td>1.616</td>
      <td>0.281</td>
      <td>0.895</td>
      <td>1.390</td>
      <td>1.570</td>
      <td>1.781</td>
      <td>2.406</td>
      <td>0.391</td>
      <td>0.743</td>
    </tr>
    <tr>
      <th>AtomO</th>
      <td>370</td>
      <td>20</td>
      <td>5.128</td>
      <td>1.951</td>
      <td>1.392</td>
      <td>0.000</td>
      <td>1.000</td>
      <td>2.000</td>
      <td>3.000</td>
      <td>7.000</td>
      <td>2.000</td>
      <td>0.621</td>
    </tr>
    <tr>
      <th>MW</th>
      <td>361</td>
      <td>29</td>
      <td>7.436</td>
      <td>410.685</td>
      <td>84.123</td>
      <td>210.240</td>
      <td>356.470</td>
      <td>423.520</td>
      <td>464.961</td>
      <td>885.011</td>
      <td>108.491</td>
      <td>0.153</td>
    </tr>
    <tr>
      <th>NHOHCount</th>
      <td>371</td>
      <td>19</td>
      <td>4.872</td>
      <td>2.456</td>
      <td>1.327</td>
      <td>0.000</td>
      <td>1.000</td>
      <td>2.000</td>
      <td>3.000</td>
      <td>8.000</td>
      <td>2.000</td>
      <td>0.786</td>
    </tr>
    <tr>
      <th>Heterocycles</th>
      <td>374</td>
      <td>16</td>
      <td>4.103</td>
      <td>2.545</td>
      <td>1.142</td>
      <td>0.000</td>
      <td>2.000</td>
      <td>2.000</td>
      <td>3.000</td>
      <td>6.000</td>
      <td>1.000</td>
      <td>0.544</td>
    </tr>
    <tr>
      <th>AromaticRings</th>
      <td>362</td>
      <td>28</td>
      <td>7.179</td>
      <td>3.348</td>
      <td>0.855</td>
      <td>1.000</td>
      <td>3.000</td>
      <td>3.000</td>
      <td>4.000</td>
      <td>10.000</td>
      <td>1.000</td>
      <td>1.375</td>
    </tr>
    <tr>
      <th>AtomCl</th>
      <td>367</td>
      <td>23</td>
      <td>5.897</td>
      <td>0.232</td>
      <td>0.466</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>2.000</td>
      <td>0.000</td>
      <td>1.834</td>
    </tr>
    <tr>
      <th>RotatableBonds</th>
      <td>374</td>
      <td>16</td>
      <td>4.103</td>
      <td>5.487</td>
      <td>3.078</td>
      <td>0.000</td>
      <td>4.000</td>
      <td>5.000</td>
      <td>7.000</td>
      <td>43.000</td>
      <td>3.000</td>
      <td>4.994</td>
    </tr>
    <tr>
      <th>HeavyAtoms</th>
      <td>374</td>
      <td>16</td>
      <td>4.103</td>
      <td>29.540</td>
      <td>5.593</td>
      <td>16.000</td>
      <td>25.000</td>
      <td>30.500</td>
      <td>33.000</td>
      <td>45.000</td>
      <td>8.000</td>
      <td>-0.324</td>
    </tr>
    <tr>
      <th>LabuteASA</th>
      <td>371</td>
      <td>19</td>
      <td>4.872</td>
      <td>174.328</td>
      <td>34.892</td>
      <td>91.378</td>
      <td>150.343</td>
      <td>180.283</td>
      <td>196.589</td>
      <td>377.906</td>
      <td>46.246</td>
      <td>0.168</td>
    </tr>
  </tbody>
</table>
</div>



```python
# Distribución de pIC50: histograma con media y mediana, y diagrama de caja
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

sns.histplot(y, bins=20, kde=True, ax=axes[0], color="#2b5c8f")
axes[0].axvline(y.mean(), color="red", linestyle="--", label=f"media: {y.mean():.2f}")
axes[0].axvline(y.median(), color="orange", linestyle="-", label=f"mediana: {y.median():.2f}")
axes[0].set_title("Histograma de pIC50")
axes[0].set_xlabel("pIC50")
axes[0].set_ylabel("Frecuencia (nº de moléculas)")
axes[0].legend()

sns.boxplot(x=y, ax=axes[1], color="#6baed6")
axes[1].set_title("Diagrama de caja de pIC50")
axes[1].set_xlabel("pIC50")

plt.tight_layout()
plt.show()
```


    
![png](1_Pre_procesamiento_files/1_Pre_procesamiento_5_0.png)
    



```python
def cuadricula(df, dibujar, titulo):
    """Dibuja una gráfica por columna de df en una cuadrícula de 4 columnas."""
    n_filas = int(np.ceil(df.shape[1] / 4))
    fig, axes = plt.subplots(n_filas, 4, figsize=(16, 2.8 * n_filas))
    for ax, col in zip(axes.flat, df.columns):
        dibujar(df[col].dropna(), ax)
        ax.set_title(col, fontsize=10)
    for ax in axes.flat[df.shape[1]:]:
        ax.set_visible(False)
    fig.suptitle(titulo, fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.show()


def histograma(s, ax):
    # Los descriptores de conteo con pocos valores se dibujan con una barra por valor
    es_conteo = (s % 1 == 0).all() and s.nunique() <= 15
    if es_conteo:
        sns.histplot(s, discrete=True, ax=ax, color="#3b7ea1")
    else:
        sns.histplot(s, bins=20, kde=True, ax=ax, color="#3b7ea1")
    ax.set_xlabel("Valor del descriptor")
    ax.set_ylabel("Frecuencia")


def boxplot(s, ax):
    sns.boxplot(x=s, ax=ax, color="#e07a5f", width=0.5)
    ax.set_xlabel("Valor del descriptor")


cuadricula(X, histograma, "Histogramas de los descriptores (sin modificar)")
```


    
![png](1_Pre_procesamiento_files/1_Pre_procesamiento_6_0.png)
    


## 1.2 Integridad de los datos y valores absentes

Comprobaciones sobre identificadores, filas duplicadas, nulos y reglas lógicas entre descriptores (por ejemplo, el total de átomos pesados debe ser la suma de carbonos y heteroátomos).
`test.csv` solo se usa aquí para comparar su distribución con la de train; no se ajusta nada con él.


```python
# Identificadores, duplicados y nulos en la variable objetivo
integridad = pd.DataFrame({
    "train": [train_df["molecule_id"].duplicated().sum(), X.duplicated().sum(), y.isna().sum()],
    "test": [test_df["molecule_id"].duplicated().sum(), X_test.duplicated().sum(), np.nan],
}, index=["IDs repetidos", "filas con descriptores duplicados", "nulos en pIC50"])
display(integridad)

print("IDs compartidos entre train y test:", len(set(train_df["molecule_id"]) & set(test_df["molecule_id"])))
print("train y test tienen las mismas columnas:", set(X.columns) == set(X_test.columns))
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
      <th>train</th>
      <th>test</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>IDs repetidos</th>
      <td>0</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>filas con descriptores duplicados</th>
      <td>0</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>nulos en pIC50</th>
      <td>0</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>
</div>


    IDs compartidos entre train y test: 0
    train y test tienen las mismas columnas: True
    


```python
# Valores absentes por descriptor (solo descriptores con algún nulo)
nulos = pd.DataFrame({
    "nulos_train": X.isna().sum(),
    "%_train": X.isna().mean() * 100,
    "nulos_test": X_test.isna().sum(),
    "%_test": X_test.isna().mean() * 100,
})
display(nulos[(nulos["nulos_train"] > 0) | (nulos["nulos_test"] > 0)])

# Número de nulos por fila
nulos_fila = pd.DataFrame({
    "train": X.isna().sum(axis=1).value_counts(),
    "test": X_test.isna().sum(axis=1).value_counts(),
}).fillna(0).astype(int).sort_index().rename_axis("nulos en la fila")
display(nulos_fila)

# Si los nulos fueran informativos, el nº de nulos de una fila se relacionaría con pIC50
print(f"Correlación entre nº de nulos por fila y pIC50 (train): {y.corr(X.isna().sum(axis=1)):.3f}")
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
      <th>nulos_train</th>
      <th>%_train</th>
      <th>nulos_test</th>
      <th>%_test</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Rings</th>
      <td>21</td>
      <td>5.385</td>
      <td>7</td>
      <td>7.143</td>
    </tr>
    <tr>
      <th>SlogP_VSA8</th>
      <td>14</td>
      <td>3.590</td>
      <td>3</td>
      <td>3.061</td>
    </tr>
    <tr>
      <th>FractionCSP3</th>
      <td>14</td>
      <td>3.590</td>
      <td>3</td>
      <td>3.061</td>
    </tr>
    <tr>
      <th>PEOE_VSA4</th>
      <td>17</td>
      <td>4.359</td>
      <td>4</td>
      <td>4.082</td>
    </tr>
    <tr>
      <th>HeteroAtoms</th>
      <td>22</td>
      <td>5.641</td>
      <td>6</td>
      <td>6.122</td>
    </tr>
    <tr>
      <th>NOCount</th>
      <td>19</td>
      <td>4.872</td>
      <td>5</td>
      <td>5.102</td>
    </tr>
    <tr>
      <th>AtomC</th>
      <td>20</td>
      <td>5.128</td>
      <td>8</td>
      <td>8.163</td>
    </tr>
    <tr>
      <th>ValenceElectrons</th>
      <td>17</td>
      <td>4.359</td>
      <td>6</td>
      <td>6.122</td>
    </tr>
    <tr>
      <th>HBD</th>
      <td>25</td>
      <td>6.410</td>
      <td>6</td>
      <td>6.122</td>
    </tr>
    <tr>
      <th>TPSA</th>
      <td>17</td>
      <td>4.359</td>
      <td>3</td>
      <td>3.061</td>
    </tr>
    <tr>
      <th>ExactMW</th>
      <td>19</td>
      <td>4.872</td>
      <td>7</td>
      <td>7.143</td>
    </tr>
    <tr>
      <th>HeavyAtomMolWt</th>
      <td>21</td>
      <td>5.385</td>
      <td>3</td>
      <td>3.061</td>
    </tr>
    <tr>
      <th>AtomS</th>
      <td>16</td>
      <td>4.103</td>
      <td>7</td>
      <td>7.143</td>
    </tr>
    <tr>
      <th>HBA</th>
      <td>21</td>
      <td>5.385</td>
      <td>6</td>
      <td>6.122</td>
    </tr>
    <tr>
      <th>AliphaticRings</th>
      <td>19</td>
      <td>4.872</td>
      <td>4</td>
      <td>4.082</td>
    </tr>
    <tr>
      <th>AtomF</th>
      <td>17</td>
      <td>4.359</td>
      <td>4</td>
      <td>4.082</td>
    </tr>
    <tr>
      <th>SaturatedRings</th>
      <td>17</td>
      <td>4.359</td>
      <td>1</td>
      <td>1.020</td>
    </tr>
    <tr>
      <th>AtomN</th>
      <td>19</td>
      <td>4.872</td>
      <td>3</td>
      <td>3.061</td>
    </tr>
    <tr>
      <th>MR</th>
      <td>23</td>
      <td>5.897</td>
      <td>2</td>
      <td>2.041</td>
    </tr>
    <tr>
      <th>BertzCT</th>
      <td>12</td>
      <td>3.077</td>
      <td>6</td>
      <td>6.122</td>
    </tr>
    <tr>
      <th>LogP</th>
      <td>22</td>
      <td>5.641</td>
      <td>7</td>
      <td>7.143</td>
    </tr>
    <tr>
      <th>AromaticHeterocycles</th>
      <td>26</td>
      <td>6.667</td>
      <td>7</td>
      <td>7.143</td>
    </tr>
    <tr>
      <th>BalabanJ</th>
      <td>16</td>
      <td>4.103</td>
      <td>10</td>
      <td>10.204</td>
    </tr>
    <tr>
      <th>AtomO</th>
      <td>20</td>
      <td>5.128</td>
      <td>3</td>
      <td>3.061</td>
    </tr>
    <tr>
      <th>MW</th>
      <td>29</td>
      <td>7.436</td>
      <td>4</td>
      <td>4.082</td>
    </tr>
    <tr>
      <th>NHOHCount</th>
      <td>19</td>
      <td>4.872</td>
      <td>2</td>
      <td>2.041</td>
    </tr>
    <tr>
      <th>Heterocycles</th>
      <td>16</td>
      <td>4.103</td>
      <td>3</td>
      <td>3.061</td>
    </tr>
    <tr>
      <th>AromaticRings</th>
      <td>28</td>
      <td>7.179</td>
      <td>8</td>
      <td>8.163</td>
    </tr>
    <tr>
      <th>AtomCl</th>
      <td>23</td>
      <td>5.897</td>
      <td>9</td>
      <td>9.184</td>
    </tr>
    <tr>
      <th>RotatableBonds</th>
      <td>16</td>
      <td>4.103</td>
      <td>7</td>
      <td>7.143</td>
    </tr>
    <tr>
      <th>HeavyAtoms</th>
      <td>16</td>
      <td>4.103</td>
      <td>7</td>
      <td>7.143</td>
    </tr>
    <tr>
      <th>LabuteASA</th>
      <td>19</td>
      <td>4.872</td>
      <td>2</td>
      <td>2.041</td>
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
      <th>train</th>
      <th>test</th>
    </tr>
    <tr>
      <th>nulos en la fila</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>70</td>
      <td>20</td>
    </tr>
    <tr>
      <th>1</th>
      <td>125</td>
      <td>26</td>
    </tr>
    <tr>
      <th>2</th>
      <td>119</td>
      <td>28</td>
    </tr>
    <tr>
      <th>3</th>
      <td>54</td>
      <td>16</td>
    </tr>
    <tr>
      <th>4</th>
      <td>15</td>
      <td>7</td>
    </tr>
    <tr>
      <th>5</th>
      <td>7</td>
      <td>1</td>
    </tr>
  </tbody>
</table>
</div>


    Correlación entre nº de nulos por fila y pIC50 (train): 0.008
    


```python
# Reglas lógicas: cada condición describe un valor imposible
reglas = [
    ("HeavyAtoms != AtomC + HeteroAtoms", ["HeavyAtoms", "AtomC", "HeteroAtoms"]),
    ("NOCount != AtomN + AtomO", ["NOCount", "AtomN", "AtomO"]),
    ("Rings != AromaticRings + AliphaticRings", ["Rings", "AromaticRings", "AliphaticRings"]),
    ("AtomC > HeavyAtoms", ["AtomC", "HeavyAtoms"]),
    ("AromaticRings > Rings", ["AromaticRings", "Rings"]),
    ("Heterocycles > Rings", ["Heterocycles", "Rings"]),
    ("RotatableBonds >= HeavyAtoms", ["RotatableBonds", "HeavyAtoms"]),
    ("FractionCSP3 < 0 or FractionCSP3 > 1", ["FractionCSP3"]),
]
incumplimientos = pd.DataFrame({
    nombre: {cond: len(df[cols].dropna().query(cond)) for cond, cols in reglas}
    for nombre, df in datasets.items()
}).rename_axis("condición de error")
display(incumplimientos)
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
      <th>train</th>
      <th>test</th>
    </tr>
    <tr>
      <th>condición de error</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>HeavyAtoms != AtomC + HeteroAtoms</th>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>NOCount != AtomN + AtomO</th>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>Rings != AromaticRings + AliphaticRings</th>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>AtomC &gt; HeavyAtoms</th>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>AromaticRings &gt; Rings</th>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>Heterocycles &gt; Rings</th>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>RotatableBonds &gt;= HeavyAtoms</th>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>FractionCSP3 &lt; 0 or FractionCSP3 &gt; 1</th>
      <td>0</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>



```python
# Descriptores con valores negativos
minimos = pd.DataFrame({"min_train": X.min(), "min_test": X_test.min()})
print("Descriptores con valores negativos:")
display(minimos[(minimos < 0).any(axis=1)])

# Descriptores cuyo rango en test sale del rango de train
rangos = pd.DataFrame({
    "min_train": X.min(), "max_train": X.max(),
    "min_test": X_test.min(), "max_test": X_test.max(),
})
print("Descriptores con valores de test fuera del rango de train:")
display(rangos[(rangos["min_test"] < rangos["min_train"]) | (rangos["max_test"] > rangos["max_train"])])
```

    Descriptores con valores negativos:
    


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
      <th>min_train</th>
      <th>min_test</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>SlogP_VSA8</th>
      <td>-0.293</td>
      <td>0.435</td>
    </tr>
    <tr>
      <th>LogP</th>
      <td>-0.305</td>
      <td>0.334</td>
    </tr>
  </tbody>
</table>
</div>


    Descriptores con valores de test fuera del rango de train:
    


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
      <th>min_train</th>
      <th>max_train</th>
      <th>min_test</th>
      <th>max_test</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>FractionCSP3</th>
      <td>0.000</td>
      <td>0.714</td>
      <td>0.000</td>
      <td>0.737</td>
    </tr>
    <tr>
      <th>HBD</th>
      <td>0.000</td>
      <td>6.000</td>
      <td>0.000</td>
      <td>7.000</td>
    </tr>
    <tr>
      <th>NHOHCount</th>
      <td>0.000</td>
      <td>8.000</td>
      <td>0.000</td>
      <td>9.000</td>
    </tr>
  </tbody>
</table>
</div>


## 1.3 Redundancia y correlaciones

Correlación de Spearman entre descriptores y con pIC50. Se compara con Pearson porque una diferencia grande entre ambas indica una relación no lineal o influida por valores extremos.
Se consideran redundantes los pares con |Spearman| ≥ `UMBRAL_CORR`.


```python
def mapa_calor(corr, titulo, etiqueta):
    plt.figure(figsize=(19, 16))
    sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1, square=True,
                annot=True, fmt=".2f", annot_kws={"size": 7}, linewidths=0.4,
                cbar_kws={"label": etiqueta})
    plt.title(titulo)
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()


df_corr = train_df[features + ["pIC50"]]
corr_s = df_corr.corr(method="spearman")
corr_p = df_corr.corr(method="pearson")

mapa_calor(corr_s, "Correlación de Spearman entre descriptores y pIC50 (sin modificar)", "Correlación de Spearman")
```


    
![png](1_Pre_procesamiento_files/1_Pre_procesamiento_13_0.png)
    



```python
# Pares de descriptores con |Spearman| >= UMBRAL_CORR (triángulo superior, sin pIC50)
corr_desc = corr_s.loc[features, features]
superior = np.triu(np.ones(corr_desc.shape, dtype=bool), k=1)
pares = corr_desc.where(superior).stack()
pares = pares[pares.abs() >= UMBRAL_CORR]

pares_df = pd.DataFrame({
    "spearman": pares,
    "pearson": corr_p.stack().reindex(pares.index),
})
pares_df["|spearman| - |pearson|"] = pares_df["spearman"].abs() - pares_df["pearson"].abs()
pares_df.index.names = ["variable_1", "variable_2"]

print(f"Pares con |Spearman| >= {UMBRAL_CORR}: {len(pares_df)}")
display(pares_df.sort_values("spearman", key=abs, ascending=False))

# Correlación de cada descriptor con pIC50
corr_y = pd.DataFrame({
    "spearman": corr_s["pIC50"].drop("pIC50"),
    "pearson": corr_p["pIC50"].drop("pIC50"),
})
print("Correlación de cada descriptor con pIC50:")
display(corr_y.sort_values("spearman", key=abs, ascending=False))
```

    Pares con |Spearman| >= 0.9: 27
    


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
      <th></th>
      <th>spearman</th>
      <th>pearson</th>
      <th>|spearman| - |pearson|</th>
    </tr>
    <tr>
      <th>variable_1</th>
      <th>variable_2</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>HeavyAtomMolWt</th>
      <th>MW</th>
      <td>1.000</td>
      <td>1.000</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th rowspan="2" valign="top">ExactMW</th>
      <th>HeavyAtomMolWt</th>
      <td>1.000</td>
      <td>1.000</td>
      <td>-0.000</td>
    </tr>
    <tr>
      <th>MW</th>
      <td>1.000</td>
      <td>1.000</td>
      <td>-0.000</td>
    </tr>
    <tr>
      <th>HeavyAtoms</th>
      <th>LabuteASA</th>
      <td>0.991</td>
      <td>0.993</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>PEOE_VSA4</th>
      <th>TPSA</th>
      <td>0.987</td>
      <td>0.689</td>
      <td>0.297</td>
    </tr>
    <tr>
      <th>ValenceElectrons</th>
      <th>HeavyAtoms</th>
      <td>0.986</td>
      <td>0.990</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>MR</th>
      <th>LabuteASA</th>
      <td>0.982</td>
      <td>0.987</td>
      <td>-0.005</td>
    </tr>
    <tr>
      <th>ValenceElectrons</th>
      <th>LabuteASA</th>
      <td>0.981</td>
      <td>0.988</td>
      <td>-0.007</td>
    </tr>
    <tr>
      <th>ExactMW</th>
      <th>LabuteASA</th>
      <td>0.980</td>
      <td>0.985</td>
      <td>-0.005</td>
    </tr>
    <tr>
      <th>SlogP_VSA8</th>
      <th>LogP</th>
      <td>0.979</td>
      <td>0.698</td>
      <td>0.282</td>
    </tr>
    <tr>
      <th>MW</th>
      <th>LabuteASA</th>
      <td>0.978</td>
      <td>0.984</td>
      <td>-0.005</td>
    </tr>
    <tr>
      <th>HeavyAtomMolWt</th>
      <th>LabuteASA</th>
      <td>0.977</td>
      <td>0.983</td>
      <td>-0.006</td>
    </tr>
    <tr>
      <th>ValenceElectrons</th>
      <th>MW</th>
      <td>0.972</td>
      <td>0.976</td>
      <td>-0.004</td>
    </tr>
    <tr>
      <th>MR</th>
      <th>HeavyAtoms</th>
      <td>0.972</td>
      <td>0.975</td>
      <td>-0.004</td>
    </tr>
    <tr>
      <th rowspan="2" valign="top">ValenceElectrons</th>
      <th>ExactMW</th>
      <td>0.971</td>
      <td>0.978</td>
      <td>-0.006</td>
    </tr>
    <tr>
      <th>HeavyAtomMolWt</th>
      <td>0.969</td>
      <td>0.976</td>
      <td>-0.008</td>
    </tr>
    <tr>
      <th>ExactMW</th>
      <th>HeavyAtoms</th>
      <td>0.968</td>
      <td>0.974</td>
      <td>-0.007</td>
    </tr>
    <tr>
      <th>MW</th>
      <th>HeavyAtoms</th>
      <td>0.967</td>
      <td>0.972</td>
      <td>-0.005</td>
    </tr>
    <tr>
      <th>HeavyAtomMolWt</th>
      <th>HeavyAtoms</th>
      <td>0.966</td>
      <td>0.973</td>
      <td>-0.008</td>
    </tr>
    <tr>
      <th>AtomC</th>
      <th>MR</th>
      <td>0.959</td>
      <td>0.963</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>ValenceElectrons</th>
      <th>MR</th>
      <td>0.949</td>
      <td>0.962</td>
      <td>-0.013</td>
    </tr>
    <tr>
      <th>ExactMW</th>
      <th>MR</th>
      <td>0.937</td>
      <td>0.953</td>
      <td>-0.016</td>
    </tr>
    <tr>
      <th>HBD</th>
      <th>NHOHCount</th>
      <td>0.937</td>
      <td>0.933</td>
      <td>0.004</td>
    </tr>
    <tr>
      <th>MR</th>
      <th>MW</th>
      <td>0.937</td>
      <td>0.951</td>
      <td>-0.014</td>
    </tr>
    <tr>
      <th>AtomC</th>
      <th>HeavyAtoms</th>
      <td>0.934</td>
      <td>0.936</td>
      <td>-0.002</td>
    </tr>
    <tr>
      <th>HeavyAtomMolWt</th>
      <th>MR</th>
      <td>0.931</td>
      <td>0.949</td>
      <td>-0.018</td>
    </tr>
    <tr>
      <th>AtomC</th>
      <th>LabuteASA</th>
      <td>0.929</td>
      <td>0.938</td>
      <td>-0.009</td>
    </tr>
  </tbody>
</table>
</div>


    Correlación de cada descriptor con pIC50:
    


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
      <th>spearman</th>
      <th>pearson</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>HBA</th>
      <td>0.240</td>
      <td>0.220</td>
    </tr>
    <tr>
      <th>FractionCSP3</th>
      <td>0.233</td>
      <td>0.219</td>
    </tr>
    <tr>
      <th>AliphaticRings</th>
      <td>0.230</td>
      <td>0.213</td>
    </tr>
    <tr>
      <th>AtomN</th>
      <td>0.206</td>
      <td>0.216</td>
    </tr>
    <tr>
      <th>HeteroAtoms</th>
      <td>0.203</td>
      <td>0.213</td>
    </tr>
    <tr>
      <th>BalabanJ</th>
      <td>-0.199</td>
      <td>-0.213</td>
    </tr>
    <tr>
      <th>SaturatedRings</th>
      <td>0.175</td>
      <td>0.174</td>
    </tr>
    <tr>
      <th>AtomS</th>
      <td>0.171</td>
      <td>0.173</td>
    </tr>
    <tr>
      <th>HeavyAtomMolWt</th>
      <td>0.166</td>
      <td>0.202</td>
    </tr>
    <tr>
      <th>NOCount</th>
      <td>0.157</td>
      <td>0.176</td>
    </tr>
    <tr>
      <th>MW</th>
      <td>0.152</td>
      <td>0.180</td>
    </tr>
    <tr>
      <th>ExactMW</th>
      <td>0.144</td>
      <td>0.179</td>
    </tr>
    <tr>
      <th>HBD</th>
      <td>0.144</td>
      <td>0.156</td>
    </tr>
    <tr>
      <th>LabuteASA</th>
      <td>0.136</td>
      <td>0.175</td>
    </tr>
    <tr>
      <th>PEOE_VSA4</th>
      <td>0.135</td>
      <td>0.146</td>
    </tr>
    <tr>
      <th>Heterocycles</th>
      <td>0.135</td>
      <td>0.127</td>
    </tr>
    <tr>
      <th>Rings</th>
      <td>0.130</td>
      <td>0.103</td>
    </tr>
    <tr>
      <th>ValenceElectrons</th>
      <td>0.125</td>
      <td>0.174</td>
    </tr>
    <tr>
      <th>HeavyAtoms</th>
      <td>0.120</td>
      <td>0.163</td>
    </tr>
    <tr>
      <th>TPSA</th>
      <td>0.109</td>
      <td>0.061</td>
    </tr>
    <tr>
      <th>MR</th>
      <td>0.091</td>
      <td>0.114</td>
    </tr>
    <tr>
      <th>AromaticRings</th>
      <td>-0.091</td>
      <td>-0.087</td>
    </tr>
    <tr>
      <th>NHOHCount</th>
      <td>0.090</td>
      <td>0.123</td>
    </tr>
    <tr>
      <th>AromaticHeterocycles</th>
      <td>0.077</td>
      <td>0.081</td>
    </tr>
    <tr>
      <th>AtomO</th>
      <td>-0.064</td>
      <td>-0.061</td>
    </tr>
    <tr>
      <th>BertzCT</th>
      <td>0.061</td>
      <td>0.052</td>
    </tr>
    <tr>
      <th>AtomCl</th>
      <td>0.060</td>
      <td>0.091</td>
    </tr>
    <tr>
      <th>AtomC</th>
      <td>0.056</td>
      <td>0.078</td>
    </tr>
    <tr>
      <th>AtomF</th>
      <td>0.053</td>
      <td>0.028</td>
    </tr>
    <tr>
      <th>SlogP_VSA8</th>
      <td>-0.045</td>
      <td>-0.048</td>
    </tr>
    <tr>
      <th>RotatableBonds</th>
      <td>0.042</td>
      <td>0.013</td>
    </tr>
    <tr>
      <th>LogP</th>
      <td>-0.032</td>
      <td>0.000</td>
    </tr>
  </tbody>
</table>
</div>



```python
# Relaciones entre descriptores casi duplicados: base de las reglas de DataCleaner
print("Cociente MW / HeavyAtomMolWt (constante si MW es un reescalado de HeavyAtomMolWt):")
display(pd.DataFrame({
    nombre: (df["MW"] / df["HeavyAtomMolWt"]).describe()[["min", "50%", "max"]]
    for nombre, df in datasets.items()
}).T)


def resumen_diferencia(a, b):
    """Distribución de a - b y nulos de b que se podrían completar con a."""
    filas = []
    for nombre, df in datasets.items():
        d = (df[a] - df[b]).dropna()
        filas.append({
            "par": f"{a} - {b}", "conjunto": nombre,
            "min": d.min(), "p01": d.quantile(0.01), "mediana": d.median(),
            "p99": d.quantile(0.99), "max": d.max(),
            f"nulos de {b} cubiertos por {a}": int((df[b].isna() & df[a].notna()).sum()),
        })
    return filas


pares_copia = [("SlogP_VSA8", "LogP"), ("PEOE_VSA4", "TPSA"), ("ExactMW", "MW")]
display(pd.DataFrame([f for a, b in pares_copia for f in resumen_diferencia(a, b)]))

# Dispersión de los dos pares casi idénticos en train, con la recta y = x
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (a, b) in zip(axes, pares_copia[:2]):
    ax.scatter(X[a], X[b], alpha=0.65, s=22, color="#2b5c8f")
    lim = [min(X[a].min(), X[b].min()), max(X[a].max(), X[b].max())]
    ax.plot(lim, lim, "k--", linewidth=1, label="y = x")
    ax.set_xlabel(a)
    ax.set_ylabel(b)
    ax.set_title(f"{b} frente a {a} (train)")
    ax.legend()
plt.tight_layout()
plt.show()
```

    Cociente MW / HeavyAtomMolWt (constante si MW es un reescalado de HeavyAtomMolWt):
    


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
      <th>min</th>
      <th>50%</th>
      <th>max</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>train</th>
      <td>100.000</td>
      <td>100.000</td>
      <td>100.000</td>
    </tr>
    <tr>
      <th>test</th>
      <td>100.000</td>
      <td>100.000</td>
      <td>100.000</td>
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
      <th>par</th>
      <th>conjunto</th>
      <th>min</th>
      <th>p01</th>
      <th>mediana</th>
      <th>p99</th>
      <th>max</th>
      <th>nulos de LogP cubiertos por SlogP_VSA8</th>
      <th>nulos de TPSA cubiertos por PEOE_VSA4</th>
      <th>nulos de MW cubiertos por ExactMW</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>SlogP_VSA8 - LogP</td>
      <td>train</td>
      <td>-14.959</td>
      <td>-0.089</td>
      <td>0.172</td>
      <td>0.439</td>
      <td>0.523</td>
      <td>19.000</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>1</th>
      <td>SlogP_VSA8 - LogP</td>
      <td>test</td>
      <td>-0.163</td>
      <td>-0.101</td>
      <td>0.200</td>
      <td>0.449</td>
      <td>0.529</td>
      <td>6.000</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>2</th>
      <td>PEOE_VSA4 - TPSA</td>
      <td>train</td>
      <td>-501.846</td>
      <td>-5.567</td>
      <td>-0.098</td>
      <td>4.278</td>
      <td>6.358</td>
      <td>NaN</td>
      <td>15.000</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>3</th>
      <td>PEOE_VSA4 - TPSA</td>
      <td>test</td>
      <td>-4.641</td>
      <td>-3.815</td>
      <td>0.012</td>
      <td>4.179</td>
      <td>4.841</td>
      <td>NaN</td>
      <td>3.000</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>4</th>
      <td>ExactMW - MW</td>
      <td>train</td>
      <td>-1.825</td>
      <td>-1.312</td>
      <td>-0.322</td>
      <td>-0.142</td>
      <td>-0.024</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>28.000</td>
    </tr>
    <tr>
      <th>5</th>
      <td>ExactMW - MW</td>
      <td>test</td>
      <td>-2.184</td>
      <td>-1.389</td>
      <td>-0.321</td>
      <td>-0.148</td>
      <td>-0.142</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>4.000</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](1_Pre_procesamiento_files/1_Pre_procesamiento_15_3.png)
    


## 1.4 Limpieza de descriptores

`DataCleaner` aplica cuatro reglas (detalle en `preprocessing.py`):

1. Completa los valores que faltan en las sumas exactas (átomos, N+O, anillos).
2. Recupera MW a partir de HeavyAtomMolWt.
3. Marca como nulos los valores incoherentes con su descriptor copia (LogP, TPSA) o con la regla de enlaces rotables.
4. Completa los nulos restantes de LogP, TPSA y MW con una recta ajustada solo con los datos de entrenamiento.

Elimina los tres descriptores duplicados (HeavyAtomMolWt, SlogP_VSA8 y PEOE_VSA4), de modo que pasa de 32 a 29 variables.
Aquí se ajusta con todo train, solo para explorar el resultado; en los modelos se ajusta dentro de cada partición.


```python
X_limpio = DataCleaner().fit_transform(X)
cols_limpias = list(X_limpio.columns)

print(f"Columnas: {X.shape[1]} -> {X_limpio.shape[1]}")
print(f"Nulos totales: {X.isna().sum().sum()} -> {X_limpio.isna().sum().sum()}")
print(f"Filas sin nulos: {(X.isna().sum(axis=1) == 0).sum()} -> {(X_limpio.isna().sum(axis=1) == 0).sum()} de {len(X)}")

# Nulos por descriptor antes y después de limpiar
nulos_limpieza = pd.DataFrame({
    "nulos_antes": X[cols_limpias].isna().sum(),
    "nulos_despues": X_limpio.isna().sum(),
})
display(nulos_limpieza[(nulos_limpieza > 0).any(axis=1)])
```

    Columnas: 32 -> 29
    Nulos totales: 620 -> 332
    Filas sin nulos: 70 -> 157 de 390
    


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
      <th>nulos_antes</th>
      <th>nulos_despues</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Rings</th>
      <td>21</td>
      <td>0</td>
    </tr>
    <tr>
      <th>FractionCSP3</th>
      <td>14</td>
      <td>14</td>
    </tr>
    <tr>
      <th>HeteroAtoms</th>
      <td>22</td>
      <td>2</td>
    </tr>
    <tr>
      <th>NOCount</th>
      <td>19</td>
      <td>1</td>
    </tr>
    <tr>
      <th>AtomC</th>
      <td>20</td>
      <td>1</td>
    </tr>
    <tr>
      <th>ValenceElectrons</th>
      <td>17</td>
      <td>17</td>
    </tr>
    <tr>
      <th>HBD</th>
      <td>25</td>
      <td>25</td>
    </tr>
    <tr>
      <th>TPSA</th>
      <td>17</td>
      <td>2</td>
    </tr>
    <tr>
      <th>ExactMW</th>
      <td>19</td>
      <td>19</td>
    </tr>
    <tr>
      <th>AtomS</th>
      <td>16</td>
      <td>16</td>
    </tr>
    <tr>
      <th>HBA</th>
      <td>21</td>
      <td>21</td>
    </tr>
    <tr>
      <th>AliphaticRings</th>
      <td>19</td>
      <td>0</td>
    </tr>
    <tr>
      <th>AtomF</th>
      <td>17</td>
      <td>17</td>
    </tr>
    <tr>
      <th>SaturatedRings</th>
      <td>17</td>
      <td>17</td>
    </tr>
    <tr>
      <th>AtomN</th>
      <td>19</td>
      <td>2</td>
    </tr>
    <tr>
      <th>MR</th>
      <td>23</td>
      <td>23</td>
    </tr>
    <tr>
      <th>BertzCT</th>
      <td>12</td>
      <td>12</td>
    </tr>
    <tr>
      <th>LogP</th>
      <td>22</td>
      <td>3</td>
    </tr>
    <tr>
      <th>AromaticHeterocycles</th>
      <td>26</td>
      <td>26</td>
    </tr>
    <tr>
      <th>BalabanJ</th>
      <td>16</td>
      <td>16</td>
    </tr>
    <tr>
      <th>AtomO</th>
      <td>20</td>
      <td>1</td>
    </tr>
    <tr>
      <th>MW</th>
      <td>29</td>
      <td>0</td>
    </tr>
    <tr>
      <th>NHOHCount</th>
      <td>19</td>
      <td>19</td>
    </tr>
    <tr>
      <th>Heterocycles</th>
      <td>16</td>
      <td>16</td>
    </tr>
    <tr>
      <th>AromaticRings</th>
      <td>28</td>
      <td>0</td>
    </tr>
    <tr>
      <th>AtomCl</th>
      <td>23</td>
      <td>23</td>
    </tr>
    <tr>
      <th>RotatableBonds</th>
      <td>16</td>
      <td>17</td>
    </tr>
    <tr>
      <th>HeavyAtoms</th>
      <td>16</td>
      <td>3</td>
    </tr>
    <tr>
      <th>LabuteASA</th>
      <td>19</td>
      <td>19</td>
    </tr>
  </tbody>
</table>
</div>



```python
# Valores que no eran nulos y DataCleaner ha modificado o invalidado
modificado = X[cols_limpias].notna().values & ~np.isclose(X[cols_limpias].values, X_limpio.values)
filas, columnas = np.where(modificado)
cambios = pd.DataFrame({
    "molecule_id": train_df["molecule_id"].values[filas],
    "variable": np.array(cols_limpias)[columnas],
    "antes": X[cols_limpias].values[filas, columnas],
    "despues": X_limpio.values[filas, columnas],
})
print(f"Valores modificados: {len(cambios)}")
display(cambios)

# Efecto sobre la correlación de Pearson con pIC50 en los descriptores modificados
vars_mod = cambios["variable"].unique()
display(pd.DataFrame({
    "antes": [X[c].corr(y) for c in vars_mod],
    "despues": [X_limpio[c].corr(y) for c in vars_mod],
}, index=vars_mod).rename_axis("variable"))
```

    Valores modificados: 4
    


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
      <th>variable</th>
      <th>antes</th>
      <th>despues</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>MOL_000002</td>
      <td>LogP</td>
      <td>16.398</td>
      <td>1.390</td>
    </tr>
    <tr>
      <th>1</th>
      <td>MOL_000281</td>
      <td>LogP</td>
      <td>19.592</td>
      <td>4.555</td>
    </tr>
    <tr>
      <th>2</th>
      <td>MOL_000087</td>
      <td>RotatableBonds</td>
      <td>43.000</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>3</th>
      <td>MOL_000266</td>
      <td>TPSA</td>
      <td>580.320</td>
      <td>78.689</td>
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
      <th>antes</th>
      <th>despues</th>
    </tr>
    <tr>
      <th>variable</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>LogP</th>
      <td>0.000</td>
      <td>-0.043</td>
    </tr>
    <tr>
      <th>RotatableBonds</th>
      <td>0.013</td>
      <td>0.060</td>
    </tr>
    <tr>
      <th>TPSA</th>
      <td>0.061</td>
      <td>0.142</td>
    </tr>
  </tbody>
</table>
</div>



```python
mapa_calor(X_limpio.corr(method="pearson"),
           "Correlación de Pearson entre los 29 descriptores tras la limpieza (train)",
           "Correlación de Pearson")
```


    
![png](1_Pre_procesamiento_files/1_Pre_procesamiento_19_0.png)
    


## 1.5 Valores extremos

Se trabaja con los descriptores ya limpios.

- Criterio univariante: Tukey con `K_TUKEY` · IQR, que no se ve afectado por los propios extremos. El |z-score| > `Z_MAX` se muestra como contraste, porque la media y la desviación sí se distorsionan con ellos.
- Criterio multivariante: IsolationForest sobre los descriptores preprocesados, sin pIC50.
- Una molécula es candidata a extremo si Tukey la marca en al menos un descriptor y IsolationForest también.
- Las candidatas se identifican aquí; si se excluyen o no del entrenamiento se decidirá en el §2 con los modelos definitivos.


```python
cuadricula(X_limpio, boxplot, "Diagramas de caja de los descriptores tras la limpieza (train)")
```


    
![png](1_Pre_procesamiento_files/1_Pre_procesamiento_21_0.png)
    



```python
def detectar_extremos(df):
    """Devuelve dos máscaras booleanas: extremos según Tukey y según z-score."""
    q1, q3 = df.quantile(0.25), df.quantile(0.75)
    iqr = q3 - q1
    tukey = ((df < q1 - K_TUKEY * iqr) | (df > q3 + K_TUKEY * iqr)) & (iqr > 0).values
    z = (df - df.mean()).abs() > Z_MAX * df.std()
    return tukey, z


tukey, z = detectar_extremos(X_limpio)

# Descriptores con algún extremo
por_variable = pd.DataFrame({
    "n_tukey": tukey.sum(),
    "n_z": z.sum(),
    "iqr": X_limpio.quantile(0.75) - X_limpio.quantile(0.25),
    "min": X_limpio.min(),
    "max": X_limpio.max(),
})
display(por_variable[(por_variable["n_tukey"] > 0) | (por_variable["n_z"] > 0)]
        .sort_values("n_tukey", ascending=False))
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
      <th>n_tukey</th>
      <th>n_z</th>
      <th>iqr</th>
      <th>min</th>
      <th>max</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Rings</th>
      <td>1</td>
      <td>2</td>
      <td>2.000</td>
      <td>1.000</td>
      <td>12.000</td>
    </tr>
    <tr>
      <th>ValenceElectrons</th>
      <td>1</td>
      <td>1</td>
      <td>38.000</td>
      <td>78.000</td>
      <td>312.000</td>
    </tr>
    <tr>
      <th>AtomC</th>
      <td>1</td>
      <td>1</td>
      <td>7.000</td>
      <td>10.000</td>
      <td>49.000</td>
    </tr>
    <tr>
      <th>MW</th>
      <td>1</td>
      <td>1</td>
      <td>109.573</td>
      <td>210.240</td>
      <td>885.011</td>
    </tr>
    <tr>
      <th>BertzCT</th>
      <td>1</td>
      <td>2</td>
      <td>344.116</td>
      <td>505.497</td>
      <td>3353.471</td>
    </tr>
    <tr>
      <th>MR</th>
      <td>1</td>
      <td>1</td>
      <td>31.428</td>
      <td>60.906</td>
      <td>250.057</td>
    </tr>
    <tr>
      <th>ExactMW</th>
      <td>1</td>
      <td>1</td>
      <td>108.589</td>
      <td>210.091</td>
      <td>884.221</td>
    </tr>
    <tr>
      <th>AromaticRings</th>
      <td>1</td>
      <td>1</td>
      <td>1.000</td>
      <td>1.000</td>
      <td>10.000</td>
    </tr>
    <tr>
      <th>LabuteASA</th>
      <td>1</td>
      <td>1</td>
      <td>46.246</td>
      <td>91.378</td>
      <td>377.906</td>
    </tr>
    <tr>
      <th>HeteroAtoms</th>
      <td>0</td>
      <td>6</td>
      <td>3.000</td>
      <td>3.000</td>
      <td>15.000</td>
    </tr>
    <tr>
      <th>NOCount</th>
      <td>0</td>
      <td>1</td>
      <td>3.000</td>
      <td>2.000</td>
      <td>14.000</td>
    </tr>
    <tr>
      <th>TPSA</th>
      <td>0</td>
      <td>3</td>
      <td>31.155</td>
      <td>37.300</td>
      <td>195.320</td>
    </tr>
    <tr>
      <th>HBD</th>
      <td>0</td>
      <td>1</td>
      <td>2.000</td>
      <td>0.000</td>
      <td>6.000</td>
    </tr>
    <tr>
      <th>AtomF</th>
      <td>0</td>
      <td>20</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>5.000</td>
    </tr>
    <tr>
      <th>AtomS</th>
      <td>0</td>
      <td>17</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>2.000</td>
    </tr>
    <tr>
      <th>LogP</th>
      <td>0</td>
      <td>3</td>
      <td>1.343</td>
      <td>-0.305</td>
      <td>8.316</td>
    </tr>
    <tr>
      <th>AtomN</th>
      <td>0</td>
      <td>1</td>
      <td>3.000</td>
      <td>0.000</td>
      <td>12.000</td>
    </tr>
    <tr>
      <th>HBA</th>
      <td>0</td>
      <td>1</td>
      <td>3.000</td>
      <td>1.000</td>
      <td>12.000</td>
    </tr>
    <tr>
      <th>AtomO</th>
      <td>0</td>
      <td>1</td>
      <td>2.000</td>
      <td>0.000</td>
      <td>7.000</td>
    </tr>
    <tr>
      <th>Heterocycles</th>
      <td>0</td>
      <td>4</td>
      <td>1.000</td>
      <td>0.000</td>
      <td>6.000</td>
    </tr>
    <tr>
      <th>NHOHCount</th>
      <td>0</td>
      <td>4</td>
      <td>2.000</td>
      <td>0.000</td>
      <td>8.000</td>
    </tr>
    <tr>
      <th>AtomCl</th>
      <td>0</td>
      <td>7</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>2.000</td>
    </tr>
    <tr>
      <th>RotatableBonds</th>
      <td>0</td>
      <td>2</td>
      <td>3.000</td>
      <td>0.000</td>
      <td>15.000</td>
    </tr>
  </tbody>
</table>
</div>



```python
# Preprocesamiento completo (limpieza, imputación y escalado) para el criterio multivariante
X_prep = crear_pipeline().fit_transform(X)

iso = IsolationForest(n_estimators=200, random_state=RANDOM_STATE)
etiqueta_iso = iso.fit_predict(X_prep)       # -1 = marcada como atípica
puntuacion_iso = iso.decision_function(X_prep)  # más negativa = más aislada

moleculas = pd.DataFrame({
    "molecule_id": train_df["molecule_id"],
    "n_variables_tukey": tukey.sum(axis=1),
    "variables_tukey": tukey.apply(lambda f: ", ".join(tukey.columns[f]), axis=1),
    "puntuacion_iso": puntuacion_iso,
    "marcada_iso": etiqueta_iso == -1,
    "pIC50": y,
})

print(f"Moléculas con algún extremo según Tukey: {(moleculas['n_variables_tukey'] > 0).sum()}")
print(f"Moléculas marcadas por IsolationForest: {moleculas['marcada_iso'].sum()}")

candidatas = moleculas[(moleculas["n_variables_tukey"] > 0) & moleculas["marcada_iso"]]
print(f"Candidatas (ambos criterios): {len(candidatas)}")
display(candidatas.sort_values("puntuacion_iso"))
```

    Moléculas con algún extremo según Tukey: 1
    Moléculas marcadas por IsolationForest: 37
    Candidatas (ambos criterios): 1
    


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
      <th>n_variables_tukey</th>
      <th>variables_tukey</th>
      <th>puntuacion_iso</th>
      <th>marcada_iso</th>
      <th>pIC50</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>182</th>
      <td>MOL_000035</td>
      <td>9</td>
      <td>Rings, AtomC, ValenceElectrons, ExactMW, MR, B...</td>
      <td>-0.241</td>
      <td>True</td>
      <td>7.056</td>
    </tr>
  </tbody>
</table>
</div>


## 1.6 Imputación, escalado y PCA

Imputación y escalado: cada experimento cambia un solo argumento de `crear_pipeline` respecto a la referencia, que es la configuración del pipeline final (primera fila de cada tabla).
Se usa validación cruzada 5x5 repetida y se evalúa un modelo lineal y uno basado en distancias, con hiperparámetros fijos, para ver si cada decisión depende del tipo de modelo. La optimización de hiperparámetros se hace en el §2.
Imputación y escalado se ajustan dentro de cada partición de entrenamiento.

PCA: aquí solo se estudia la varianza explicada. Su efecto en el rendimiento se evalúa con todos los modelos, mediante el argumento `pca` de `crear_pipeline`.


```python
MODELOS = {
    "Ridge (alpha=10)": Ridge(alpha=10.0),
    "KNN (k=7, pesos por distancia)": KNeighborsRegressor(n_neighbors=7, weights="distance"),
}


def evaluar(pipe):
    resultado = cross_validate(pipe, X, y, cv=CV, scoring=("neg_mean_squared_error", "r2"), n_jobs=-1)
    mse = -resultado["test_neg_mean_squared_error"]
    return {"mse": mse.mean(), "mse_std": mse.std(), "r2": resultado["test_r2"].mean()}


def comparar(variantes):
    """Evalúa cada variante con cada modelo; la primera variante es la referencia."""
    filas = []
    for nombre_modelo, modelo in MODELOS.items():
        mse_ref = None
        for nombre, kwargs in variantes.items():
            res = evaluar(crear_pipeline(modelo=clone(modelo), **kwargs))
            mse_ref = res["mse"] if mse_ref is None else mse_ref
            filas.append({"modelo": nombre_modelo, "configuración": nombre, **res,
                          "mse - mse_ref": res["mse"] - mse_ref})
    return pd.DataFrame(filas)


# Imputación de los nulos que quedan tras la limpieza
display(comparar({
    "KNNImputer k=5 (referencia)": {},
    "mediana": {"imputador": SimpleImputer(strategy="median")},
    "IterativeImputer": {"imputador": IterativeImputer(max_iter=15, random_state=RANDOM_STATE)},
}))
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
      <th>configuración</th>
      <th>mse</th>
      <th>mse_std</th>
      <th>r2</th>
      <th>mse - mse_ref</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Ridge (alpha=10)</td>
      <td>KNNImputer k=5 (referencia)</td>
      <td>1.085</td>
      <td>0.110</td>
      <td>0.125</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Ridge (alpha=10)</td>
      <td>mediana</td>
      <td>1.107</td>
      <td>0.098</td>
      <td>0.107</td>
      <td>0.021</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Ridge (alpha=10)</td>
      <td>IterativeImputer</td>
      <td>1.120</td>
      <td>0.140</td>
      <td>0.098</td>
      <td>0.035</td>
    </tr>
    <tr>
      <th>3</th>
      <td>KNN (k=7, pesos por distancia)</td>
      <td>KNNImputer k=5 (referencia)</td>
      <td>0.893</td>
      <td>0.119</td>
      <td>0.280</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>4</th>
      <td>KNN (k=7, pesos por distancia)</td>
      <td>mediana</td>
      <td>0.925</td>
      <td>0.138</td>
      <td>0.254</td>
      <td>0.032</td>
    </tr>
    <tr>
      <th>5</th>
      <td>KNN (k=7, pesos por distancia)</td>
      <td>IterativeImputer</td>
      <td>0.903</td>
      <td>0.125</td>
      <td>0.272</td>
      <td>0.010</td>
    </tr>
  </tbody>
</table>
</div>



```python
# Asimetría de los descriptores con |asimetría| > 1 tras la limpieza
asimetria = pd.DataFrame({
    "asimetria_sin_limpiar": X[cols_limpias].skew(),
    "asimetria_limpia": X_limpio.skew(),
    "max_limpio": X_limpio.max(),
})
display(asimetria[asimetria["asimetria_limpia"].abs() > 1].sort_values("asimetria_limpia", ascending=False))

# Estandarización frente a transformación Yeo-Johnson
display(comparar({
    "StandardScaler (referencia)": {},
    "Yeo-Johnson": {"escalador": PowerTransformer(method="yeo-johnson", standardize=True)},
}))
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
      <th>asimetria_sin_limpiar</th>
      <th>asimetria_limpia</th>
      <th>max_limpio</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>AtomF</th>
      <td>2.888</td>
      <td>2.888</td>
      <td>5.000</td>
    </tr>
    <tr>
      <th>AtomS</th>
      <td>2.072</td>
      <td>2.072</td>
      <td>2.000</td>
    </tr>
    <tr>
      <th>AtomCl</th>
      <td>1.834</td>
      <td>1.834</td>
      <td>2.000</td>
    </tr>
    <tr>
      <th>BertzCT</th>
      <td>1.628</td>
      <td>1.628</td>
      <td>3353.471</td>
    </tr>
    <tr>
      <th>AromaticRings</th>
      <td>1.375</td>
      <td>1.282</td>
      <td>10.000</td>
    </tr>
    <tr>
      <th>Rings</th>
      <td>1.266</td>
      <td>1.238</td>
      <td>12.000</td>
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
      <th>modelo</th>
      <th>configuración</th>
      <th>mse</th>
      <th>mse_std</th>
      <th>r2</th>
      <th>mse - mse_ref</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Ridge (alpha=10)</td>
      <td>StandardScaler (referencia)</td>
      <td>1.085</td>
      <td>0.110</td>
      <td>0.125</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Ridge (alpha=10)</td>
      <td>Yeo-Johnson</td>
      <td>1.084</td>
      <td>0.099</td>
      <td>0.126</td>
      <td>-0.002</td>
    </tr>
    <tr>
      <th>2</th>
      <td>KNN (k=7, pesos por distancia)</td>
      <td>StandardScaler (referencia)</td>
      <td>0.893</td>
      <td>0.119</td>
      <td>0.280</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>3</th>
      <td>KNN (k=7, pesos por distancia)</td>
      <td>Yeo-Johnson</td>
      <td>0.926</td>
      <td>0.136</td>
      <td>0.253</td>
      <td>0.033</td>
    </tr>
  </tbody>
</table>
</div>



```python
# Varianza explicada sobre los descriptores preprocesados (train)
var_exp = PCA().fit(X_prep).explained_variance_ratio_
var_acum = np.cumsum(var_exp)

umbrales = [0.80, 0.90, 0.95]
display(pd.DataFrame({
    "varianza explicada": umbrales,
    "componentes necesarios": [int(np.argmax(var_acum >= u) + 1) for u in umbrales],
}))

fig, ax = plt.subplots(figsize=(9, 4.2))
componentes = np.arange(1, len(var_exp) + 1)
ax.bar(componentes, var_exp * 100, alpha=0.65, color="#3b7ea1", label="Varianza individual")
ax.plot(componentes, var_acum * 100, marker="o", color="#e07a5f", label="Varianza acumulada")
for u in umbrales:
    ax.axhline(u * 100, color="gray", linestyle=":", linewidth=0.9)
ax.set_xlabel("Componente principal")
ax.set_ylabel("Varianza explicada (%)")
ax.set_title("Varianza explicada por PCA (descriptores preprocesados, train)")
ax.set_xticks(componentes[::2])
ax.legend()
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
      <th>varianza explicada</th>
      <th>componentes necesarios</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.800</td>
      <td>5</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.900</td>
      <td>8</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.950</td>
      <td>10</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](1_Pre_procesamiento_files/1_Pre_procesamiento_27_1.png)
    


## 1.7 Pipeline final

`crear_pipeline()` sin argumentos es el preprocesamiento definitivo: `DataCleaner`, estandarización, `KNNImputer` (k=5, pesos por distancia) y estandarización.


```python
pipeline_final = crear_pipeline()
X_train_listo = pipeline_final.fit_transform(X)

print(pipeline_final)
print(f"Forma de los datos preprocesados: {X_train_listo.shape}")
print(f"Nulos: {np.isnan(X_train_listo).sum()}, valores no finitos: {(~np.isfinite(X_train_listo)).sum()}")
print(f"Media por columna (min, max): {X_train_listo.mean(axis=0).min():.3f}, {X_train_listo.mean(axis=0).max():.3f}")
print(f"Desviación por columna (min, max): {X_train_listo.std(axis=0).min():.3f}, {X_train_listo.std(axis=0).max():.3f}")
```

    Pipeline(steps=[('limpieza', DataCleaner()),
                    ('escalado_imputacion', StandardScaler()),
                    ('imputacion', KNNImputer(weights='distance')),
                    ('escalado_modelo', StandardScaler())])
    Forma de los datos preprocesados: (390, 29)
    Nulos: 0, valores no finitos: 0
    Media por columna (min, max): -0.000, 0.000
    Desviación por columna (min, max): 1.000, 1.000
    
