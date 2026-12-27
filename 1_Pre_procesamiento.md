# Preprocesamiento de datos (Sección 1)

Este notebook cubre el análisis exploratorio, la limpieza de datos y la definición del pipeline de preprocesamiento correspondientes a la sección 1 del informe.
Las clases `DataCleaner`, `ImputadorEscalado` y la función `crear_pipeline` están definidas en `preprocessing.py`, y la validación cruzada común (`CV`, `RANDOM_STATE`) se importa desde `evaluation.py`.


```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import PowerTransformer

from evaluation import CV, RANDOM_STATE, evaluar_modelo
from preprocessing import DataCleaner, crear_pipeline

sns.set_theme(style="whitegrid")
pd.options.display.float_format = "{:.3f}".format
pd.options.display.max_columns = 50
```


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
# Estadísticos de la variable objetivo (pIC50)
stats_y = y.describe()
stats_y["nulos"] = y.isna().sum()
stats_y["%_nulos"] = y.isna().mean() * 100
stats_y["iqr"] = stats_y["75%"] - stats_y["25%"]
stats_y["asimetria"] = y.skew()
display(stats_y.to_frame("pIC50"))

# Estadísticos de los 32 descriptores
stats_X = X.describe().T
stats_X["nulos"] = X.isna().sum()
stats_X["%_nulos"] = X.isna().mean() * 100
stats_X["iqr"] = stats_X["75%"] - stats_X["25%"]
stats_X["asimetria"] = X.skew()
display(stats_X)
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
      <th>pIC50</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>390.000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>6.395</td>
    </tr>
    <tr>
      <th>std</th>
      <td>1.124</td>
    </tr>
    <tr>
      <th>min</th>
      <td>4.018</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>5.569</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>6.338</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>7.136</td>
    </tr>
    <tr>
      <th>max</th>
      <td>9.523</td>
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
      <th>count</th>
      <th>mean</th>
      <th>std</th>
      <th>min</th>
      <th>25%</th>
      <th>50%</th>
      <th>75%</th>
      <th>max</th>
      <th>nulos</th>
      <th>%_nulos</th>
      <th>iqr</th>
      <th>asimetria</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Rings</th>
      <td>369.000</td>
      <td>4.157</td>
      <td>1.119</td>
      <td>1.000</td>
      <td>3.000</td>
      <td>4.000</td>
      <td>5.000</td>
      <td>12.000</td>
      <td>21</td>
      <td>5.385</td>
      <td>2.000</td>
      <td>1.266</td>
    </tr>
    <tr>
      <th>SlogP_VSA8</th>
      <td>376.000</td>
      <td>3.815</td>
      <td>1.212</td>
      <td>-0.293</td>
      <td>3.085</td>
      <td>3.920</td>
      <td>4.516</td>
      <td>8.840</td>
      <td>14</td>
      <td>3.590</td>
      <td>1.431</td>
      <td>-0.062</td>
    </tr>
    <tr>
      <th>FractionCSP3</th>
      <td>376.000</td>
      <td>0.277</td>
      <td>0.163</td>
      <td>0.000</td>
      <td>0.167</td>
      <td>0.268</td>
      <td>0.400</td>
      <td>0.714</td>
      <td>14</td>
      <td>3.590</td>
      <td>0.233</td>
      <td>0.027</td>
    </tr>
    <tr>
      <th>PEOE_VSA4</th>
      <td>373.000</td>
      <td>93.458</td>
      <td>26.077</td>
      <td>34.343</td>
      <td>74.969</td>
      <td>91.378</td>
      <td>105.756</td>
      <td>195.295</td>
      <td>17</td>
      <td>4.359</td>
      <td>30.787</td>
      <td>0.761</td>
    </tr>
    <tr>
      <th>HeteroAtoms</th>
      <td>368.000</td>
      <td>8.247</td>
      <td>2.133</td>
      <td>3.000</td>
      <td>7.000</td>
      <td>8.000</td>
      <td>10.000</td>
      <td>15.000</td>
      <td>22</td>
      <td>5.641</td>
      <td>3.000</td>
      <td>0.316</td>
    </tr>
    <tr>
      <th>NOCount</th>
      <td>371.000</td>
      <td>7.434</td>
      <td>1.842</td>
      <td>2.000</td>
      <td>6.000</td>
      <td>7.000</td>
      <td>9.000</td>
      <td>14.000</td>
      <td>19</td>
      <td>4.872</td>
      <td>3.000</td>
      <td>0.132</td>
    </tr>
    <tr>
      <th>AtomC</th>
      <td>370.000</td>
      <td>21.400</td>
      <td>4.636</td>
      <td>10.000</td>
      <td>18.000</td>
      <td>21.000</td>
      <td>25.000</td>
      <td>49.000</td>
      <td>20</td>
      <td>5.128</td>
      <td>7.000</td>
      <td>0.413</td>
    </tr>
    <tr>
      <th>ValenceElectrons</th>
      <td>373.000</td>
      <td>152.595</td>
      <td>30.663</td>
      <td>78.000</td>
      <td>134.000</td>
      <td>160.000</td>
      <td>172.000</td>
      <td>312.000</td>
      <td>17</td>
      <td>4.359</td>
      <td>38.000</td>
      <td>-0.092</td>
    </tr>
    <tr>
      <th>HBD</th>
      <td>365.000</td>
      <td>2.195</td>
      <td>1.101</td>
      <td>0.000</td>
      <td>1.000</td>
      <td>2.000</td>
      <td>3.000</td>
      <td>6.000</td>
      <td>25</td>
      <td>6.410</td>
      <td>2.000</td>
      <td>0.453</td>
    </tr>
    <tr>
      <th>TPSA</th>
      <td>373.000</td>
      <td>94.919</td>
      <td>36.116</td>
      <td>37.300</td>
      <td>74.350</td>
      <td>92.190</td>
      <td>105.610</td>
      <td>580.320</td>
      <td>17</td>
      <td>4.359</td>
      <td>31.260</td>
      <td>6.781</td>
    </tr>
    <tr>
      <th>ExactMW</th>
      <td>371.000</td>
      <td>412.915</td>
      <td>84.946</td>
      <td>210.091</td>
      <td>357.136</td>
      <td>424.201</td>
      <td>465.724</td>
      <td>884.221</td>
      <td>19</td>
      <td>4.872</td>
      <td>108.589</td>
      <td>0.123</td>
    </tr>
    <tr>
      <th>HeavyAtomMolWt</th>
      <td>369.000</td>
      <td>4.129</td>
      <td>0.849</td>
      <td>2.102</td>
      <td>3.569</td>
      <td>4.275</td>
      <td>4.656</td>
      <td>8.850</td>
      <td>21</td>
      <td>5.385</td>
      <td>1.087</td>
      <td>0.118</td>
    </tr>
    <tr>
      <th>AtomS</th>
      <td>374.000</td>
      <td>0.246</td>
      <td>0.526</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>2.000</td>
      <td>16</td>
      <td>4.103</td>
      <td>0.000</td>
      <td>2.072</td>
    </tr>
    <tr>
      <th>HBA</th>
      <td>369.000</td>
      <td>5.683</td>
      <td>1.749</td>
      <td>1.000</td>
      <td>4.000</td>
      <td>6.000</td>
      <td>7.000</td>
      <td>12.000</td>
      <td>21</td>
      <td>5.385</td>
      <td>3.000</td>
      <td>0.196</td>
    </tr>
    <tr>
      <th>AliphaticRings</th>
      <td>371.000</td>
      <td>0.811</td>
      <td>0.744</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>1.000</td>
      <td>1.000</td>
      <td>3.000</td>
      <td>19</td>
      <td>4.872</td>
      <td>1.000</td>
      <td>0.715</td>
    </tr>
    <tr>
      <th>AtomF</th>
      <td>373.000</td>
      <td>0.314</td>
      <td>0.840</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>5.000</td>
      <td>17</td>
      <td>4.359</td>
      <td>0.000</td>
      <td>2.888</td>
    </tr>
    <tr>
      <th>SaturatedRings</th>
      <td>373.000</td>
      <td>0.606</td>
      <td>0.620</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>1.000</td>
      <td>1.000</td>
      <td>2.000</td>
      <td>17</td>
      <td>4.359</td>
      <td>1.000</td>
      <td>0.510</td>
    </tr>
    <tr>
      <th>AtomN</th>
      <td>371.000</td>
      <td>5.447</td>
      <td>1.864</td>
      <td>0.000</td>
      <td>4.000</td>
      <td>5.000</td>
      <td>7.000</td>
      <td>12.000</td>
      <td>19</td>
      <td>4.872</td>
      <td>3.000</td>
      <td>-0.110</td>
    </tr>
    <tr>
      <th>MR</th>
      <td>367.000</td>
      <td>114.956</td>
      <td>22.993</td>
      <td>60.906</td>
      <td>99.407</td>
      <td>115.884</td>
      <td>130.835</td>
      <td>250.057</td>
      <td>23</td>
      <td>5.897</td>
      <td>31.428</td>
      <td>0.349</td>
    </tr>
    <tr>
      <th>BertzCT</th>
      <td>378.000</td>
      <td>1116.320</td>
      <td>274.429</td>
      <td>505.497</td>
      <td>941.396</td>
      <td>1078.884</td>
      <td>1285.512</td>
      <td>3353.471</td>
      <td>12</td>
      <td>3.077</td>
      <td>344.116</td>
      <td>1.628</td>
    </tr>
    <tr>
      <th>LogP</th>
      <td>368.000</td>
      <td>3.721</td>
      <td>1.556</td>
      <td>-0.305</td>
      <td>2.985</td>
      <td>3.745</td>
      <td>4.293</td>
      <td>19.592</td>
      <td>22</td>
      <td>5.641</td>
      <td>1.309</td>
      <td>4.280</td>
    </tr>
    <tr>
      <th>AromaticHeterocycles</th>
      <td>364.000</td>
      <td>1.978</td>
      <td>0.921</td>
      <td>0.000</td>
      <td>1.000</td>
      <td>2.000</td>
      <td>3.000</td>
      <td>4.000</td>
      <td>26</td>
      <td>6.667</td>
      <td>2.000</td>
      <td>0.448</td>
    </tr>
    <tr>
      <th>BalabanJ</th>
      <td>374.000</td>
      <td>1.616</td>
      <td>0.281</td>
      <td>0.895</td>
      <td>1.390</td>
      <td>1.570</td>
      <td>1.781</td>
      <td>2.406</td>
      <td>16</td>
      <td>4.103</td>
      <td>0.391</td>
      <td>0.743</td>
    </tr>
    <tr>
      <th>AtomO</th>
      <td>370.000</td>
      <td>1.951</td>
      <td>1.392</td>
      <td>0.000</td>
      <td>1.000</td>
      <td>2.000</td>
      <td>3.000</td>
      <td>7.000</td>
      <td>20</td>
      <td>5.128</td>
      <td>2.000</td>
      <td>0.621</td>
    </tr>
    <tr>
      <th>MW</th>
      <td>361.000</td>
      <td>410.685</td>
      <td>84.123</td>
      <td>210.240</td>
      <td>356.470</td>
      <td>423.520</td>
      <td>464.961</td>
      <td>885.011</td>
      <td>29</td>
      <td>7.436</td>
      <td>108.491</td>
      <td>0.153</td>
    </tr>
    <tr>
      <th>NHOHCount</th>
      <td>371.000</td>
      <td>2.456</td>
      <td>1.327</td>
      <td>0.000</td>
      <td>1.000</td>
      <td>2.000</td>
      <td>3.000</td>
      <td>8.000</td>
      <td>19</td>
      <td>4.872</td>
      <td>2.000</td>
      <td>0.786</td>
    </tr>
    <tr>
      <th>Heterocycles</th>
      <td>374.000</td>
      <td>2.545</td>
      <td>1.142</td>
      <td>0.000</td>
      <td>2.000</td>
      <td>2.000</td>
      <td>3.000</td>
      <td>6.000</td>
      <td>16</td>
      <td>4.103</td>
      <td>1.000</td>
      <td>0.544</td>
    </tr>
    <tr>
      <th>AromaticRings</th>
      <td>362.000</td>
      <td>3.348</td>
      <td>0.855</td>
      <td>1.000</td>
      <td>3.000</td>
      <td>3.000</td>
      <td>4.000</td>
      <td>10.000</td>
      <td>28</td>
      <td>7.179</td>
      <td>1.000</td>
      <td>1.375</td>
    </tr>
    <tr>
      <th>AtomCl</th>
      <td>367.000</td>
      <td>0.232</td>
      <td>0.466</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>2.000</td>
      <td>23</td>
      <td>5.897</td>
      <td>0.000</td>
      <td>1.834</td>
    </tr>
    <tr>
      <th>RotatableBonds</th>
      <td>374.000</td>
      <td>5.487</td>
      <td>3.078</td>
      <td>0.000</td>
      <td>4.000</td>
      <td>5.000</td>
      <td>7.000</td>
      <td>43.000</td>
      <td>16</td>
      <td>4.103</td>
      <td>3.000</td>
      <td>4.994</td>
    </tr>
    <tr>
      <th>HeavyAtoms</th>
      <td>374.000</td>
      <td>29.540</td>
      <td>5.593</td>
      <td>16.000</td>
      <td>25.000</td>
      <td>30.500</td>
      <td>33.000</td>
      <td>45.000</td>
      <td>16</td>
      <td>4.103</td>
      <td>8.000</td>
      <td>-0.324</td>
    </tr>
    <tr>
      <th>LabuteASA</th>
      <td>371.000</td>
      <td>174.328</td>
      <td>34.892</td>
      <td>91.378</td>
      <td>150.343</td>
      <td>180.283</td>
      <td>196.589</td>
      <td>377.906</td>
      <td>19</td>
      <td>4.872</td>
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
    


## 1.2 Integridad de los datos y valores ausentes

Comprobaciones sobre identificadores, filas duplicadas, nulos y reglas lógicas entre descriptores (por ejemplo, el total de átomos pesados debe ser la suma de carbonos y heteroátomos).
`test.csv` solo se consulta aquí para verificar su integridad, proporción de nulos, reglas lógicas y rangos frente a `train.csv`; no se ajusta ningún parámetro ni se define ninguna regla de limpieza con él.


```python
# Identificadores, duplicados y nulos en la variable objetivo
integridad = pd.DataFrame({
    "train": [train_df["molecule_id"].duplicated().sum(), X.duplicated().sum(), y.isna().sum()],
    "test": [test_df["molecule_id"].duplicated().sum(), X_test.duplicated().sum(), "-"],
}, index=["IDs repetidos", "filas con descriptores duplicados", "nulos en pIC50"])
display(integridad)

cols_train = set(train_df.columns) - {"molecule_id", "pIC50"}
cols_test = set(test_df.columns) - {"molecule_id"}
print("IDs compartidos entre train y test:", len(set(train_df["molecule_id"]) & set(test_df["molecule_id"])))
print("train y test tienen los mismos descriptores:", cols_train == cols_test)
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
      <td>0</td>
    </tr>
    <tr>
      <th>filas con descriptores duplicados</th>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>nulos en pIC50</th>
      <td>0</td>
      <td>-</td>
    </tr>
  </tbody>
</table>
</div>


    IDs compartidos entre train y test: 0
    train y test tienen los mismos descriptores: True
    


```python
# Valores ausentes por descriptor
nulos = pd.DataFrame({
    "nulos_train": X.isna().sum(),
    "%_train": X.isna().mean() * 100,
    "nulos_test": X_test.isna().sum(),
    "%_test": X_test.isna().mean() * 100,
})
display(nulos[(nulos["nulos_train"] > 0) | (nulos["nulos_test"] > 0)])

# Comprobación rápida de relación lineal entre el nº de nulos por fila y pIC50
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

filas = []
for cond, cols in reglas:
    filas.append({
        "condición de error": cond,
        "train": len(X[cols].dropna().query(cond)),
        "test": len(X_test[cols].dropna().query(cond)),
    })

display(pd.DataFrame(filas).set_index("condición de error"))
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
rangos = pd.DataFrame({
    "min_train": X.min(), "max_train": X.max(),
    "min_test": X_test.min(), "max_test": X_test.max(),
})
print("Descriptores con valores negativos:")
display(rangos[(rangos["min_train"] < 0) | (rangos["min_test"] < 0)][["min_train", "min_test"]])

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

Correlación de Spearman entre descriptores y con `pIC50`. Se compara con Pearson porque una diferencia grande entre `|Spearman|` y `|Pearson|` apunta a relaciones no lineales o afectadas por valores extremos (como ocurre en `PEOE_VSA4`–`TPSA` y `SlogP_VSA8`–`LogP`).
Se consideran altamente redundantes los pares con |Spearman| ≥ `UMBRAL_CORR`.

Al final se comprueban en `train` las relaciones entre los descriptores casi duplicados o reescalados (`MW`/`HeavyAtomMolWt` y los pares de `DataCleaner.PARES_LINEALES`) que sirven de base para las reglas de limpieza de la sección 1.4.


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
UMBRAL_CORR = 0.90

# Pares de descriptores con |Spearman| >= UMBRAL_CORR (sin incluir pIC50)
filas = []
for i, v1 in enumerate(features):
    for v2 in features[i + 1:]:
        s = corr_s.loc[v1, v2]
        if abs(s) >= UMBRAL_CORR:
            p = corr_p.loc[v1, v2]
            filas.append({
                "variable_1": v1,
                "variable_2": v2,
                "spearman": s,
                "pearson": p,
                "|spearman| - |pearson|": abs(s) - abs(p),
            })

pares_df = (
    pd.DataFrame(filas)
    .sort_values("spearman", key=abs, ascending=False)
    .reset_index(drop=True)
)
print(f"Pares con |Spearman| >= {UMBRAL_CORR}: {len(pares_df)}")
display(pares_df)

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
      <th>variable_1</th>
      <th>variable_2</th>
      <th>spearman</th>
      <th>pearson</th>
      <th>|spearman| - |pearson|</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>HeavyAtomMolWt</td>
      <td>MW</td>
      <td>1.000</td>
      <td>1.000</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>1</th>
      <td>ExactMW</td>
      <td>HeavyAtomMolWt</td>
      <td>1.000</td>
      <td>1.000</td>
      <td>-0.000</td>
    </tr>
    <tr>
      <th>2</th>
      <td>ExactMW</td>
      <td>MW</td>
      <td>1.000</td>
      <td>1.000</td>
      <td>-0.000</td>
    </tr>
    <tr>
      <th>3</th>
      <td>HeavyAtoms</td>
      <td>LabuteASA</td>
      <td>0.991</td>
      <td>0.993</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>4</th>
      <td>PEOE_VSA4</td>
      <td>TPSA</td>
      <td>0.987</td>
      <td>0.689</td>
      <td>0.297</td>
    </tr>
    <tr>
      <th>5</th>
      <td>ValenceElectrons</td>
      <td>HeavyAtoms</td>
      <td>0.986</td>
      <td>0.990</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>6</th>
      <td>MR</td>
      <td>LabuteASA</td>
      <td>0.982</td>
      <td>0.987</td>
      <td>-0.005</td>
    </tr>
    <tr>
      <th>7</th>
      <td>ValenceElectrons</td>
      <td>LabuteASA</td>
      <td>0.981</td>
      <td>0.988</td>
      <td>-0.007</td>
    </tr>
    <tr>
      <th>8</th>
      <td>ExactMW</td>
      <td>LabuteASA</td>
      <td>0.980</td>
      <td>0.985</td>
      <td>-0.005</td>
    </tr>
    <tr>
      <th>9</th>
      <td>SlogP_VSA8</td>
      <td>LogP</td>
      <td>0.979</td>
      <td>0.698</td>
      <td>0.282</td>
    </tr>
    <tr>
      <th>10</th>
      <td>MW</td>
      <td>LabuteASA</td>
      <td>0.978</td>
      <td>0.984</td>
      <td>-0.005</td>
    </tr>
    <tr>
      <th>11</th>
      <td>HeavyAtomMolWt</td>
      <td>LabuteASA</td>
      <td>0.977</td>
      <td>0.983</td>
      <td>-0.006</td>
    </tr>
    <tr>
      <th>12</th>
      <td>ValenceElectrons</td>
      <td>MW</td>
      <td>0.972</td>
      <td>0.976</td>
      <td>-0.004</td>
    </tr>
    <tr>
      <th>13</th>
      <td>MR</td>
      <td>HeavyAtoms</td>
      <td>0.972</td>
      <td>0.975</td>
      <td>-0.004</td>
    </tr>
    <tr>
      <th>14</th>
      <td>ValenceElectrons</td>
      <td>ExactMW</td>
      <td>0.971</td>
      <td>0.978</td>
      <td>-0.006</td>
    </tr>
    <tr>
      <th>15</th>
      <td>ValenceElectrons</td>
      <td>HeavyAtomMolWt</td>
      <td>0.969</td>
      <td>0.976</td>
      <td>-0.008</td>
    </tr>
    <tr>
      <th>16</th>
      <td>ExactMW</td>
      <td>HeavyAtoms</td>
      <td>0.968</td>
      <td>0.974</td>
      <td>-0.007</td>
    </tr>
    <tr>
      <th>17</th>
      <td>MW</td>
      <td>HeavyAtoms</td>
      <td>0.967</td>
      <td>0.972</td>
      <td>-0.005</td>
    </tr>
    <tr>
      <th>18</th>
      <td>HeavyAtomMolWt</td>
      <td>HeavyAtoms</td>
      <td>0.966</td>
      <td>0.973</td>
      <td>-0.008</td>
    </tr>
    <tr>
      <th>19</th>
      <td>AtomC</td>
      <td>MR</td>
      <td>0.959</td>
      <td>0.963</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>20</th>
      <td>ValenceElectrons</td>
      <td>MR</td>
      <td>0.949</td>
      <td>0.962</td>
      <td>-0.013</td>
    </tr>
    <tr>
      <th>21</th>
      <td>ExactMW</td>
      <td>MR</td>
      <td>0.937</td>
      <td>0.953</td>
      <td>-0.016</td>
    </tr>
    <tr>
      <th>22</th>
      <td>HBD</td>
      <td>NHOHCount</td>
      <td>0.937</td>
      <td>0.933</td>
      <td>0.004</td>
    </tr>
    <tr>
      <th>23</th>
      <td>MR</td>
      <td>MW</td>
      <td>0.937</td>
      <td>0.951</td>
      <td>-0.014</td>
    </tr>
    <tr>
      <th>24</th>
      <td>AtomC</td>
      <td>HeavyAtoms</td>
      <td>0.934</td>
      <td>0.936</td>
      <td>-0.002</td>
    </tr>
    <tr>
      <th>25</th>
      <td>HeavyAtomMolWt</td>
      <td>MR</td>
      <td>0.931</td>
      <td>0.949</td>
      <td>-0.018</td>
    </tr>
    <tr>
      <th>26</th>
      <td>AtomC</td>
      <td>LabuteASA</td>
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
# Relaciones entre descriptores casi duplicados en train (base de las reglas de DataCleaner)
print("Cociente MW / HeavyAtomMolWt en train:")
display((X["MW"] / X["HeavyAtomMolWt"]).describe()[["min", "50%", "max"]].to_frame("MW / HeavyAtomMolWt").T)

filas = []
for a, b in DataCleaner.PARES_LINEALES:
    d = (X[a] - X[b]).dropna()
    filas.append({
        "par": f"{a} - {b}",
        "min": d.min(),
        "p01": d.quantile(0.01),
        "mediana": d.median(),
        "p99": d.quantile(0.99),
        "max": d.max(),
        "nulos_b_cubiertos": int((X[b].isna() & X[a].notna()).sum()),
    })
display(pd.DataFrame(filas))

# Dispersión de los dos pares casi idénticos en train, con la recta y = x
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (a, b) in zip(axes, DataCleaner.PARES_LINEALES[:2]):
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

    Cociente MW / HeavyAtomMolWt en train:
    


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
      <th>MW / HeavyAtomMolWt</th>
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
      <th>min</th>
      <th>p01</th>
      <th>mediana</th>
      <th>p99</th>
      <th>max</th>
      <th>nulos_b_cubiertos</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>SlogP_VSA8 - LogP</td>
      <td>-14.959</td>
      <td>-0.089</td>
      <td>0.172</td>
      <td>0.439</td>
      <td>0.523</td>
      <td>19</td>
    </tr>
    <tr>
      <th>1</th>
      <td>PEOE_VSA4 - TPSA</td>
      <td>-501.846</td>
      <td>-5.567</td>
      <td>-0.098</td>
      <td>4.278</td>
      <td>6.358</td>
      <td>15</td>
    </tr>
    <tr>
      <th>2</th>
      <td>ExactMW - MW</td>
      <td>-1.825</td>
      <td>-1.312</td>
      <td>-0.322</td>
      <td>-0.142</td>
      <td>-0.024</td>
      <td>28</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](1_Pre_procesamiento_files/1_Pre_procesamiento_15_3.png)
    


## 1.4 Limpieza de descriptores

`DataCleaner` aplica cuatro reglas (detalle en `preprocessing.py`):

1. Completa los valores que faltan en las sumas exactas (`HeavyAtoms = AtomC + HeteroAtoms`, `NOCount = AtomN + AtomO` y `Rings = AromaticRings + AliphaticRings`).
2. Recupera `MW` a partir de `HeavyAtomMolWt * 100`.
3. Marca como nulos los valores incoherentes con su descriptor de referencia (`|SlogP_VSA8 - LogP| > 1.0`, `|PEOE_VSA4 - TPSA| > 10.0`) o con la regla `RotatableBonds >= HeavyAtoms`.
4. Completa los nulos restantes de `LogP`, `TPSA` y `MW` con una recta ajustada solo con entrenamiento a partir de `SlogP_VSA8`, `PEOE_VSA4` y `ExactMW`, respectivamente.

Después elimina los tres descriptores duplicados (`HeavyAtomMolWt`, `SlogP_VSA8` y `PEOE_VSA4`), pasando de 32 a 29 variables.
Aquí se ajusta con todo `train` solo para explorar el resultado; en los modelos se ajusta dentro de cada partición.


```python
X_limpio = DataCleaner().fit_transform(X)
cols_limpias = list(X_limpio.columns)

nulos_29_antes = X[cols_limpias].isna().sum().sum()
nulos_29_despues = X_limpio.isna().sum().sum()
print(f"Columnas: {X.shape[1]} -> {X_limpio.shape[1]}")
print(f"Nulos totales (32 -> 29 cols): {X.isna().sum().sum()} -> {nulos_29_despues}")
print(f"Nulos en las 29 columnas conservadas: {nulos_29_antes} -> {nulos_29_despues}")
print(
    f"Filas sin nulos (en las 29 cols): "
    f"{(X[cols_limpias].isna().sum(axis=1) == 0).sum()} -> "
    f"{(X_limpio.isna().sum(axis=1) == 0).sum()} de {len(X)}"
)

# Nulos por descriptor antes y después de limpiar
nulos_limpieza = pd.DataFrame({
    "nulos_antes": X[cols_limpias].isna().sum(),
    "nulos_despues": X_limpio.isna().sum(),
})
display(nulos_limpieza[(nulos_limpieza > 0).any(axis=1)])
```

    Columnas: 32 -> 29
    Nulos totales (32 -> 29 cols): 620 -> 332
    Nulos en las 29 columnas conservadas: 568 -> 332
    Filas sin nulos (en las 29 cols): 76 -> 157 de 390
    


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
cambios = []
for col in cols_limpias:
    antes = X[col]
    despues = X_limpio[col]
    mascara = antes.notna() & ~np.isclose(antes, despues)
    for i in X.index[mascara]:
        cambios.append({
            "molecule_id": train_df.loc[i, "molecule_id"],
            "variable": col,
            "antes": antes.loc[i],
            "despues": despues.loc[i],
        })

cambios_df = pd.DataFrame(cambios)
print(f"Valores modificados: {len(cambios_df)}")
display(cambios_df)

# Efecto global de DataCleaner sobre la correlación de Pearson con pIC50
# (incluye tanto los valores corregidos/invalidados como los nulos rellenados)
vars_mod = cambios_df["variable"].unique()
display(pd.DataFrame({
    "antes": X[vars_mod].corrwith(y),
    "despues": X_limpio[vars_mod].corrwith(y),
}).rename_axis("variable"))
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
      <td>MOL_000266</td>
      <td>TPSA</td>
      <td>580.320</td>
      <td>78.689</td>
    </tr>
    <tr>
      <th>1</th>
      <td>MOL_000002</td>
      <td>LogP</td>
      <td>16.398</td>
      <td>1.390</td>
    </tr>
    <tr>
      <th>2</th>
      <td>MOL_000281</td>
      <td>LogP</td>
      <td>19.592</td>
      <td>4.555</td>
    </tr>
    <tr>
      <th>3</th>
      <td>MOL_000087</td>
      <td>RotatableBonds</td>
      <td>43.000</td>
      <td>NaN</td>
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
      <th>TPSA</th>
      <td>0.061</td>
      <td>0.142</td>
    </tr>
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

- Criterio univariante: regla de Tukey con `K_TUKEY` · IQR (extremos severos, aplicada solo en descriptores con IQR > 0 para no marcar los conteos con Q1 = Q3 = 0, como `AtomF`, `AtomS` y `AtomCl`), que es más resistente a los extremos que la media y la desviación estándar. El |z-score| > `Z_MAX` se muestra como contraste porque ambos estadísticos sí se distorsionan con ellos.
- Criterio multivariante: `IsolationForest` (`contamination="auto"`) sobre los descriptores preprocesados con `crear_pipeline()` ajustado en `train` solo con fines exploratorios, sin `pIC50`.
- Una molécula es candidata a extremo si Tukey la marca en al menos un descriptor y también lo hace `IsolationForest`.
- Las candidatas se identifican aquí; si se excluyen o no del entrenamiento se decidirá en la sección 2 con los modelos definitivos.


```python
cuadricula(X_limpio, boxplot, "Diagramas de caja de los descriptores tras la limpieza (train)")
```


    
![png](1_Pre_procesamiento_files/1_Pre_procesamiento_21_0.png)
    



```python
K_TUKEY = 3  # umbral de Tukey para extremos severos (Q1 - 3*IQR, Q3 + 3*IQR)
Z_MAX = 3    # umbral de |z-score| usado como contraste

q1 = X_limpio.quantile(0.25)
q3 = X_limpio.quantile(0.75)
iqr = q3 - q1

tukey = ((X_limpio < q1 - K_TUKEY * iqr) | (X_limpio > q3 + K_TUKEY * iqr)) & (iqr > 0)
z = (X_limpio - X_limpio.mean()).abs() > Z_MAX * X_limpio.std()

# Descriptores con algún extremo
por_variable = pd.DataFrame({
    "n_tukey": tukey.sum(),
    "n_z": z.sum(),
    "iqr": iqr,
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
etiqueta_iso = iso.fit_predict(X_prep)          # -1 = marcada como atípica
puntuacion_iso = iso.decision_function(X_prep)  # más negativa = más aislada

moleculas = pd.DataFrame({
    "molecule_id": train_df["molecule_id"],
    "n_variables_tukey": tukey.sum(axis=1),
    "puntuacion_iso": puntuacion_iso,
    "marcada_iso": etiqueta_iso == -1,
    "pIC50": y,
})

print(f"Moléculas con algún extremo según Tukey: {(moleculas['n_variables_tukey'] > 0).sum()}")
print(f"Moléculas marcadas por IsolationForest: {moleculas['marcada_iso'].sum()}")

candidatas = moleculas[(moleculas["n_variables_tukey"] > 0) & moleculas["marcada_iso"]].copy()
candidatas["variables_tukey"] = [
    ", ".join(tukey.columns[tukey.loc[idx]]) for idx in candidatas.index
]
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
      <th>puntuacion_iso</th>
      <th>marcada_iso</th>
      <th>pIC50</th>
      <th>variables_tukey</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>182</th>
      <td>MOL_000035</td>
      <td>9</td>
      <td>-0.241</td>
      <td>True</td>
      <td>7.056</td>
      <td>Rings, AtomC, ValenceElectrons, ExactMW, MR, B...</td>
    </tr>
  </tbody>
</table>
</div>


## 1.6 Imputación, escalado y PCA

Imputación y escalado: cada experimento cambia un solo argumento de `crear_pipeline` respecto a la referencia, que es la configuración del pipeline final (primera fila de cada tabla). El argumento `escalador` solo sustituye el escalado final antes del modelo; la imputación sigue calculando distancias en espacio estandarizado (`ImputadorEscalado`).
Se usa validación cruzada 5x5 repetida (`CV` y `evaluar_modelo` de `evaluation.py`) evaluando un modelo lineal y uno basado en distancias, con hiperparámetros fijos, para ver si cada decisión depende del tipo de modelo. La optimización de hiperparámetros se hace en la sección 2.
La limpieza, la imputación y el escalado se ajustan dentro de cada partición de entrenamiento.

PCA: aquí solo se estudia la varianza explicada sobre `X_prep` (calculado en la sección 1.5 sobre `train` con fines exploratorios). Su efecto en el rendimiento se evalúa en la sección 2 mediante el argumento `pca` de `crear_pipeline`.


```python
MODELOS = {
    "Ridge (alpha=10)": Ridge(alpha=10.0),
    "KNN (k=7, pesos por distancia)": KNeighborsRegressor(n_neighbors=7, weights="distance"),
}


def comparar(variantes):
    """Evalúa cada variante con cada modelo; la primera variante es la referencia."""
    filas = []
    for nombre_modelo, modelo in MODELOS.items():
        mse_ref = None
        for nombre, kwargs in variantes.items():
            pipe = crear_pipeline(modelo=modelo, **kwargs)
            res = evaluar_modelo(nombre_modelo, pipe, X, y, cv=CV)
            if mse_ref is None:
                mse_ref = res["mse_val"]
            filas.append({
                "modelo": nombre_modelo,
                "configuración": nombre,
                "mse_val": res["mse_val"],
                "mse_val_std": res["mse_val_std"],
                "r2_val": res["r2_val"],
                "delta_mse_vs_ref": res["mse_val"] - mse_ref,
            })
    return pd.DataFrame(filas)


# Imputación de los nulos que quedan tras la limpieza
display(comparar({
    "KNNImputer k=5, distance (referencia)": {},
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
      <th>mse_val</th>
      <th>mse_val_std</th>
      <th>r2_val</th>
      <th>delta_mse_vs_ref</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Ridge (alpha=10)</td>
      <td>KNNImputer k=5, distance (referencia)</td>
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
      <td>KNNImputer k=5, distance (referencia)</td>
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
      <th>mse_val</th>
      <th>mse_val_std</th>
      <th>r2_val</th>
      <th>delta_mse_vs_ref</th>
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
      <td>1.092</td>
      <td>0.099</td>
      <td>0.119</td>
      <td>0.007</td>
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
      <td>0.935</td>
      <td>0.141</td>
      <td>0.246</td>
      <td>0.042</td>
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

`crear_pipeline()` sin argumentos define el preprocesamiento definitivo: `DataCleaner`, `ImputadorEscalado` (que estandariza, imputa con `KNNImputer(n_neighbors=5, weights="distance")` y devuelve los datos a la escala original) y `StandardScaler` (`escalado_modelo`).
Aquí se ajusta sobre todo `train` únicamente para verificar que la salida no tenga nulos ni valores no finitos y quede correctamente escalada; en el entrenamiento y validación de los modelos se ajusta dentro de cada partición.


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
                    ('imputacion', ImputadorEscalado()),
                    ('escalado_modelo', StandardScaler())])
    Forma de los datos preprocesados: (390, 29)
    Nulos: 0, valores no finitos: 0
    Media por columna (min, max): -0.000, 0.000
    Desviación por columna (min, max): 1.000, 1.000
    
