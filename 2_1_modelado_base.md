# Modelado base y validación cruzada (Sección 2.1)

Definición de la estrategia de validación cruzada común (`RepeatedKFold` 5×5 desde `evaluation.py`), evaluación de los modelos de referencia (`DummyRegressor` y `LinearRegression` base) y análisis inicial de residuos.


```python
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from preprocessing import crear_pipeline
from evaluation import (
    CV,
    evaluar_modelo,
    graficar_residuos,
    guardar_resultados,
    tabla_iteraciones,
)

train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

features = [c for c in train_df.columns if c not in ["molecule_id", "pIC50"]]
X = train_df[features].copy()
y = train_df["pIC50"].copy()

primer_train, primer_val = next(CV.split(X, y))
tabla_particiones = pd.DataFrame([{
    "estrategia": "RepeatedKFold (5 folds × 5 repeticiones)",
    "evaluaciones_totales": CV.get_n_splits(),
    "n_train_por_fold": len(primer_train),
    "%_train": round(len(primer_train) / len(X) * 100, 1),
    "n_val_por_fold": len(primer_val),
    "%_val": round(len(primer_val) / len(X) * 100, 1),
    "n_test_sin_etiqueta": len(test_df),
}])
display(tabla_particiones)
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
      <th>estrategia</th>
      <th>evaluaciones_totales</th>
      <th>n_train_por_fold</th>
      <th>%_train</th>
      <th>n_val_por_fold</th>
      <th>%_val</th>
      <th>n_test_sin_etiqueta</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>RepeatedKFold (5 folds × 5 repeticiones)</td>
      <td>25</td>
      <td>312</td>
      <td>80.0</td>
      <td>78</td>
      <td>20.0</td>
      <td>98</td>
    </tr>
  </tbody>
</table>
</div>


## Modelos de referencia

Evaluamos la media (`DummyRegressor`) y una regresión lineal sin regularización sobre las 29 variables tras `DataCleaner`. Los resultados se guardan en `resultados/2_1_base.csv` como referencia para el resto de notebooks.


```python
resultados_base = [
    evaluar_modelo("DummyRegressor (media)", crear_pipeline(modelo=DummyRegressor()), X, y),
    evaluar_modelo("Referencia: LinearRegression (base)", crear_pipeline(modelo=LinearRegression()), X, y),
]

guardar_resultados(resultados_base, "2_1_base.csv")
display(tabla_iteraciones(resultados_base))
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
      <td>0.00000</td>
      <td>-0.021155</td>
      <td>-1.417303</td>
    </tr>
    <tr>
      <th>1</th>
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
      <td>0.28571</td>
      <td>-1.106107</td>
      <td>0.000000</td>
    </tr>
  </tbody>
</table>
</div>


## Residuos de la referencia (`LinearRegression` base)

Gráficos de predicciones frente a valores reales y de residuos con `KFold(5)` (`graficar_residuos` en `evaluation.py`).


```python
pipe_ref = crear_pipeline(modelo=LinearRegression())
graficar_residuos(pipe_ref, "LinearRegression (base)", X, y)
```


    
![png](2_1_modelado_base_files/2_1_modelado_base_5_0.png)
    

