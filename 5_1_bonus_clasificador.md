# Bonus 1: Clasificación binaria con EBM

Transformamos `pIC50` en un problema binario usando solo `train.csv` (390 moléculas) y comparamos los subconjuntos `original` (29 variables, sin duplicadas exactas) frente a `vif10` (15 variables, sin multicolinealidad severa) tanto en `LogisticRegression` como en `EBM`.


```python
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from interpret.glassbox import ExplainableBoostingClassifier

from preprocessing import crear_pipeline
from evaluation import RANDOM_STATE

sns.set_theme(style="whitegrid")

train_df = pd.read_csv("train.csv")
features = [c for c in train_df.columns if c not in ["molecule_id", "pIC50"]]
X = train_df[features].copy()
y_cont = train_df["pIC50"].copy()

with open("resultados/subconjuntos_variables.json", encoding="utf-8") as f:
    subconjuntos = json.load(f)

SUBCONJUNTOS = ["original", "vif10"]
cols_29 = subconjuntos["original"]

def construir_pipeline_subconjunto(nombre, modelo=None, estandarizar=False):
    cols = subconjuntos[nombre]
    prep = (
        crear_pipeline(eliminar_duplicadas=True)
        if estandarizar
        else crear_pipeline(escalador=None, eliminar_duplicadas=True)
    )
    idx = [cols_29.index(c) for c in cols]
    pasos = [
        ("prep", prep),
        ("seleccion", ColumnTransformer([("keep", "passthrough", idx)])),
    ]
    if modelo is not None:
        pasos.append(("modelo", modelo))
    return Pipeline(pasos)

print(
    f"Filas: {len(y_cont)} | Descriptores totales: {X.shape[1]} | "
    + " | ".join(f"{s}: {len(subconjuntos[s])}" for s in SUBCONJUNTOS)
)
```

    Filas: 390 | Descriptores totales: 32 | original: 29 | vif10: 15
    

## 1. Criterio de binarización y equilibrio de clases

Comparamos umbrales habituales en química médica ($\text{pIC}_{50} = -\log_{10}(\text{IC}_{50}\ [\text{M}])$) y la mediana muestral (solo como referencia descriptiva, por no tener un significado químico fijo).


```python
desc_y = y_cont.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])
display(desc_y.to_frame(name="pIC50").round(4))

mediana_y = float(y_cont.median())
umbrales = [
    ("5.0 (10 µM)", 5.0),
    ("5.5 (~3.2 µM)", 5.5),
    ("6.0 (1 µM)", 6.0),
    (f"Mediana ({mediana_y:.2f})", mediana_y),
    ("6.5 (~0.32 µM)", 6.5),
    ("7.0 (0.1 µM)", 7.0),
]

filas_umb = []
for etiqueta, t in umbrales:
    yb = (y_cont >= t).astype(int)
    n1 = int(yb.sum())
    n0 = int(len(yb) - n1)
    p1 = n1 / len(yb)
    ratio = max(n1, n0) / min(n1, n0) if min(n1, n0) > 0 else np.inf
    en_front = int(((y_cont >= t - 0.3) & (y_cont <= t + 0.3)).sum())
    filas_umb.append({
        "umbral": etiqueta,
        "n_activa (1)": n1,
        "n_no_activa (0)": n0,
        "%_activa": round(100 * p1, 1),
        "%_no_activa": round(100 * (1 - p1), 1),
        "ratio_may_min": round(ratio, 2),
        "acc_trivial": round(max(p1, 1 - p1), 4),
        "frontera_±0.3": en_front,
        "%_frontera": round(100 * en_front / len(yb), 1),
    })

umb_df = pd.DataFrame(filas_umb)
display(umb_df)

fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.1))
sns.histplot(y_cont, bins=25, kde=True, color="#2b5c8f", alpha=0.6, ax=axes[0])
axes[0].axvline(6.0, color="#e07a5f", ls="--", lw=2, label="Umbral 6.0")
axes[0].axvline(mediana_y, color="#d8ec00", ls=":", lw=2, label=f"Mediana ({mediana_y:.2f})")
axes[0].axvspan(5.7, 6.3, color="#e07a5f", alpha=0.12, label="Frontera ±0.3")
axes[0].set_xlabel("pIC50")
axes[0].set_ylabel("Moléculas")
axes[0].set_title("Distribución de pIC50 y corte elegido")
axes[0].legend(fontsize=8.5)

x_pos = np.arange(len(umb_df))
axes[1].bar(x_pos, umb_df["%_activa"], color="#2a9d8f", label="Activa (1)")
axes[1].bar(x_pos, umb_df["%_no_activa"], bottom=umb_df["%_activa"], color="#e07a5f", label="No activa (0)")
axes[1].axhline(50, color="white", ls="--", lw=1)
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(umb_df["umbral"], rotation=25, ha="right", fontsize=8)
axes[1].set_ylabel("Porcentaje (%)")
axes[1].set_title("Equilibrio de clases por umbral")
axes[1].legend(fontsize=8.5)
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
      <th>pIC50</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>390.0000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>6.3949</td>
    </tr>
    <tr>
      <th>std</th>
      <td>1.1236</td>
    </tr>
    <tr>
      <th>min</th>
      <td>4.0177</td>
    </tr>
    <tr>
      <th>10%</th>
      <td>5.0000</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>5.5686</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>6.3384</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>7.1358</td>
    </tr>
    <tr>
      <th>90%</th>
      <td>8.0000</td>
    </tr>
    <tr>
      <th>max</th>
      <td>9.5229</td>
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
      <th>umbral</th>
      <th>n_activa (1)</th>
      <th>n_no_activa (0)</th>
      <th>%_activa</th>
      <th>%_no_activa</th>
      <th>ratio_may_min</th>
      <th>acc_trivial</th>
      <th>frontera_±0.3</th>
      <th>%_frontera</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>5.0 (10 µM)</td>
      <td>352</td>
      <td>38</td>
      <td>90.3</td>
      <td>9.7</td>
      <td>9.26</td>
      <td>0.9026</td>
      <td>45</td>
      <td>11.5</td>
    </tr>
    <tr>
      <th>1</th>
      <td>5.5 (~3.2 µM)</td>
      <td>301</td>
      <td>89</td>
      <td>77.2</td>
      <td>22.8</td>
      <td>3.38</td>
      <td>0.7718</td>
      <td>53</td>
      <td>13.6</td>
    </tr>
    <tr>
      <th>2</th>
      <td>6.0 (1 µM)</td>
      <td>245</td>
      <td>145</td>
      <td>62.8</td>
      <td>37.2</td>
      <td>1.69</td>
      <td>0.6282</td>
      <td>79</td>
      <td>20.3</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Mediana (6.34)</td>
      <td>195</td>
      <td>195</td>
      <td>50.0</td>
      <td>50.0</td>
      <td>1.00</td>
      <td>0.5000</td>
      <td>83</td>
      <td>21.3</td>
    </tr>
    <tr>
      <th>4</th>
      <td>6.5 (~0.32 µM)</td>
      <td>170</td>
      <td>220</td>
      <td>43.6</td>
      <td>56.4</td>
      <td>1.29</td>
      <td>0.5641</td>
      <td>79</td>
      <td>20.3</td>
    </tr>
    <tr>
      <th>5</th>
      <td>7.0 (0.1 µM)</td>
      <td>115</td>
      <td>275</td>
      <td>29.5</td>
      <td>70.5</td>
      <td>2.39</td>
      <td>0.7051</td>
      <td>64</td>
      <td>16.4</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](5_1_bonus_clasificador_files/5_1_bonus_clasificador_3_2.png)
    


Elegimos **`pIC50 >= 6.0`** (IC50 <= 1 µM): es un criterio estándar de cribado, deja un **desequilibrio leve** (`62.8%` activas / `37.2%` no activas; ratio `1.69:1`) con tamaño suficiente en cada *fold* (`49/29`), y evita el desequilibrio severo de `5.0` (`9.26:1`) o `7.0` (`2.39:1`) y la dependencia muestral de la mediana.

Aun así, binarizar **no es óptimo para el objetivo original**: trata igual `5.95` que `4.02` y `6.05` que `9.52`, y sitúa el corte junto al núcleo denso de la distribución (`79` moléculas, `20.3%`, caen a `±0.3` de `6.0`), donde el ruido experimental puede invertir la etiqueta. Solo sirve para priorización binaria (cribado), no para ordenar potencia.

## 2. Validación estratificada y métricas

Usamos `RepeatedStratifiedKFold(5×5)` para mantener fija la proporción de clases en las 25 particiones y reducir la varianza. Evaluamos métricas de ordenamiento (`ROC-AUC`, `PR-AUC`) y de decisión con corte `0.5` (`accuracy`, `balanced_accuracy`, `precision`, `recall`, `especificidad` y `F1`).

Elegimos **`ROC-AUC`** como métrica principal (evalúa el ranking sin depender del corte) y **`balanced_accuracy`** como resumen equilibrado, leyendo siempre `recall` y `especificidad` juntas. La `accuracy` sola engaña: predecir siempre la clase mayoritaria logra `0.63` (y un `F1` alto de `0.77`) sin distinguir ninguna molécula inactiva (`especificidad = 0`, `ROC-AUC = 0.50`). Por su parte, la línea base de `PR-AUC` depende de la prevalencia de la clase positiva (`0.63`).


```python
UMBRAL_PIC50 = 6.0
y_bin = (y_cont >= UMBRAL_PIC50).astype(int)
en_frontera = ((y_cont >= UMBRAL_PIC50 - 0.3) & (y_cont <= UMBRAL_PIC50 + 0.3)).sum()
print(
    f"Umbral: pIC50 >= {UMBRAL_PIC50:.1f} | Clase 1: {int(y_bin.sum())} ({100*y_bin.mean():.2f}%) | "
    f"Clase 0: {int((1-y_bin).sum())} ({100*(1-y_bin).mean():.2f}%) | "
    f"Frontera ±0.3: {int(en_frontera)} ({100*en_frontera/len(y_cont):.1f}%)"
)

CV_STRAT = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE)
part_df = pd.DataFrame([
    {
        "n_train": len(tr), "train_c1": int(y_bin.iloc[tr].sum()), "train_c0": int(len(tr) - y_bin.iloc[tr].sum()),
        "n_val": len(va), "val_c1": int(y_bin.iloc[va].sum()), "val_c0": int(len(va) - y_bin.iloc[va].sum()),
        "val_p1_%": 100.0 * y_bin.iloc[va].mean(),
    }
    for tr, va in CV_STRAT.split(X, y_bin)
])
print("\nResumen de las 25 particiones (RepeatedStratifiedKFold 5x5):")
display(part_df.agg(["min", "mean", "max"]).T.round(2))

cv_no_strat = RepeatedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE)
p_ns = np.array([100.0 * y_bin.iloc[va].mean() for _, va in cv_no_strat.split(X, y_cont)])
print(
    f"Sin estratificar -> [{p_ns.min():.2f}%, {p_ns.max():.2f}%] (std={p_ns.std():.2f}%) | "
    f"Estratificado -> [{part_df['val_p1_%'].min():.2f}%, {part_df['val_p1_%'].max():.2f}%] (std=0.00%)"
)

SCORING_CLF = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "specificity": make_scorer(recall_score, pos_label=0, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "f1_macro": "f1_macro",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}

def evaluar_clasificador(nombre, pipe, X_df, y_s, cv=CV_STRAT):
    out = cross_validate(
        pipe, X_df, y_s, cv=cv, scoring=SCORING_CLF,
        return_train_score=True, n_jobs=-1
    )
    fila = {"modelo": nombre}
    for k in SCORING_CLF:
        fila[f"{k}_tr"] = float(out[f"train_{k}"].mean())
        fila[f"{k}_va"] = float(out[f"test_{k}"].mean())
        fila[f"{k}_va_std"] = float(out[f"test_{k}"].std())
    return fila

cols_val = [
    "modelo", "accuracy_va", "balanced_accuracy_va", "precision_va", "recall_va",
    "specificity_va", "f1_va", "f1_macro_va", "roc_auc_va", "pr_auc_va",
]
filas_triv = [
    evaluar_clasificador(
        "Dummy (mayoritaria)",
        construir_pipeline_subconjunto("original", DummyClassifier(strategy="most_frequent")),
        X, y_bin,
    ),
    evaluar_clasificador(
        "Dummy (estratificado)",
        construir_pipeline_subconjunto("original", DummyClassifier(strategy="stratified", random_state=RANDOM_STATE)),
        X, y_bin,
    ),
]
print("\nClasificadores triviales (validación, pIC50 >= 6.0):")
display(pd.DataFrame(filas_triv)[cols_val].round(4))
```

    Umbral: pIC50 >= 6.0 | Clase 1: 245 (62.82%) | Clase 0: 145 (37.18%) | Frontera ±0.3: 79 (20.3%)
    
    Resumen de las 25 particiones (RepeatedStratifiedKFold 5x5):
    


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
      <th>mean</th>
      <th>max</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>n_train</th>
      <td>312.00</td>
      <td>312.00</td>
      <td>312.00</td>
    </tr>
    <tr>
      <th>train_c1</th>
      <td>196.00</td>
      <td>196.00</td>
      <td>196.00</td>
    </tr>
    <tr>
      <th>train_c0</th>
      <td>116.00</td>
      <td>116.00</td>
      <td>116.00</td>
    </tr>
    <tr>
      <th>n_val</th>
      <td>78.00</td>
      <td>78.00</td>
      <td>78.00</td>
    </tr>
    <tr>
      <th>val_c1</th>
      <td>49.00</td>
      <td>49.00</td>
      <td>49.00</td>
    </tr>
    <tr>
      <th>val_c0</th>
      <td>29.00</td>
      <td>29.00</td>
      <td>29.00</td>
    </tr>
    <tr>
      <th>val_p1_%</th>
      <td>62.82</td>
      <td>62.82</td>
      <td>62.82</td>
    </tr>
  </tbody>
</table>
</div>


    Sin estratificar -> [51.28%, 71.79%] (std=6.00%) | Estratificado -> [62.82%, 62.82%] (std=0.00%)
    
    Clasificadores triviales (validación, pIC50 >= 6.0):
    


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
      <th>accuracy_va</th>
      <th>balanced_accuracy_va</th>
      <th>precision_va</th>
      <th>recall_va</th>
      <th>specificity_va</th>
      <th>f1_va</th>
      <th>f1_macro_va</th>
      <th>roc_auc_va</th>
      <th>pr_auc_va</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Dummy (mayoritaria)</td>
      <td>0.6282</td>
      <td>0.5000</td>
      <td>0.6282</td>
      <td>1.0000</td>
      <td>0.0000</td>
      <td>0.7717</td>
      <td>0.3858</td>
      <td>0.5000</td>
      <td>0.6282</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Dummy (estratificado)</td>
      <td>0.5451</td>
      <td>0.5026</td>
      <td>0.6300</td>
      <td>0.6686</td>
      <td>0.3366</td>
      <td>0.6487</td>
      <td>0.5018</td>
      <td>0.5026</td>
      <td>0.6308</td>
    </tr>
  </tbody>
</table>
</div>


## 3. Entrenamiento del `Pipeline` con EBM

Un **EBM** (`ExplainableBoostingClassifier`) es un modelo aditivo generalizado que suma funciones de forma no lineales por descriptor:

$$\text{logit}\bigl(P(y = 1 \mid \mathbf{x})\bigr) = \beta_0 + \sum_{j} f_j(x_j)$$

Fijamos `interactions=0` desde el inicio por parsimonia (hay pocos datos por *fold*) y para obtener una única curva legible por variable. Comparamos `EBM` (sin escalar) y `LogisticRegression` (escalado dentro del `Pipeline`) sobre `original` y `vif10` usando `GridSearchCV` en las mismas 25 particiones (`refit="roc_auc"`), junto con los dos modelos triviales. Al seleccionar y evaluar con la misma validación cruzada, los resultados tienen cierto optimismo similar para todos los modelos.


```python
ebm_base = ExplainableBoostingClassifier(
    interactions=0, learning_rate=0.02, max_bins=64, outer_bags=8,
    random_state=RANDOM_STATE, n_jobs=1,
)

gs = {}
for sub in SUBCONJUNTOS:
    gs[f"LogReg [{sub}]"] = GridSearchCV(
        construir_pipeline_subconjunto(
            sub, LogisticRegression(max_iter=2000, random_state=RANDOM_STATE), estandarizar=True
        ),
        {"modelo__alpha": [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]},
        scoring=SCORING_CLF, refit="roc_auc", cv=CV_STRAT,
        return_train_score=True, n_jobs=-1,
    ).fit(X, y_bin)

    gs[f"EBM [{sub}]"] = GridSearchCV(
        construir_pipeline_subconjunto(sub, clone(ebm_base), estandarizar=False),
        {"modelo__min_samples_leaf": [5, 15], "modelo__max_leaves": [2, 3]},
        scoring=SCORING_CLF, refit="roc_auc", cv=CV_STRAT,
        return_train_score=True, n_jobs=-1,
    ).fit(X, y_bin)

for nombre, g in gs.items():
    print(f"{nombre} | mejores parámetros: {g.best_params_}")

def tabla_grid(g):
    r = pd.DataFrame(g.cv_results_)
    pc = [c for c in r.columns if c.startswith("param_")]
    t = r[pc + ["mean_test_roc_auc", "std_test_roc_auc", "mean_train_roc_auc",
                "mean_test_balanced_accuracy"]].copy()
    t.columns = [c.replace("param_modelo__", "") for c in t.columns]
    t["gap_roc_auc"] = t["mean_train_roc_auc"] - t["mean_test_roc_auc"]
    return t.sort_values("mean_test_roc_auc", ascending=False).reset_index(drop=True)

for nombre, g in gs.items():
    print(f"\nRejilla — {nombre}:")
    display(tabla_grid(g).round(4))

def fila_desde_grid(nombre, g):
    i = g.best_index_
    f = {"modelo": nombre}
    for k in SCORING_CLF:
        f[f"{k}_tr"] = g.cv_results_[f"mean_train_{k}"][i]
        f[f"{k}_va"] = g.cv_results_[f"mean_test_{k}"][i]
        f[f"{k}_va_std"] = g.cv_results_[f"std_test_{k}"][i]
    return f

res_b1_df = pd.DataFrame(filas_triv + [fila_desde_grid(n, g) for n, g in gs.items()])
res_b1_df["gap_roc_auc"] = res_b1_df["roc_auc_tr"] - res_b1_df["roc_auc_va"]
print("\nResumen comparativo en validación (corte 0.5, pIC50 >= 6.0):")
display(res_b1_df[cols_val + ["gap_roc_auc"]].round(4))

def scores_por_fold(g, metrica):
    i = g.best_index_
    return np.array([g.cv_results_[f"split{k}_test_{metrica}"][i] for k in range(g.n_splits_)])

for label, a, b in [
    ("LogReg (vif10 − original)", "LogReg [vif10]", "LogReg [original]"),
    ("EBM (vif10 − original)", "EBM [vif10]", "EBM [original]"),
]:
    d = scores_por_fold(gs[a], "roc_auc") - scores_por_fold(gs[b], "roc_auc")
    print(f"{label}: media={d.mean():+.4f}, std={d.std():.4f}, gana vif10 en {100*(d > 0).mean():.1f}%")

fig, ax = plt.subplots(figsize=(9.2, 4.3))
datos = pd.DataFrame({
    "modelo": np.repeat(list(gs.keys()), CV_STRAT.get_n_splits()),
    "ROC-AUC": np.concatenate([scores_por_fold(g, "roc_auc") for g in gs.values()]),
})
sns.boxplot(data=datos, x="modelo", y="ROC-AUC", color="#a8dadc", showfliers=False, ax=ax)
sns.stripplot(data=datos, x="modelo", y="ROC-AUC", color="#2b5c8f", alpha=0.45, size=3.5, ax=ax)
ax.set_ylabel("ROC-AUC en validación")
ax.set_title("Distribución en las 25 particiones (original vs. vif10)")
plt.tight_layout()
plt.show()

res_b1_df.to_csv("resultados/bonus_1_ebm.csv", index=False)
```

    LogReg [original] | mejores parámetros: {'modelo__alpha': 0.3}
    EBM [original] | mejores parámetros: {'modelo__max_leaves': 2, 'modelo__min_samples_leaf': 5}
    LogReg [vif10] | mejores parámetros: {'modelo__alpha': 0.3}
    EBM [vif10] | mejores parámetros: {'modelo__max_leaves': 2, 'modelo__min_samples_leaf': 5}
    
    Rejilla — LogReg [original]:
    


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
      <th>alpha</th>
      <th>mean_test_roc_auc</th>
      <th>std_test_roc_auc</th>
      <th>mean_train_roc_auc</th>
      <th>mean_test_balanced_accuracy</th>
      <th>gap_roc_auc</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.3</td>
      <td>0.7582</td>
      <td>0.0579</td>
      <td>0.8308</td>
      <td>0.6844</td>
      <td>0.0726</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1.0</td>
      <td>0.7566</td>
      <td>0.0573</td>
      <td>0.8260</td>
      <td>0.6764</td>
      <td>0.0695</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.1</td>
      <td>0.7565</td>
      <td>0.0582</td>
      <td>0.8326</td>
      <td>0.6811</td>
      <td>0.0761</td>
    </tr>
    <tr>
      <th>3</th>
      <td>3.0</td>
      <td>0.7497</td>
      <td>0.0577</td>
      <td>0.8169</td>
      <td>0.6678</td>
      <td>0.0672</td>
    </tr>
    <tr>
      <th>4</th>
      <td>10.0</td>
      <td>0.7364</td>
      <td>0.0578</td>
      <td>0.7972</td>
      <td>0.6555</td>
      <td>0.0608</td>
    </tr>
    <tr>
      <th>5</th>
      <td>30.0</td>
      <td>0.7170</td>
      <td>0.0589</td>
      <td>0.7709</td>
      <td>0.6524</td>
      <td>0.0539</td>
    </tr>
    <tr>
      <th>6</th>
      <td>100.0</td>
      <td>0.6920</td>
      <td>0.0625</td>
      <td>0.7340</td>
      <td>0.6472</td>
      <td>0.0420</td>
    </tr>
  </tbody>
</table>
</div>


    
    Rejilla — EBM [original]:
    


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
      <th>max_leaves</th>
      <th>min_samples_leaf</th>
      <th>mean_test_roc_auc</th>
      <th>std_test_roc_auc</th>
      <th>mean_train_roc_auc</th>
      <th>mean_test_balanced_accuracy</th>
      <th>gap_roc_auc</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2</td>
      <td>5</td>
      <td>0.7069</td>
      <td>0.0644</td>
      <td>0.8715</td>
      <td>0.6476</td>
      <td>0.1647</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>15</td>
      <td>0.7052</td>
      <td>0.0664</td>
      <td>0.8810</td>
      <td>0.6420</td>
      <td>0.1758</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>5</td>
      <td>0.6923</td>
      <td>0.0699</td>
      <td>0.8971</td>
      <td>0.6379</td>
      <td>0.2048</td>
    </tr>
    <tr>
      <th>3</th>
      <td>3</td>
      <td>15</td>
      <td>0.6901</td>
      <td>0.0701</td>
      <td>0.9000</td>
      <td>0.6415</td>
      <td>0.2100</td>
    </tr>
  </tbody>
</table>
</div>


    
    Rejilla — LogReg [vif10]:
    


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
      <th>alpha</th>
      <th>mean_test_roc_auc</th>
      <th>std_test_roc_auc</th>
      <th>mean_train_roc_auc</th>
      <th>mean_test_balanced_accuracy</th>
      <th>gap_roc_auc</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.3</td>
      <td>0.7429</td>
      <td>0.0565</td>
      <td>0.7978</td>
      <td>0.6635</td>
      <td>0.0548</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1.0</td>
      <td>0.7429</td>
      <td>0.0561</td>
      <td>0.7977</td>
      <td>0.6606</td>
      <td>0.0549</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.1</td>
      <td>0.7427</td>
      <td>0.0562</td>
      <td>0.7977</td>
      <td>0.6641</td>
      <td>0.0550</td>
    </tr>
    <tr>
      <th>3</th>
      <td>3.0</td>
      <td>0.7420</td>
      <td>0.0568</td>
      <td>0.7958</td>
      <td>0.6560</td>
      <td>0.0538</td>
    </tr>
    <tr>
      <th>4</th>
      <td>10.0</td>
      <td>0.7361</td>
      <td>0.0567</td>
      <td>0.7868</td>
      <td>0.6567</td>
      <td>0.0507</td>
    </tr>
    <tr>
      <th>5</th>
      <td>30.0</td>
      <td>0.7222</td>
      <td>0.0563</td>
      <td>0.7669</td>
      <td>0.6551</td>
      <td>0.0447</td>
    </tr>
    <tr>
      <th>6</th>
      <td>100.0</td>
      <td>0.6992</td>
      <td>0.0600</td>
      <td>0.7374</td>
      <td>0.6442</td>
      <td>0.0382</td>
    </tr>
  </tbody>
</table>
</div>


    
    Rejilla — EBM [vif10]:
    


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
      <th>max_leaves</th>
      <th>min_samples_leaf</th>
      <th>mean_test_roc_auc</th>
      <th>std_test_roc_auc</th>
      <th>mean_train_roc_auc</th>
      <th>mean_test_balanced_accuracy</th>
      <th>gap_roc_auc</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2</td>
      <td>5</td>
      <td>0.7178</td>
      <td>0.0609</td>
      <td>0.8679</td>
      <td>0.6562</td>
      <td>0.1501</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>15</td>
      <td>0.7169</td>
      <td>0.0647</td>
      <td>0.8753</td>
      <td>0.6452</td>
      <td>0.1584</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>5</td>
      <td>0.6917</td>
      <td>0.0671</td>
      <td>0.8818</td>
      <td>0.6328</td>
      <td>0.1902</td>
    </tr>
    <tr>
      <th>3</th>
      <td>3</td>
      <td>15</td>
      <td>0.6901</td>
      <td>0.0655</td>
      <td>0.8859</td>
      <td>0.6258</td>
      <td>0.1958</td>
    </tr>
  </tbody>
</table>
</div>


    
    Resumen comparativo en validación (corte 0.5, pIC50 >= 6.0):
    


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
      <th>accuracy_va</th>
      <th>balanced_accuracy_va</th>
      <th>precision_va</th>
      <th>recall_va</th>
      <th>specificity_va</th>
      <th>f1_va</th>
      <th>f1_macro_va</th>
      <th>roc_auc_va</th>
      <th>pr_auc_va</th>
      <th>gap_roc_auc</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Dummy (mayoritaria)</td>
      <td>0.6282</td>
      <td>0.5000</td>
      <td>0.6282</td>
      <td>1.0000</td>
      <td>0.0000</td>
      <td>0.7717</td>
      <td>0.3858</td>
      <td>0.5000</td>
      <td>0.6282</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Dummy (estratificado)</td>
      <td>0.5451</td>
      <td>0.5026</td>
      <td>0.6300</td>
      <td>0.6686</td>
      <td>0.3366</td>
      <td>0.6487</td>
      <td>0.5018</td>
      <td>0.5026</td>
      <td>0.6308</td>
      <td>-0.0012</td>
    </tr>
    <tr>
      <th>2</th>
      <td>LogReg [original]</td>
      <td>0.7241</td>
      <td>0.6844</td>
      <td>0.7517</td>
      <td>0.8392</td>
      <td>0.5297</td>
      <td>0.7919</td>
      <td>0.6894</td>
      <td>0.7582</td>
      <td>0.8319</td>
      <td>0.0726</td>
    </tr>
    <tr>
      <th>3</th>
      <td>EBM [original]</td>
      <td>0.7128</td>
      <td>0.6476</td>
      <td>0.7162</td>
      <td>0.9020</td>
      <td>0.3931</td>
      <td>0.7976</td>
      <td>0.6488</td>
      <td>0.7069</td>
      <td>0.7830</td>
      <td>0.1647</td>
    </tr>
    <tr>
      <th>4</th>
      <td>LogReg [vif10]</td>
      <td>0.7056</td>
      <td>0.6635</td>
      <td>0.7367</td>
      <td>0.8278</td>
      <td>0.4993</td>
      <td>0.7786</td>
      <td>0.6678</td>
      <td>0.7429</td>
      <td>0.8228</td>
      <td>0.0548</td>
    </tr>
    <tr>
      <th>5</th>
      <td>EBM [vif10]</td>
      <td>0.7159</td>
      <td>0.6562</td>
      <td>0.7233</td>
      <td>0.8890</td>
      <td>0.4234</td>
      <td>0.7965</td>
      <td>0.6598</td>
      <td>0.7178</td>
      <td>0.7997</td>
      <td>0.1501</td>
    </tr>
  </tbody>
</table>
</div>


    LogReg (vif10 − original): media=-0.0153, std=0.0245, gana vif10 en 28.0%
    EBM (vif10 − original): media=+0.0110, std=0.0285, gana vif10 en 56.0%
    


    
![png](5_1_bonus_clasificador_files/5_1_bonus_clasificador_8_11.png)
    


Todos los modelos superan claramente el azar, aunque su capacidad discriminativa es moderada. La tabla muestra tres resultados claros:

* **Efecto opuesto del subconjunto:** `LogReg` rinde mejor con **`original`** (la regularización L2 maneja la colinealidad sin perder señal), mientras que `EBM` mejora con **`vif10`** (menos variables redundantes). En `EBM`, `max_leaves=3` empeora siempre y aumenta el sobreajuste.
* **Ventaja lineal clara:** `LogReg [original]` supera a `EBM [vif10]` en `ROC-AUC` (`0.76` frente a `0.72`), en `balanced_accuracy` y con la mitad de brecha entrenamiento–validación (`0.07` frente a `0.15`).
* **Sesgo del corte `0.5` y trampa del `F1`:** el `F1` algo mayor de `EBM` (`~0.80` frente a `0.79`) se debe solo a que clasifica casi todo como activo (`recall` cercano a `0.90`, `especificidad` muy baja). `LogReg` también prioriza sensibilidad sobre especificidad; si se quisiera evitar falsos positivos, bastaría subir el umbral de decisión.

En resumen, `EBM` no aporta ventaja predictiva frente a la referencia lineal, pero resulta útil para interpretar el efecto de cada variable en la siguiente sección.

## 4. Evaluación diagnóstica e interpretabilidad

Evaluamos los dos mejores modelos (`LogReg [original]` y `EBM [vif10]`) con un `StratifiedKFold(5)` único de carácter ilustrativo (las métricas oficiales siguen siendo las medias `5×5` de la sección 3) y revisamos cómo varía el error según la distancia al umbral `6.0`. Después, analizamos la importancia y las curvas de forma de `EBM [vif10]` ajustado a las 390 moléculas (análisis descriptivo, no evaluación) frente a los coeficientes estandarizados de `LogReg` sobre el mismo subconjunto `vif10`.


```python
sub_lr = max(SUBCONJUNTOS, key=lambda s: gs[f"LogReg [{s}]"].best_score_)
sub_ebm = max(SUBCONJUNTOS, key=lambda s: gs[f"EBM [{s}]"].best_score_)

nombre_lr, nombre_ebm = f"LogReg [{sub_lr}]", f"EBM [{sub_ebm}]"
cols_ebm = subconjuntos[sub_ebm]
nombre_lr, nombre_ebm = f"LogReg [{sub_lr}]", f"EBM [{sub_ebm}]"
cols_ebm = subconjuntos[sub_ebm]

pipe_lr = clone(gs[nombre_lr].best_estimator_)
pipe_ebm = clone(gs[nombre_ebm].best_estimator_)
print(f"Seleccionados para diagnóstico -> {nombre_lr} | {nombre_ebm}")

# 4.1 Predicciones fuera de muestra (corte 0.5, 5-fold estratificado ilustrativo)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
oof = {
    nombre: {
        "proba": cross_val_predict(pipe, X, y_bin, cv=skf, method="predict_proba", n_jobs=-1)[:, 1],
        "pred": cross_val_predict(pipe, X, y_bin, cv=skf, n_jobs=-1),
    }
    for nombre, pipe in [(nombre_lr, pipe_lr), (nombre_ebm, pipe_ebm)]
}

fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
for ax, (nombre, d) in zip(axes, oof.items()):
    cm = confusion_matrix(y_bin, d["pred"])
    cm_pct = 100.0 * cm / cm.sum(axis=1, keepdims=True)
    anot = np.array([[f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)])
    sns.heatmap(
        cm_pct, annot=anot, fmt="", cmap="Blues", vmin=0, vmax=100, cbar=False,
        linewidths=0.8, linecolor="white", ax=ax,
        xticklabels=["Pred: 0 (<6)", "Pred: 1 (≥6)"],
        yticklabels=["Real: 0 (<6)", "Real: 1 (≥6)"],
    )
    ax.set_title(f"{nombre} (corte 0.5)", fontsize=10)
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")
fig.suptitle("Matrices de confusión fuera de muestra (5-fold estratificado, N = 390; % por fila)", fontsize=11)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3))
for (nombre, d), col in zip(oof.items(), ["#2b5c8f", "#2a9d8f"]):
    fpr, tpr, _ = roc_curve(y_bin, d["proba"])
    axes[0].plot(fpr, tpr, color=col, lw=2, label=f"{nombre} (AUC = {roc_auc_score(y_bin, d['proba']):.3f})")
    p_, r_, _ = precision_recall_curve(y_bin, d["proba"])
    axes[1].plot(r_, p_, color=col, lw=2, label=f"{nombre} (AP = {average_precision_score(y_bin, d['proba']):.3f})")
axes[0].plot([0, 1], [0, 1], "--", color="#8d99ae", label="Azar (AUC = 0.500)")
axes[0].set_xlabel("1 − especificidad")
axes[0].set_ylabel("Sensibilidad (recall)")
axes[0].set_title("Curva ROC (5-fold ilustrativo)")
axes[0].legend(loc="lower right", fontsize=8.5)
axes[1].axhline(y_bin.mean(), ls="--", color="#8d99ae", label=f"Prevalencia ({y_bin.mean():.3f})")
axes[1].set_xlabel("Sensibilidad (recall)")
axes[1].set_ylabel("Precisión")
axes[1].set_title("Curva Precision–Recall (5-fold ilustrativo)")
axes[1].legend(loc="lower left", fontsize=8.5)
plt.tight_layout()
plt.show()

# 4.2 Error según distancia |pIC50 - 6.0| (corte 0.5)
dist = (y_cont - UMBRAL_PIC50).abs()
bandas = pd.cut(dist, [-0.001, 0.3, 1.0, np.inf], labels=["≤0.3 (frontera)", "0.3–1.0", ">1.0"])
tab_band = pd.DataFrame({"n_moleculas": bandas.value_counts().sort_index()})
for nombre, d in oof.items():
    err = pd.Series(d["pred"] != y_bin.to_numpy(), index=y_bin.index)
    tab_band[f"error_% {nombre}"] = (100 * err.groupby(bandas, observed=True).mean()).round(1)
print("Error fuera de muestra (corte 0.5) según distancia al umbral 6.0:")
display(tab_band)

# 4.3 Interpretabilidad global del EBM y contraste con LogReg sobre el mismo subconjunto
prep_final = construir_pipeline_subconjunto(sub_ebm, estandarizar=False)
X_ebm_df = pd.DataFrame(prep_final.fit_transform(X), columns=cols_ebm)
ebm_full = clone(pipe_ebm.named_steps["modelo"]).fit(X_ebm_df, y_bin)

imp = pd.Series(ebm_full.term_importances(), index=ebm_full.term_names_).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(7.8, 4.8))
imp.iloc[::-1].plot.barh(color="#2a9d8f", ax=ax)
ax.set_xlabel("Contribución absoluta media (log-odds)")
ax.set_ylabel("Descriptor")
ax.set_title(f"Importancia global de descriptores — {nombre_ebm}")
plt.tight_layout()
plt.show()

eg = ebm_full.explain_global(name="EBM")
fig, axes = plt.subplots(2, 2, figsize=(11.8, 6.8))
for ax, nombre in zip(axes.ravel(), imp.index[:4]):
    d = eg.data(ebm_full.term_names_.index(nombre))
    s = np.asarray(d["scores"], dtype=float)
    try:
        b = np.asarray(d["names"], dtype=float)
    except (TypeError, ValueError):
        b = None
    if b is not None and len(b) == len(s) + 1:
        ax.step(b, np.r_[s, s[-1]], where="post", color="#2b5c8f", lw=2, label="f(x)")
        lb, ub = np.asarray(d["lower_bounds"], float), np.asarray(d["upper_bounds"], float)
        ax.fill_between(b, np.r_[lb, lb[-1]], np.r_[ub, ub[-1]], step="post",
                        color="#2b5c8f", alpha=0.18, label="Incertidumbre")
        ax.plot(X_ebm_df[nombre], np.full(len(X_ebm_df), 0.02), "|",
                color="gray", alpha=0.35, transform=ax.get_xaxis_transform())
        ax.set_xlabel(f"{nombre} (valor original)")
        ax.legend(fontsize=8)
    else:
        ax.bar(np.arange(len(s)), s, color="#2b5c8f", alpha=0.85)
        ax.set_xticks(np.arange(len(s)))
        ax.set_xticklabels([str(v) for v in d["names"]], rotation=35, ha="right", fontsize=8)
        ax.set_xlabel(nombre)
    ax.axhline(0, color="#333333", ls="--", lw=0.9)
    ax.set_ylabel("Contribución (log-odds)")
    ax.set_title(f"{nombre} (imp = {imp[nombre]:.3f})", fontsize=10)
fig.suptitle(f"Curvas de forma — top 4 descriptores de {nombre_ebm}", fontsize=11.5)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

lr_comp = construir_pipeline_subconjunto(
    sub_ebm, clone(pipe_lr.named_steps["modelo"]), estandarizar=True
).fit(X, y_bin)
coef = pd.Series(lr_comp.named_steps["modelo"].coef_[0], index=cols_ebm)
comp = pd.DataFrame({"imp_EBM": imp.reindex(cols_ebm).round(4), "coef_LogReg_std": coef.round(3)})
comp["rango_EBM"] = comp["imp_EBM"].rank(ascending=False).astype(int)
comp["rango_LogReg"] = comp["coef_LogReg_std"].abs().rank(ascending=False).astype(int)
display(comp.sort_values("rango_EBM"))
```

    Seleccionados para diagnóstico -> LogReg [original] | EBM [vif10]
    


    
![png](5_1_bonus_clasificador_files/5_1_bonus_clasificador_11_1.png)
    



    
![png](5_1_bonus_clasificador_files/5_1_bonus_clasificador_11_2.png)
    


    Error fuera de muestra (corte 0.5) según distancia al umbral 6.0:
    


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
      <th>n_moleculas</th>
      <th>error_% LogReg [original]</th>
      <th>error_% EBM [vif10]</th>
    </tr>
    <tr>
      <th>pIC50</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>≤0.3 (frontera)</th>
      <td>79</td>
      <td>39.2</td>
      <td>45.6</td>
    </tr>
    <tr>
      <th>0.3–1.0</th>
      <td>161</td>
      <td>32.3</td>
      <td>36.0</td>
    </tr>
    <tr>
      <th>&gt;1.0</th>
      <td>150</td>
      <td>16.7</td>
      <td>15.3</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](5_1_bonus_clasificador_files/5_1_bonus_clasificador_11_5.png)
    



    
![png](5_1_bonus_clasificador_files/5_1_bonus_clasificador_11_6.png)
    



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
      <th>imp_EBM</th>
      <th>coef_LogReg_std</th>
      <th>rango_EBM</th>
      <th>rango_LogReg</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>AtomO</th>
      <td>0.2597</td>
      <td>-0.758</td>
      <td>1</td>
      <td>3</td>
    </tr>
    <tr>
      <th>BalabanJ</th>
      <td>0.2503</td>
      <td>-1.225</td>
      <td>2</td>
      <td>1</td>
    </tr>
    <tr>
      <th>AtomS</th>
      <td>0.2089</td>
      <td>0.589</td>
      <td>3</td>
      <td>4</td>
    </tr>
    <tr>
      <th>FractionCSP3</th>
      <td>0.1706</td>
      <td>0.501</td>
      <td>4</td>
      <td>6</td>
    </tr>
    <tr>
      <th>HBA</th>
      <td>0.1490</td>
      <td>0.313</td>
      <td>5</td>
      <td>11</td>
    </tr>
    <tr>
      <th>AtomF</th>
      <td>0.1268</td>
      <td>0.372</td>
      <td>6</td>
      <td>8</td>
    </tr>
    <tr>
      <th>LogP</th>
      <td>0.1260</td>
      <td>-0.483</td>
      <td>7</td>
      <td>7</td>
    </tr>
    <tr>
      <th>RotatableBonds</th>
      <td>0.1242</td>
      <td>-0.548</td>
      <td>8</td>
      <td>5</td>
    </tr>
    <tr>
      <th>AliphaticRings</th>
      <td>0.1034</td>
      <td>0.205</td>
      <td>9</td>
      <td>14</td>
    </tr>
    <tr>
      <th>HBD</th>
      <td>0.1019</td>
      <td>0.319</td>
      <td>10</td>
      <td>10</td>
    </tr>
    <tr>
      <th>AromaticRings</th>
      <td>0.0966</td>
      <td>-0.369</td>
      <td>11</td>
      <td>9</td>
    </tr>
    <tr>
      <th>TPSA</th>
      <td>0.0669</td>
      <td>-0.008</td>
      <td>12</td>
      <td>15</td>
    </tr>
    <tr>
      <th>AtomCl</th>
      <td>0.0576</td>
      <td>0.234</td>
      <td>13</td>
      <td>12</td>
    </tr>
    <tr>
      <th>SaturatedRings</th>
      <td>0.0310</td>
      <td>-0.783</td>
      <td>14</td>
      <td>2</td>
    </tr>
    <tr>
      <th>AromaticHeterocycles</th>
      <td>0.0231</td>
      <td>-0.217</td>
      <td>15</td>
      <td>13</td>
    </tr>
  </tbody>
</table>
</div>


En las matrices y curvas ilustrativas, `LogReg [original]` comete menos errores totales (`28%` frente a `30%`) y domina casi toda la curva ROC y Precision–Recall; `EBM [vif10]` solo se acerca en la zona de muy alta tasa de falsos positivos.

**Error según cercanía al umbral:** los fallos se concentran en la frontera (±0.3 de `6.0`), donde el error ronda el `40–46%` (cercano al azar, coherente con el ruido experimental). En la banda intermedia baja de forma moderada y, lejos del umbral (>1.0), cae a menos de la mitad (`15–17%`). El ruido de etiqueta explica parte del problema, pero no todo.

**Curvas de forma (`EBM [vif10]`):** la importancia se reparte entre varios descriptores, encabezados por los cuatro graficados:

* **`AtomO`:** tendencia decreciente, con una caída brusca al superar 2 átomos de oxígeno.
* **`BalabanJ`:** descenso progresivo y una caída marcada en los valores más altos (`> 2.2`).
* **`AtomS`:** tendencia creciente por escalones (los pequeños pasos intermedios encajan con valores fraccionarios imputados).
* **`FractionCSP3`:** subida suave seguida de un salto fuerte por encima de `0.54`, aunque con una banda de incertidumbre muy ancha por escasez de moléculas en esa cola.

**Contraste con `LogReg` (`vif10`):** el acuerdo entre rankings es moderado (Spearman `0.56`). Coinciden en el *top 4* y en el signo de sus efectos, pero chocan en **`SaturatedRings`** (`14.º` en `EBM` frente a `2.º` en `LogReg`) y en **`HBA`**, algo compatible con la colinealidad residual entre descriptores estructurales. En todos los casos se trata de asociaciones en estos datos, no de relaciones causales.

## 5. Conclusiones

* **Binarización y adecuación:** `pIC50 >= 6.0` (IC50 <= 1 µM) ofrece un corte estándar con desequilibrio leve (63% / 37%), pero pierde información de potencia y deja ~20% de moléculas pegadas a la frontera (±0.3). Es útil como cribado binario, no como sustituto de la regresión.
* **Validación y métricas:** la validación estratificada `5×5` estabiliza las clases en cada *fold*. La `accuracy` y el `F1` no bastan (el modelo trivial mayoritario obtiene `0.63` y `0.77` respectivamente sin acertar inactivas); por eso combinamos `ROC-AUC`, `balanced_accuracy`, `recall` y `especificidad`.
* **Comparación de modelos y subconjuntos:** `LogReg` aprovecha mejor `original` gracias a la penalización L2, mientras que `EBM` prefiere `vif10`. Con todo, `LogReg [original]` es la mejor opción predictiva: logra mayor `ROC-AUC` (`0.76` frente a `0.72`), es más simple y se sobreajusta mucho menos (`gap` de `0.07` frente a `0.15`).
* **Errores e interpretabilidad:** gran parte del fallo ocurre cerca del umbral, aunque persiste un ~15–17% de error incluso en moléculas claramente lejanas a `6.0`. Las curvas de `EBM` aportan una lectura intuitiva y ayudan a detectar efectos inestables por colinealidad residual (`SaturatedRings`), pero sus colas con pocos datos tienen mucha incertidumbre.
* **Limitaciones:** muestra pequeña (390 moléculas), validación aleatoria (posiblemente más optimista que una partición por esqueleto molecular) y selección de hiperparámetros sin validación cruzada anidada.
