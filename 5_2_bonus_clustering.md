# Bonus 2: Agrupamiento no supervisado de moléculas

Exploramos si las 390 moléculas de `train.csv` forman grupos naturales usando solo sus descriptores (sin `pIC50` ni `test.csv`); `pIC50` solo entra en la sección 3 como análisis descriptivo posterior.

Evaluamos cinco espacios preprocesados con `crear_pipeline` (`DataCleaner`, `KNNImputer` y `StandardScaler`): `completo_32` (32 vars), `original` (29), `vif10` (15), `pca80` (5 PCs) y `pca90` (8 PCs). Omitimos `sin_exactas` y `pca95` por ser intermedios o muy cercanos a `original`.


```python
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage as hc_linkage

from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    pairwise_distances,
    silhouette_samples,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors

from preprocessing import crear_pipeline
from evaluation import RANDOM_STATE

sns.set_theme(style="whitegrid")

# Cargar train.csv separando IDs, X (32 descriptores) e y_post (solo sección 3)
train_df = pd.read_csv("train.csv")
ids = train_df["molecule_id"].copy()
features = [c for c in train_df.columns if c not in ["molecule_id", "pIC50"]]
X_raw = train_df[features].copy()
y_post = train_df["pIC50"].copy()  

with open("resultados/subconjuntos_variables.json", encoding="utf-8") as f:
    subconjuntos = json.load(f)

cols_29 = subconjuntos["original"]
idx_vif10 = [cols_29.index(c) for c in subconjuntos["vif10"]]

# Ajustar el pipeline base una sola vez y derivar vif10, pca80 y pca90 sobre él
mat_orig = crear_pipeline(eliminar_duplicadas=True).fit_transform(X_raw)
assert mat_orig.shape[1] == len(cols_29), (
    f"Se esperaban {len(cols_29)} columnas tras eliminar duplicadas, pero hay {mat_orig.shape[1]}"
)

X_mat = {
    "completo_32": crear_pipeline(eliminar_duplicadas=False).fit_transform(X_raw),
    "original": mat_orig,
    "vif10": mat_orig[:, idx_vif10],
    "pca80": PCA(n_components=0.80).fit_transform(mat_orig),
    "pca90": PCA(n_components=0.90).fit_transform(mat_orig),
}

ESPACIOS = tuple(X_mat.keys())

print(f"Moléculas: {len(X_raw)} | Matrices estandarizadas / PCA (sin pIC50):")
for nombre in ESPACIOS:
    mat = X_mat[nombre]
    print(f"  {nombre:12s}: {mat.shape} | nulos={np.isnan(mat).sum()} | no_finitos={(~np.isfinite(mat)).sum()}")
```

    Moléculas: 390 | Matrices estandarizadas / PCA (sin pIC50):
      completo_32 : (390, 32) | nulos=0 | no_finitos=0
      original    : (390, 29) | nulos=0 | no_finitos=0
      vif10       : (390, 15) | nulos=0 | no_finitos=0
      pca80       : (390, 5) | nulos=0 | no_finitos=0
      pca90       : (390, 8) | nulos=0 | no_finitos=0
    

## 1. Selección del espacio, método y número de clústeres

### 1.1 Diagnóstico de PCA sobre `original` (29 vars)

Revisamos la varianza explicada (80%, 90% y 95%) y los pesos principales de las 4 primeras componentes para interpretar los ejes.


```python
pca_full = PCA().fit(X_mat["original"])
var_exp = pca_full.explained_variance_ratio_
var_acum = np.cumsum(var_exp)

umbrales = [0.80, 0.90, 0.95]
tabla_pca = pd.DataFrame({
    "varianza_objetivo": umbrales,
    "componentes_necesarios": [int(np.argmax(var_acum >= u) + 1) for u in umbrales],
    "varianza_real_acumulada": [float(var_acum[np.argmax(var_acum >= u)]) for u in umbrales],
})
display(tabla_pca.round(4))

fig, ax = plt.subplots(figsize=(9.5, 4.2))
comps = np.arange(1, len(var_exp) + 1)
ax.bar(comps, var_exp * 100, alpha=0.65, color="#3b7ea1", label="Varianza individual")
ax.plot(comps, var_acum * 100, marker="o", color="#e07a5f", linewidth=1.8, label="Varianza acumulada")
for u in umbrales:
    ax.axhline(u * 100, color="gray", linestyle=":", linewidth=0.9)
    ax.text(1.0, u * 100 + 0.8, f"{int(u * 100)}%", fontsize=8, color="dimgray", va="bottom")
ax.set_xlabel("Componente principal")
ax.set_ylabel("Varianza explicada (%)")
ax.set_title("Varianza explicada por PCA sobre `original` (29 vars, sin pIC50)")
ax.set_xticks(comps[::2])
ax.set_ylim(0, 106)
ax.legend()
plt.tight_layout()
plt.show()

pesos = pd.DataFrame(
    pca_full.components_[:4].T,
    index=cols_29,
    columns=[f"PC{i+1} ({var_exp[i]*100:.1f}%)" for i in range(4)],
)
print("Top 6 descriptores por peso absoluto en las 4 primeras componentes:")
for col in pesos.columns:
    top_vars = pesos[col].abs().sort_values(ascending=False).head(6).index
    resumen = ", ".join(f"{v} ({pesos.loc[v, col]:+.2f})" for v in top_vars)
    print(f"  {col}: {resumen}")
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
      <th>varianza_objetivo</th>
      <th>componentes_necesarios</th>
      <th>varianza_real_acumulada</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.8000</td>
      <td>5</td>
      <td>0.8006</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.9000</td>
      <td>8</td>
      <td>0.9149</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.9500</td>
      <td>10</td>
      <td>0.9542</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](5_2_bonus_clustering_files/5_2_bonus_clustering_3_1.png)
    


    Top 6 descriptores por peso absoluto en las 4 primeras componentes:
      PC1 (41.5%): ValenceElectrons (+0.28), LabuteASA (+0.28), ExactMW (+0.28), MW (+0.28), HeavyAtoms (+0.28), MR (+0.27)
      PC2 (14.6%): NHOHCount (+0.33), HBD (+0.32), TPSA (+0.32), Rings (-0.30), Heterocycles (-0.30), RotatableBonds (+0.27)
      PC3 (10.8%): AtomN (+0.41), AromaticHeterocycles (+0.40), LogP (-0.34), Heterocycles (+0.32), AtomO (-0.23), NOCount (+0.23)
      PC4 (7.8%): FractionCSP3 (+0.49), AromaticRings (-0.45), SaturatedRings (+0.42), AliphaticRings (+0.42), BertzCT (-0.26), AromaticHeterocycles (-0.20)
    

### 1.2 Test de Hopkins: tendencia frente a uniformidad

Evaluamos el estadístico de Hopkins (`100` repeticiones Monte Carlo, `m = 10%`, sin `pIC50`).

donde $w_i$ es la distancia de una molécula muestreada a su vecino real más cercano y $u_i$ la de un punto uniforme en la caja `[min, max]` al punto real más cercano. Como `H` contrasta uniformidad espacial (valores altos también pueden reflejar concentración no uniforme, extremos o colinealidad, y no necesariamente clústeres separados), lo interpretamos junto con las métricas de separación y estabilidad de `1.3`.


```python
def estadistico_hopkins(X, frac_muestra=0.10, n_reps=100, seed=RANDOM_STATE):
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    m = max(2, min(n - 1, int(round(frac_muestra * n))))

    mins, maxs = X.min(axis=0), X.max(axis=0)
    rng = np.random.default_rng(seed)
    nn = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(X)
    valores_h = []

    for _ in range(n_reps):
        idx = rng.choice(n, size=m, replace=False)
        # k=2 porque el vecino más cercano de un punto real es él mismo (distancia 0)
        w = nn.kneighbors(X[idx], n_neighbors=2)[0][:, 1]
        q_rand = rng.uniform(low=mins, high=maxs, size=(m, d))
        u = nn.kneighbors(q_rand, n_neighbors=1)[0][:, 0]

        denom = float(u.sum() + w.sum())
        if denom > 0.0:
            valores_h.append(float(u.sum()) / denom)

    return np.array(valores_h)

N_REPS_H = 100
FRAC_H = 0.10

hopkins_long = pd.DataFrame([
    {"espacio": conj, "H": v}
    for conj in ESPACIOS
    for v in estadistico_hopkins(
        X_mat[conj], frac_muestra=FRAC_H, n_reps=N_REPS_H, seed=RANDOM_STATE
    )
])

resumen_h = (
    hopkins_long.groupby("espacio", sort=False)["H"]
    .agg(media="mean", std="std", mediana="median", min="min", max="max")
)

print(f"Test de Hopkins ({N_REPS_H} repeticiones, m = {int(round(FRAC_H * len(X_raw)))} muestras):")
display(resumen_h.round(4))

fig, ax = plt.subplots(figsize=(9.5, 4.6))
sns.boxplot(
    data=hopkins_long, x="espacio", y="H", order=list(ESPACIOS),
    color="#a8dadc", showfliers=False, width=0.55, ax=ax,
)
sns.stripplot(
    data=hopkins_long, x="espacio", y="H", order=list(ESPACIOS),
    color="#2b5c8f", alpha=0.35, size=3.2, ax=ax,
)
ax.axhline(0.50, color="black", linestyle=":", linewidth=1.1, label="Azar uniforme (H = 0.50)")
ax.axhline(0.75, color="#e07a5f", linestyle="--", linewidth=1.2, label="Umbral heurístico (H = 0.75)")
ax.set_xlabel("Espacio de descriptores")
ax.set_ylabel("Estadístico de Hopkins (H, exponente 1)")
ax.set_title("Test de Hopkins en los espacios de descriptores (sin usar pIC50)")
y_lo = min(0.35, float(hopkins_long["H"].min()) - 0.03)
ax.set_ylim(y_lo, 1.02)
ax.legend(loc="lower right", fontsize=8.5, frameon=True)
plt.tight_layout()
plt.show()
```

    Test de Hopkins (100 repeticiones, m = 39 muestras):
    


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
      <th>media</th>
      <th>std</th>
      <th>mediana</th>
      <th>min</th>
      <th>max</th>
    </tr>
    <tr>
      <th>espacio</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>completo_32</th>
      <td>0.8516</td>
      <td>0.0128</td>
      <td>0.8516</td>
      <td>0.8088</td>
      <td>0.8746</td>
    </tr>
    <tr>
      <th>original</th>
      <td>0.8529</td>
      <td>0.0149</td>
      <td>0.8537</td>
      <td>0.8030</td>
      <td>0.8898</td>
    </tr>
    <tr>
      <th>vif10</th>
      <td>0.8211</td>
      <td>0.0165</td>
      <td>0.8226</td>
      <td>0.7896</td>
      <td>0.8628</td>
    </tr>
    <tr>
      <th>pca80</th>
      <td>0.8333</td>
      <td>0.0207</td>
      <td>0.8347</td>
      <td>0.7800</td>
      <td>0.8886</td>
    </tr>
    <tr>
      <th>pca90</th>
      <td>0.8187</td>
      <td>0.0198</td>
      <td>0.8213</td>
      <td>0.7485</td>
      <td>0.8551</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](5_2_bonus_clustering_files/5_2_bonus_clustering_5_2.png)
    


### 1.3 Comparación de `KMeans` y `Ward` en los 5 espacios

Evaluamos `KMeans` (`n_init=50`) y `AgglomerativeClustering` (`linkage="ward"`) para `k` entre `2` y `10` en `completo_32`, `original`, `vif10`, `pca80` y `pca90`. Reportamos inercia normalizada (para comparar codos entre distintas dimensiones), silueta, índice de Dunn, tamaños extremos y acuerdo entre métodos (`ARI`).


```python
def indice_dunn(dist_mat, labels):
    clusters = np.unique(labels)
    if len(clusters) < 2:
        return np.nan

    max_diam = 0.0
    min_inter = np.inf
    for i, ci in enumerate(clusters):
        idx_i = np.where(labels == ci)[0]
        if len(idx_i) > 1:
            diam_i = float(dist_mat[np.ix_(idx_i, idx_i)].max())
            if diam_i > max_diam:
                max_diam = diam_i
        for cj in clusters[i + 1:]:
            idx_j = np.where(labels == cj)[0]
            inter_ij = float(dist_mat[np.ix_(idx_i, idx_j)].min())
            if inter_ij < min_inter:
                min_inter = inter_ij

    if max_diam <= 0.0 or not np.isfinite(min_inter):
        return np.nan
    return min_inter / max_diam

D_mat = {nombre: pairwise_distances(mat, metric="euclidean") for nombre, mat in X_mat.items()}
inercia_total = {
    nombre: float(np.sum((mat - mat.mean(axis=0)) ** 2))
    for nombre, mat in X_mat.items()
}

K_RANGE = range(2, 11)
filas_clust = []
etiquetas_dict = {}  

for conj in ESPACIOS:
    mat = X_mat[conj]
    dmat = D_mat[conj]
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=50, random_state=RANDOM_STATE)
        lab_km = km.fit_predict(mat)
        sizes_km = np.bincount(lab_km)

        wd = AgglomerativeClustering(n_clusters=k, linkage="ward")
        lab_wd = wd.fit_predict(mat)
        sizes_wd = np.bincount(lab_wd)

        etiquetas_dict[(conj, "KMeans", k)] = lab_km
        etiquetas_dict[(conj, "Ward", k)] = lab_wd

        ari_kw = float(adjusted_rand_score(lab_km, lab_wd))

        filas_clust.append({
            "conjunto": conj, "metodo": "KMeans", "k": k,
            "inercia": float(km.inertia_),
            "inercia_rel": float(km.inertia_) / inercia_total[conj],
            "silueta": float(silhouette_score(dmat, lab_km, metric="precomputed")),
            "dunn": float(indice_dunn(dmat, lab_km)),
            "min_cluster": int(sizes_km.min()),
            "max_cluster": int(sizes_km.max()),
            "ari_vs_otro": ari_kw,
        })
        filas_clust.append({
            "conjunto": conj, "metodo": "Ward", "k": k,
            "inercia": np.nan,
            "inercia_rel": np.nan,
            "silueta": float(silhouette_score(dmat, lab_wd, metric="precomputed")),
            "dunn": float(indice_dunn(dmat, lab_wd)),
            "min_cluster": int(sizes_wd.min()),
            "max_cluster": int(sizes_wd.max()),
            "ari_vs_otro": ari_kw,
        })

clust_df = pd.DataFrame(filas_clust)

# Resumen compacto de mejores k por silueta (evitando singletons min_cluster == 1)
sin_singletons = clust_df[clust_df["min_cluster"] > 1]
top_resumen = (
    sin_singletons.sort_values("silueta", ascending=False)
    .groupby(["conjunto", "metodo"], as_index=False)
    .first()
    .sort_values("silueta", ascending=False)
    .reset_index(drop=True)
)
print("Mejor k por silueta (restringido a min_cluster > 1) en cada espacio y método:")
display(top_resumen.round(4))

# Tablas detalladas por espacio
for conj in ESPACIOS:
    print(f"\nMétricas completas — {conj} ({X_mat[conj].shape[1]} dims):")
    display(
        clust_df[clust_df["conjunto"] == conj]
        .sort_values(["metodo", "k"])
        .reset_index(drop=True)
        .round(4)
    )

# Figura 1 (2x3): fila superior KMeans, fila inferior Ward
paleta_esp = {
    "completo_32": ("#6d597a", "-", "D", "completo_32 (32)"),
    "original":    ("#2b5c8f", "-", "o", "original (29)"),
    "vif10":       ("#2a9d8f", "-", "s", "vif10 (15)"),
    "pca80":       ("#e07a5f", "--", "^", "pca80 (5 PCs)"),
    "pca90":       ("#f4a261", ":", "v", "pca90 (8 PCs)"),
}

fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.6), sharex=True)

for conj in ESPACIOS:
    col, ls, mk, lbl = paleta_esp[conj]
    sub_km = clust_df[(clust_df["conjunto"] == conj) & (clust_df["metodo"] == "KMeans")]
    sub_wd = clust_df[(clust_df["conjunto"] == conj) & (clust_df["metodo"] == "Ward")]

    axes[0, 0].plot(sub_km["k"], sub_km["inercia_rel"], color=col, linestyle=ls, marker=mk, linewidth=1.6, label=lbl)
    axes[0, 1].plot(sub_km["k"], sub_km["silueta"],     color=col, linestyle=ls, marker=mk, linewidth=1.6, label=lbl)
    axes[0, 2].plot(sub_km["k"], sub_km["dunn"],        color=col, linestyle=ls, marker=mk, linewidth=1.6, label=lbl)

    axes[1, 0].plot(sub_km["k"], sub_km["ari_vs_otro"], color=col, linestyle=ls, marker=mk, linewidth=1.6, label=lbl)
    axes[1, 1].plot(sub_wd["k"], sub_wd["silueta"],     color=col, linestyle=ls, marker=mk, linewidth=1.6, label=lbl)
    axes[1, 2].plot(sub_wd["k"], sub_wd["dunn"],        color=col, linestyle=ls, marker=mk, linewidth=1.6, label=lbl)

axes[0, 0].set_title("KMeans — Inercia relativa (codo)")
axes[0, 0].set_ylabel("Inercia / varianza total")
axes[0, 1].set_title("KMeans — Coeficiente de silueta")
axes[0, 1].set_ylabel("Silueta media")
axes[0, 2].set_title("KMeans — Índice de Dunn")
axes[0, 2].set_ylabel("Índice de Dunn")

axes[1, 0].set_title("Acuerdo KMeans vs. Ward (ARI)")
axes[1, 0].set_ylabel("ARI")
axes[1, 1].set_title("Ward — Coeficiente de silueta")
axes[1, 1].set_ylabel("Silueta media")
axes[1, 2].set_title("Ward — Índice de Dunn")
axes[1, 2].set_ylabel("Índice de Dunn")

for ax in axes.flat:
    ax.set_xticks(list(K_RANGE))
for ax in axes[1, :]:
    ax.set_xlabel("Número de clústeres (k)")

handles, labels_leg = axes[0, 1].get_legend_handles_labels()
fig.legend(handles, labels_leg, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.94), frameon=True)
fig.suptitle("Selección de representación, método y número de clústeres (sin usar pIC50)", fontsize=13, y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.90])
plt.show()
```

    Mejor k por silueta (restringido a min_cluster > 1) en cada espacio y método:
    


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
      <th>metodo</th>
      <th>k</th>
      <th>inercia</th>
      <th>inercia_rel</th>
      <th>silueta</th>
      <th>dunn</th>
      <th>min_cluster</th>
      <th>max_cluster</th>
      <th>ari_vs_otro</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>pca80</td>
      <td>KMeans</td>
      <td>2</td>
      <td>5983.7954</td>
      <td>0.6609</td>
      <td>0.2990</td>
      <td>0.0339</td>
      <td>150</td>
      <td>240</td>
      <td>0.6309</td>
    </tr>
    <tr>
      <th>1</th>
      <td>pca80</td>
      <td>Ward</td>
      <td>2</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.2680</td>
      <td>0.0605</td>
      <td>184</td>
      <td>206</td>
      <td>0.6309</td>
    </tr>
    <tr>
      <th>2</th>
      <td>pca90</td>
      <td>KMeans</td>
      <td>2</td>
      <td>7274.8726</td>
      <td>0.7030</td>
      <td>0.2614</td>
      <td>0.0384</td>
      <td>149</td>
      <td>241</td>
      <td>0.6782</td>
    </tr>
    <tr>
      <th>3</th>
      <td>pca90</td>
      <td>Ward</td>
      <td>2</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.2523</td>
      <td>0.0706</td>
      <td>117</td>
      <td>273</td>
      <td>0.6782</td>
    </tr>
    <tr>
      <th>4</th>
      <td>original</td>
      <td>KMeans</td>
      <td>2</td>
      <td>8234.3163</td>
      <td>0.7281</td>
      <td>0.2390</td>
      <td>0.0554</td>
      <td>149</td>
      <td>241</td>
      <td>0.5442</td>
    </tr>
    <tr>
      <th>5</th>
      <td>completo_32</td>
      <td>KMeans</td>
      <td>2</td>
      <td>9100.1086</td>
      <td>0.7292</td>
      <td>0.2377</td>
      <td>0.0568</td>
      <td>150</td>
      <td>240</td>
      <td>0.6962</td>
    </tr>
    <tr>
      <th>6</th>
      <td>completo_32</td>
      <td>Ward</td>
      <td>2</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.2143</td>
      <td>0.0614</td>
      <td>128</td>
      <td>262</td>
      <td>0.6962</td>
    </tr>
    <tr>
      <th>7</th>
      <td>original</td>
      <td>Ward</td>
      <td>2</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.2033</td>
      <td>0.1089</td>
      <td>188</td>
      <td>202</td>
      <td>0.5442</td>
    </tr>
    <tr>
      <th>8</th>
      <td>vif10</td>
      <td>KMeans</td>
      <td>9</td>
      <td>2966.0201</td>
      <td>0.5070</td>
      <td>0.1893</td>
      <td>0.0828</td>
      <td>13</td>
      <td>79</td>
      <td>0.5246</td>
    </tr>
    <tr>
      <th>9</th>
      <td>vif10</td>
      <td>Ward</td>
      <td>10</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1673</td>
      <td>0.1523</td>
      <td>17</td>
      <td>84</td>
      <td>0.4230</td>
    </tr>
  </tbody>
</table>
</div>


    
    Métricas completas — completo_32 (32 dims):
    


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
      <th>metodo</th>
      <th>k</th>
      <th>inercia</th>
      <th>inercia_rel</th>
      <th>silueta</th>
      <th>dunn</th>
      <th>min_cluster</th>
      <th>max_cluster</th>
      <th>ari_vs_otro</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>completo_32</td>
      <td>KMeans</td>
      <td>2</td>
      <td>9100.1086</td>
      <td>0.7292</td>
      <td>0.2377</td>
      <td>0.0568</td>
      <td>150</td>
      <td>240</td>
      <td>0.6962</td>
    </tr>
    <tr>
      <th>1</th>
      <td>completo_32</td>
      <td>KMeans</td>
      <td>3</td>
      <td>8111.7556</td>
      <td>0.6500</td>
      <td>0.1907</td>
      <td>0.0383</td>
      <td>121</td>
      <td>144</td>
      <td>0.4110</td>
    </tr>
    <tr>
      <th>2</th>
      <td>completo_32</td>
      <td>KMeans</td>
      <td>4</td>
      <td>7322.8530</td>
      <td>0.5868</td>
      <td>0.1651</td>
      <td>0.0357</td>
      <td>61</td>
      <td>131</td>
      <td>0.3073</td>
    </tr>
    <tr>
      <th>3</th>
      <td>completo_32</td>
      <td>KMeans</td>
      <td>5</td>
      <td>6772.7326</td>
      <td>0.5427</td>
      <td>0.1632</td>
      <td>0.0354</td>
      <td>50</td>
      <td>107</td>
      <td>0.4827</td>
    </tr>
    <tr>
      <th>4</th>
      <td>completo_32</td>
      <td>KMeans</td>
      <td>6</td>
      <td>6356.9809</td>
      <td>0.5094</td>
      <td>0.1663</td>
      <td>0.0754</td>
      <td>34</td>
      <td>98</td>
      <td>0.3273</td>
    </tr>
    <tr>
      <th>5</th>
      <td>completo_32</td>
      <td>KMeans</td>
      <td>7</td>
      <td>5990.6907</td>
      <td>0.4800</td>
      <td>0.1689</td>
      <td>0.1381</td>
      <td>1</td>
      <td>97</td>
      <td>0.3664</td>
    </tr>
    <tr>
      <th>6</th>
      <td>completo_32</td>
      <td>KMeans</td>
      <td>8</td>
      <td>5680.8355</td>
      <td>0.4552</td>
      <td>0.1693</td>
      <td>0.0781</td>
      <td>1</td>
      <td>92</td>
      <td>0.4569</td>
    </tr>
    <tr>
      <th>7</th>
      <td>completo_32</td>
      <td>KMeans</td>
      <td>9</td>
      <td>5401.4416</td>
      <td>0.4328</td>
      <td>0.1664</td>
      <td>0.1009</td>
      <td>1</td>
      <td>85</td>
      <td>0.5166</td>
    </tr>
    <tr>
      <th>8</th>
      <td>completo_32</td>
      <td>KMeans</td>
      <td>10</td>
      <td>5151.7214</td>
      <td>0.4128</td>
      <td>0.1704</td>
      <td>0.0806</td>
      <td>1</td>
      <td>66</td>
      <td>0.4980</td>
    </tr>
    <tr>
      <th>9</th>
      <td>completo_32</td>
      <td>Ward</td>
      <td>2</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.2143</td>
      <td>0.0614</td>
      <td>128</td>
      <td>262</td>
      <td>0.6962</td>
    </tr>
    <tr>
      <th>10</th>
      <td>completo_32</td>
      <td>Ward</td>
      <td>3</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.2019</td>
      <td>0.0712</td>
      <td>23</td>
      <td>239</td>
      <td>0.4110</td>
    </tr>
    <tr>
      <th>11</th>
      <td>completo_32</td>
      <td>Ward</td>
      <td>4</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1570</td>
      <td>0.0712</td>
      <td>23</td>
      <td>128</td>
      <td>0.3073</td>
    </tr>
    <tr>
      <th>12</th>
      <td>completo_32</td>
      <td>Ward</td>
      <td>5</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1359</td>
      <td>0.0712</td>
      <td>21</td>
      <td>124</td>
      <td>0.4827</td>
    </tr>
    <tr>
      <th>13</th>
      <td>completo_32</td>
      <td>Ward</td>
      <td>6</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1325</td>
      <td>0.0712</td>
      <td>21</td>
      <td>124</td>
      <td>0.3273</td>
    </tr>
    <tr>
      <th>14</th>
      <td>completo_32</td>
      <td>Ward</td>
      <td>7</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1444</td>
      <td>0.0712</td>
      <td>21</td>
      <td>107</td>
      <td>0.3664</td>
    </tr>
    <tr>
      <th>15</th>
      <td>completo_32</td>
      <td>Ward</td>
      <td>8</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1483</td>
      <td>0.1405</td>
      <td>1</td>
      <td>107</td>
      <td>0.4569</td>
    </tr>
    <tr>
      <th>16</th>
      <td>completo_32</td>
      <td>Ward</td>
      <td>9</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1514</td>
      <td>0.1478</td>
      <td>1</td>
      <td>102</td>
      <td>0.5166</td>
    </tr>
    <tr>
      <th>17</th>
      <td>completo_32</td>
      <td>Ward</td>
      <td>10</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1529</td>
      <td>0.1478</td>
      <td>1</td>
      <td>66</td>
      <td>0.4980</td>
    </tr>
  </tbody>
</table>
</div>


    
    Métricas completas — original (29 dims):
    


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
      <th>metodo</th>
      <th>k</th>
      <th>inercia</th>
      <th>inercia_rel</th>
      <th>silueta</th>
      <th>dunn</th>
      <th>min_cluster</th>
      <th>max_cluster</th>
      <th>ari_vs_otro</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>original</td>
      <td>KMeans</td>
      <td>2</td>
      <td>8234.3163</td>
      <td>0.7281</td>
      <td>0.2390</td>
      <td>0.0554</td>
      <td>149</td>
      <td>241</td>
      <td>0.5442</td>
    </tr>
    <tr>
      <th>1</th>
      <td>original</td>
      <td>KMeans</td>
      <td>3</td>
      <td>7364.5921</td>
      <td>0.6512</td>
      <td>0.1892</td>
      <td>0.0383</td>
      <td>121</td>
      <td>141</td>
      <td>0.2986</td>
    </tr>
    <tr>
      <th>2</th>
      <td>original</td>
      <td>KMeans</td>
      <td>4</td>
      <td>6649.7545</td>
      <td>0.5880</td>
      <td>0.1643</td>
      <td>0.0367</td>
      <td>67</td>
      <td>132</td>
      <td>0.4273</td>
    </tr>
    <tr>
      <th>3</th>
      <td>original</td>
      <td>KMeans</td>
      <td>5</td>
      <td>6170.4128</td>
      <td>0.5456</td>
      <td>0.1662</td>
      <td>0.0665</td>
      <td>41</td>
      <td>113</td>
      <td>0.5834</td>
    </tr>
    <tr>
      <th>4</th>
      <td>original</td>
      <td>KMeans</td>
      <td>6</td>
      <td>5784.1730</td>
      <td>0.5114</td>
      <td>0.1648</td>
      <td>0.0748</td>
      <td>35</td>
      <td>92</td>
      <td>0.5547</td>
    </tr>
    <tr>
      <th>5</th>
      <td>original</td>
      <td>KMeans</td>
      <td>7</td>
      <td>5455.9198</td>
      <td>0.4824</td>
      <td>0.1618</td>
      <td>0.1130</td>
      <td>1</td>
      <td>94</td>
      <td>0.5468</td>
    </tr>
    <tr>
      <th>6</th>
      <td>original</td>
      <td>KMeans</td>
      <td>8</td>
      <td>5210.5976</td>
      <td>0.4607</td>
      <td>0.1571</td>
      <td>0.1249</td>
      <td>1</td>
      <td>63</td>
      <td>0.4263</td>
    </tr>
    <tr>
      <th>7</th>
      <td>original</td>
      <td>KMeans</td>
      <td>9</td>
      <td>4990.8777</td>
      <td>0.4413</td>
      <td>0.1660</td>
      <td>0.0359</td>
      <td>1</td>
      <td>77</td>
      <td>0.4023</td>
    </tr>
    <tr>
      <th>8</th>
      <td>original</td>
      <td>KMeans</td>
      <td>10</td>
      <td>4753.3541</td>
      <td>0.4203</td>
      <td>0.1771</td>
      <td>0.1140</td>
      <td>1</td>
      <td>73</td>
      <td>0.5100</td>
    </tr>
    <tr>
      <th>9</th>
      <td>original</td>
      <td>Ward</td>
      <td>2</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.2033</td>
      <td>0.1089</td>
      <td>188</td>
      <td>202</td>
      <td>0.5442</td>
    </tr>
    <tr>
      <th>10</th>
      <td>original</td>
      <td>Ward</td>
      <td>3</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1547</td>
      <td>0.0894</td>
      <td>59</td>
      <td>202</td>
      <td>0.2986</td>
    </tr>
    <tr>
      <th>11</th>
      <td>original</td>
      <td>Ward</td>
      <td>4</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1632</td>
      <td>0.0918</td>
      <td>23</td>
      <td>179</td>
      <td>0.4273</td>
    </tr>
    <tr>
      <th>12</th>
      <td>original</td>
      <td>Ward</td>
      <td>5</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1416</td>
      <td>0.0918</td>
      <td>23</td>
      <td>129</td>
      <td>0.5834</td>
    </tr>
    <tr>
      <th>13</th>
      <td>original</td>
      <td>Ward</td>
      <td>6</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1443</td>
      <td>0.0918</td>
      <td>23</td>
      <td>111</td>
      <td>0.5547</td>
    </tr>
    <tr>
      <th>14</th>
      <td>original</td>
      <td>Ward</td>
      <td>7</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1476</td>
      <td>0.1815</td>
      <td>1</td>
      <td>111</td>
      <td>0.5468</td>
    </tr>
    <tr>
      <th>15</th>
      <td>original</td>
      <td>Ward</td>
      <td>8</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1398</td>
      <td>0.1815</td>
      <td>1</td>
      <td>80</td>
      <td>0.4263</td>
    </tr>
    <tr>
      <th>16</th>
      <td>original</td>
      <td>Ward</td>
      <td>9</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1428</td>
      <td>0.1815</td>
      <td>1</td>
      <td>80</td>
      <td>0.4023</td>
    </tr>
    <tr>
      <th>17</th>
      <td>original</td>
      <td>Ward</td>
      <td>10</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1490</td>
      <td>0.1932</td>
      <td>1</td>
      <td>78</td>
      <td>0.5100</td>
    </tr>
  </tbody>
</table>
</div>


    
    Métricas completas — vif10 (15 dims):
    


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
      <th>metodo</th>
      <th>k</th>
      <th>inercia</th>
      <th>inercia_rel</th>
      <th>silueta</th>
      <th>dunn</th>
      <th>min_cluster</th>
      <th>max_cluster</th>
      <th>ari_vs_otro</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>vif10</td>
      <td>KMeans</td>
      <td>2</td>
      <td>4930.6369</td>
      <td>0.8428</td>
      <td>0.1512</td>
      <td>0.0326</td>
      <td>191</td>
      <td>199</td>
      <td>0.3523</td>
    </tr>
    <tr>
      <th>1</th>
      <td>vif10</td>
      <td>KMeans</td>
      <td>3</td>
      <td>4355.2122</td>
      <td>0.7445</td>
      <td>0.1461</td>
      <td>0.0521</td>
      <td>121</td>
      <td>137</td>
      <td>0.5165</td>
    </tr>
    <tr>
      <th>2</th>
      <td>vif10</td>
      <td>KMeans</td>
      <td>4</td>
      <td>3975.6585</td>
      <td>0.6796</td>
      <td>0.1562</td>
      <td>0.0541</td>
      <td>59</td>
      <td>124</td>
      <td>0.4734</td>
    </tr>
    <tr>
      <th>3</th>
      <td>vif10</td>
      <td>KMeans</td>
      <td>5</td>
      <td>3709.3583</td>
      <td>0.6341</td>
      <td>0.1588</td>
      <td>0.0751</td>
      <td>37</td>
      <td>109</td>
      <td>0.3931</td>
    </tr>
    <tr>
      <th>4</th>
      <td>vif10</td>
      <td>KMeans</td>
      <td>6</td>
      <td>3473.3768</td>
      <td>0.5937</td>
      <td>0.1688</td>
      <td>0.0751</td>
      <td>24</td>
      <td>103</td>
      <td>0.4536</td>
    </tr>
    <tr>
      <th>5</th>
      <td>vif10</td>
      <td>KMeans</td>
      <td>7</td>
      <td>3290.1936</td>
      <td>0.5624</td>
      <td>0.1701</td>
      <td>0.0631</td>
      <td>25</td>
      <td>78</td>
      <td>0.4048</td>
    </tr>
    <tr>
      <th>6</th>
      <td>vif10</td>
      <td>KMeans</td>
      <td>8</td>
      <td>3096.7962</td>
      <td>0.5294</td>
      <td>0.1834</td>
      <td>0.0872</td>
      <td>18</td>
      <td>86</td>
      <td>0.4732</td>
    </tr>
    <tr>
      <th>7</th>
      <td>vif10</td>
      <td>KMeans</td>
      <td>9</td>
      <td>2966.0201</td>
      <td>0.5070</td>
      <td>0.1893</td>
      <td>0.0828</td>
      <td>13</td>
      <td>79</td>
      <td>0.5246</td>
    </tr>
    <tr>
      <th>8</th>
      <td>vif10</td>
      <td>KMeans</td>
      <td>10</td>
      <td>2847.3730</td>
      <td>0.4867</td>
      <td>0.1762</td>
      <td>0.0641</td>
      <td>11</td>
      <td>65</td>
      <td>0.4230</td>
    </tr>
    <tr>
      <th>9</th>
      <td>vif10</td>
      <td>Ward</td>
      <td>2</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1448</td>
      <td>0.1277</td>
      <td>136</td>
      <td>254</td>
      <td>0.3523</td>
    </tr>
    <tr>
      <th>10</th>
      <td>vif10</td>
      <td>Ward</td>
      <td>3</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1376</td>
      <td>0.1158</td>
      <td>82</td>
      <td>172</td>
      <td>0.5165</td>
    </tr>
    <tr>
      <th>11</th>
      <td>vif10</td>
      <td>Ward</td>
      <td>4</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1441</td>
      <td>0.1158</td>
      <td>65</td>
      <td>172</td>
      <td>0.4734</td>
    </tr>
    <tr>
      <th>12</th>
      <td>vif10</td>
      <td>Ward</td>
      <td>5</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1433</td>
      <td>0.1158</td>
      <td>27</td>
      <td>172</td>
      <td>0.3931</td>
    </tr>
    <tr>
      <th>13</th>
      <td>vif10</td>
      <td>Ward</td>
      <td>6</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1532</td>
      <td>0.1523</td>
      <td>23</td>
      <td>172</td>
      <td>0.4536</td>
    </tr>
    <tr>
      <th>14</th>
      <td>vif10</td>
      <td>Ward</td>
      <td>7</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1427</td>
      <td>0.1523</td>
      <td>23</td>
      <td>101</td>
      <td>0.4048</td>
    </tr>
    <tr>
      <th>15</th>
      <td>vif10</td>
      <td>Ward</td>
      <td>8</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1525</td>
      <td>0.1523</td>
      <td>23</td>
      <td>101</td>
      <td>0.4732</td>
    </tr>
    <tr>
      <th>16</th>
      <td>vif10</td>
      <td>Ward</td>
      <td>9</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1623</td>
      <td>0.1523</td>
      <td>20</td>
      <td>101</td>
      <td>0.5246</td>
    </tr>
    <tr>
      <th>17</th>
      <td>vif10</td>
      <td>Ward</td>
      <td>10</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1673</td>
      <td>0.1523</td>
      <td>17</td>
      <td>84</td>
      <td>0.4230</td>
    </tr>
  </tbody>
</table>
</div>


    
    Métricas completas — pca80 (5 dims):
    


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
      <th>metodo</th>
      <th>k</th>
      <th>inercia</th>
      <th>inercia_rel</th>
      <th>silueta</th>
      <th>dunn</th>
      <th>min_cluster</th>
      <th>max_cluster</th>
      <th>ari_vs_otro</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>pca80</td>
      <td>KMeans</td>
      <td>2</td>
      <td>5983.7954</td>
      <td>0.6609</td>
      <td>0.2990</td>
      <td>0.0339</td>
      <td>150</td>
      <td>240</td>
      <td>0.6309</td>
    </tr>
    <tr>
      <th>1</th>
      <td>pca80</td>
      <td>KMeans</td>
      <td>3</td>
      <td>5129.6890</td>
      <td>0.5665</td>
      <td>0.2397</td>
      <td>0.0231</td>
      <td>123</td>
      <td>141</td>
      <td>0.3246</td>
    </tr>
    <tr>
      <th>2</th>
      <td>pca80</td>
      <td>KMeans</td>
      <td>4</td>
      <td>4438.2756</td>
      <td>0.4902</td>
      <td>0.2195</td>
      <td>0.0318</td>
      <td>67</td>
      <td>127</td>
      <td>0.4582</td>
    </tr>
    <tr>
      <th>3</th>
      <td>pca80</td>
      <td>KMeans</td>
      <td>5</td>
      <td>3981.8649</td>
      <td>0.4398</td>
      <td>0.2228</td>
      <td>0.0275</td>
      <td>53</td>
      <td>99</td>
      <td>0.4358</td>
    </tr>
    <tr>
      <th>4</th>
      <td>pca80</td>
      <td>KMeans</td>
      <td>6</td>
      <td>3636.2143</td>
      <td>0.4016</td>
      <td>0.2282</td>
      <td>0.0382</td>
      <td>43</td>
      <td>92</td>
      <td>0.4181</td>
    </tr>
    <tr>
      <th>5</th>
      <td>pca80</td>
      <td>KMeans</td>
      <td>7</td>
      <td>3357.2829</td>
      <td>0.3708</td>
      <td>0.2161</td>
      <td>0.0588</td>
      <td>1</td>
      <td>96</td>
      <td>0.4410</td>
    </tr>
    <tr>
      <th>6</th>
      <td>pca80</td>
      <td>KMeans</td>
      <td>8</td>
      <td>3082.7435</td>
      <td>0.3405</td>
      <td>0.2201</td>
      <td>0.0793</td>
      <td>1</td>
      <td>65</td>
      <td>0.5084</td>
    </tr>
    <tr>
      <th>7</th>
      <td>pca80</td>
      <td>KMeans</td>
      <td>9</td>
      <td>2864.1911</td>
      <td>0.3163</td>
      <td>0.2303</td>
      <td>0.0919</td>
      <td>1</td>
      <td>66</td>
      <td>0.4904</td>
    </tr>
    <tr>
      <th>8</th>
      <td>pca80</td>
      <td>KMeans</td>
      <td>10</td>
      <td>2671.0454</td>
      <td>0.2950</td>
      <td>0.2419</td>
      <td>0.0631</td>
      <td>1</td>
      <td>62</td>
      <td>0.5109</td>
    </tr>
    <tr>
      <th>9</th>
      <td>pca80</td>
      <td>Ward</td>
      <td>2</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.2680</td>
      <td>0.0605</td>
      <td>184</td>
      <td>206</td>
      <td>0.6309</td>
    </tr>
    <tr>
      <th>10</th>
      <td>pca80</td>
      <td>Ward</td>
      <td>3</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.2208</td>
      <td>0.0522</td>
      <td>51</td>
      <td>206</td>
      <td>0.3246</td>
    </tr>
    <tr>
      <th>11</th>
      <td>pca80</td>
      <td>Ward</td>
      <td>4</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.2308</td>
      <td>0.0540</td>
      <td>23</td>
      <td>183</td>
      <td>0.4582</td>
    </tr>
    <tr>
      <th>12</th>
      <td>pca80</td>
      <td>Ward</td>
      <td>5</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.2034</td>
      <td>0.0540</td>
      <td>23</td>
      <td>133</td>
      <td>0.4358</td>
    </tr>
    <tr>
      <th>13</th>
      <td>pca80</td>
      <td>Ward</td>
      <td>6</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1870</td>
      <td>0.0426</td>
      <td>23</td>
      <td>126</td>
      <td>0.4181</td>
    </tr>
    <tr>
      <th>14</th>
      <td>pca80</td>
      <td>Ward</td>
      <td>7</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1906</td>
      <td>0.0915</td>
      <td>1</td>
      <td>126</td>
      <td>0.4410</td>
    </tr>
    <tr>
      <th>15</th>
      <td>pca80</td>
      <td>Ward</td>
      <td>8</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1937</td>
      <td>0.0915</td>
      <td>1</td>
      <td>95</td>
      <td>0.5084</td>
    </tr>
    <tr>
      <th>16</th>
      <td>pca80</td>
      <td>Ward</td>
      <td>9</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.2044</td>
      <td>0.0915</td>
      <td>1</td>
      <td>85</td>
      <td>0.4904</td>
    </tr>
    <tr>
      <th>17</th>
      <td>pca80</td>
      <td>Ward</td>
      <td>10</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.2112</td>
      <td>0.0915</td>
      <td>1</td>
      <td>85</td>
      <td>0.5109</td>
    </tr>
  </tbody>
</table>
</div>


    
    Métricas completas — pca90 (8 dims):
    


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
      <th>metodo</th>
      <th>k</th>
      <th>inercia</th>
      <th>inercia_rel</th>
      <th>silueta</th>
      <th>dunn</th>
      <th>min_cluster</th>
      <th>max_cluster</th>
      <th>ari_vs_otro</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>pca90</td>
      <td>KMeans</td>
      <td>2</td>
      <td>7274.8726</td>
      <td>0.7030</td>
      <td>0.2614</td>
      <td>0.0384</td>
      <td>149</td>
      <td>241</td>
      <td>0.6782</td>
    </tr>
    <tr>
      <th>1</th>
      <td>pca90</td>
      <td>KMeans</td>
      <td>3</td>
      <td>6405.8769</td>
      <td>0.6190</td>
      <td>0.2089</td>
      <td>0.0229</td>
      <td>124</td>
      <td>140</td>
      <td>0.3708</td>
    </tr>
    <tr>
      <th>2</th>
      <td>pca90</td>
      <td>KMeans</td>
      <td>4</td>
      <td>5710.5737</td>
      <td>0.5519</td>
      <td>0.1837</td>
      <td>0.0254</td>
      <td>62</td>
      <td>129</td>
      <td>0.2881</td>
    </tr>
    <tr>
      <th>3</th>
      <td>pca90</td>
      <td>KMeans</td>
      <td>5</td>
      <td>5242.9794</td>
      <td>0.5067</td>
      <td>0.1833</td>
      <td>0.0402</td>
      <td>47</td>
      <td>107</td>
      <td>0.3531</td>
    </tr>
    <tr>
      <th>4</th>
      <td>pca90</td>
      <td>KMeans</td>
      <td>6</td>
      <td>4866.0575</td>
      <td>0.4702</td>
      <td>0.1860</td>
      <td>0.0446</td>
      <td>34</td>
      <td>93</td>
      <td>0.4097</td>
    </tr>
    <tr>
      <th>5</th>
      <td>pca90</td>
      <td>KMeans</td>
      <td>7</td>
      <td>4569.4735</td>
      <td>0.4416</td>
      <td>0.1870</td>
      <td>0.0877</td>
      <td>1</td>
      <td>86</td>
      <td>0.4702</td>
    </tr>
    <tr>
      <th>6</th>
      <td>pca90</td>
      <td>KMeans</td>
      <td>8</td>
      <td>4345.6440</td>
      <td>0.4199</td>
      <td>0.1782</td>
      <td>0.0653</td>
      <td>1</td>
      <td>74</td>
      <td>0.4356</td>
    </tr>
    <tr>
      <th>7</th>
      <td>pca90</td>
      <td>KMeans</td>
      <td>9</td>
      <td>4080.6170</td>
      <td>0.3943</td>
      <td>0.1920</td>
      <td>0.0504</td>
      <td>1</td>
      <td>71</td>
      <td>0.4730</td>
    </tr>
    <tr>
      <th>8</th>
      <td>pca90</td>
      <td>KMeans</td>
      <td>10</td>
      <td>3864.8121</td>
      <td>0.3735</td>
      <td>0.2026</td>
      <td>0.0971</td>
      <td>1</td>
      <td>60</td>
      <td>0.5726</td>
    </tr>
    <tr>
      <th>9</th>
      <td>pca90</td>
      <td>Ward</td>
      <td>2</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.2523</td>
      <td>0.0706</td>
      <td>117</td>
      <td>273</td>
      <td>0.6782</td>
    </tr>
    <tr>
      <th>10</th>
      <td>pca90</td>
      <td>Ward</td>
      <td>3</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.2324</td>
      <td>0.0847</td>
      <td>23</td>
      <td>250</td>
      <td>0.3708</td>
    </tr>
    <tr>
      <th>11</th>
      <td>pca90</td>
      <td>Ward</td>
      <td>4</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1786</td>
      <td>0.0847</td>
      <td>23</td>
      <td>143</td>
      <td>0.2881</td>
    </tr>
    <tr>
      <th>12</th>
      <td>pca90</td>
      <td>Ward</td>
      <td>5</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1773</td>
      <td>0.0847</td>
      <td>23</td>
      <td>143</td>
      <td>0.3531</td>
    </tr>
    <tr>
      <th>13</th>
      <td>pca90</td>
      <td>Ward</td>
      <td>6</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1468</td>
      <td>0.0763</td>
      <td>23</td>
      <td>143</td>
      <td>0.4097</td>
    </tr>
    <tr>
      <th>14</th>
      <td>pca90</td>
      <td>Ward</td>
      <td>7</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1613</td>
      <td>0.0671</td>
      <td>23</td>
      <td>99</td>
      <td>0.4702</td>
    </tr>
    <tr>
      <th>15</th>
      <td>pca90</td>
      <td>Ward</td>
      <td>8</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1650</td>
      <td>0.1357</td>
      <td>1</td>
      <td>99</td>
      <td>0.4356</td>
    </tr>
    <tr>
      <th>16</th>
      <td>pca90</td>
      <td>Ward</td>
      <td>9</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1744</td>
      <td>0.1357</td>
      <td>1</td>
      <td>99</td>
      <td>0.4730</td>
    </tr>
    <tr>
      <th>17</th>
      <td>pca90</td>
      <td>Ward</td>
      <td>10</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.1642</td>
      <td>0.1171</td>
      <td>1</td>
      <td>74</td>
      <td>0.5726</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](5_2_bonus_clustering_files/5_2_bonus_clustering_7_12.png)
    



```python
ESPACIO_DENDO = "original"

filas_link = []
for link in ("ward", "complete", "average"):
    for k in K_RANGE:
        lab = AgglomerativeClustering(n_clusters=k, linkage=link).fit_predict(X_mat[ESPACIO_DENDO])
        sizes = np.bincount(lab)
        filas_link.append({
            "linkage": link, "k": k,
            "silueta": float(silhouette_score(D_mat[ESPACIO_DENDO], lab, metric="precomputed")),
            "dunn": float(indice_dunn(D_mat[ESPACIO_DENDO], lab)),
            "min_cluster": int(sizes.min()),
            "max_cluster": int(sizes.max()),
        })

piv_link = pd.DataFrame(filas_link).pivot(index="k", columns="linkage", values=["silueta", "min_cluster"])
piv_link["silueta"] = piv_link["silueta"].round(4)
piv_link["min_cluster"] = piv_link["min_cluster"].astype(int)

print(f"Sensibilidad al criterio de enlace jerárquico en '{ESPACIO_DENDO}':")
display(piv_link)

Z_ward = hc_linkage(X_mat[ESPACIO_DENDO], method="ward")
fig, ax = plt.subplots(figsize=(13.0, 5.2))
dendrogram(
    Z_ward,
    truncate_mode="lastp",
    p=30,
    show_leaf_counts=True,
    leaf_rotation=90,
    leaf_font_size=8.5,
    ax=ax,
    color_threshold=0,
    above_threshold_color="#2b5c8f",
)
for k_guia, col_g in [(2, "#e07a5f"), (3, "#2a9d8f"), (4, "#f4a261")]:
    altura_corte = 0.5 * (Z_ward[-(k_guia - 1), 2] + Z_ward[-k_guia, 2])
    ax.axhline(altura_corte, color=col_g, linestyle="--", linewidth=1.1, label=f"Corte k={k_guia} (h={altura_corte:.1f})")

ax.set_xlabel("Subclústeres agrupados (entre paréntesis: nº de moléculas)")
ax.set_ylabel("Distancia de enlace (Ward)")
ax.set_title(f"Dendrograma de Ward (truncado a 30 ramas) — espacio '{ESPACIO_DENDO}'")
ax.legend()
plt.tight_layout()
plt.show()
```

    Sensibilidad al criterio de enlace jerárquico en 'original':
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead tr th {
        text-align: left;
    }

    .dataframe thead tr:last-of-type th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr>
      <th></th>
      <th colspan="3" halign="left">silueta</th>
      <th colspan="3" halign="left">min_cluster</th>
    </tr>
    <tr>
      <th>linkage</th>
      <th>average</th>
      <th>complete</th>
      <th>ward</th>
      <th>average</th>
      <th>complete</th>
      <th>ward</th>
    </tr>
    <tr>
      <th>k</th>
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
      <th>2</th>
      <td>0.6768</td>
      <td>0.6768</td>
      <td>0.2033</td>
      <td>1</td>
      <td>1</td>
      <td>188</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.3039</td>
      <td>0.2188</td>
      <td>0.1547</td>
      <td>1</td>
      <td>1</td>
      <td>59</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.1988</td>
      <td>0.1555</td>
      <td>0.1632</td>
      <td>1</td>
      <td>1</td>
      <td>23</td>
    </tr>
    <tr>
      <th>5</th>
      <td>0.1310</td>
      <td>0.1158</td>
      <td>0.1416</td>
      <td>1</td>
      <td>1</td>
      <td>23</td>
    </tr>
    <tr>
      <th>6</th>
      <td>0.1868</td>
      <td>0.1081</td>
      <td>0.1443</td>
      <td>1</td>
      <td>1</td>
      <td>23</td>
    </tr>
    <tr>
      <th>7</th>
      <td>0.1784</td>
      <td>0.1069</td>
      <td>0.1476</td>
      <td>1</td>
      <td>1</td>
      <td>1</td>
    </tr>
    <tr>
      <th>8</th>
      <td>0.1587</td>
      <td>0.1127</td>
      <td>0.1398</td>
      <td>1</td>
      <td>1</td>
      <td>1</td>
    </tr>
    <tr>
      <th>9</th>
      <td>0.1247</td>
      <td>0.1114</td>
      <td>0.1428</td>
      <td>1</td>
      <td>1</td>
      <td>1</td>
    </tr>
    <tr>
      <th>10</th>
      <td>0.1185</td>
      <td>0.1174</td>
      <td>0.1490</td>
      <td>1</td>
      <td>1</td>
      <td>1</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](5_2_bonus_clustering_files/5_2_bonus_clustering_8_2.png)
    


## 2. Visualización, separación, estabilidad y limitaciones

Fijamos **`original` (29 vars) y `k=2`**: evita las 3 duplicadas de `completo_32`, no pierde el 20% de varianza de `pca80` (cuya silueta algo mayor responde en parte al recorte dimensional y arroja tamaños casi idénticos: `149/241` frente a `150/240`) y descarta `vif10`, donde el `k=2` se diluye.

Alineamos las etiquetas `0`/`1` de `Ward` con `KMeans` cuando `k=2` para facilitar la lectura visual del mapa de calor y del análisis posterior de `pIC50`, sin alterar ninguna métrica.


```python
ESPACIO_ELEGIDO = "original"
K_ELEGIDO = 2

mat_sel = X_mat[ESPACIO_ELEGIDO]
dmat_sel = D_mat[ESPACIO_ELEGIDO]

km_final = KMeans(n_clusters=K_ELEGIDO, n_init=50, random_state=RANDOM_STATE)
lab_km = km_final.fit_predict(mat_sel)

wd_final = AgglomerativeClustering(n_clusters=K_ELEGIDO, linkage="ward")
lab_wd = wd_final.fit_predict(mat_sel)

# Alinear numeración 0/1 de Ward a KMeans para lectura coherente en gráficos
if K_ELEGIDO == 2 and np.mean(lab_km == lab_wd) < 0.5:
    lab_wd = 1 - lab_wd

ari_final = adjusted_rand_score(lab_km, lab_wd)
print(f"Configuración seleccionada: espacio='{ESPACIO_ELEGIDO}' ({mat_sel.shape[1]} dims), k={K_ELEGIDO}")
print(f"ARI entre KMeans y Ward: {ari_final:.4f}")

print("\nTabla cruzada de asignaciones (filas: KMeans, columnas: Ward):")
display(pd.crosstab(pd.Series(lab_km, name="KMeans"), pd.Series(lab_wd, name="Ward"), margins=True))
```

    Configuración seleccionada: espacio='original' (29 dims), k=2
    ARI entre KMeans y Ward: 0.5442
    
    Tabla cruzada de asignaciones (filas: KMeans, columnas: Ward):
    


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
      <th>Ward</th>
      <th>0</th>
      <th>1</th>
      <th>All</th>
    </tr>
    <tr>
      <th>KMeans</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>196</td>
      <td>45</td>
      <td>241</td>
    </tr>
    <tr>
      <th>1</th>
      <td>6</td>
      <td>143</td>
      <td>149</td>
    </tr>
    <tr>
      <th>All</th>
      <td>202</td>
      <td>188</td>
      <td>390</td>
    </tr>
  </tbody>
</table>
</div>



```python
pca_2d = PCA(n_components=2).fit(X_mat["original"])
coords_2d = pca_2d.transform(X_mat["original"])
var_pc1, var_pc2 = pca_2d.explained_variance_ratio_ * 100

fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), sharex=True, sharey=True)
paleta_cl = sns.color_palette("tab10", n_colors=K_ELEGIDO)

for ax, labels, titulo in [
    (axes[0], lab_km, f"KMeans (k={K_ELEGIDO}, espacio='{ESPACIO_ELEGIDO}')"),
    (axes[1], lab_wd, f"Ward (k={K_ELEGIDO}, espacio='{ESPACIO_ELEGIDO}')"),
]:
    for c in range(K_ELEGIDO):
        mask = labels == c
        ax.scatter(
            coords_2d[mask, 0], coords_2d[mask, 1],
            s=30, alpha=0.72, color=paleta_cl[c],
            label=f"Clúster {c} (n={mask.sum()})",
        )
        cx, cy = coords_2d[mask].mean(axis=0)
        ax.scatter(cx, cy, s=160, marker="X", color=paleta_cl[c], edgecolor="black", linewidth=1.2)

    ax.set_xlabel(f"PC1 ({var_pc1:.1f}% varianza explicada)")
    ax.set_ylabel(f"PC2 ({var_pc2:.1f}% varianza explicada)")
    ax.set_title(titulo)
    ax.legend(fontsize=8.2)

fig.suptitle(
    f"Proyección PCA 2D ({var_pc1 + var_pc2:.1f}% varianza acumulada; 29 vars originales estandarizadas)",
    fontsize=12,
)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.show()

df_perfil = pd.DataFrame(X_mat["original"], columns=cols_29)
perfil_km = df_perfil.assign(cluster=lab_km).groupby("cluster").mean().T
perfil_wd = df_perfil.assign(cluster=lab_wd).groupby("cluster").mean().T

orden_vars = perfil_km.std(axis=1).sort_values(ascending=False).index
vmax_hm = float(min(2.5, max(perfil_km.abs().to_numpy().max(), perfil_wd.abs().to_numpy().max())))

fig, axes = plt.subplots(1, 2, figsize=(12.8, 9.6), sharey=True)
for ax, perfil, titulo in [
    (axes[0], perfil_km.loc[orden_vars], "KMeans — Media estandarizada (z)"),
    (axes[1], perfil_wd.loc[orden_vars], "Ward — Media estandarizada (z)"),
]:
    sns.heatmap(
        perfil, cmap="coolwarm", center=0, vmin=-vmax_hm, vmax=vmax_hm,
        annot=True, fmt=".2f", annot_kws={"size": 7.5}, linewidths=0.3,
        cbar_kws={"label": "Media z-score"}, ax=ax,
    )
    ax.set_xlabel("Clúster")
    ax.set_ylabel("Descriptor molecular (29 vars post-DataCleaner)")
    ax.set_title(titulo)

fig.suptitle(f"Perfil químico de los grupos (agrupamiento en '{ESPACIO_ELEGIDO}', k={K_ELEGIDO})", fontsize=12.5)
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.show()
```


    
![png](5_2_bonus_clustering_files/5_2_bonus_clustering_11_0.png)
    



    
![png](5_2_bonus_clustering_files/5_2_bonus_clustering_11_1.png)
    



```python
def resumen_silueta(dmat, labels, nombre_metodo):
    sil_pts = silhouette_samples(dmat, labels, metric="precomputed")
    filas = []
    for c in range(K_ELEGIDO):
        s_c = sil_pts[labels == c]
        filas.append({
            "metodo": nombre_metodo,
            "cluster": c,
            "n": len(s_c),
            "%": len(s_c) / len(labels) * 100,
            "sil_media": float(s_c.mean()),
            "sil_mediana": float(np.median(s_c)),
            "%_sil_negativa": float((s_c < 0).mean() * 100),
        })
    return pd.DataFrame(filas), sil_pts

tab_sil_km, sil_km = resumen_silueta(dmat_sel, lab_km, "KMeans")
tab_sil_wd, sil_wd = resumen_silueta(dmat_sel, lab_wd, "Ward")
display(pd.concat([tab_sil_km, tab_sil_wd], ignore_index=True).round(4))

fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), sharex=True)
for ax, labels, sil_pts, titulo in [
    (axes[0], lab_km, sil_km, f"KMeans (silueta media = {sil_km.mean():.3f})"),
    (axes[1], lab_wd, sil_wd, f"Ward (silueta media = {sil_wd.mean():.3f})"),
]:
    y_lower = 10
    for c in range(K_ELEGIDO):
        vals = np.sort(sil_pts[labels == c])
        size_c = len(vals)
        y_upper = y_lower + size_c
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, vals, facecolor=paleta_cl[c], edgecolor=paleta_cl[c], alpha=0.8)
        ax.text(-0.08, y_lower + 0.5 * size_c, str(c), fontsize=9, fontweight="bold")
        y_lower = y_upper + 10

    ax.axvline(sil_pts.mean(), color="red", linestyle="--", linewidth=1.2, label="Silueta media global")
    ax.axvline(0, color="black", linestyle=":", linewidth=0.9)
    ax.set_xlabel("Coeficiente de silueta")
    ax.set_ylabel("Moléculas ordenadas por clúster")
    ax.set_title(titulo)
    ax.set_yticks([])
    ax.set_xlim(-0.25, 0.65)
    ax.legend(fontsize=8.2)

fig.suptitle(f"Diagrama de silueta por clúster — espacio '{ESPACIO_ELEGIDO}', k={K_ELEGIDO}", fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.94])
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
      <th>metodo</th>
      <th>cluster</th>
      <th>n</th>
      <th>%</th>
      <th>sil_media</th>
      <th>sil_mediana</th>
      <th>%_sil_negativa</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>KMeans</td>
      <td>0</td>
      <td>241</td>
      <td>61.7949</td>
      <td>0.2073</td>
      <td>0.2276</td>
      <td>5.3942</td>
    </tr>
    <tr>
      <th>1</th>
      <td>KMeans</td>
      <td>1</td>
      <td>149</td>
      <td>38.2051</td>
      <td>0.2903</td>
      <td>0.3071</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Ward</td>
      <td>0</td>
      <td>202</td>
      <td>51.7949</td>
      <td>0.2105</td>
      <td>0.2362</td>
      <td>4.4554</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Ward</td>
      <td>1</td>
      <td>188</td>
      <td>48.2051</td>
      <td>0.1957</td>
      <td>0.2345</td>
      <td>13.8298</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](5_2_bonus_clustering_files/5_2_bonus_clustering_12_1.png)
    



```python
N_SEEDS = 30
N_SUB = 50
FRAC_SUB = 0.80
rng = np.random.default_rng(RANDOM_STATE)
n_total = len(mat_sel)
n_sub = int(n_total * FRAC_SUB)

# 1. Sensibilidad a la inicialización en KMeans (n_init=1 vs n_init=50)
ari_km_init1 = [
    adjusted_rand_score(lab_km, KMeans(n_clusters=K_ELEGIDO, n_init=1, random_state=s).fit_predict(mat_sel))
    for s in range(N_SEEDS)
]
ari_km_init50 = [
    adjusted_rand_score(lab_km, KMeans(n_clusters=K_ELEGIDO, n_init=50, random_state=s).fit_predict(mat_sel))
    for s in range(N_SEEDS)
]

# 2. Estabilidad por submuestreo sin reemplazo (80%) en KMeans y Ward sobre la matriz preprocesada
ari_km_sub, ari_wd_sub = [], []
for i in range(N_SUB):
    idx = rng.choice(n_total, size=n_sub, replace=False)
    X_sub = mat_sel[idx]
    lab_km_s = KMeans(n_clusters=K_ELEGIDO, n_init=20, random_state=RANDOM_STATE + i).fit_predict(X_sub)
    lab_wd_s = AgglomerativeClustering(n_clusters=K_ELEGIDO, linkage="ward").fit_predict(X_sub)
    ari_km_sub.append(adjusted_rand_score(lab_km[idx], lab_km_s))
    ari_wd_sub.append(adjusted_rand_score(lab_wd[idx], lab_wd_s))

pruebas_ari = {
    "KMeans (init, n_init=1)": ari_km_init1,
    "KMeans (init, n_init=50)": ari_km_init50,
    "KMeans (submuestreo 80%)": ari_km_sub,
    "Ward (submuestreo 80%)": ari_wd_sub,
}

estab_long = pd.DataFrame([
    {"prueba": nombre, "ARI": val}
    for nombre, vals in pruebas_ari.items()
    for val in vals
])

res_estab = (
    estab_long.groupby("prueba", sort=False)["ARI"]
    .agg(count="count", mean="mean", std="std", min="min", mediana="median", max="max")
)
display(res_estab.round(4))

orden_pruebas = list(pruebas_ari.keys())
fig, ax = plt.subplots(figsize=(10.5, 4.6))
sns.boxplot(
    data=estab_long, x="prueba", y="ARI", order=orden_pruebas,
    color="#a8dadc", showfliers=False, ax=ax,
)
sns.stripplot(
    data=estab_long, x="prueba", y="ARI", order=orden_pruebas,
    color="#2b5c8f", alpha=0.55, size=3.8, ax=ax,
)
ax.axhline(ari_final, color="#e07a5f", linestyle="--", linewidth=1.3, label=f"ARI KMeans vs. Ward ({ari_final:.3f})")
ax.set_ylim(-0.05, 1.05)
ax.set_xlabel("Prueba de estabilidad")
ax.set_ylabel("Adjusted Rand Index (ARI)")
ax.set_title(f"Estabilidad del agrupamiento (espacio='{ESPACIO_ELEGIDO}', k={K_ELEGIDO})")
ax.tick_params(axis="x", rotation=10)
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
      <th>count</th>
      <th>mean</th>
      <th>std</th>
      <th>min</th>
      <th>mediana</th>
      <th>max</th>
    </tr>
    <tr>
      <th>prueba</th>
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
      <th>KMeans (init, n_init=1)</th>
      <td>30</td>
      <td>1.0000</td>
      <td>0.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
    </tr>
    <tr>
      <th>KMeans (init, n_init=50)</th>
      <td>30</td>
      <td>1.0000</td>
      <td>0.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
    </tr>
    <tr>
      <th>KMeans (submuestreo 80%)</th>
      <td>50</td>
      <td>0.9916</td>
      <td>0.0151</td>
      <td>0.9118</td>
      <td>1.0000</td>
      <td>1.0000</td>
    </tr>
    <tr>
      <th>Ward (submuestreo 80%)</th>
      <td>50</td>
      <td>0.4788</td>
      <td>0.1298</td>
      <td>0.2232</td>
      <td>0.4645</td>
      <td>0.7933</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](5_2_bonus_clustering_files/5_2_bonus_clustering_13_1.png)
    


## 3. Comparación posterior de `pIC50` entre grupos

Reintroducimos `y_post` (`pIC50`) de forma estrictamente *post-hoc* para evaluar si los grupos difieren en potencia. El contraste de Kruskal-Wallis se reporta solo como apoyo exploratorio, pues los clústeres se ajustaron sobre estas mismas 390 moléculas.


```python
def tabla_pic50(labels, nombre_metodo):
    df_tmp = pd.DataFrame({"cluster": labels, "pIC50": y_post.to_numpy()})
    g = df_tmp.groupby("cluster")["pIC50"]
    tab = pd.DataFrame({
        "metodo": nombre_metodo,
        "n": g.count(),
        "%": g.count() / len(df_tmp) * 100,
        "media": g.mean(),
        "std": g.std(),
        "mediana": g.median(),
        "Q1": g.quantile(0.25),
        "Q3": g.quantile(0.75),
        "IQR": g.quantile(0.75) - g.quantile(0.25),
        "min": g.min(),
        "max": g.max(),
    }).reset_index()

    grupos_y = [grp.to_numpy() for _, grp in g]
    h_stat, p_kw = stats.kruskal(*grupos_y)
    k_act = len(grupos_y)
    eta2_h = max(0.0, (h_stat - k_act + 1) / (len(df_tmp) - k_act))
    print(f"{nombre_metodo} — Kruskal-Wallis (exploratorio): H={h_stat:.3f}, p={p_kw:.4g}, eta²_H={eta2_h:.3f}")
    return tab, df_tmp

tab_y_km, df_y_km = tabla_pic50(lab_km, "KMeans")
tab_y_wd, df_y_wd = tabla_pic50(lab_wd, "Ward")
display(pd.concat([tab_y_km, tab_y_wd], ignore_index=True).round(4))

fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), sharey=True)
media_global = y_post.mean()

for ax, df_tmp, titulo in [
    (axes[0], df_y_km, f"KMeans (k={K_ELEGIDO})"),
    (axes[1], df_y_wd, f"Ward (k={K_ELEGIDO})"),
]:
    sns.boxplot(
        data=df_tmp, x="cluster", y="pIC50", hue="cluster",
        palette=paleta_cl, legend=False, showfliers=False, width=0.55, ax=ax,
    )
    sns.stripplot(
        data=df_tmp, x="cluster", y="pIC50",
        color=".22", alpha=0.50, size=3.4, jitter=0.22, ax=ax,
    )
    ax.axhline(media_global, color="red", linestyle="--", linewidth=1.1, label=f"Media global ({media_global:.2f})")
    ax.set_xlabel("Clúster")
    ax.set_ylabel("pIC50 (análisis posterior)")
    ax.set_title(titulo)
    ax.legend(fontsize=8.2)

fig.suptitle(f"Distribución posterior de pIC50 por clúster — espacio '{ESPACIO_ELEGIDO}', k={K_ELEGIDO}", fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.show()
```

    KMeans — Kruskal-Wallis (exploratorio): H=6.148, p=0.01316, eta²_H=0.013
    Ward — Kruskal-Wallis (exploratorio): H=0.323, p=0.5699, eta²_H=0.000
    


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
      <th>cluster</th>
      <th>metodo</th>
      <th>n</th>
      <th>%</th>
      <th>media</th>
      <th>std</th>
      <th>mediana</th>
      <th>Q1</th>
      <th>Q3</th>
      <th>IQR</th>
      <th>min</th>
      <th>max</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0</td>
      <td>KMeans</td>
      <td>241</td>
      <td>61.7949</td>
      <td>6.4972</td>
      <td>1.0312</td>
      <td>6.4260</td>
      <td>5.8182</td>
      <td>7.0863</td>
      <td>1.2681</td>
      <td>4.0177</td>
      <td>9.0000</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>KMeans</td>
      <td>149</td>
      <td>38.2051</td>
      <td>6.2294</td>
      <td>1.2447</td>
      <td>6.0070</td>
      <td>5.3010</td>
      <td>7.1549</td>
      <td>1.8539</td>
      <td>4.0410</td>
      <td>9.5229</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>Ward</td>
      <td>202</td>
      <td>51.7949</td>
      <td>6.4101</td>
      <td>0.9849</td>
      <td>6.3926</td>
      <td>5.7809</td>
      <td>6.9913</td>
      <td>1.2105</td>
      <td>4.0177</td>
      <td>8.6990</td>
    </tr>
    <tr>
      <th>3</th>
      <td>1</td>
      <td>Ward</td>
      <td>188</td>
      <td>48.2051</td>
      <td>6.3786</td>
      <td>1.2582</td>
      <td>6.2292</td>
      <td>5.3934</td>
      <td>7.3010</td>
      <td>1.9076</td>
      <td>4.0410</td>
      <td>9.5229</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](5_2_bonus_clustering_files/5_2_bonus_clustering_15_2.png)
    

