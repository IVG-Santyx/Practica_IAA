"""Utilidades comunes de validación, métricas, residuos y registro de resultados."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, RepeatedKFold, cross_val_predict, cross_validate

RANDOM_STATE = 42
CV = RepeatedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE)
KF_RESIDUOS = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

SCORING = {
    "mse": "neg_mean_squared_error",
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}

CARPETA_RESULTADOS = Path("resultados")


def evaluar_modelo(nombre, pipe, X_data, y_data, cv=CV):
    res = cross_validate(
        pipe, X_data, y_data,
        cv=cv, scoring=SCORING,
        return_train_score=True,
        n_jobs=-1,
    )
    fila = {"modelo": nombre}
    for metrica in ["mse", "rmse", "mae", "r2"]:
        signo = 1.0 if metrica == "r2" else -1.0
        for origen, col in [("train", "train"), ("test", "val")]:
            vals = signo * res[f"{origen}_{metrica}"]
            fila[f"{metrica}_{col}"] = vals.mean()
            fila[f"{metrica}_{col}_std"] = vals.std()
            fila[f"{metrica}_{col}_mediana"] = np.median(vals)
            q1, q3 = np.percentile(vals, [25, 75])
            fila[f"{metrica}_{col}_iqr"] = q3 - q1
    return fila


def tabla_iteraciones(resultados, referencia="Referencia: LinearRegression (base)"):
    df = pd.DataFrame(resultados)
    cols = [
        "modelo",
        "mse_train", "mse_val", "mse_val_std", "mse_val_mediana", "mse_val_iqr",
        "rmse_train", "rmse_val",
        "mae_train", "mae_val",
        "r2_train", "r2_val",
    ]
    df = df[cols].copy()
    if referencia in df["modelo"].values:
        mse_ref = df.loc[df["modelo"] == referencia, "mse_val"].iloc[0]
        df["delta_mse_vs_ref"] = df["mse_val"] - mse_ref
    return df.sort_values("mse_val").reset_index(drop=True)


def guardar_resultados(resultados, nombre_archivo):
    CARPETA_RESULTADOS.mkdir(exist_ok=True)
    ruta = CARPETA_RESULTADOS / nombre_archivo
    pd.DataFrame(resultados).to_csv(ruta, index=False)
    return ruta


def cargar_resultados():
    archivos = sorted(CARPETA_RESULTADOS.glob("*.csv"))
    return pd.concat([pd.read_csv(f) for f in archivos], ignore_index=True)


def graficar_residuos(pipe, titulo, X_data, y_data, cv=KF_RESIDUOS):
    y_pred = cross_val_predict(pipe, X_data, y_data, cv=cv, n_jobs=-1)
    y_real = np.asarray(y_data)
    residuos = y_real - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].scatter(y_real, y_pred, alpha=0.6, s=22, color="#2b5c8f")
    lims = [min(y_real.min(), y_pred.min()), max(y_real.max(), y_pred.max())]
    axes[0].plot(lims, lims, "k--", linewidth=1, label="Predicción exacta (y = x)")
    axes[0].set_xlabel("pIC50 real")
    axes[0].set_ylabel("pIC50 predicho (KFold 5)")
    axes[0].set_title(f"{titulo}: real vs predicho")
    axes[0].legend()

    axes[1].scatter(y_pred, residuos, alpha=0.6, s=22, color="#e07a5f")
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set_xlabel("pIC50 predicho (KFold 5)")
    axes[1].set_ylabel("Residuo (real - predicho)")
    axes[1].set_title(f"{titulo}: residuos vs predicciones")

    plt.tight_layout()
    plt.show()


def comprobar_estabilidad(pipe, X_data, y_data, ids=None, n_reps=5, seed=RANDOM_STATE):
    preds = np.array([
        cross_val_predict(
            pipe, X_data, y_data,
            cv=KFold(n_splits=5, shuffle=True, random_state=seed + r),
            n_jobs=-1,
        )
        for r in range(n_reps)
    ])
    diag = pd.DataFrame({
        "molecule_id": ids.values if ids is not None else np.arange(len(y_data)),
        "pIC50_real": np.asarray(y_data),
        "pred_mediana": np.median(preds, axis=0),
        "pred_std": preds.std(axis=0, ddof=1),
        "pred_rango": preds.max(axis=0) - preds.min(axis=0),
    })
    return diag.sort_values("pred_std", ascending=False)