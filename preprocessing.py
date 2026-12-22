"""Preprocesamiento de los descriptores moleculares (apartado 1).

DataCleaner corrige y completa descriptores a partir de las relaciones entre ellos.
crear_pipeline construye el pipeline de preprocesamiento definitivo.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class DataCleaner(BaseEstimator, TransformerMixin):
    """Corrige y completa descriptores usando relaciones entre ellos.

    Reglas por fila (no dependen de los datos de entrenamiento):
      1. Si falta un valor de una suma exacta (total = a + b), se calcula con los otros dos.
      2. Si falta MW y existe HeavyAtomMolWt, MW = HeavyAtomMolWt * 100.
      3. Se marcan como NaN los valores incoherentes con su descriptor "copia"
         (LogP frente a SlogP_VSA8, TPSA frente a PEOE_VSA4) y los RotatableBonds >= HeavyAtoms.

    Regla ajustada en fit (solo con los datos de entrenamiento):
      4. Los NaN restantes de LogP, TPSA y MW se estiman con la recta de regresión
         de SlogP_VSA8, PEOE_VSA4 y ExactMW respectivamente.

    Al final se eliminan los descriptores duplicados (COLUMNAS_DUPLICADAS).
    Requiere un DataFrame de pandas como entrada.
    """

    # (total, parte_a, parte_b): total = parte_a + parte_b
    SUMAS_EXACTAS = [
        ("HeavyAtoms", "AtomC", "HeteroAtoms"),
        ("NOCount", "AtomN", "AtomO"),
        ("Rings", "AromaticRings", "AliphaticRings"),
    ]
    # (descriptor_origen, descriptor_a_completar): se ajusta destino = m * origen + b
    PARES_LINEALES = [
        ("SlogP_VSA8", "LogP"),
        ("PEOE_VSA4", "TPSA"),
        ("ExactMW", "MW"),
    ]
    COLUMNAS_DUPLICADAS = ["HeavyAtomMolWt", "SlogP_VSA8", "PEOE_VSA4"]

    def __init__(self, tol_logp=1.0, tol_tpsa=10.0):
        # Diferencia máxima admitida entre cada descriptor y su "copia"
        self.tol_logp = tol_logp
        self.tol_tpsa = tol_tpsa

    def _completar_sumas(self, df):
        for total, a, b in self.SUMAS_EXACTAS:
            df[total] = df[total].fillna(df[a] + df[b])
            for faltante, otro in ((a, b), (b, a)):
                resto = df[total] - df[otro]
                # Un conteo no puede ser negativo: si la resta lo es, se deja como NaN
                df[faltante] = df[faltante].fillna(resto.where(resto >= 0))
        return df

    def _recuperar_mw(self, df):
        df["MW"] = df["MW"].fillna(df["HeavyAtomMolWt"] * 100.0)
        return df

    def _invalidar_incoherentes(self, df):
        df.loc[(df["SlogP_VSA8"] - df["LogP"]).abs() > self.tol_logp, "LogP"] = np.nan
        df.loc[(df["PEOE_VSA4"] - df["TPSA"]).abs() > self.tol_tpsa, "TPSA"] = np.nan
        df.loc[df["RotatableBonds"] >= df["HeavyAtoms"], "RotatableBonds"] = np.nan
        return df

    def _aplicar_reglas(self, X):
        df = X.copy()
        df = self._completar_sumas(df)
        df = self._recuperar_mw(df)
        return self._invalidar_incoherentes(df)

    def fit(self, X, y=None):
        df = self._aplicar_reglas(X)
        # Recta destino = m * origen + b, ajustada con las filas donde existen ambos valores
        self.rectas_ = {}
        for origen, destino in self.PARES_LINEALES:
            validas = df[[origen, destino]].dropna()
            m, b = np.polyfit(validas[origen], validas[destino], 1)
            self.rectas_[(origen, destino)] = (float(m), float(b))
        self.feature_names_out_ = [c for c in df.columns if c not in self.COLUMNAS_DUPLICADAS]
        return self

    def transform(self, X):
        df = self._aplicar_reglas(X)
        for origen, destino in self.PARES_LINEALES:
            m, b = self.rectas_[(origen, destino)]
            df[destino] = df[destino].fillna(m * df[origen] + b)
        return df.drop(columns=self.COLUMNAS_DUPLICADAS)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_out_)


def crear_pipeline(modelo=None, imputador=None, escalador=None, pca=None):
    """Pipeline de preprocesamiento definitivo, con modelo opcional al final.

    Sin argumentos devuelve la configuración final:
      DataCleaner -> estandarización -> KNNImputer(5, pesos por distancia) -> estandarización.
    La primera estandarización pone los descriptores en la misma escala para que las
    distancias del KNNImputer no dependan de las unidades. La segunda re-estandariza
    las columnas después de imputar.
    Los argumentos permiten cambiar una sola pieza para comparar alternativas.
    Se ajusta solo con los datos de entrenamiento de cada partición.
    """
    if imputador is None:
        imputador = KNNImputer(n_neighbors=5, weights="distance")
    if escalador is None:
        escalador = StandardScaler()

    pasos = [
        ("limpieza", DataCleaner()),
        ("escalado_imputacion", StandardScaler()),
        ("imputacion", imputador),
        ("escalado_modelo", escalador),
    ]
    if pca is not None:
        pasos.append(("pca", pca))
    if modelo is not None:
        pasos.append(("modelo", modelo))
    return Pipeline(pasos)
