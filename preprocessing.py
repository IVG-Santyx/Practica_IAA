"""Preprocesamiento de los descriptores moleculares (apartado 1).

DataCleaner corrige y completa descriptores a partir de las relaciones entre ellos.
ImputadorEscalado imputa valores ausentes calculando distancias en escala estandarizada
y devuelve los datos en su escala original.
crear_pipeline construye el pipeline de preprocesamiento definitivo.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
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

    Por defecto elimina al final los descriptores duplicados (COLUMNAS_DUPLICADAS).
    Requiere un DataFrame de pandas como entrada.
    """

    SUMAS_EXACTAS = [
        ("HeavyAtoms", "AtomC", "HeteroAtoms"),
        ("NOCount", "AtomN", "AtomO"),
        ("Rings", "AromaticRings", "AliphaticRings"),
    ]
    PARES_LINEALES = [
        ("SlogP_VSA8", "LogP"),
        ("PEOE_VSA4", "TPSA"),
        ("ExactMW", "MW"),
    ]
    COLUMNAS_DUPLICADAS = ["HeavyAtomMolWt", "SlogP_VSA8", "PEOE_VSA4"]

    def __init__(self, tol_logp=1.0, tol_tpsa=10.0, eliminar_duplicadas=True):
        self.tol_logp = tol_logp
        self.tol_tpsa = tol_tpsa
        self.eliminar_duplicadas = eliminar_duplicadas

    def _completar_sumas(self, df):
        for total, a, b in self.SUMAS_EXACTAS:
            df[total] = df[total].fillna(df[a] + df[b])
            for faltante, otro in ((a, b), (b, a)):
                resto = df[total] - df[otro]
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
        self.rectas_ = {}
        for origen, destino in self.PARES_LINEALES:
            validas = df[[origen, destino]].dropna()
            m, b = np.polyfit(validas[origen], validas[destino], 1)
            self.rectas_[(origen, destino)] = (float(m), float(b))
        if self.eliminar_duplicadas:
            self.feature_names_out_ = [c for c in df.columns if c not in self.COLUMNAS_DUPLICADAS]
        else:
            self.feature_names_out_ = list(df.columns)
        return self

    def transform(self, X):
        df = self._aplicar_reglas(X)
        for origen, destino in self.PARES_LINEALES:
            m, b = self.rectas_[(origen, destino)]
            df[destino] = df[destino].fillna(m * df[origen] + b)
        if self.eliminar_duplicadas:
            return df.drop(columns=self.COLUMNAS_DUPLICADAS)
        return df

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_out_)


class ImputadorEscalado(BaseEstimator, TransformerMixin):
    """Imputa nulos en espacio estandarizado y devuelve los valores en escala original."""

    def __init__(self, imputador=None):
        self.imputador = imputador

    def fit(self, X, y=None):
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X)
        base_imp = (
            KNNImputer(n_neighbors=5, weights="distance")
            if self.imputador is None
            else clone(self.imputador)
        )
        self.imputador_ = base_imp.fit(X_scaled)
        return self

    def transform(self, X):
        X_scaled = self.scaler_.transform(X)
        X_imp_scaled = self.imputador_.transform(X_scaled)
        return self.scaler_.inverse_transform(X_imp_scaled)

    def get_feature_names_out(self, input_features=None):
        return self.scaler_.get_feature_names_out(input_features)


_ESCALADOR_POR_DEFECTO = object()


def crear_pipeline(
    modelo=None,
    imputador=None,
    escalador=_ESCALADOR_POR_DEFECTO,
    pca=None,
    eliminar_duplicadas=True,
):
    """Pipeline de preprocesamiento con modelo opcional al final.

    Flujo por defecto:
      DataCleaner -> ImputadorEscalado (StandardScaler -> KNNImputer -> inverse_transform)
      -> StandardScaler.
    Si escalador=None o escalador="passthrough", se omite el escalado final del modelo,
    pero la imputación sigue calculando distancias en escala estandarizada.
    """
    pasos = [
        ("limpieza", DataCleaner(eliminar_duplicadas=eliminar_duplicadas)),
        ("imputacion", ImputadorEscalado(imputador=imputador)),
    ]

    if escalador is _ESCALADOR_POR_DEFECTO:
        pasos.append(("escalado_modelo", StandardScaler()))
    elif escalador is not None and escalador != "passthrough":
        pasos.append(("escalado_modelo", escalador))

    if pca is not None:
        pasos.append(("pca", pca))
    if modelo is not None:
        pasos.append(("modelo", modelo))
    return Pipeline(pasos)