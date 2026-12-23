"""Regresión lineal propia mediante descenso del gradiente (apartado 2.2).

Basada en LinearRegressionGD del Laboratorio 7, adaptada para:
  - Separar actualización de sesgo (w_[0]) y pesos (w_[1:]).
  - Normalizar el gradiente por el tamaño del lote (función de coste MSE).
  - Soportar full-batch (batch_size=None) y mini-batch / SGD (batch_size=int).
  - Ser compatible con Pipeline, clone y cross_validate de scikit-learn.
"""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class LinearRegressionGD(BaseEstimator, RegressorMixin):
    """Regresión lineal ajustada por descenso del gradiente (batch o mini-batch).

    Minimiza el error cuadrático medio (MSE):
        J(b, w) = (1 / m) * sum((y_i - (X_i @ w + b))^2)

    Parámetros
    ----------
    lr : float, default=0.01
        Tasa de aprendizaje.
    n_iter : int, default=1000
        Número de épocas (pasadas completas sobre el conjunto de entrenamiento).
    batch_size : int o None, default=None
        Tamaño del lote. None usa todo el conjunto (full-batch); 1 equivale a SGD.
    random_state : int o None, default=42
        Semilla para barajar las muestras al inicio de cada época en mini-batch.

    Atributos (tras fit)
    --------------------
    w_ : ndarray de forma (n_features + 1,)
        Parámetros ajustados: w_[0] es el sesgo y w_[1:] los pesos.
    intercept_ : float
        Término independiente (igual a w_[0], alias estándar de scikit-learn).
    coef_ : ndarray de forma (n_features,)
        Coeficientes de las variables (igual a w_[1:], alias estándar).
    cost_ : list of float
        MSE sobre todo el conjunto de entrenamiento al final de cada época.
    diverged_ : bool
        True si el coste o los pesos dejaron de ser finitos (overflow/NaN).
    n_iter_ : int
        Número de épocas efectivamente completadas.
    """

    def __init__(self, lr=0.01, n_iter=1000, batch_size=None, random_state=42):
        self.lr = lr
        self.n_iter = n_iter
        self.batch_size = batch_size
        self.random_state = random_state

    def _actualizar(self, X_batch, y_batch):
        """Aplica un paso de descenso del gradiente sobre un lote."""
        errors = y_batch - self.net_input(X_batch)
        m = len(y_batch)
        factor = 2.0 * self.lr / m
        self.w_[1:] += factor * errors.dot(X_batch)
        self.w_[0] += factor * errors.sum()

    def _mse(self, X, y):
        errors = y - self.net_input(X)
        return float(np.mean(errors ** 2))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()

        if X.ndim != 2:
            raise ValueError(f"X debe ser 2D, recibido shape={X.shape}")
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X e y tienen distinto número de filas: {X.shape[0]} vs {y.shape[0]}"
            )

        n_samples, n_features = X.shape
        self.w_ = np.zeros(n_features + 1, dtype=float)
        self.cost_ = []
        self.diverged_ = False

        usar_mini_batch = self.batch_size is not None and self.batch_size < n_samples
        rng = np.random.default_rng(self.random_state)

        for _ in range(self.n_iter):
            if usar_mini_batch:
                indices = rng.permutation(n_samples)
                for start in range(0, n_samples, self.batch_size):
                    idx = indices[start:start + self.batch_size]
                    self._actualizar(X[idx], y[idx])
                    if not np.all(np.isfinite(self.w_)):
                        self.diverged_ = True
                        break
            else:
                self._actualizar(X, y)
                if not np.all(np.isfinite(self.w_)):
                    self.diverged_ = True

            if self.diverged_:
                break

            cost = self._mse(X, y)
            if not np.isfinite(cost):
                self.diverged_ = True
                break
            self.cost_.append(cost)

        self.intercept_ = float(self.w_[0])
        self.coef_ = self.w_[1:].copy()
        self.n_features_in_ = n_features
        self.n_iter_ = len(self.cost_)
        return self

    def net_input(self, X):
        """Calcula la combinación lineal X @ w_[1:] + w_[0]."""
        return np.dot(X, self.w_[1:]) + self.w_[0]

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return self.net_input(X)
