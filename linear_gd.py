import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class LinearRegressionGD(BaseEstimator, RegressorMixin):

    def __init__(self, lr=0.01, n_iter=1000, batch_size=None, random_state=42):
        self.lr = lr
        self.n_iter = n_iter
        self.batch_size = batch_size
        self.random_state = random_state

    def _actualizar(self, X_batch, y_batch):
        #Aplica un paso de descenso del gradiente sobre un lote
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
        return np.dot(X, self.w_[1:]) + self.w_[0]

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return self.net_input(X)
