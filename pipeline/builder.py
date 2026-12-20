"""Design pattern Builder : construit pas à pas un VirusDiagnosisSystem."""
from core import Dataset
from utils import Standardizer

from .evaluator import Evaluator
from .system import VirusDiagnosisSystem


class VirusModelBuilder:
    """Chaque méthode réalise UNE étape et retourne self (interface fluide)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._split = None
        self._feature_names = None
        self._scaler = None
        self._model = None
        self._metrics = {}
        self._trained = False
        return self

    # ---- Étapes de construction ----
    def with_data(self, path, test_size=0.2, seed=42):
        dataset = Dataset(path)
        self._feature_names = dataset.feature_names
        self._split = dataset.split(test_size=test_size, seed=seed)
        self._trained = False
        return self

    def with_preprocessing(self, scaler=None):
        self._scaler = scaler if scaler is not None else Standardizer()
        self._trained = False
        return self

    def with_model(self, model):
        self._model = model
        self._trained = False
        return self

    def train(self):
        self._require(self._split, "with_data()")
        self._require(self._scaler, "with_preprocessing()")
        self._require(self._model, "with_model()")
        X_train, _, y_train, _ = self._split
        self._model.fit(self._scaler.fit_transform(X_train), y_train)
        self._trained = True
        return self

    def evaluate(self):
        self._require_trained()
        _, X_test, _, y_test = self._split
        self._metrics = Evaluator(self._model, self._scaler).evaluate(X_test, y_test)
        return self

    # ---- Produit final ----
    def build(self):
        self._require_trained()
        system = VirusDiagnosisSystem(
            self._model, self._scaler,
            metrics=self._metrics, feature_names=self._feature_names,
        )
        self.reset()          # le builder est réutilisable pour un autre système
        return system

    # ---- Vérifications ----
    @staticmethod
    def _require(part, step):
        if part is None:
            raise ValueError(f"Étape manquante : appelez {step} avant.")

    def _require_trained(self):
        if not self._trained:
            raise ValueError("Étape manquante : appelez train() avant.")