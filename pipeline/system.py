"""Produit final du Builder : un système de diagnostic complet et prêt à l'emploi."""
import pickle

from app.api import ClinicalPredictor


class VirusDiagnosisSystem:
    """Regroupe modèle entraîné + prétraitement + métriques + prédicteur."""

    def __init__(self, model, scaler, metrics=None, feature_names=None, threshold=0.5):
        self.model = model
        self.scaler = scaler
        self.metrics = metrics or {}
        self.feature_names = feature_names
        self.predictor = ClinicalPredictor(model, scaler, threshold)

    def diagnose(self, patient_data):
        """Retourne "Infecté" ou "Sain" pour un patient."""
        return self.predictor.diagnose(patient_data)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)