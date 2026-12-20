"""Trainer : Director du pattern Builder.

Il impose l'ORDRE de construction ; le détail de chaque étape
est délégué au VirusModelBuilder.
"""
from .builder import VirusModelBuilder


class Trainer:
    def __init__(self, builder=None):
        self.builder = builder or VirusModelBuilder()

    def build_system(self, data_path, model, scaler=None):
        return (self.builder
                .with_data(data_path)
                .with_preprocessing(scaler)
                .with_model(model)
                .train()
                .evaluate()
                .build())