"""Point d'entrée : construit des systèmes de diagnostic avec le Builder."""
import sys
from pathlib import Path

from core import LogisticRegression, NeuralNetwork
from pipeline import Trainer
from app.api import FEATURES, diagnose_endpoint


def show(name, system):
    print(f"\n[{name}]")
    for k, v in system.metrics.items():
        print(f"  {k}: {v if isinstance(v, tuple) else round(v, 3)}")


if __name__ == "__main__":
    DATA = Path(__file__).parent / "data" / "patient_data.csv"
    trainer = Trainer()

    systems = {
        "LogReg": trainer.build_system(DATA, LogisticRegression()),
        "NN": trainer.build_system(DATA, NeuralNetwork()),
    }
    for name, system in systems.items():
        show(name, system)

    sick = dict(zip(FEATURES, [60, 39.0, 1, 1, 1, 1, 91.0, 4.8, 55.0]))
    healthy = dict(zip(FEATURES, [30, 36.8, 0, 0, 0, 0, 98.0, 7.0, 4.0]))
    for name, system in systems.items():
        print(f"\n{name} -> patient fiévreux : {diagnose_endpoint(system, sick)['diagnosis']}"
              f" | patient sain : {diagnose_endpoint(system, healthy)['diagnosis']}")

    if "--cli" in sys.argv:
        from app.interface_clinique import run
        run(systems["NN"])