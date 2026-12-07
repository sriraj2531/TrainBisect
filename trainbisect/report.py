from dataclasses import dataclass, asdict
from pathlib import Path
import json

from .bisect import BisectionResult
from .schemas import TrainingMetrics, AnomalyReport


@dataclass    # 	Automatically generates the constructor and other common methods.
class DiagnosticReport:
    """Store the diagnostic information of a training failure."""

    metrics: TrainingMetrics  # Stores the training metrics collected during the detected failure.
    anomalies: list[AnomalyReport]  # Stores all anomalies detected during that step.
    localization: BisectionResult  #  Stores the results produced by the bisection engine.

    def to_dict(self):  #  Converts the report into a serializable dictionary.
        """Convert the diagnostic report into a dictionary."""

        return {
            "run_id": self.metrics.run_id,
            "detected_step": self.metrics.step,
            "metrics": self.metrics.to_dict(),
            "anomalies": [
                anomaly.to_dict()
                for anomaly in self.anomalies
            ],
            "localization": asdict(self.localization),
        }
 
    def save(self, path):   #  Exports the report to a JSON file.
        """Save the diagnostic report as a JSON file."""

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        path.write_text(
            json.dumps(
                self.to_dict(),
                indent=2,
                allow_nan=False
            ) + "\n",
            encoding="utf-8"
        )

        return path