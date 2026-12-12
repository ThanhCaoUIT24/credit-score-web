"""Model artifact loading and thread-safe CatBoost inference service."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from catboost import CatBoostClassifier

from app.features import transform_for_inference

logger = logging.getLogger(__name__)


class ModelNotReadyError(RuntimeError):
    """Raised when prediction is requested before artifacts are loaded."""


class CreditModelService:
    """Manages CatBoost model lifecycle, metadata, and predictions."""

    def __init__(self, artifact_dir: Path, thread_count: int | None = None) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.thread_count = (
            thread_count
            if thread_count is not None
            else int(os.getenv("CATBOOST_THREADS", "1"))
        )
        self.model: CatBoostClassifier | None = None
        self.metadata: dict[str, Any] | None = None
        self.sample_inputs: list[dict[str, Any]] = []
        self.load_error: str | None = None

    @property
    def is_ready(self) -> bool:
        return self.model is not None and self.metadata is not None

    def load(self) -> None:
        """Load model_metadata.json, .cbm binary model, and optional sample inputs."""
        metadata_path = self.artifact_dir / "model_metadata.json"
        if not metadata_path.exists():
            self.load_error = f"Missing metadata file: {metadata_path}"
            logger.warning(self.load_error)
            return

        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        model_filename = metadata.get("model_file", "credit_score_catboost.cbm")
        model_path = self.artifact_dir / model_filename
        if not model_path.exists():
            self.load_error = f"Missing model file: {model_path}"
            logger.warning(self.load_error)
            return

        model = CatBoostClassifier()
        model.load_model(str(model_path))

        samples_path = self.artifact_dir / "sample_inputs.json"
        sample_inputs: list[dict[str, Any]] = []
        if samples_path.exists():
            with open(samples_path, "r", encoding="utf-8") as f:
                sample_inputs = json.load(f)

        self.metadata = metadata
        self.model = model
        self.sample_inputs = sample_inputs
        self.load_error = None
        logger.info(
            "Loaded CatBoost model v%s from %s (%d features)",
            metadata.get("model_version", "unknown"),
            model_path,
            len(metadata.get("feature_columns", [])),
        )

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run feature engineering and CatBoost inference on a single request."""
        if not self.is_ready:
            raise ModelNotReadyError(self.load_error or "Model artifacts are not loaded.")

        assert self.model is not None and self.metadata is not None
        model_df, financial_summary = transform_for_inference(payload, self.metadata)

        raw_proba = self.model.predict_proba(
            model_df, thread_count=self.thread_count
        )[0]
        classes = [str(c) for c in self.model.classes_]
        probabilities = {cls: round(float(prob), 6) for cls, prob in zip(classes, raw_proba)}
        best_idx = int(raw_proba.argmax())

        return {
            "credit_score": classes[best_idx],
            "confidence": round(float(raw_proba[best_idx]), 6),
            "probabilities": probabilities,
            "financial_summary": financial_summary,
            "model_version": str(self.metadata.get("model_version", "1.0.0")),
        }

    def get_ui_schema(self) -> dict[str, Any]:
        """Return options and stats needed by the frontend form."""
        if not self.is_ready or self.metadata is None:
            raise ModelNotReadyError(self.load_error or "Model artifacts are not loaded.")

        return {
            "model_version": str(self.metadata.get("model_version", "1.0.0")),
            "classes": self.metadata.get("classes", []),
            "loan_vocab": self.metadata.get("loan_vocab", []),
            "categorical_options": self.metadata.get("categorical_options", {}),
            "numeric_summary": self.metadata.get("numeric_summary", {}),
            "validation_metrics": self.metadata.get("validation_metrics", {}),
            "top_features": self.metadata.get("top_features", []),
        }

