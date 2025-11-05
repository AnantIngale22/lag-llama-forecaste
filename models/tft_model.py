# enhanced_tft_model.py (replace entire file)
import torch
import pandas as pd
import numpy as np
import logging
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss, RMSE
try:
    import lightning.pytorch as pl
except ImportError:
    import pytorch_lightning as pl

from models.feature_engineering import PASFeatureEngineer

logger = logging.getLogger(__name__)

class EnhancedTFTForecaster:
    """Stable TFT Forecaster for PAS Forecasting"""
    def __init__(self, company_id: int):
        self.company_id = company_id
        self.model = None
        self.trainer = None
        self.training_dataset = None
        self.is_trained = False
        self.feature_engineer = PASFeatureEngineer()

    def train(self, data: pd.DataFrame, max_epochs: int = 50):
        """Train a Temporal Fusion Transformer on engineered PAS data"""
        logger.info("🧠 Starting TFT training pipeline...")
        df = self.feature_engineer.prepare_features(data)

        # Ensure entity_id is string
        df["entity_id"] = df["entity_id"].astype(str)

        # Build dataset
        try:
            training = TimeSeriesDataSet(
                df[lambda x: x.time_idx <= x.time_idx.max() - 4],
                time_idx="time_idx",
                target="spend_amount",
                group_ids=["entity_id"],
                min_encoder_length=6,
                max_encoder_length=12,
                max_prediction_length=4,
                static_categoricals=["entity_id"],
                time_varying_known_reals=["time_idx"],
                time_varying_unknown_reals=["spend_amount", "spend_amount_mean", "spend_amount_std"],
                target_normalizer=GroupNormalizer(groups=["entity_id"]),
                add_relative_time_idx=True,
                add_target_scales=True,
                add_encoder_length=True,
            )
        except Exception as e:
            logger.error(f"Failed to create TimeSeriesDataSet: {e}")
            raise

        validation = TimeSeriesDataSet.from_dataset(training, df, predict=True, stop_randomization=True)
        train_loader = training.to_dataloader(train=True, batch_size=32, num_workers=0)
        val_loader = validation.to_dataloader(train=False, batch_size=128, num_workers=0)

        # Define TFT model
        self.model = TemporalFusionTransformer.from_dataset(
            training,
            learning_rate=0.005,
            hidden_size=128,
            attention_head_size=8,
            dropout=0.1,
            hidden_continuous_size=64,
            loss=QuantileLoss(),
            logging_metrics=[RMSE()],
        )

        # Train
        self.trainer = pl.Trainer(
            max_epochs=max_epochs,
            accelerator="cpu",
            devices=1,
            enable_checkpointing=False,
            enable_progress_bar=True,
        )

        self.trainer.fit(self.model, train_loader, val_loader)
        self.is_trained = True
        self.training_dataset = training
        logger.info("✅ TFT model training completed successfully")

    def predict(self, data: pd.DataFrame, periods: int = 4):
        """Generate future forecasts"""
        if not self.is_trained:
            raise ValueError("Model must be trained before predicting")

        df = self.feature_engineer.prepare_features(data)
        df["entity_id"] = df["entity_id"].astype(str)

        dataset = TimeSeriesDataSet.from_dataset(self.training_dataset, df, predict=True, stop_randomization=True)
        dataloader = dataset.to_dataloader(train=False, batch_size=1, num_workers=0)

        preds = self.model.predict(dataloader, return_y=False)
        forecasts = preds.cpu().numpy()

        if forecasts.ndim == 2 and forecasts.shape[1] == 7:
            median = forecasts[:, 3].tolist()
            lower = forecasts[:, 1].tolist()
            upper = forecasts[:, 5].tolist()
        else:
            median = forecasts[:, 0].tolist()
            lower = [p * 0.8 for p in median]
            upper = [p * 1.2 for p in median]

        return {
            "point_forecasts": median[:periods],
            "confidence_intervals": {"lower": lower[:periods], "upper": upper[:periods]},
        }
