import pandas as pd
import numpy as np
import logging
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_percentage_error
from models.feature_engineering import EnsembleFeatureEngineer

import warnings
warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)


class EnsembleForecaster:
    """
    High-accuracy ensemble forecaster that learns per-entity models
    and maintains consistent feature transformations using EnsembleFeatureEngineer.
    """

    def __init__(self, company_id: int):
        self.company_id = company_id
        self.entity_models = {}     # {entity_id: {model_name: model_instance}}
        self.scalers = {}           # {entity_id: StandardScaler}
        self.label_encoders = {}    # {col: LabelEncoder}
        self.calibrators = {}       # {entity_id: IsotonicRegression}
        self.best_weights = {}      # {entity_id: [rf_w, gbm_w, ridge_w]}
        self.trained = False

        # Our reusable feature generator
        self.fe = EnsembleFeatureEngineer(lags=(1, 2, 3, 4, 6), rolling_window=3)

    # -------------------------------------------------------------------
    # Data Preparation
    # -------------------------------------------------------------------
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Basic outlier and missing-value cleaning."""
        df = df.copy()
        df = df.sort_values(["entity_id", "timestamp"])
        df["spend_amount"] = df.groupby("entity_id")["spend_amount"].transform(
            lambda x: x.interpolate(method="linear").fillna(method="bfill").fillna(method="ffill")
        )

        for eid in df["entity_id"].unique():
            mask = df["entity_id"] == eid
            values = df.loc[mask, "spend_amount"]
            mean, std = values.mean(), values.std()
            outlier_mask = (values > mean + 3 * std) | (values < mean - 3 * std)
            df.loc[mask & outlier_mask, "spend_amount"] = mean
        return df

    def _encode_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode object/string columns consistently."""
        df = df.copy()
        cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
        if not cat_cols:
            return df

        for col in cat_cols:
            le = self.label_encoders.get(col, LabelEncoder())
            try:
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            except Exception as e:
                logger.warning(f"⚠️ Encoding failed for {col}: {e}")
                df[col] = 0
        return df

    # -------------------------------------------------------------------
    # Training
    # -------------------------------------------------------------------
    def train_ensemble(self, df: pd.DataFrame):
        """Train per-entity ensemble models with consistent data types"""
        logger.info("🎯 Starting EnsembleForecaster training for company %s", self.company_id)

        df = self.clean_data(df)
        df = self.fe.create_features(df)
        df = self._encode_categoricals(df)

        # === FIX: Ensure consistent entity ID data type ===
        df['entity_id'] = df['entity_id'].astype(str)

        entities = sorted(df['entity_id'].unique(), key=lambda x: int(x))
        logger.info(f"🔍 TRAINING DEBUG: Entity IDs converted to {type(df['entity_id'].iloc[0])}")

        feature_cols = [
            c for c in df.columns if c not in ["entity_id", "timestamp", "spend_amount", "company_id"]
        ]

        if not feature_cols:
            raise ValueError("No usable features found after preprocessing.")

        total_entities = df["entity_id"].nunique()
        logger.info("📊 Training models for %d entities...", total_entities)

        for entity_id in entities:
            # entity_id is now guaranteed to be string
            subset = df[df["entity_id"] == entity_id]
            if len(subset) < 5:
                logger.debug(f"Skipping entity {entity_id}: insufficient data ({len(subset)})")
                continue

            X = subset[feature_cols].to_numpy(dtype=float)
            y = subset["spend_amount"].astype(float).to_numpy()

            X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)

            scaler = StandardScaler()
            try:
                X_scaled = scaler.fit_transform(X)
            except Exception as e:
                logger.error(f"⚠️ Scaling failed for entity {entity_id}: {e}")
                continue

            models = {
                "rf": RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42),
                "gbm": GradientBoostingRegressor(n_estimators=200, max_depth=6, random_state=42),
                "ridge": Ridge(alpha=1.0),
            }

            trained_models = {}
            for name, model in models.items():
                try:
                    model.fit(X_scaled, y)
                    trained_models[name] = model
                except Exception as e:
                    logger.warning(f"⚠️ Model {name} failed for entity {entity_id}: {e}")

            if trained_models:
                # === FIX: Store with consistent string keys ===
                self.entity_models[entity_id] = trained_models
                self.scalers[entity_id] = scaler

        self.trained = True
        logger.info("✅ Ensemble training complete. Entities trained: %d/%d",
                    len(self.entity_models), total_entities)
        
        # === DEBUG: Verify storage ===
        logger.info(f"🔍 TRAINING DEBUG: Stored {len(self.entity_models)} entities as {type(list(self.entity_models.keys())[0])}")
    # -------------------------------------------------------------------
    # Cross-validation (optional tuning)
    # -------------------------------------------------------------------
    def cross_validate_tune(self, df: pd.DataFrame):
        """Tune blending weights for better ensemble accuracy."""
        logger.info("🔧 Starting cross-validation tuning...")
        df = self.fe.create_features(self.clean_data(df))
        df = self._encode_categoricals(df)

        feature_cols = [
            c for c in df.columns if c not in ["entity_id", "timestamp", "spend_amount", "company_id"]
        ]
        tscv = TimeSeriesSplit(n_splits=3)

        for eid in self.entity_models.keys():
            sub = df[df["entity_id"] == eid]
            if len(sub) < 15:
                continue

            X = sub[feature_cols].to_numpy(dtype=float)
            y = sub["spend_amount"].astype(float).to_numpy()
            X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)

            scaler = self.scalers.get(eid)
            if not scaler:
                continue

            best_score = np.inf
            best_w = [0.4, 0.4, 0.2]

            for w in [
                [0.5, 0.3, 0.2],
                [0.4, 0.4, 0.2],
                [0.33, 0.33, 0.34],
                [0.6, 0.3, 0.1],
            ]:
                scores = []
                for train_idx, val_idx in tscv.split(X):
                    Xtr, Xv = X[train_idx], X[val_idx]
                    ytr, yv = y[train_idx], y[val_idx]
                    Xtr_s, Xv_s = scaler.fit_transform(Xtr), scaler.transform(Xv)

                    preds = []
                    for name, model in self.entity_models[eid].items():
                        try:
                            model.fit(Xtr_s, ytr)
                            preds.append(model.predict(Xv_s))
                        except Exception as e:
                            logger.warning(f"⚠️ {name} CV failed for entity {eid}: {e}")

                    if len(preds) == 3:
                        ens = w[0] * preds[0] + w[1] * preds[1] + w[2] * preds[2]
                        score = mean_absolute_percentage_error(yv, ens)
                        scores.append(score)
                if scores:
                    avg = np.mean(scores)
                    if avg < best_score:
                        best_score, best_w = avg, w

            self.best_weights[eid] = best_w
            logger.info("Entity %s tuned weights: %s (MAPE %.3f)", eid, best_w, best_score)

        logger.info("✅ Cross-validation tuning complete.")

    # -------------------------------------------------------------------
    # Prediction
    # -------------------------------------------------------------------
    def predict(self, df: pd.DataFrame, periods: int = 4) -> dict:
        """Generate ensemble forecasts for each entity with consistent data types"""
        if not self.trained or not self.entity_models:
            raise ValueError("Model not trained. Train before predicting.")

        df = self.fe.create_features(df)
        df = self._encode_categoricals(df)
        
        # === FIX: Convert to string AND sort numerically ===
        df['entity_id'] = df['entity_id'].astype(str)
        
        # Force numeric sorting instead of string sorting
        entities = sorted(df['entity_id'].unique(), key=lambda x: int(x))
        logger.info(f"🔍 PREDICTION DEBUG: Numerically sorted entities: {entities[:10]}")
        
        df = df.sort_values(["entity_id", "timestamp"])

        feature_cols = [
            c for c in df.columns if c not in ["entity_id", "timestamp", "spend_amount", "company_id"]
        ]

        results = {}
        successful_predictions = 0
        failed_predictions = 0
        
        # Use numerically sorted entities
        for eid in entities:
            subset = df[df["entity_id"] == eid]
            if len(subset) == 0:
                failed_predictions += 1
                continue

            X = subset[feature_cols].to_numpy(dtype=float)
            X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)

            scaler = self.scalers.get(eid)
            if not scaler:
                logger.warning(f"⚠️ No scaler for entity {eid}, skipping.")
                results[eid] = [0.0] * periods
                failed_predictions += 1
                continue

            try:
                Xs = scaler.transform(X)
            except Exception as e:
                logger.warning(f"⚠️ Scaling failed for entity {eid}: {e}")
                results[eid] = [0.0] * periods
                failed_predictions += 1
                continue

            preds = []
            entity_models = self.entity_models.get(eid, {})
            for name, model in entity_models.items():
                try:
                    preds.append(model.predict(Xs))
                except Exception as e:
                    logger.warning(f"⚠️ Model {name} failed for entity {eid}: {e}")

            if preds:
                preds = np.array(preds)
                weights = self.best_weights.get(eid, [1/len(preds)] * len(preds))
                ensemble_pred = np.average(preds, axis=0, weights=weights)
                results[eid] = ensemble_pred[-periods:].tolist()
                successful_predictions += 1
            else:
                results[eid] = [0.0] * periods
                failed_predictions += 1

        logger.info("📈 Generated forecasts for %d entities (%d successful, %d failed)", 
                    len(results), successful_predictions, failed_predictions)
        return results
    # -------------------------------------------------------------------
    # Calibration (optional)
    # -------------------------------------------------------------------
    def calibrate_predictions(self, df: pd.DataFrame, predictions: dict) -> dict:
        """Apply isotonic regression calibration."""
        calibrated = {}
        for eid, preds in predictions.items():
            sub = df[df["entity_id"] == int(eid)]
            if len(sub) < 8:
                calibrated[eid] = preds
                continue
            y_true = sub["spend_amount"].values[-len(preds):]
            y_pred = np.array(preds)
            try:
                cal = IsotonicRegression(out_of_bounds="clip")
                cal.fit(y_pred, y_true)
                calibrated[eid] = cal.transform(y_pred).tolist()
                self.calibrators[eid] = cal
            except Exception as e:
                logger.warning(f"⚠️ Calibration failed for {eid}: {e}")
                calibrated[eid] = preds
        return calibrated

    # -------------------------------------------------------------------
    # Evaluation
    # -------------------------------------------------------------------
    def safe_mape(self, y_true, y_pred):
        """Compute safe MAPE that handles zeros and missing values."""
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        mask = (y_true != 0) & np.isfinite(y_true) & np.isfinite(y_pred)
        if mask.sum() == 0:
            return np.inf
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]))


    def evaluate_accuracy(self, df: pd.DataFrame, preds: dict) -> dict:
        """Compute per-entity accuracy (%) from forecasts."""
        acc = {}
        for eid, p in preds.items():
            try:
                entity_id = int(eid)
                sub = df[df["entity_id"] == entity_id]
                if sub.empty or len(sub) < len(p):
                    acc[eid] = 0.0
                    continue

                actual = sub["spend_amount"].iloc[-len(p):].to_numpy()
                mape = self.safe_mape(actual, p)
                acc[eid] = round(max(0, (1 - mape)) * 100, 2)

            except Exception as e:
                logger.error(f"❌ Accuracy computation failed for entity {eid}: {e}")
                acc[eid] = 0.0

        logger.info(f"📊 Average ensemble accuracy: {np.mean(list(acc.values())):.2f}%")
        return acc