import logging
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.ensemble import GradientBoostingRegressor

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

# -----------------------------------------------------------------------------
# Optional Lag-Llama
# -----------------------------------------------------------------------------
try:
    from lag_llama.model.module import LagLlamaModel
    from gluonts.torch.distributions import StudentTOutput
    import torch
    LAG_LLAMA_AVAILABLE = True
    logger.info("✅ Lag-Llama successfully imported")
except Exception as e:
    LAG_LLAMA_AVAILABLE = False
    torch = None
    logger.warning(f"⚠️ Lag-Llama not available: {e}")

# -----------------------------------------------------------------------------
# Optional feature engineering
# -----------------------------------------------------------------------------
try:
    from models.feature_engineering import PASFeatureEngineer
    _HAS_PAS_FE = True
except Exception:
    PASFeatureEngineer = None
    _HAS_PAS_FE = False
    logger.info("ℹ️ PASFeatureEngineer not found; using minimal calendar features")


# =============================================================================
# Forecaster
# =============================================================================
class LagLlamaForecaster:
    """Hybrid forecaster with Lag-Llama + GradientBoosting + enhanced statistical fallback."""

    def __init__(self, company_id, context_length=32, prediction_length=4):
        self.company_id = company_id
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.model = None
        self.entity_series = {}
        self.fallback_models = {}
        self.entity_features = {}
        self.ensemble_weights = {}
        self.bias = {}
        self.is_trained = False
        self.feature_engineer = PASFeatureEngineer() if _HAS_PAS_FE else None
        self.global_feature_columns = []

        logger.info("🚀 LagLlamaForecaster initialized")

    # -------------------------------------------------------------------------
    # Data Preparation
    # -------------------------------------------------------------------------
    def _winsorize(self, s, lower=0.05, upper=0.95):
        ql, qu = s.quantile([lower, upper])
        return s.clip(ql, qu)

    def _add_basic_features(self, df):
        df = df.copy()
        ts = pd.to_datetime(df["timestamp"])
        df["month"] = ts.dt.month
        df["quarter"] = ts.dt.quarter
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
        df["quarter_sin"] = np.sin(2 * np.pi * df["quarter"] / 4)
        df["quarter_cos"] = np.cos(2 * np.pi * df["quarter"] / 4)
        return df

    def prepare_data(self, data):
        data = data.copy()
        data["entity_id"] = data["entity_id"].astype(str)
        data["timestamp"] = pd.to_datetime(data["timestamp"])
        data = data.sort_values(["entity_id", "timestamp"])

        # feature engineering
        if self.feature_engineer is not None:
            try:
                data = self.feature_engineer.prepare_features(data)
            except Exception as e:
                logger.warning(f"Feature engineer failed: {e}; using basic features.")
                data = self._add_basic_features(data)
        else:
            data = self._add_basic_features(data)

        # impute + winsorize
        data["spend_amount"] = data.groupby("entity_id")["spend_amount"].transform(
            lambda x: x.fillna(x.median() or x.mean() or 1000)
        ).fillna(1000)
        data["spend_amount"] = data.groupby("entity_id", group_keys=False)["spend_amount"].apply(self._winsorize)

        # normalization
        g = data.groupby("entity_id")["spend_amount"]
        mu, sigma = g.transform("mean"), g.transform("std").replace(0, 1.0)
        data["spend_norm"] = (data["spend_amount"] - mu) / sigma

        # cache per entity
        self.entity_series = {}
        for eid, gdf in data.groupby("entity_id"):
            self.entity_series[eid] = {
                "values": gdf["spend_amount"].to_numpy(),
                "timestamps": gdf["timestamp"].to_numpy(),
                "length": len(gdf),
            }

        # numeric features
        self.global_feature_columns = [
            c for c in data.columns if c not in ("timestamp", "spend_amount", "entity_id", "company_id") and pd.api.types.is_numeric_dtype(data[c])
        ]
        logger.info(f"✅ Prepared {len(self.entity_series)} entities | {len(self.global_feature_columns)} numeric features")
        return data

    # -------------------------------------------------------------------------
    # Model Initialization
    # -------------------------------------------------------------------------
    def initialize_lag_llama(self):
        if not LAG_LLAMA_AVAILABLE:
            return None
        try:
            model = LagLlamaModel(
                context_length=self.context_length,
                max_context_length=64,
                scaling="mean",
                input_size=1,
                lags_seq=[1, 2],
                n_layer=2,
                n_head=2,
                n_embd_per_head=16,
                distr_output=StudentTOutput(),
                dropout=0.1,
                num_parallel_samples=50,
            )
            logger.info("✅ Lag-Llama initialized")
            return model
        except Exception as e:
            logger.error(f"❌ Lag-Llama init failed: {e}")
            return None

    # -------------------------------------------------------------------------
    # Training
    # -------------------------------------------------------------------------
    def train(self, data):
        prepared = self.prepare_data(data)
        self._train_fallbacks(prepared)
        self.model = self.initialize_lag_llama()
        self._compute_ensemble_weights(prepared)
        self.is_trained = True

    def _train_fallbacks(self, data):
        for eid, gdf in data.groupby("entity_id"):
            if len(gdf) < 8:
                continue
            X = gdf[self.global_feature_columns].fillna(0)
            y = gdf["spend_amount"]
            model = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42)
            model.fit(X, y)
            self.fallback_models[eid] = model
            self.entity_features[eid] = self.global_feature_columns
        logger.info(f"💪 Trained {len(self.fallback_models)} fallback models")

    def _compute_ensemble_weights(self, data, val_periods=4):
        if not LAG_LLAMA_AVAILABLE or self.model is None:
            return
        for eid, info in self.entity_series.items():
            if info["length"] < val_periods + 4:
                continue
            vals = info["values"]
            train_vals, val_vals = vals[:-val_periods], vals[-val_periods:]

            try:
                llama_pred, _ = self._lag_llama_predict({"values": train_vals, "length": len(train_vals)}, val_periods)
                llama_err = mean_absolute_percentage_error(val_vals, llama_pred)
            except Exception:
                llama_err = 1.0

            try:
                df_e = data[data["entity_id"] == eid]
                fb_pred, _ = self._ml_fallback_predict({"values": train_vals}, df_e, val_periods)
                fb_err = mean_absolute_percentage_error(val_vals, fb_pred)
            except Exception:
                fb_err = 1.0

            total = llama_err + fb_err
            if total > 0:
                self.ensemble_weights[eid] = {"llama": fb_err / total, "fallback": llama_err / total}
        logger.info(f"⚖️ Computed ensemble weights for {len(self.ensemble_weights)} entities")

    # -------------------------------------------------------------------------
    # Prediction
    # -------------------------------------------------------------------------
    def predict(self, data, periods=4):
        prepared = self.prepare_data(data)
        preds, cis, types = {}, {}, {}

        for eid in prepared["entity_id"].astype(str).unique():
            if eid not in self.entity_series:
                f, ci = self._conservative_fallback(prepared, eid, periods)
                m = "Conservative_Fallback"
            else:
                info = self.entity_series[eid]
                if eid in self.ensemble_weights and self.model is not None:
                    w = self.ensemble_weights[eid]
                    llama_f, llama_ci = self._lag_llama_predict(info, periods)
                    fb_f, fb_ci = self._ml_fallback_predict(info, prepared[prepared["entity_id"] == eid], periods)
                    f = [w["llama"] * lf + w["fallback"] * ff for lf, ff in zip(llama_f, fb_f)]
                    ci = {
                        "lower": [w["llama"] * l + w["fallback"] * fl for l, fl in zip(llama_ci["lower"], fb_ci["lower"])],
                        "upper": [w["llama"] * u + w["fallback"] * fu for u, fu in zip(llama_ci["upper"], fb_ci["upper"])],
                    }
                    m = f"Ensemble (L:{w['llama']:.2f}/F:{w['fallback']:.2f})"
                elif eid in self.fallback_models:
                    f, ci = self._ml_fallback_predict(info, prepared[prepared["entity_id"] == eid], periods)
                    m = "Feature_GB_Fallback"
                else:
                    f, ci = self._enhanced_statistical_predict(info, periods)
                    m = "Enhanced_Statistical"

            # bias correction
            if eid in self.bias:
                b = self.bias[eid]
                f = [max(1000.0, fx * b) for fx in f]
                ci = {"lower": [lb * b for lb in ci["lower"]], "upper": [ub * b for ub in ci["upper"]]}

            preds[eid], cis[eid], types[eid] = f, ci, m

        return {
            "predictions": preds,
            "confidence_intervals": cis,
            "entity_model_types": types,
            "status": "success",
            "total_entities": len(preds),
        }

    # -------------------------------------------------------------------------
    # Internal Predictors
    # -------------------------------------------------------------------------
    def _lag_llama_predict(self, info, periods):
        if not (LAG_LLAMA_AVAILABLE and self.model and torch is not None):
            return self._enhanced_statistical_predict(info, periods)
        try:
            vals = np.asarray(info["values"], dtype=float)
            T = min(self.context_length, len(vals))
            if T <= 2:
                return self._enhanced_statistical_predict(info, periods)
            context = torch.tensor(vals[-T:], dtype=torch.float32).reshape(1, -1, 1)
            with torch.no_grad():
                out = self.model(past_target=context, past_observed_values=torch.ones_like(context))
                if isinstance(out, tuple):
                    if len(out) >= 3:
                        p, loc, scale = out
                        s = self.model.output_distribution(p, loc, scale).sample((200,))
                    else:
                        s = out[0].sample((200,)) if hasattr(out[0], "sample") else out[0]
                else:
                    s = out.sample((200,)) if hasattr(out, "sample") else out
                if s.dim() == 3:
                    s = s.squeeze(-1)
                mean = s.mean(dim=0).tolist()
                lb = torch.quantile(s, 0.05, dim=0).tolist()
                ub = torch.quantile(s, 0.95, dim=0).tolist()
            return [max(1000.0, x) for x in mean], {"lower": [max(500.0, x) for x in lb], "upper": [max(2000.0, x) for x in ub]}
        except Exception:
            return self._enhanced_statistical_predict(info, periods)

    def _enhanced_statistical_predict(self, info, periods):
        vals = np.asarray(info["values"], dtype=float)
        n = len(vals)
        if n < 3:
            return self._conservative_fallback_single(vals, periods)
        recent = vals[-min(6, n):]
        base = np.mean(recent)
        t1 = (vals[-1] - vals[-2]) / vals[-2] if vals[-2] != 0 else 0
        t2 = (vals[-1] - vals[-3]) / (2 * vals[-3]) if n >= 4 and vals[-3] != 0 else 0
        trend = np.clip(0.7 * t1 + 0.3 * t2, -0.3, 0.5)
        vol = min(np.std(recent) / base if base > 0 else 0.3, 1.0)
        f = [max(1000.0, base * ((1 + trend * (0.9 ** i)) ** (i + 1))) for i in range(periods)]
        ciw = 0.15 + 0.2 * vol
        lb = [x * (1 - ciw) for x in f]
        ub = [x * (1 + ciw) for x in f]
        return f, {"lower": lb, "upper": ub}

    def _ml_fallback_predict(self, info, df, periods):
        eid = df["entity_id"].iloc[0]
        model = self.fallback_models.get(eid)
        feats = self.entity_features.get(eid, [])
        if not model or not feats:
            return self._enhanced_statistical_predict(info, periods)
        X = df[feats].iloc[-1:].fillna(0)
        f = [max(1000.0, model.predict(X)[0]) for _ in range(periods)]
        return f, {"lower": [x * 0.9 for x in f], "upper": [x * 1.1 for x in f]}

    def _conservative_fallback(self, df, eid, periods):
        vals = df.loc[df["entity_id"] == eid, "spend_amount"].to_numpy()
        return self._conservative_fallback_single(vals, periods)

    def _conservative_fallback_single(self, vals, periods):
        if len(vals) == 0:
            base, vol = 50000, 0.5
        else:
            base = np.mean(vals)
            vol = np.std(vals) / base if base > 0 else 0.4
        f = [max(1000.0, base * (1.02 ** (i + 1))) for i in range(periods)]
        lb = [x * (1 - 1.5 * vol) for x in f]
        ub = [x * (1 + 1.5 * vol) for x in f]
        return f, {"lower": lb, "upper": ub}

    # -------------------------------------------------------------------------
    # Misc
    # -------------------------------------------------------------------------
    def set_bias(self, bias_map):
        self.bias.update({str(k): float(v) for k, v in bias_map.items()})

    def evaluate(self, data):
        if not self.is_trained:
            return {"status": "not_trained"}
        q = {"optimal": 0, "good": 0, "minimal": 0, "insufficient": 0}
        for _, info in self.entity_series.items():
            n = info["length"]
            if n >= 12: q["optimal"] += 1
            elif n >= 8: q["good"] += 1
            elif n >= 4: q["minimal"] += 1
            else: q["insufficient"] += 1
        return {"status": "trained", "quality": q, "entities": len(self.entity_series),
                "lag_llama": LAG_LLAMA_AVAILABLE, "context_length": self.context_length}


# -----------------------------------------------------------------------------
# Quick synthetic test
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    np.random.seed(42)
    df = pd.DataFrame({
        "entity_id": ["E1"] * 12 + ["E2"] * 8 + ["E3"] * 5,
        "timestamp": pd.date_range("2020-01-01", periods=25, freq="Q"),
        "spend_amount": np.concatenate([
            np.random.normal(50000, 10000, 12),
            np.random.normal(70000, 15000, 8),
            np.random.normal(30000, 8000, 5),
        ])
    })
    model = LagLlamaForecaster(company_id=1)
    model.train(df)
    out = model.predict(df, 4)
    print(out["entity_model_types"])
