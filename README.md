# PAS-TFT-Model

A production-ready Temporal Fusion Transformer (TFT) implementation for PAS (Purchase Agreement System) time series forecasting.

## Project Structure

```
PAS-TFT-Model/
├── api/                    # FastAPI server and visualization endpoints
│   ├── fastapi_server.py   # Main API server
│   └── visualization.py    # Data visualization utilities
├── data/                   # Data processing and database layer
│   ├── database_connector.py # Database connection and queries
│   └── train_model_with_limited_data.py # Training utilities
├── models/                 # Core ML models and feature engineering
│   ├── tft_model.py        # TFT model implementation
│   └── feature_engineering.py # Feature processing pipeline
├── scripts/                # Utility scripts and data processing
│   ├── add_manufacturer_data.py
│   ├── create_readable_forecasts_fixed.py
│   ├── dummy_pas_data.py
│   ├── fix_forecast_errors.py
│   └── quick_start.py
├── tests/                  # Test suite
│   ├── test_connection.py
│   ├── debug_database.py
│   └── test_features.py
├── outputs/                # Generated forecasts and visualizations
├── logs/                   # Application and training logs
├── main.py                 # Main application entry point
├── config.py               # Configuration management
└── requirements.txt        # Python dependencies
```

## Quick Start

### 1. Environment Setup
```bash
# Clone the repository
git clone https://github.com/AnantIngale22/PAS-TFT-Model.git
cd PAS-TFT-Model

# Install dependencies
pip install -r requirements.txt

# Configure environment variables
cp .env.example .env  # Edit with your database credentials
```

### 2. Database Configuration
Update `.env` file with your PostgreSQL credentials:
```
DB_HOST=localhost
DB_PORT=5432
DB_NAME=forecast_model
DB_USER=your_username
DB_PASSWORD=your_password
```

### 3. Run the Application

**Web Dashboard (Recommended):**
```bash
python run_ui.py
```
Then open http://localhost:8000 in your browser

**Training Mode (2019-2024 data):**
```bash
python main.py --mode train --company-id 1
```

**Train and Validate 2025 Predictions:**
```bash
python scripts/train_and_validate_2025.py --company-id 1
```

**API Server:**
```bash
python main.py --mode api
```

**List Companies:**
```bash
python main.py --mode list
```

## Features

### 🤖 Machine Learning
- **Temporal Fusion Transformer (TFT)** - State-of-the-art time series forecasting
- **6-Year Training Window** - Uses 2019-2024 data for robust model training
- **2025 Predictions** - Generates forecasts for 2025 with actual data validation
- **Cross-Validation** - Compares predictions with actual 2025 data for accuracy assessment
- **Adaptive Configuration** - Optimized for multi-year datasets
- **Feature Engineering** - Automated feature processing pipeline
- **Model Evaluation** - Comprehensive performance metrics with real-world validation

### 🌐 Web UI & API
- **Interactive Dashboard** - Easy-to-use web interface
- **Real-time Charts** - Dynamic forecast visualizations
- **FastAPI Server** - RESTful API for model serving
- **Excel Export** - Professional forecast reports
- **PAS Contract Templates** - Predefined contract configurations

### 💾 Data Management
- **PostgreSQL Integration** - Robust database connectivity
- **Multi-company Support** - Handle multiple client datasets
- **Data Validation** - Automated data quality checks
- **Logging System** - Comprehensive application logging

## API Endpoints

- `GET /` - Health check and API information
- `POST /forecast` - Generate 2025 forecasts for company
- `GET /companies/{company_id}/actuals/2025` - Get actual 2025 data for validation
- `GET /forecast/compare/{forecast_id}` - Compare predictions with 2025 actuals
- `GET /pas-contracts/templates` - Available contract templates
- `GET /companies` - List available companies

## Training and Validation Workflow

### Data Configuration
- **Training Data**: 2019-2024 (6 years of historical data)
- **Prediction Target**: 2025 (quarterly forecasts)
- **Validation**: Cross-check 2025 predictions with actual 2025 data

### Usage Examples

**1. Train Model on Historical Data:**
```bash
# Train using 2019-2024 data
python main.py --mode train --company-id 1
```

**2. Generate and Validate 2025 Predictions:**
```bash
# Complete workflow with validation
python scripts/train_and_validate_2025.py --company-id 1
```

**3. API-based Forecasting:**
```bash
# Start API server
python main.py --mode api

# Generate forecast via API
curl -X POST "http://localhost:8000/forecast/generate" \
  -H "Content-Type: application/json" \
  -d '{"company_id": 1, "periods": 4}'
```

### Validation Metrics
- **Overall Model Accuracy**: Percentage accuracy across all predictions
- **Mean Absolute Error (MAE)**: Average prediction error in dollars
- **Entity-Level Performance**: Individual accuracy for each physician/entity
- **Quarterly Breakdown**: Q1-Q4 2025 prediction vs actual comparison

## Requirements

- Python 3.8+
- PostgreSQL 12+
- **Data Requirements**: 
  - Historical data: 2019-2024 in `purchase_transactions` table
  - Validation data: 2025 actuals in `purchase_transactions` table
  - Year format: 2-digit (19, 20, 21, 22, 23, 24, 25)
- See `requirements.txt` for Python dependencies

## License

This project is proprietary software developed for PAS forecasting applications.

<!-- 
def train(self, data, customer_manufacturers=None, products=None, discount_with_pas=None, rebate_with_pas=None, max_epochs=30, use_feature_engineering=True, **kwargs):
        """Train enhanced TFT model with optional high-accuracy ensemble"""
        if self.use_high_accuracy:
            logger.info("Training high-accuracy ensemble model...")
            self.high_accuracy_model.train(
                data, 
                customer_manufacturers=customer_manufacturers,
                products=products,
                discount_with_pas=discount_with_pas,
                rebate_with_pas=rebate_with_pas,
                max_epochs=max_epochs
            )
            return
        
        logger.info("Preparing TFT training data...")
        
        # Prepare data with all available tables
        tft_data = self.prepare_tft_data(data, customer_manufacturers, products, discount_with_pas, rebate_with_pas)
        
        # Define prediction length
        max_prediction_length = 4
        max_encoder_length = 12
        
        # Dynamic feature configuration based on available columns
        static_categoricals = ["entity_id"]
        static_reals = []
        time_varying_known_categoricals = ["month", "quarter"]
        time_varying_unknown_reals = ["spend_amount"]
        
        # Add all enhanced features including PAS financial data
        for col in ["spending_tier", "entity_size", "primary_manufacturer", "primary_contract_type", 
                   "primary_category", "primary_product_type"]:
            if col in tft_data.columns:
                static_categoricals.append(col)
        
        for col in ["spend_amount_mean", "spend_amount_std", "spend_amount_min", 
                   "spend_amount_max", "transaction_count", "avg_growth_rate",
                   "mfg_relationship_count", "mfg_diversity", "avg_relationship_strength",
                   "product_count", "avg_product_price", "price_variance",
                   "avg_discount_rate", "avg_discount_amount", "total_discount_amount",
                   "avg_rebate_rate", "avg_rebate_amount", "total_rebate_amount"]:
            if col in tft_data.columns:
                static_reals.append(col)
        
        for col in ["spend_lag1", "spend_lag3", "spend_ma3", "year"]:
            if col in tft_data.columns:
                if col == "year":
                    time_varying_known_categoricals.append(col)
                else:
                    time_varying_unknown_reals.append(col)
        
        # Create training dataset
        training = TimeSeriesDataSet(
            tft_data[lambda x: x.time_idx <= x.time_idx.max() - max_prediction_length],
            time_idx="time_idx",
            target="spend_amount",
            group_ids=["entity_id"],
            min_encoder_length=max_encoder_length // 2,
            max_encoder_length=max_encoder_length,
            min_prediction_length=1,
            max_prediction_length=max_prediction_length,
            static_categoricals=static_categoricals,
            static_reals=static_reals,
            time_varying_known_categoricals=time_varying_known_categoricals,
            time_varying_known_reals=["time_idx"],
            time_varying_unknown_categoricals=[],
            time_varying_unknown_reals=time_varying_unknown_reals,
            target_normalizer=GroupNormalizer(groups=["entity_id"], transformation="softplus"),
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
        )
        
        # Create validation dataset
        validation = TimeSeriesDataSet.from_dataset(training, tft_data, predict=True, stop_randomization=True)
        unique_physicians = tft_data['physician_id'].unique()
        for physician_id in unique_physicians:
            logger.info(f"Traininf for Physician {physician_id}")

            train_data=data[data["physician_id"]==physician_id]
            val_data=data[data["physician_id"]==physician_id]
            
            # Create dataloaders
            batch_size = 64
            train_dataloader = training.to_dataloader(train_data, batch_size=batch_size, num_workers=0)
            val_dataloader = validation.to_dataloader(val_data, batch_size=batch_size * 10, num_workers=0)
            
            # Configure model for high accuracy with better regularization
            self.model = TemporalFusionTransformer.from_dataset(
                training,
                learning_rate=0.001,
                hidden_size=320,
                attention_head_size=8,
                dropout=0.2,
                hidden_continuous_size=320,
                output_size=7,
                loss=QuantileLoss(),
                reduce_on_plateau_patience=15,
            )
            
            # Training for high accuracy
            trainer = pl.Trainer(
                max_epochs=60,
                accelerator="cpu",
                devices=1,
                logger=False,
                enable_checkpointing=False,
                enable_progress_bar=False,
                gradient_clip_val=1.0,

                callbacks=[pl.callbacks.EarlyStopping(monitor="val_loss", patience=5, mode="min",min_delta=0.005)]
            )
            
            logger.info(f"Training TFT model for {max_epochs} epochs...")
            try:
                trainer.fit(self.model, train_dataloader, val_dataloader)
                logger.info(f"Finished Physician {physician_id} at epoch {trainer.current_epoch}")
            except Exception as e:
                traceback.print_exc()
                logger.warning(f"Training failed with error: {e}, trying alternative approach")
                # Fallback: use the model's own fit method if available
                if hasattr(self.model, 'fit'):
                    self.model.fit(train_dataloader, val_dataloader, max_epochs=max_epochs)
                else:
                    raise e
            
            self.training_data = training
            self.validation_data = validation
            
            logger.info("TFT training completed")
             -->



<!-- this is the previous code  -->

<!-- 

import logging
import numpy as np
import pandas as pd
from scipy.stats import linregress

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
    from lag_llama.model.module import LagLlamaModel  # LTSMConfig not used
    from gluonts.torch.distributions import StudentTOutput
    import torch
    LAG_LLAMA_AVAILABLE = True
    logger.info("✅ Lag-Llama successfully imported")
except Exception as e:
    LAG_LLAMA_AVAILABLE = False
    torch = None
    logger.warning(f"⚠️ Lag-Llama not available: {e}")


class LagLlamaForecaster:
    """
    Hybrid forecaster:
      1) Uses Lag-Llama when available
      2) Otherwise a tuned statistical fallback designed to avoid over-forecasting
         for high-variance physicians (trend decay, mean reversion, growth caps,
         hybrid linear regression blending).
    """

    def __init__(self, company_id, context_length=32, prediction_length=4):
        self.company_id = company_id
        self.model = None
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.entity_series = {}   # entity_id -> {"values": np.array, "length": int, "mu": float, "sigma": float, ...}
        self.is_trained = False
        self.bias = {}  # optional physician-level bias correction, e.g., {"Annie Chiu, MD": 0.85}

        logger.info("🚀 Initializing Lag-Llama Forecaster")

    # ------------------------------ Data Prep ------------------------------- #
    def validate_training_data(self, data: pd.DataFrame):
        """Validate training depth per entity."""
        validation_report = {
            'optimal_data': [],      # 12+
            'good_data': [],         # 8-11
            'minimal_data': [],      # 4-7
            'insufficient_data': []  # <4
        }

        for entity_id in data['entity_id'].astype(str).unique():
            n = (data['entity_id'].astype(str) == entity_id).sum()
            bucket = (
                'optimal_data' if n >= 12 else
                'good_data' if n >= 8 else
                'minimal_data' if n >= 4 else
                'insufficient_data'
            )
            validation_report[bucket].append({'entity_id': entity_id, 'records': n})

        logger.info(
            "📊 DATA VALIDATION: %s optimal, %s good, %s minimal, %s insufficient",
            len(validation_report['optimal_data']),
            len(validation_report['good_data']),
            len(validation_report['minimal_data']),
            len(validation_report['insufficient_data']),
        )
        return validation_report

    def _winsorize(self, s: pd.Series, lower=0.05, upper=0.95) -> pd.Series:
        """Clamp extremes to reduce the impact of one-off spikes."""
        ql, qu = s.quantile([lower, upper])
        return s.clip(ql, qu)

    def prepare_lag_llama_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Prepare per-entity normalized values and cache series/stats."""
        logger.info("📊 Preparing data for Lag-Llama / fallback...")
        data = data.copy()
        data['entity_id'] = data['entity_id'].astype(str)
        data = data.sort_values(['entity_id', 'timestamp']).reset_index(drop=True)

        # Impute & basic cleaning
        data['spend_amount'] = data.groupby('entity_id')['spend_amount'].transform(
            lambda x: x.fillna(x.median() if pd.notna(x.median()) else (x.mean() if pd.notna(x.mean()) else 1000.0))
        ).fillna(1000.0).clip(lower=10)

        # Winsorize per entity to tame outliers
        data['spend_amount'] = data.groupby('entity_id', group_keys=False)['spend_amount'].apply(self._winsorize)

        # Per-entity normalization (z-score style) to stabilize modeling
        g = data.groupby('entity_id')['spend_amount']
        mu = g.transform('mean')
        sigma = g.transform('std').replace(0, 1.0)
        data['spend_norm'] = (data['spend_amount'] - mu) / sigma

        # Cache series
        self.entity_series = {}
        for eid, df_e in data.groupby('entity_id'):
            vals = df_e['spend_amount'].values.astype(float)
            vals_norm = df_e['spend_norm'].values.astype(float)
            self.entity_series[eid] = {
                'values': vals,
                'values_norm': vals_norm,
                'timestamps': df_e['timestamp'].values,
                'length': len(df_e),
                'mu': float(df_e['spend_amount'].mean()),
                'sigma': float(df_e['spend_amount'].std() if df_e['spend_amount'].std() > 0 else 1.0),
            }

        logger.info("✅ Data prep done. Prepared %d entities", len(self.entity_series))
        return data

    # ------------------------------- Model --------------------------------- #
    def initialize_lag_llama_model(self):
        """Initialize the Lag-Llama model if available."""
        if not LAG_LLAMA_AVAILABLE:
            logger.warning("❌ Lag-Llama not available - using fallback")
            return None
        try:
            logger.info("🏗️ Initializing Lag-Llama model...")
            model = LagLlamaModel(
                context_length=self.context_length,
                max_context_length=64,
                scaling="mean",
                input_size=1,
                n_layer=2,
                n_embd_per_head=32,
                n_head=2,
                lags_seq=[1, 2, 3, 4],
                distr_output=StudentTOutput(),
                dropout=0.1,
                num_parallel_samples=50,
            )
            logger.info("✅ Lag-Llama model initialized")
            return model
        except Exception as e:
            logger.error(f"❌ Failed to initialize Lag-Llama model: {e}")
            return None

    def train(self, data: pd.DataFrame, **kwargs):
        """Prepare structures; Lag-Llama (if any) stays as foundation."""
        _ = self.validate_training_data(data)
        try:
            self.prepare_lag_llama_data(data)
            if not self.entity_series:
                raise ValueError("No sufficient entity data for training")

            self.model = self.initialize_lag_llama_model()
            logger.info("✅ Using %s",
                        "Lag-Llama foundation model" if self.model is not None else "statistical fallback")
            self.is_trained = True
            logger.info("✅ Training preparation completed for %d entities", len(self.entity_series))
        except Exception as e:
            logger.error(f"❌ Training preparation failed: {e}")
            # We can still serve fallbacks
            self.is_trained = True

    # ------------------------------ Predict -------------------------------- #
    def predict(self, data: pd.DataFrame, periods: int = 4):
        """Forecast next `periods` steps per entity."""
        logger.info("🎯 Generating predictions...")
        try:
            self.prepare_lag_llama_data(data)

            predictions, confidence_intervals, model_types = {}, {}, {}
            for eid in data['entity_id'].astype(str).unique():
                if eid in self.entity_series:
                    info = self.entity_series[eid]
                    if self.model is not None and LAG_LLAMA_AVAILABLE:
                        f, ci = self._lag_llama_predict(info, periods)
                        mtype = "Lag-Llama_Foundation"
                    else:
                        f, ci = self._lag_llama_statistical_predict(info, periods)
                        mtype = "Lag-Llama_Statistical"
                else:
                    f, ci = self._conservative_fallback(data, eid, periods)
                    mtype = "Conservative_Fallback"

                # Optional per-physician bias correction (learned externally)
                if eid in self.bias:
                    bias = float(self.bias[eid])
                    f = [max(1000.0, fx * bias) for fx in f]
                    ci = {
                        'lower': [lb * bias for lb in ci['lower']],
                        'upper': [ub * bias for ub in ci['upper']],
                    }

                predictions[eid] = f
                confidence_intervals[eid] = ci
                model_types[eid] = mtype

            return {
                'predictions': predictions,
                'confidence_intervals': confidence_intervals,
                'model_type': 'LagLlamaHybridForecaster',
                'entity_model_types': model_types,
                'status': 'success',
                'total_entities': len(predictions),
                'lag_llama_used': self.model is not None and LAG_LLAMA_AVAILABLE,
            }
        except Exception as e:
            logger.error(f"❌ Prediction failed: {e}")
            return self._get_emergency_predictions(data, periods)

    # ------------------------------ Internals ------------------------------ #
    def _lag_llama_predict(self, entity_info, prediction_length: int):
        """Use Lag-Llama; if anything odd occurs, fall back to statistical."""
        try:
            values = entity_info['values']
            series_length = entity_info['length']
            context_length = min(self.context_length, series_length)

            if context_length < 8 or torch is None:
                logger.warning("⚠️ Limited context or torch missing; using statistical fallback")
                return self._lag_llama_statistical_predict(entity_info, prediction_length)

            context = values[-context_length:]
            context_tensor = torch.tensor(context, dtype=torch.float32).unsqueeze(0)  # [1, T]

            with torch.no_grad():
                past_target = context_tensor
                past_observed_values = torch.ones_like(past_target)
                output = self.model(
                    past_target=past_target,
                    past_observed_values=past_observed_values
                )

                if isinstance(output, tuple):
                    if len(output) >= 3:
                        distr_params, loc, scale = output
                        samples = self.model.output_distribution(distr_params, loc, scale).sample((200,))
                    else:
                        samples = output[0].sample((200,)) if hasattr(output[0], 'sample') else output[0]
                else:
                    samples = output.sample((200,)) if hasattr(output, 'sample') else output

                if samples.dim() == 3:
                    samples = samples.squeeze(-1)

                # Take last `prediction_length` steps
                if samples.shape[1] > prediction_length:
                    forecast_samples = samples[:, -prediction_length:]
                else:
                    # If the model emitted fewer steps than we want, pad with last known mean
                    pad_len = prediction_length - samples.shape[1]
                    if pad_len > 0:
                        pad = samples[:, -1:].repeat(1, pad_len)
                        forecast_samples = torch.cat([samples, pad], dim=1)
                    else:
                        forecast_samples = samples

                forecast_mean = forecast_samples.mean(dim=0).tolist()
                lower_bound = torch.quantile(forecast_samples, 0.05, dim=0).tolist()
                upper_bound = torch.quantile(forecast_samples, 0.95, dim=0).tolist()

            # Business floors
            forecast_mean = [max(1000.0, f) for f in forecast_mean]
            lower_bound = [max(500.0, lb) for lb in lower_bound]
            upper_bound = [max(2000.0, ub) for ub in upper_bound]

            logger.debug(f"✅ Lag-Llama prediction: {forecast_mean}")
            return forecast_mean, {'lower': lower_bound, 'upper': upper_bound}

        except Exception as e:
            logger.warning(f"⚠️ Lag-Llama prediction failed: {e}")
            return self._lag_llama_statistical_predict(entity_info, prediction_length)

    def _lag_llama_statistical_predict(self, entity_info, prediction_length: int):
        """
        Tuned statistical fallback:
          * Multi-lag composite trend with volatility-adaptive weights
          * Trend decay for volatile series
          * Mean reversion to long-run level
          * Per-step growth cap to prevent blow-ups
          * Hybrid with (dampened) linear regression, blended by volatility
        """
        values = entity_info['values']
        n = entity_info['length']

        if n < 4:
            return self._conservative_fallback_single(values, prediction_length)

        # Base value from recent window
        recent_k = min(6, n)
        recent_values = values[-recent_k:]
        base_value = float(np.mean(recent_values))
        base_value = max(10.0, base_value)

        # Volatility & stability
        tail = values[-min(8, n):]
        mu_tail = float(np.mean(tail))
        vol = float(np.std(tail) / mu_tail) if mu_tail > 0 else 0.4
        vol = min(max(vol, 0.0), 2.0)  # clamp

        stability = 1.0 - min(vol, 0.8)          # 0.2..1.0
        weight_boost = 0.5 + stability           # 0.5..1.5

        # Multi-lag trends
        trends, weights = [], []
        if n >= 2:
            t1 = (values[-1] - values[-2]) / abs(values[-2]) if values[-2] != 0 else 0.0
            trends.append(t1); weights.append(0.50 * weight_boost)
        if n >= 3:
            t2 = (values[-1] - values[-3]) / abs(values[-3]) if values[-3] != 0 else 0.0
            trends.append(t2); weights.append(0.30 * weight_boost)
        if n >= 5:
            t4 = (values[-1] - values[-5]) / abs(values[-5]) if values[-5] != 0 else 0.0
            trends.append(t4); weights.append(0.15 * weight_boost)

        # Small seasonal prior (quarterly)
        if n >= 5:
            trends.append(0.02)   # default gentle growth
            weights.append(0.05)

        if trends:
            comp_trend = float(np.average(trends, weights=weights))
        else:
            comp_trend = 0.02

        # Clamp raw composite trend
        comp_trend = float(np.clip(comp_trend, -0.20, 0.20))

        # Trend decay for volatile series (prevents overshoot)
        if vol > 0.25:
            comp_trend *= (1.0 - 0.5 * vol)  # damp more as vol rises

        # Local linear regression (dampened)
        use_linreg = n >= 8
        if use_linreg:
            x = np.arange(n)
            slope, intercept, _, _, _ = linregress(x, values)
            slope *= 0.6  # damp slope
            lin_fore = intercept + slope * np.arange(n, n + prediction_length)
            lin_fore = np.maximum(lin_fore, 1000.0)
        else:
            lin_fore = None

        # Forecast loop with mean reversion & growth caps
        forecasts, lb, ub = [], [], []
        mean_level = float(np.mean(values[-min(8, n):]))
        mean_level = max(10.0, mean_level)

        # Per-step max growth over base_value (prevents runaway)
        max_growth_per_step = 0.50  # +50% per quarter
        unc0 = 0.5 * vol if n >= 4 else 0.4

        for i in range(prediction_length):
            # time-decayed growth from composite trend
            trend_factor = 1.0 + (comp_trend * max(0.5, 1.0 - 0.10 * i))
            pred_trend = base_value * (trend_factor ** (i + 1))

            # Mean reversion: pull 30% toward recent mean
            pred_mr = 0.7 * pred_trend + 0.3 * mean_level

            # Cap quarterly growth w.r.t. base_value
            cap_value = base_value * ((1.0 + max_growth_per_step) ** (i + 1))
            pred_capped = min(pred_mr, cap_value)

            # Blend with (dampened) linear regression based on volatility
            if lin_fore is not None:
                alpha = 0.7 if vol < 0.10 else 0.4  # stable -> lean on lag model
                pred_final = alpha * pred_capped + (1 - alpha) * lin_fore[i]
            else:
                pred_final = pred_capped

            pred_final = max(1000.0, float(pred_final))
            forecasts.append(pred_final)

            # Uncertainty grows mildly with horizon, scaled by volatility
            unc = unc0 * (1.0 + 0.15 * i)
            lb.append(max(500.0, pred_final * (1.0 - unc)))
            ub.append(pred_final * (1.0 + unc))

        logger.debug(f"📊 Statistical prediction: {forecasts}")
        return forecasts, {'lower': lb, 'upper': ub}

    def _conservative_fallback(self, data, entity_id: str, prediction_length: int):
        """Fallback when entity wasn't cached (should be rare)."""
        vals = data.loc[data['entity_id'].astype(str) == entity_id, 'spend_amount'].values
        return self._conservative_fallback_single(vals, prediction_length)

    def _conservative_fallback_single(self, values, prediction_length: int):
        """Very safe baseline when history is tiny or missing."""
        if len(values) == 0:
            base_value, vol = 50000.0, 0.5
        else:
            base_value = float(np.mean(values))
            vol = float(np.std(values) / base_value) if base_value > 0 else 0.4

        forecasts = []
        for i in range(prediction_length):
            if len(values) >= 3:
                recent_trend = (values[-1] - values[-2]) / abs(values[-2]) if values[-2] != 0 else 0.02
                tf = 1.0 + float(np.clip(recent_trend, -0.10, 0.10))
                pred = base_value * (tf ** (i + 1))
            else:
                pred = base_value * (1.02 ** (i + 1))
            forecasts.append(max(1000.0, float(pred)))

        unc = 1.5 * vol
        lower_bounds = [max(500.0, f * (1.0 - unc)) for f in forecasts]
        upper_bounds = [f * (1.0 + unc) for f in forecasts]
        return forecasts, {'lower': lower_bounds, 'upper': upper_bounds}

    def _get_emergency_predictions(self, data: pd.DataFrame, periods: int):
        """Last-resort method if something unrecoverable happens."""
        logger.warning("🚨 Using emergency fallback predictions")
        predictions, confidence_intervals = {}, {}

        for eid in data['entity_id'].astype(str).unique():
            vals = data.loc[data['entity_id'].astype(str) == eid, 'spend_amount'].values
            if len(vals) > 0:
                base_value = float(np.mean(vals))
                if len(vals) >= 4:
                    recent_avg = float(np.mean(vals[-3:]))
                    historical_avg = float(np.mean(vals))
                    momentum = (recent_avg - historical_avg) / historical_avg if historical_avg > 0 else 0.0
                    momentum = float(np.clip(momentum, -0.10, 0.10))
                    f = [max(1000.0, recent_avg * (1.0 + momentum * (i + 1) * 0.5)) for i in range(periods)]
                else:
                    f = [max(1000.0, base_value * (1.02 ** i)) for i in range(1, periods + 1)]
                lower = [fi * 0.75 for fi in f]
                upper = [fi * 1.30 for fi in f]
            else:
                base_forecast = 50000.0
                f = [base_forecast * (1.05 ** i) for i in range(periods)]
                lower = [fi * 0.70 for fi in f]
                upper = [fi * 1.40 for fi in f]

            predictions[eid] = f
            confidence_intervals[eid] = {'lower': lower, 'upper': upper}

        return {
            'predictions': predictions,
            'confidence_intervals': confidence_intervals,
            'model_type': 'Emergency_Fallback',
            'status': 'emergency'
        }

    # -------------------------- Bias Correction API ------------------------ #
    def set_bias(self, bias_map: dict):
        """
        Optionally supply per-physician bias (e.g., learned from last quarter):
          bias < 1.0  => we tended to over-forecast -> scale down
          bias > 1.0  => we tended to under-forecast -> scale up
        Example: {"Annie Chiu, MD": 0.82}
        """
        self.bias.update({str(k): float(v) for k, v in bias_map.items()})

    # ------------------------------- Eval ---------------------------------- #
    def evaluate(self, data: pd.DataFrame):
        if not self.is_trained:
            return {"status": "not_trained"}

        buckets = {'optimal': 0, 'good': 0, 'minimal': 0, 'insufficient': 0}
        for _, info in self.entity_series.items():
            if info['length'] >= 12:
                buckets['optimal'] += 1
            elif info['length'] >= 8:
                buckets['good'] += 1
            elif info['length'] >= 4:
                buckets['minimal'] += 1
            else:
                buckets['insufficient'] += 1

        return {
            "status": "trained",
            "model_type": "LagLlamaHybridForecaster",
            "entities_prepared": len(self.entity_series),
            "entity_data_quality": buckets,
            "lag_llama_available": LAG_LLAMA_AVAILABLE,
            "model_initialized": self.model is not None,
            "context_length": self.context_length,
        }


# -----------------------------------------------------------------------------
# Test / Demo
# -----------------------------------------------------------------------------
def test_corrected_lag_llama_forecaster():
    """Synthetic test to verify run path / no crashes."""
    np.random.seed(42)
    sample_data = pd.DataFrame({
        'entity_id': ['Entity_1'] * 12 + ['Entity_2'] * 8 + ['Entity_3'] * 5 + ['Entity_4'] * 3,
        'timestamp': pd.date_range('2020-01-01', periods=28, freq='Q-DEC'),
        'spend_amount': np.concatenate([
            np.random.normal(50000, 10000, 12),    # optimal
            np.random.normal(75000, 15000, 8),     # good
            np.random.normal(30000,  8000, 5),     # minimal
            np.random.normal(60000, 12000, 3),     # insufficient
        ])
    })

    forecaster = LagLlamaForecaster(company_id=1)
    forecaster.train(sample_data)

    # Example of plugging in bias (optional)
    # forecaster.set_bias({"Entity_1": 0.95})

    preds = forecaster.predict(sample_data, periods=4)

    print("🎯 FORECASTER RESULTS:")
    print(f"Model: {preds['model_type']}")
    print(f"Status: {preds['status']}")
    print(f"Entities: {preds['total_entities']}")
    print(f"Lag-Llama Used: {preds['lag_llama_used']}")

    for eid, forecast in preds['predictions'].items():
        mtype = preds['entity_model_types'][eid]
        ci = preds['confidence_intervals'][eid]
        first_range = (ci['upper'][0] - ci['lower'][0]) / 2.0 if ci['upper'] and ci['lower'] else float('nan')
        print(f"\n{eid} ({mtype}):")
        print(f"  Forecasts: {[round(f, 2) for f in forecast]}")
        print(f"  Range: ±{round(first_range, 2)}")

    return forecaster, preds


if __name__ == "__main__":
    test_corrected_lag_llama_forecaster() -->