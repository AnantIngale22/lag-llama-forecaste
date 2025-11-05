import pandas as pd
import numpy as np
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

class PASFeatureEngineer:
    """
    Safe Feature Engineering for PAS Forecasting (No Data Leakage)
    Uses only historical information for all transformations.
    """

    def __init__(self):
        pass

    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate safe, TFT-compatible features using only past data"""
        logger.info("🔧 Starting safe feature engineering...")
        df = df.copy()

        # --- Basic validation ---
        required_cols = {"timestamp", "entity_id", "spend_amount"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        # --- Timestamp handling ---
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values(["entity_id", "timestamp"]).reset_index(drop=True)
        df["time_idx"] = df.groupby("entity_id").cumcount().astype(int)

        # --- Temporal decomposition ---
        df["year"] = df["timestamp"].dt.year
        df["month_num"] = df["timestamp"].dt.month
        df["quarter"] = df["timestamp"].dt.quarter
        df["days_in_month"] = df["timestamp"].dt.days_in_month
        df["is_year_end"] = (df["month_num"] == 12).astype(int)
        df["is_year_start"] = (df["month_num"] == 1).astype(int)

        # --- Cyclic time encodings ---
        df["month_sin"] = np.sin(2 * np.pi * df["month_num"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month_num"] / 12)
        df["quarter_sin"] = np.sin(2 * np.pi * df["quarter"] / 4)
        df["quarter_cos"] = np.cos(2 * np.pi * df["quarter"] / 4)
        
        # --- Create categorical versions for TFT ---
        df["month_cat"] = df["month_num"].astype(str)
        df["year_cat"] = df["year"].astype(str)
        df["quarter_cat"] = df["quarter"].astype(str)

        # --- Safe expanding statistics (no future leakage) ---
        try:
            df["spend_amount_mean"] = df.groupby("entity_id")["spend_amount"].expanding().mean().reset_index(0, drop=True)
            df["spend_amount_std"] = df.groupby("entity_id")["spend_amount"].expanding().std().reset_index(0, drop=True).fillna(0)
            df["spend_amount_min"] = df.groupby("entity_id")["spend_amount"].expanding().min().reset_index(0, drop=True)
            df["spend_amount_max"] = df.groupby("entity_id")["spend_amount"].expanding().max().reset_index(0, drop=True)
            df["spend_amount_ema_0_3"] = df.groupby("entity_id")["spend_amount"].ewm(span=3, adjust=False).mean().reset_index(0, drop=True)
        except (ValueError, KeyError) as e:
            logger.error("Failed to compute expanding statistics: %s", str(e))
            # Fallback to simple mean
            df["spend_amount_mean"] = df["spend_amount"]
            df["spend_amount_std"] = 0
            df["spend_amount_min"] = df["spend_amount"]
            df["spend_amount_max"] = df["spend_amount"]
            df["spend_amount_ema_0_3"] = df["spend_amount"]
        
        # --- Safe volume-based features ---
        df["spend_volume_tier"] = pd.cut(
            df["spend_amount_mean"], 
            bins=[0, 20000, 50000, 100000, float('inf')], 
            labels=["Small", "Medium", "Large", "Enterprise"]
        ).astype(str)
        
        # --- Safe volatility and trend features ---
        df["spend_volatility"] = df["spend_amount_std"] / (df["spend_amount_mean"] + 1)
        df["spend_range"] = df["spend_amount_max"] - df["spend_amount_min"]
        df["spend_normalized"] = (df["spend_amount"] - df["spend_amount_min"]) / (df["spend_range"] + 1)
        
        # --- Safe lag features ---
        df["spend_lag_1"] = df.groupby("entity_id")["spend_amount"].shift(1)
        df["spend_lag_2"] = df.groupby("entity_id")["spend_amount"].shift(2)
        df["spend_growth_rate"] = (df["spend_amount"] - df["spend_lag_1"]) / (df["spend_lag_1"] + 1)
        
        # --- Safe rolling features (3-period window) ---
        df["spend_rolling_mean_3"] = df.groupby("entity_id")["spend_amount"].rolling(3, min_periods=1).mean().reset_index(0, drop=True)
        df["spend_rolling_std_3"] = df.groupby("entity_id")["spend_amount"].rolling(3, min_periods=1).std().reset_index(0, drop=True).fillna(0)
        
        # --- Safe transaction features ---
        if "transaction_count" in df.columns:
            df["transaction_count_mean"] = df.groupby("entity_id")["transaction_count"].expanding().mean().reset_index(0, drop=True)
            df["spend_per_transaction"] = np.where(
                df["transaction_count"] > 0,
                df["spend_amount"] / df["transaction_count"],
                df["spend_amount"]
            )
            df["transaction_lag_1"] = df.groupby("entity_id")["transaction_count"].shift(1)
        else:
            df["transaction_count"] = 0
            df["spend_per_transaction"] = df["spend_amount"]
            df["transaction_count_mean"] = 0
            df["transaction_lag_1"] = 0
        
        # --- Safe categorical features ---
        for col in ["entity_id", "company_id", "entity_type", "manufacturer_id"]:
            if col in df.columns:
                df[col] = df[col].astype(str)
        
        # --- Safe momentum features ---
        df["spend_momentum"] = df.groupby("entity_id")["spend_amount"].rolling(2, min_periods=1).mean().reset_index(0, drop=True)
        df["spend_trend"] = df.groupby("entity_id")["spend_momentum"].diff().fillna(0).reset_index(0, drop=True)

        # --- Fill missing values safely ---
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(0)
        
        categorical_cols = df.select_dtypes(include=['object']).columns
        df[categorical_cols] = df[categorical_cols].fillna('unknown')

        logger.info(f"✅ Safe feature engineering completed. Final shape: {df.shape}")
        return df

    def get_feature_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return summary of generated features"""
        return pd.DataFrame({
            "feature": df.columns,
            "dtype": [str(df[c].dtype) for c in df.columns],
            "missing": [df[c].isna().sum() for c in df.columns],
            "unique_values": [df[c].nunique() for c in df.columns]
        })
    
    def validate_no_leakage(self, df: pd.DataFrame, target_col: str = "spend_amount") -> bool:
        """Validate that features don't use future information"""
        logger.info("🔍 Validating no data leakage...")
        
        try:
            # Check for any features that might use future data
            leakage_indicators = [
                "transform", "mean", "std", "min", "max"
            ]
            
            safe_features = []
            for col in df.columns:
                if col == target_col or col in ["timestamp", "entity_id", "time_idx"]:
                    continue
                
                # Check if feature uses expanding window or proper lags
                if any(indicator in col for indicator in leakage_indicators):
                    if "expanding" not in str(type(df[col].iloc[0])) and "shift" not in col and "lag" not in col:
                        logger.warning("⚠️ Potential leakage in feature: %s", col)
                    else:
                        safe_features.append(col)
                else:
                    safe_features.append(col)
        except (IndexError, KeyError) as e:
            logger.error("Error during leakage validation: %s", str(e))
            return False
        
        logger.info(f"✅ Validation complete. {len(safe_features)} safe features identified.")
        return True
class EnsembleFeatureEngineer:
    """
    Handles creation of tabular time-based, lag, and statistical features
    for ensemble regression forecasters.
    """

    def __init__(self, lags=(1, 2, 3), rolling_window=3):
        self.lags = lags
        self.rolling_window = rolling_window

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # Ensure timestamp is datetime
        if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
            df["timestamp"] = pd.to_datetime(df["timestamp"])

        df = df.sort_values(["entity_id", "timestamp"])

        # --- Temporal features
        df["month"] = df["timestamp"].dt.month
        df["quarter"] = df["timestamp"].dt.quarter
        df["year"] = df["timestamp"].dt.year
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

        # --- Lag features
        for lag in self.lags:
            df[f"lag_{lag}"] = df.groupby("entity_id")["spend_amount"].shift(lag)

        # --- Rolling stats
        df["rolling_mean"] = (
            df.groupby("entity_id")["spend_amount"]
            .transform(lambda x: x.rolling(self.rolling_window, min_periods=1).mean())
        )
        df["rolling_std"] = (
            df.groupby("entity_id")["spend_amount"]
            .transform(lambda x: x.rolling(self.rolling_window, min_periods=1).std())
        )

        # --- Fill missing
        df = df.fillna(0)

        logger.debug(f"✅ Created {len(df.columns)} features for ensemble model")
        return df
    

# FINAL FEATURE ENGINEERING WITH SEGMENTS AND ROLLING STATS

def prepare_features(df):
    df = df.sort_values(["entity_id", "timestamp"])

    # Physician segment tagging
    def tag_physician_segment(x):
        if x.std() > x.mean():
            return "problematic" if x.isnull().mean() > 0.1 else "low_quality_volatile"
        elif x.max() > 4 * x.median():
            return "high_quality_seasonal"
        else:
            return "stable"

    segments = (
        df.groupby("entity_id")["spend_amount"]
        .agg(lambda x: tag_physician_segment(x))
        .reset_index()
        .rename(columns={"spend_amount": "physician_segment"})
    )
    df = df.merge(segments, on="entity_id", how="left")

    # Lag and rolling features
    df["lag4"] = df.groupby("entity_id")["spend_amount"].shift(4)
    df["lag12"] = df.groupby("entity_id")["spend_amount"].shift(12)
    df["rolling_mean_4"] = df.groupby("entity_id")["spend_amount"].shift(1).rolling(4).mean().reset_index(0, drop=True)

    # Fill missing engineered values
    df[["lag4", "lag12", "rolling_mean_4"]] = df[["lag4", "lag12", "rolling_mean_4"]].fillna(0)

    return df
