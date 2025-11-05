import os
import pandas as pd
import numpy as np
import logging
from sqlalchemy import create_engine, text
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DatabaseConnector:
    def __init__(self, db_url: Optional[str] = None):
        if db_url:
            self.db_url = db_url
        else:
            host = os.getenv('DB_HOST', 'localhost')
            port = os.getenv('DB_PORT', '5432')
            name = os.getenv('DB_NAME', 'forecast_model')
            user = os.getenv('DB_USER', 'anantingale')
            password = os.getenv('DB_PASSWORD', '')
            self.db_url = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{name}"
        
        try:
            self.engine = create_engine(self.db_url)
        except Exception as e:
            logger.error(f"Failed to create database engine: {e}")
            raise

    def fetch_purchase_data(self, start_year: int = 2019, end_year: int = 2024) -> pd.DataFrame:
        try:
            years = [str(y)[-2:] for y in range(start_year, end_year + 1)]
            
            query = text("""
                SELECT
                    pt.id,
                    pt.company_id,
                    pt.customer_id AS entity_id,
                    pt.manufacturer_id,
                    pt.amount::numeric AS spend_amount,
                    pt.year,
                    pt.quarter,
                    pt.created_at,
                    'Customer ' || pt.customer_id as customer_name,
                    COALESCE(m.manufacturer_name, 'Manufacturer ' || pt.manufacturer_id) as manufacturer_name
                FROM purchase_transactions pt
                LEFT JOIN manufacturers m ON m.id = pt.manufacturer_id
                WHERE pt.year = ANY(:years)
                ORDER BY pt.customer_id, pt.created_at
            """)
            
            df = pd.read_sql(query, self.engine, params={"years": years})
            
            if df.empty:
                logger.warning(f"No data found for years {start_year}-{end_year}")
                return pd.DataFrame()

            return self._aggregate_features(df)
            
        except Exception as e:
            logger.error(f"Database error: {e}")
            return pd.DataFrame()

    def _aggregate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            df["year_full"] = df["year"].apply(lambda y: int("20" + y) if len(y) == 2 else int(y))
            df["month_from_date"] = df["created_at"].dt.month
            df["timestamp"] = pd.to_datetime(
                df.apply(lambda x: f"{x['year_full']}-{x['month_from_date']:02d}-01", axis=1)
            )

            agg = df.groupby(["entity_id", "timestamp", "company_id"], as_index=False).agg(
                spend_amount=("spend_amount", "sum"),
                n_transactions=("id", "count"),
                manufacturer_name=("manufacturer_name", "first"),
                customer_count=("customer_id", "nunique"),
            )

            agg["time_idx"] = agg.groupby("entity_id").cumcount().astype(int)
            agg = agg.sort_values(["entity_id", "timestamp"]).reset_index(drop=True)

            return agg
            
        except Exception as e:
            logger.error(f"Aggregation error: {e}")
            return df

    def test_connection(self) -> bool:
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception as e:
            logger.error(f"Connection test failed: {e}")
            return False

    def get_available_companies(self) -> pd.DataFrame:
        try:
            query = text("""
                SELECT DISTINCT 
                    company_id,
                    'Company ' || company_id as company_name,
                    COUNT(*) as transaction_count
                FROM purchase_transactions
                GROUP BY company_id
                ORDER BY company_id
            """)
            return pd.read_sql(query, self.engine)
        except Exception as e:
            logger.error(f"Failed to get companies: {e}")
            return pd.DataFrame()

    def get_purchase_data(self, company_id: int) -> pd.DataFrame:
        try:
            data = self.fetch_purchase_data(2019, 2024)
            company_data = data[data['company_id'] == company_id]
            logger.info(f"Training data for company {company_id}: {len(company_data)} rows")
            return company_data
        except Exception as e:
            logger.error(f"Failed to get purchase data: {e}")
            return pd.DataFrame()

    def verify_actuals_mapping(self, company_id: int):
        try:
            query = text("""
                SELECT 
                    COUNT(*) as total_transactions,
                    COUNT(DISTINCT customer_id) as unique_customers,
                    SUM(amount::numeric) as total_spend
                FROM purchase_transactions 
                WHERE company_id = :company_id AND year = '25'
            """)
            
            with self.engine.connect() as conn:
                result = conn.execute(query, {"company_id": company_id})
                row = result.fetchone()
                
            return {
                "total_2025_transactions": row[0] if row else 0,
                "unique_2025_customers": row[1] if row else 0,
                "total_2025_spend": float(row[2]) if row and row[2] else 0.0
            }
        except Exception as e:
            logger.error(f"Error verifying actuals: {e}")
            return {"error": str(e)}