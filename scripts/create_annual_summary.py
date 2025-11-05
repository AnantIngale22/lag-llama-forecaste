#!/usr/bin/env python3

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.database_connector import DatabaseConnector
from sqlalchemy import text
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_annual_summary_table():
    """Create annual summary table with 2020 actual values"""
    
    db_connector = DatabaseConnector()
    
    try:
        with db_connector.engine.begin() as conn:
            # Create table
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS annual_physician_summary (
                    id SERIAL PRIMARY KEY,
                    year VARCHAR(4) NOT NULL,
                    company_id INTEGER NOT NULL,
                    company_name VARCHAR(255),
                    physician_id INTEGER NOT NULL,
                    physician_name VARCHAR(255) NOT NULL,
                    total_annual_amount NUMERIC(12,2) NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """))
            
            # Clear existing data
            conn.execute(text("DELETE FROM annual_physician_summary WHERE year = '2020'"))
            
            # Insert 2020 data
            conn.execute(text("""
                INSERT INTO annual_physician_summary (year, company_id, company_name, physician_id, physician_name, total_annual_amount)
                SELECT 
                    '2020' as year,
                    pt.company_id,
                    'Company ' || pt.company_id as company_name,
                    pt.customer_id as physician_id,
                    COALESCE(c.customer_name, 'Physician ' || pt.customer_id) as physician_name,
                    SUM(pt.amount) as total_annual_amount
                FROM purchase_transactions pt
                LEFT JOIN customers c ON c.id = pt.customer_id
                WHERE pt.year = '20'
                GROUP BY pt.company_id, pt.customer_id, c.customer_name
                ORDER BY pt.company_id, total_annual_amount DESC
            """))
            
            # Create indexes
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_annual_summary_company_year ON annual_physician_summary(company_id, year)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_annual_summary_physician ON annual_physician_summary(physician_id)"))
        
        # Query results after transaction is committed
        with db_connector.engine.connect() as conn:
            result = conn.execute(text("SELECT COUNT(*) FROM annual_physician_summary WHERE year = '2020'"))
            count = result.fetchone()[0]
            
            logger.info(f"✅ Created annual_physician_summary table with {count} records for 2020")
            
            # Show sample data
            result = conn.execute(text("""
                SELECT company_name, physician_name, total_annual_amount 
                FROM annual_physician_summary 
                WHERE year = '2020' 
                ORDER BY total_annual_amount DESC 
                LIMIT 5
            """))
            
            print("\n📊 Sample 2020 Annual Summary Data:")
            print("Company | Physician | Annual Amount")
            print("-" * 50)
            for row in result:
                print(f"{row[0]} | {row[1]} | ${row[2]:,.2f}")
                
    except Exception as e:
        logger.error(f"❌ Failed to create annual summary table: {e}")
        raise

if __name__ == "__main__":
    create_annual_summary_table()