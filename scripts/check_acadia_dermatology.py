#!/usr/bin/env python3

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.database_connector import DatabaseConnector
from sqlalchemy import text

def check_acadia_dermatology():
    """Check Acadia Dermatology values in database"""
    
    db_connector = DatabaseConnector()
    
    try:
        with db_connector.engine.connect() as conn:
            # Search for Acadia Dermatology in customers table
            result = conn.execute(text("""
                SELECT id, customer_name 
                FROM customers 
                WHERE LOWER(customer_name) LIKE '%acadia%' 
                   OR LOWER(customer_name) LIKE '%dermatology%'
            """))
            
            print("🔍 Customers matching 'Acadia' or 'Dermatology':")
            customers = result.fetchall()
            for row in customers:
                print(f"ID: {row[0]}, Name: {row[1]}")
            
            if customers:
                # Get transaction data for these customers
                customer_ids = [str(row[0]) for row in customers]
                result = conn.execute(text(f"""
                    SELECT pt.customer_id, c.customer_name, pt.year, pt.quarter, 
                           SUM(pt.amount) as total_amount, COUNT(*) as transaction_count
                    FROM purchase_transactions pt
                    JOIN customers c ON c.id = pt.customer_id
                    WHERE pt.customer_id IN ({','.join(customer_ids)})
                    GROUP BY pt.customer_id, c.customer_name, pt.year, pt.quarter
                    ORDER BY pt.customer_id, pt.year, pt.quarter
                """))
                
                print("\n📊 Transaction Data:")
                print("Customer ID | Name | Year | Quarter | Amount | Count")
                print("-" * 70)
                for row in result:
                    print(f"{row[0]} | {row[1]} | 20{row[2]} | {row[3]} | ${row[4]:,.2f} | {row[5]}")
                
                # Check annual summary table
                result = conn.execute(text(f"""
                    SELECT physician_id, physician_name, year, total_annual_amount
                    FROM annual_physician_summary
                    WHERE physician_id IN ({','.join(customer_ids)})
                    ORDER BY physician_id, year
                """))
                
                print("\n📋 Annual Summary Data:")
                print("Physician ID | Name | Year | Annual Amount")
                print("-" * 60)
                for row in result:
                    print(f"{row[0]} | {row[1]} | {row[2]} | ${row[3]:,.2f}")
            else:
                print("❌ No customers found matching 'Acadia' or 'Dermatology'")
                
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    check_acadia_dermatology()