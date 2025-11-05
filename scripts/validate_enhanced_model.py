#!/usr/bin/env python3

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.database_connector import DatabaseConnector
from models.tft_model import PASForecaster
from sqlalchemy import text
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def validate_enhanced_model():
    """Train on 2019 data and validate against 2020 actuals"""
    
    db_connector = DatabaseConnector()
    
    # Get 2019 training data
    train_data = db_connector.fetch_purchase_data(2019, 2019)
    train_data = train_data[train_data['company_id'] == 1]
    
    logger.info(f"Training data: {len(train_data)} records")
    
    # Train model
    forecaster = PASForecaster(company_id=1)
    model = forecaster.train(train_data, use_feature_engineering=True)
    
    # Generate predictions for Q1 2020
    predictions = forecaster.predict(train_data, periods=1)
    
    # Get actual 2020 Q1 values
    with db_connector.engine.connect() as conn:
        result = conn.execute(text("""
            SELECT physician_id, physician_name, total_annual_amount / 4 as q1_estimate
            FROM annual_physician_summary 
            WHERE year = '2020' AND company_id = 1
            ORDER BY physician_id
        """))
        
        actuals = {row[0]: row[2] for row in result}
    
    # Compare predictions vs actuals
    print("\n🎯 Enhanced Model Validation Results:")
    print("Entity ID | Predicted | Actual | Accuracy")
    print("-" * 50)
    
    entities = train_data['entity_id'].unique()
    point_forecasts = predictions['point_forecasts']
    
    total_accuracy = 0
    count = 0
    
    for i, entity_id in enumerate(entities):
        if i < len(point_forecasts) and entity_id in actuals:
            predicted = point_forecasts[i]
            actual = actuals[entity_id]
            accuracy = max(0, 100 - abs(predicted - float(actual)) / float(actual) * 100)
            
            print(f"{entity_id} | ${predicted:,.0f} | ${actual:,.0f} | {accuracy:.1f}%")
            
            total_accuracy += accuracy
            count += 1
    
    if count > 0:
        avg_accuracy = total_accuracy / count
        print(f"\n📊 Average Accuracy: {avg_accuracy:.1f}%")
        
        # Check specific cases
        total_derm_id = 22
        acadia_id = 25
        
        if total_derm_id in entities and acadia_id in entities:
            total_idx = list(entities).index(total_derm_id)
            acadia_idx = list(entities).index(acadia_id)
            
            if total_idx < len(point_forecasts) and acadia_idx < len(point_forecasts):
                print(f"\n🔍 Key Practice Analysis:")
                print(f"Total Dermatology: Predicted ${point_forecasts[total_idx]:,.0f}, Actual ${actuals.get(total_derm_id, 0):,.0f}")
                print(f"Acadia Dermatology: Predicted ${point_forecasts[acadia_idx]:,.0f}, Actual ${actuals.get(acadia_id, 0):,.0f}")

if __name__ == "__main__":
    validate_enhanced_model()