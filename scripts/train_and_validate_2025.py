#!/usr/bin/env python3
"""
Train and Validate 2025 Predictions Script
==========================================
This script demonstrates the new approach:
1. Train on 2019-2024 data
2. Predict 2025 data
3. Cross-check with actual 2025 data
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
import pandas as pd
from data.database_connector import DatabaseConnector
from models.tft_model import PASForecaster
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def train_and_validate_2025(company_id: int = 1):
    """
    Complete workflow: Train on 2019-2024, predict 2025, validate against actuals
    """
    logger.info("🚀 Starting 2025 Prediction and Validation Workflow")
    
    # Initialize database connector
    db = DatabaseConnector()
    
    # Step 1: Load training data (2019-2024)
    logger.info("📊 Loading training data (2019-2024)...")
    training_data = db.get_purchase_data(company_id)
    
    if training_data.empty:
        logger.error(f"❌ No training data found for company {company_id}")
        return None
    
    logger.info(f"✅ Loaded {len(training_data)} training records")
    logger.info(f"📅 Training period: {training_data['timestamp'].min()} to {training_data['timestamp'].max()}")
    logger.info(f"👥 Unique entities: {training_data['entity_id'].nunique()}")
    
    # Step 2: Train the model
    logger.info("🤖 Training TFT model on 2019-2024 data...")
    forecaster = PASForecaster(company_id)
    model = forecaster.train(training_data)
    
    # Step 3: Generate 2025 predictions
    logger.info("🔮 Generating 2025 predictions...")
    predictions = forecaster.predict(training_data, periods=4)  # 4 quarters of 2025
    
    # Step 4: Load actual 2025 data for validation
    logger.info("📋 Loading actual 2025 data for validation...")
    actual_2025_data = db.get_actual_2025_data(company_id)
    
    if actual_2025_data.empty:
        logger.warning("⚠️ No actual 2025 data found for validation")
        logger.info("📊 Model training completed successfully, but validation not possible")
        return {
            "model": forecaster,
            "predictions": predictions,
            "validation_possible": False,
            "message": "No 2025 actual data available for validation"
        }
    
    # Step 5: Cross-check predictions with actuals
    logger.info("🔍 Cross-checking predictions with actual 2025 data...")
    validation_results = validate_predictions(predictions, actual_2025_data)
    
    # Step 6: Display results
    display_validation_results(validation_results)
    
    return {
        "model": forecaster,
        "predictions": predictions,
        "actual_data": actual_2025_data,
        "validation_results": validation_results,
        "validation_possible": True
    }

def validate_predictions(predictions, actual_data):
    """
    Compare model predictions with actual 2025 data
    """
    validation_results = {
        "entity_comparisons": [],
        "overall_metrics": {},
        "accuracy_summary": {}
    }
    
    # Convert actual data to comparison format
    actuals_by_entity = {}
    for _, row in actual_data.iterrows():
        entity_id = int(row['entity_id'])
        quarter = int(row['quarter'])
        actual_spend = float(row['actual_spend'])
        
        if entity_id not in actuals_by_entity:
            actuals_by_entity[entity_id] = {}
        actuals_by_entity[entity_id][quarter] = actual_spend
    
    # Get predicted values (assuming quarterly predictions)
    predicted_values = predictions.get('point_forecasts', [])
    entities = predictions.get('entities', [])
    
    if not predicted_values or not entities:
        logger.warning("No predictions available for validation")
        return validation_results
    
    # Compare predictions with actuals
    all_predicted = []
    all_actual = []
    entity_accuracies = []
    
    for i, entity_id in enumerate(entities):
        if entity_id in actuals_by_entity:
            entity_comparison = {
                "entity_id": entity_id,
                "quarterly_comparisons": [],
                "entity_accuracy": 0
            }
            
            entity_predicted = []
            entity_actual = []
            
            # Compare each quarter (assuming 4 quarters predicted)
            for quarter in range(1, 5):  # Q1, Q2, Q3, Q4
                pred_index = i * 4 + (quarter - 1)  # Assuming 4 periods per entity
                
                if pred_index < len(predicted_values) and quarter in actuals_by_entity[entity_id]:
                    predicted_amount = predicted_values[pred_index]
                    actual_amount = actuals_by_entity[entity_id][quarter]
                    
                    # Calculate accuracy metrics
                    absolute_error = abs(predicted_amount - actual_amount)
                    percentage_error = (absolute_error / actual_amount * 100) if actual_amount > 0 else 0
                    accuracy = max(0, 100 - percentage_error)
                    
                    entity_comparison["quarterly_comparisons"].append({
                        "quarter": quarter,
                        "predicted": round(predicted_amount, 2),
                        "actual": round(actual_amount, 2),
                        "absolute_error": round(absolute_error, 2),
                        "percentage_error": round(percentage_error, 2),
                        "accuracy": round(accuracy, 2)
                    })
                    
                    entity_predicted.append(predicted_amount)
                    entity_actual.append(actual_amount)
                    all_predicted.append(predicted_amount)
                    all_actual.append(actual_amount)
            
            if entity_predicted:
                # Calculate entity-level accuracy
                entity_mae = mean_absolute_error(entity_actual, entity_predicted)
                entity_mape = np.mean([abs((a - p) / a * 100) for a, p in zip(entity_actual, entity_predicted) if a > 0])
                entity_accuracy = max(0, 100 - entity_mape)
                
                entity_comparison["entity_accuracy"] = round(entity_accuracy, 2)
                entity_comparison["mae"] = round(entity_mae, 2)
                entity_accuracies.append(entity_accuracy)
                
                validation_results["entity_comparisons"].append(entity_comparison)
    
    # Calculate overall metrics
    if all_predicted and all_actual:
        overall_mae = mean_absolute_error(all_actual, all_predicted)
        overall_mse = mean_squared_error(all_actual, all_predicted)
        overall_rmse = np.sqrt(overall_mse)
        overall_mape = np.mean([abs((a - p) / a * 100) for a, p in zip(all_actual, all_predicted) if a > 0])
        overall_accuracy = max(0, 100 - overall_mape)
        
        validation_results["overall_metrics"] = {
            "mae": round(overall_mae, 2),
            "mse": round(overall_mse, 2),
            "rmse": round(overall_rmse, 2),
            "mape": round(overall_mape, 2),
            "accuracy": round(overall_accuracy, 2)
        }
        
        validation_results["accuracy_summary"] = {
            "entities_validated": len(entity_accuracies),
            "average_entity_accuracy": round(np.mean(entity_accuracies), 2),
            "best_entity_accuracy": round(max(entity_accuracies), 2) if entity_accuracies else 0,
            "worst_entity_accuracy": round(min(entity_accuracies), 2) if entity_accuracies else 0,
            "entities_above_80_percent": sum(1 for acc in entity_accuracies if acc >= 80),
            "entities_above_90_percent": sum(1 for acc in entity_accuracies if acc >= 90)
        }
    
    return validation_results

def display_validation_results(validation_results):
    """
    Display validation results in a readable format
    """
    logger.info("=" * 60)
    logger.info("📊 2025 PREDICTION VALIDATION RESULTS")
    logger.info("=" * 60)
    
    if not validation_results.get("overall_metrics"):
        logger.warning("⚠️ No validation metrics available")
        return
    
    # Overall metrics
    metrics = validation_results["overall_metrics"]
    logger.info(f"🎯 Overall Model Accuracy: {metrics['accuracy']}%")
    logger.info(f"📏 Mean Absolute Error: ${metrics['mae']:,.2f}")
    logger.info(f"📐 Root Mean Square Error: ${metrics['rmse']:,.2f}")
    logger.info(f"📊 Mean Absolute Percentage Error: {metrics['mape']:.2f}%")
    
    # Accuracy summary
    summary = validation_results["accuracy_summary"]
    logger.info(f"\n👥 Entity Performance Summary:")
    logger.info(f"   Entities Validated: {summary['entities_validated']}")
    logger.info(f"   Average Accuracy: {summary['average_entity_accuracy']}%")
    logger.info(f"   Best Entity: {summary['best_entity_accuracy']}%")
    logger.info(f"   Worst Entity: {summary['worst_entity_accuracy']}%")
    logger.info(f"   Entities ≥80% Accurate: {summary['entities_above_80_percent']}")
    logger.info(f"   Entities ≥90% Accurate: {summary['entities_above_90_percent']}")
    
    # Top performing entities
    entity_comparisons = validation_results["entity_comparisons"]
    if entity_comparisons:
        logger.info(f"\n🏆 Top 3 Most Accurate Entities:")
        sorted_entities = sorted(entity_comparisons, key=lambda x: x['entity_accuracy'], reverse=True)
        for i, entity in enumerate(sorted_entities[:3], 1):
            logger.info(f"   {i}. Entity {entity['entity_id']}: {entity['entity_accuracy']}% (MAE: ${entity['mae']:,.2f})")
    
    logger.info("=" * 60)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train on 2019-2024 data and validate 2025 predictions')
    parser.add_argument('--company-id', type=int, default=1, help='Company ID to process')
    
    args = parser.parse_args()
    
    try:
        results = train_and_validate_2025(args.company_id)
        
        if results and results.get("validation_possible"):
            logger.info("✅ Training and validation completed successfully!")
            logger.info(f"🎯 Model achieved {results['validation_results']['overall_metrics']['accuracy']:.1f}% accuracy on 2025 data")
        else:
            logger.info("✅ Training completed, but validation data not available")
            
    except Exception as e:
        logger.error(f"❌ Error during training and validation: {e}")
        import traceback
        logger.error(traceback.format_exc())