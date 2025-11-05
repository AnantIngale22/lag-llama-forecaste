#!/usr/bin/env python3
"""
Model Validation API Endpoints
Compare 2020 actual values vs 2020 predictions made from 2019 data
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, List, Optional
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
import logging
from datetime import datetime

from data.database_connector import DatabaseConnector
from models.tft_model import PASForecaster
from models.hybrid_forecaster import HybridForecaster

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/validation", tags=["Model Validation"])

class ValidationRequest(BaseModel):
    company_id: int
    entity_ids: Optional[List[int]] = None

class ValidationResult(BaseModel):
    entity_id: int
    entity_name: str
    predicted_2020: float
    actual_2020: float
    accuracy_percent: float
    absolute_error: float
    quarter_breakdown: Dict[str, Dict[str, float]]

class ValidationResponse(BaseModel):
    company_id: int
    validation_date: str
    overall_accuracy: float
    mae: float
    rmse: float
    total_entities: int
    results: List[ValidationResult]
    summary: Dict[str, float]

@router.post("/compare-2019-to-2020", response_model=ValidationResponse)
async def validate_2019_model_on_2020_data(request: ValidationRequest):
    """
    Train model on 2019 data and validate predictions against 2020 actual values
    """
    try:
        db_connector = DatabaseConnector()
        
        # Get 2019 training data
        train_data_2019 = db_connector.fetch_purchase_data(2019, 2019)
        train_data_2019 = train_data_2019[train_data_2019['company_id'] == request.company_id]
        
        if train_data_2019.empty:
            raise HTTPException(status_code=404, detail=f"No 2019 training data found for company {request.company_id}")
        
        # Get 2020 actual data for comparison
        actual_data_2020 = db_connector.fetch_purchase_data(2020, 2020)
        actual_data_2020 = actual_data_2020[actual_data_2020['company_id'] == request.company_id]
        
        if actual_data_2020.empty:
            raise HTTPException(status_code=404, detail=f"No 2020 actual data found for company {request.company_id}")
        
        logger.info(f"Training on {len(train_data_2019)} records from 2019")
        logger.info(f"Validating against {len(actual_data_2020)} records from 2020")
        
        # Train model on 2019 data only
        forecaster = HybridForecaster()
        forecaster.train(train_data_2019)
        
        # Generate predictions for 2020 (4 quarters)
        predictions_2020 = forecaster.predict(train_data_2019, periods=4)
        
        # Process actual 2020 data by entity
        actual_by_entity = actual_data_2020.groupby('entity_id').agg({
            'spend_amount': 'sum',
            'entity_name': 'first',
            'quarter_num': lambda x: dict(zip([f'Q{q}' for q in x], 
                                            actual_data_2020[actual_data_2020['entity_id'] == x.name]['spend_amount']))
        }).reset_index()
        
        # Get entity names
        entity_names = train_data_2019.groupby('entity_id')['entity_name'].first().to_dict()
        
        # Filter entities if specified
        if request.entity_ids:
            valid_entities = [e for e in request.entity_ids if e in entity_names]
        else:
            valid_entities = list(entity_names.keys())
        
        # Compare predictions vs actuals
        results = []
        predicted_values = []
        actual_values = []
        
        point_forecasts = predictions_2020['point_forecasts']
        
        for i, entity_id in enumerate(valid_entities):
            if i * 4 + 3 < len(point_forecasts):  # Ensure we have 4 quarters of predictions
                # Sum 4 quarters of predictions for annual total
                predicted_annual = sum(point_forecasts[i*4:(i+1)*4])
                
                # Get actual 2020 annual spending
                actual_row = actual_by_entity[actual_by_entity['entity_id'] == entity_id]
                if not actual_row.empty:
                    actual_annual = float(actual_row.iloc[0]['spend_amount'])
                    
                    # Calculate accuracy
                    absolute_error = abs(predicted_annual - actual_annual)
                    accuracy_percent = max(0, 100 - (absolute_error / actual_annual * 100)) if actual_annual > 0 else 0
                    
                    # Quarter breakdown
                    quarter_breakdown = {}
                    for q in range(4):
                        pred_q = point_forecasts[i*4 + q] if i*4 + q < len(point_forecasts) else 0
                        actual_q_data = actual_data_2020[
                            (actual_data_2020['entity_id'] == entity_id) & 
                            (actual_data_2020['quarter_num'] == q+1)
                        ]
                        actual_q = float(actual_q_data['spend_amount'].sum()) if not actual_q_data.empty else 0
                        
                        quarter_breakdown[f'Q{q+1}'] = {
                            'predicted': round(pred_q, 2),
                            'actual': round(actual_q, 2),
                            'accuracy': max(0, 100 - (abs(pred_q - actual_q) / actual_q * 100)) if actual_q > 0 else 0
                        }
                    
                    results.append(ValidationResult(
                        entity_id=entity_id,
                        entity_name=entity_names.get(entity_id, f"Entity {entity_id}"),
                        predicted_2020=round(predicted_annual, 2),
                        actual_2020=round(actual_annual, 2),
                        accuracy_percent=round(accuracy_percent, 1),
                        absolute_error=round(absolute_error, 2),
                        quarter_breakdown=quarter_breakdown
                    ))
                    
                    predicted_values.append(predicted_annual)
                    actual_values.append(actual_annual)
        
        if not results:
            raise HTTPException(status_code=400, detail="No matching entities found for validation")
        
        # Calculate overall metrics
        mae = mean_absolute_error(actual_values, predicted_values)
        rmse = np.sqrt(mean_squared_error(actual_values, predicted_values))
        overall_accuracy = 100 - (mae / np.mean(actual_values) * 100)
        
        # Summary statistics
        summary = {
            "best_accuracy": max([r.accuracy_percent for r in results]),
            "worst_accuracy": min([r.accuracy_percent for r in results]),
            "median_accuracy": np.median([r.accuracy_percent for r in results]),
            "total_predicted": sum(predicted_values),
            "total_actual": sum(actual_values),
            "total_error": sum([r.absolute_error for r in results])
        }
        
        return ValidationResponse(
            company_id=request.company_id,
            validation_date=datetime.now().isoformat(),
            overall_accuracy=round(overall_accuracy, 1),
            mae=round(mae, 2),
            rmse=round(rmse, 2),
            total_entities=len(results),
            results=results,
            summary=summary
        )
        
    except Exception as e:
        logger.error(f"Validation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Validation failed: {str(e)}")

@router.get("/accuracy-report/{company_id}")
async def get_accuracy_report(company_id: int):
    """Get a quick accuracy report for the model"""
    try:
        # Run validation
        request = ValidationRequest(company_id=company_id)
        validation_result = await validate_2019_model_on_2020_data(request)
        
        # Create simplified report
        high_accuracy_count = len([r for r in validation_result.results if r.accuracy_percent >= 90])
        medium_accuracy_count = len([r for r in validation_result.results if 80 <= r.accuracy_percent < 90])
        low_accuracy_count = len([r for r in validation_result.results if r.accuracy_percent < 80])
        
        return {
            "company_id": company_id,
            "overall_accuracy": validation_result.overall_accuracy,
            "model_reliability": "Excellent" if validation_result.overall_accuracy >= 90 else 
                               "Good" if validation_result.overall_accuracy >= 80 else 
                               "Fair" if validation_result.overall_accuracy >= 70 else "Poor",
            "entity_accuracy_distribution": {
                "high_accuracy_90_plus": high_accuracy_count,
                "medium_accuracy_80_89": medium_accuracy_count,
                "low_accuracy_below_80": low_accuracy_count
            },
            "mae_dollars": validation_result.mae,
            "rmse_dollars": validation_result.rmse,
            "total_entities_tested": validation_result.total_entities,
            "recommendation": _get_model_recommendation(validation_result.overall_accuracy)
        }
        
    except Exception as e:
        logger.error(f"Accuracy report failed: {e}")
        raise HTTPException(status_code=500, detail=f"Report generation failed: {str(e)}")

def _get_model_recommendation(accuracy: float) -> str:
    """Get recommendation based on model accuracy"""
    if accuracy >= 95:
        return "Model is highly reliable. Safe to use for business decisions."
    elif accuracy >= 90:
        return "Model shows excellent performance. Recommended for forecasting."
    elif accuracy >= 85:
        return "Model performance is good. Use with confidence but monitor results."
    elif accuracy >= 80:
        return "Model performance is acceptable. Consider additional validation."
    elif accuracy >= 70:
        return "Model needs improvement. Use with caution and manual verification."
    else:
        return "Model requires significant improvement before production use."