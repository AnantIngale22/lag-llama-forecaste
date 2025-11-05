import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # Database settings
    DB_HOST = os.getenv('DB_HOST', 'localhost')
    DB_PORT = os.getenv('DB_PORT', '5432')
    DB_NAME = os.getenv('DB_NAME', 'forecast_model')
    DB_USER = os.getenv('DB_USER', 'anantingale')
    DB_PASSWORD = os.getenv('DB_PASSWORD', '')
    
    # Model settings
    MAX_EPOCHS = 50
    BATCH_SIZE = 16
    LEARNING_RATE = 1e-3
    
    # Training settings
    TRAIN_YEARS = (2019, 2024)
    PREDICT_YEAR = 2025