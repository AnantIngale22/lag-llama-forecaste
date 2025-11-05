#!/bin/bash

# Activate virtual environment and start training
echo "🚀 Starting TFT Model Training..."

# Check if venv exists
if [ -d "venv" ]; then
    echo "📦 Activating virtual environment..."
    source venv/bin/activate
elif [ -d ".venv" ]; then
    echo "📦 Activating virtual environment..."
    source .venv/bin/activate
else
    echo "⚠️  No virtual environment found. Using system Python."
fi

# Test components first
echo "🔍 Testing training components..."
python test_training_simple.py

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ Components working! Starting actual training..."
    echo ""
    
    # Run training
    python main.py --mode train --company-id 1
else
    echo ""
    echo "❌ Component test failed. Please check the errors above."
    echo "Make sure you have installed all dependencies:"
    echo "pip install -r requirements.txt"
fi