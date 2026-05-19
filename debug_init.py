import traceback
import sys
import os

try:
    print("Attempting to import get_predictor and initialize...")
    from healthai_predict import get_predictor, get_agent
    
    predictor = get_predictor()
    print("Predictor initialized successfully.")
    
    agent = get_agent(predictor.predict)
    print("Agent initialized successfully.")
    
    # Test a simple prediction
    res = predictor.predict("fever")
    print(f"Test prediction: {res}")
    
except Exception as e:
    print("\n--- INITIALIZATION FAILED ---")
    traceback.print_exc()
    sys.exit(1)
