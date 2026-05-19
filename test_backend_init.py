import os, sys
from healthai_predict_v4 import get_predictor

try:
    print("Initializing predictor...")
    predictor = get_predictor()
    print("SUCCESS: Predictor initialized.")
    print(f"Labels: {len(predictor.labels)}")
    
    test_text = "high fever, severe headache, joint pain, rash"
    print(f"\nTesting prediction: '{test_text}'")
    result = predictor.predict(test_text)
    print(f"Result: {result['disease']} ({result['confidence']}% confidence)")
    
except Exception as e:
    print(f"FAILED: {e}")
    import traceback
    traceback.print_exc()
