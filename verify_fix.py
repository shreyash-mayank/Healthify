import sys
import os

# Add current dir to path
sys.path.append(os.getcwd())

print("Testing HealthAI Predictors...")

def test_v4():
    try:
        from healthai_predict_v4 import get_predictor
        p = get_predictor()
        res = p.predict("High fever, cough, and night sweats")
        print(f"V4 Result: {res['disease']} ({res['confidence']}%)")
        return True
    except Exception as e:
        print(f"V4 Failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_v5():
    try:
        from healthai_predict_v5 import get_predictor
        p = get_predictor()
        res = p.predict("Progressive dyspnoea, smoker for 30 years, wheezing")
        print(f"V5 Result: {res['disease']} ({res['confidence']}%)")
        return True
    except Exception as e:
        print(f"V5 Failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    v4_ok = test_v4()
    v5_ok = test_v5()
    
    if v4_ok or v5_ok:
        print("\nSUCCESS: At least one engine is functional.")
    else:
        print("\nFAILURE: Both engines failed.")
        sys.exit(1)
