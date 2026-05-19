import sys
import os
import json
import traceback

def test_init():
    print("--- HealthAI v4 Initialization Test ---")
    try:
        import torch
        print(f"Torch version: {torch.__version__}")
        import transformers
        print(f"Transformers version: {transformers.__version__}")
        
        # 1. Test Predictor
        print("\n1. Initializing Predictor...")
        import healthai_predict
        predictor = healthai_predict.get_predictor()
        print("Success: Predictor initialized.")
        print(f"Number of labels: {predictor.n}")
        print(f"Labels: {predictor.labels[:5]}...")
        
        # 2. Test Agent
        print("\n2. Initializing Agent...")
        agent = healthai_predict.get_agent(predictor.predict)
        print("Success: Agent initialized.")
        
        # 3. Test a mock prediction
        print("\n3. Testing prediction...")
        res = predictor.predict("fever and headache")
        print(f"Prediction result: {res['disease']} ({res['confidence']}%)")
        
        # 4. Test agent session
        print("\n4. Testing agent session...")
        session = agent.start_session("I have fever")
        print(f"Agent session status: {session['status']}")
        if session['status'] == 'asking':
            print(f"Agent question: {session['question']}")
            
        print("\n--- ALL TESTS PASSED ---")
        
    except Exception as e:
        print("\n--- TEST FAILED ---")
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    test_init()
