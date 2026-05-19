import traceback
from healthai_predict_v4 import get_predictor

try:
    print("Trying to initialize predictor...")
    p = get_predictor()
    print("Success!")
except Exception as e:
    print("Error during initialization:")
    traceback.print_exc()
