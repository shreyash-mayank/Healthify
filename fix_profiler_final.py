import pickle
import os
import sys
import numpy as np

# We need to define the class in the exact location pickle expects it
# If it was saved in step3_tfidf, it might be step3_tfidf.TFIDFDiseaseProfiler
class TFIDFDiseaseProfiler:
    def __init__(self, *args, **kwargs):
        pass

# Force the class into multiple potential namespaces
import types
mock_mod = types.ModuleType("step3_tfidf")
mock_mod.TFIDFDiseaseProfiler = TFIDFDiseaseProfiler
sys.modules["step3_tfidf"] = mock_mod

# Also put it in __main__ just in case
sys.modules["__main__"].TFIDFDiseaseProfiler = TFIDFDiseaseProfiler

PROFILER_PATH = 'profiler/tfidf_profiler.pkl'
CLEAN_PATH    = 'profiler/clean_profiler.pkl'

def fix():
    if not os.path.exists(PROFILER_PATH):
        print(f"Error: {PROFILER_PATH} not found.")
        return

    print(f"Attempting to load {PROFILER_PATH}...")
    try:
        with open(PROFILER_PATH, 'rb') as f:
            obj = pickle.load(f)
        
        print("Success! Extracting data...")
        # Extract only the raw components
        clean_data = {
            "vectorizer":     obj.vectorizer,
            "centroids":      obj.centroids,
            "num_labels":     getattr(obj, 'num_labels', 12),
            "disease_labels": getattr(obj, 'disease_labels', {}),
            "label_names":    getattr(obj, 'label_names', {}),
        }
        
        with open(CLEAN_PATH, 'wb') as f:
            pickle.dump(clean_data, f)
        
        print(f"Finished! Saved to {CLEAN_PATH}")
        
    except Exception as e:
        print(f"Failed to load or save: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    fix()
