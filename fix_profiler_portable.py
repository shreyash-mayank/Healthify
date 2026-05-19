import pickle
import os
import sys
import numpy as np
import json

# Mock the class for extraction
class TFIDFDiseaseProfiler:
    def __init__(self, *args, **kwargs):
        pass

import types
mock_mod = types.ModuleType("step3_tfidf")
mock_mod.TFIDFDiseaseProfiler = TFIDFDiseaseProfiler
sys.modules["step3_tfidf"] = mock_mod
sys.modules["__main__"].TFIDFDiseaseProfiler = TFIDFDiseaseProfiler

PROFILER_PATH = 'profiler/tfidf_profiler.pkl'
VECTORIZER_PATH = 'profiler/vectorizer.pkl'
CENTROIDS_PATH = 'profiler/centroids.npz'
METADATA_PATH = 'profiler/metadata.json'

def fix():
    if not os.path.exists(PROFILER_PATH):
        print(f"Error: {PROFILER_PATH} not found.")
        return

    print(f"Attempting to load {PROFILER_PATH}...")
    try:
        with open(PROFILER_PATH, 'rb') as f:
            obj = pickle.load(f)
        
        print("Success! Extracting data...")
        
        # 1. Save Vectorizer (standard sklearn object)
        with open(VECTORIZER_PATH, 'wb') as f:
            pickle.dump(obj.vectorizer, f)
        
        # 2. Save Centroids as NPZ
        # Centroids is a dict of {label_id: array}
        np.savez(CENTROIDS_PATH, **{str(k): v for k, v in obj.centroids.items()})
        
        # 3. Save Metadata as JSON
        metadata = {
            "num_labels":     getattr(obj, 'num_labels', 12),
            "disease_labels": getattr(obj, 'disease_labels', {}),
            "label_names":    getattr(obj, 'label_names', {}),
        }
        with open(METADATA_PATH, 'w') as f:
            json.dump(metadata, f, indent=2)
            
        print(f"Finished! Clean files saved in profiler/")
        
    except Exception as e:
        print(f"Failed to load or save: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    fix()
