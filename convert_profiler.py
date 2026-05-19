import os
import pickle
import json

# Paths
BASE = os.path.dirname(os.path.abspath(__file__))
PKL_PATH = os.path.join(BASE, "profiler", "tfidf_profiler_dict.pkl")
JSON_PATH = os.path.join(BASE, "profiler", "tfidf.json")

def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def convert_to_json(pickle_obj):
    # Ensure all objects are JSON-serializable (e.g., numpy arrays to lists)
    import numpy as np
    def serialize(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.float_, np.int_)):
            return o.item()
        raise TypeError(f"Object of type {type(o)} is not JSON serializable")
    return json.dumps(pickle_obj, default=serialize, indent=2)

def main():
    if not os.path.exists(PKL_PATH):
        print(f"Pickle file not found at {PKL_PATH}")
        return
    data = load_pickle(PKL_PATH)
    # data is expected to be a dict with keys used by healthai_predict_v4
    json_str = convert_to_json(data)
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        f.write(json_str)
    print(f"Converted profiler saved to {JSON_PATH}")

if __name__ == "__main__":
    main()
