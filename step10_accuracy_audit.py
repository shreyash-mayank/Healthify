import os
import json
import torch
import numpy as np
import pandas as pd
from healthai_predict_v4 import HealthAIPredictor

def run_audit():
    print("=" * 60)
    print("HEALTHAI — ACCURACY AUDIT (Universal Sieve)")
    print("=" * 60)
    
    predictor = HealthAIPredictor()
    test_csv  = "data/test.csv"
    
    if not os.path.exists(test_csv):
        print(f"Error: {test_csv} not found. Run step3_tfidf.py first.")
        return

    df = pd.read_csv(test_csv)
    # Take a larger sample for better statistical significance
    sample_df = df.sample(200, random_state=42)
    
    results = []
    print(f"\nEvaluating {len(sample_df)} samples...")
    
    for i, row in sample_df.iterrows():
        true_label = row['label']
        text       = row['input_text']
        
        pred_result = predictor.predict(text)
        top3_names  = [d for d, c in pred_result['top3']]
        
        results.append({
            'true': true_label,
            'predicted': pred_result['disease'],
            'in_top3': true_label in top3_names
        })
        
        if (i+1) % 50 == 0:
            print(f"  Processed {i+1}/200...")

    res_df = pd.DataFrame(results)
    
    print("\n" + "=" * 40)
    print(f"{'Disease':<25} | {'In-Top-3 Accuracy':>10}")
    print("-" * 40)
    
    summary = res_df.groupby('true')['in_top3'].mean()
    for disease, acc in summary.items():
        print(f"{disease:<25} | {acc:>10.1%}")
    
    print("-" * 40)
    total_acc = res_df['in_top3'].mean()
    print(f"{'TOTAL SYSTEM ACCURACY':<25} | {total_acc:>10.1%}")
    print("=" * 40)

if __name__ == "__main__":
    run_audit()
