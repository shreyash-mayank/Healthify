import pandas as pd
from sklearn.model_selection import train_test_split
import os

def main():
    print("Loading respiratory dataset...")
    df_resp = pd.read_csv("respiratory_scraped_apify_v3.csv")
    
    # Existing labels are 0-11
    # We assign:
    RESP_MAP = {
        'tuberculosis': 12,
        'copd': 13,
        'asthma': 14,
        'pneumonia': 15
    }
    
    df_resp['label_id'] = df_resp['label'].map(RESP_MAP)
    
    # Ensure ID exists and is properly formatted
    if 'id' not in df_resp.columns:
        df_resp['id'] = df_resp['label'] + "_" + df_resp.index.astype(str)
        
    print("Splitting respiratory data 80/10/10...")
    train_r, temp_r = train_test_split(df_resp, test_size=0.2, random_state=42, stratify=df_resp['label_id'])
    val_r, test_r = train_test_split(temp_r, test_size=0.5, random_state=42, stratify=temp_r['label_id'])
    
    print("Loading existing data/train.csv, val.csv, test.csv...")
    train_e = pd.read_csv("data/train.csv")
    val_e = pd.read_csv("data/val.csv")
    test_e = pd.read_csv("data/test.csv")
    
    # Append
    train_new = pd.concat([train_e, train_r], ignore_index=True)
    val_new = pd.concat([val_e, val_r], ignore_index=True)
    test_new = pd.concat([test_e, test_r], ignore_index=True)
    
    # Shuffle the train set to evenly distribute the new classes across batches
    train_new = train_new.sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    print(f"Final Train Size: {len(train_new)} (was {len(train_e)})")
    
    train_new.to_csv("data/train.csv", index=False)
    val_new.to_csv("data/val.csv", index=False)
    test_new.to_csv("data/test.csv", index=False)
    
    print("Data merging complete!")

if __name__ == "__main__":
    main()
