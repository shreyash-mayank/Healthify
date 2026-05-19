import pandas as pd

def main():
    print("Loading master 12k dataset...")
    df1 = pd.read_csv("data/healthai_scraped_dataset_12000.csv")
    
    print("Loading respiratory dataset...")
    df2 = pd.read_csv("respiratory_scraped_apify_v3.csv")
    
    # Ensure id columns exist
    if 'id' not in df2.columns:
        df2['id'] = df2['label'] + "_" + df2.index.astype(str)
        
    df_combined = pd.concat([df1, df2], ignore_index=True)
    
    out_path = "data/healthai_scraped_dataset_16000.csv"
    df_combined.to_csv(out_path, index=False)
    print(f"Combined dataset saved to {out_path} with {len(df_combined)} rows.")

if __name__ == "__main__":
    main()
