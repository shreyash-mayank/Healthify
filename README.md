# Healthify Backend System

Follow these steps to deploy and train the V2 X-ray diagnostic engine.

STEP 1: pip install -r requirements.txt

STEP 2: Download NIH dataset:
  kaggle datasets download -d nih-chest-xrays/data
  OR manual: kaggle.com/datasets/nih-chest-xrays/data
  Extract to data/nih_xray/ so it has:
    data/nih_xray/Data_Entry_2017.csv
    data/nih_xray/train_val_list.txt
    data/nih_xray/images_001/images/ ... images_012/

STEP 3: python xray_train_v2.py
  (3-5 hrs GPU, expects 78-87%)
  Creates: checkpoints/xray_efficientnet_b3.pth

STEP 4: Set ANTHROPIC_API_KEY in .env for instant fallback
  (works immediately without training)

STEP 5: python app.py
