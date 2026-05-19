import torch
import os

IMAGE_PT = 'checkpoints/image_encoder.pt'

if os.path.exists(IMAGE_PT):
    print(f"Loading {IMAGE_PT}...")
    try:
        data = torch.load(IMAGE_PT, map_location='cpu')
        print("SUCCESS: Image encoder loaded.")
    except Exception as e:
        print(f"FAILED: {e}")
        import traceback
        traceback.print_exc()
else:
    print(f"File not found: {IMAGE_PT}")
