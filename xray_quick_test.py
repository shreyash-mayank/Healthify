"""
Quick test script — verify X-ray predictor works with sample images.
Run this BEFORE integrating into the app.

Usage:
  python xray_quick_test.py                    # tests all PNGs in current dir
  python xray_quick_test.py path/to/image.png  # test single image
"""
import sys, os, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from xray_predictor import predict_xray, xray_health_check

def test_image(img_path: str):
    with open(img_path, "rb") as f:
        img_bytes = f.read()

    ext = img_path.lower().split(".")[-1]
    media_map = {"png": "image/png", "jpg": "image/jpeg",
                 "jpeg": "image/jpeg", "webp": "image/webp"}
    media_type = media_map.get(ext, "image/png")

    result = predict_xray(img_bytes, media_type)

    print(f"\n{'─'*50}")
    print(f"Image   : {os.path.basename(img_path)}")
    print(f"Source  : {result.get('source','?')}")
    if "error" in result:
        print(f"ERROR   : {result['error']}")
        return

    print(f"Disease : {result['disease_display']}")
    print(f"Confid. : {result['confidence_score']*100:.1f}% ({result['confidence_level']})")
    print(f"Findings: {result['findings'][:120]}...")
    if "top3" in result:
        print("Top 3   :")
        for item in result["top3"]:
            print(f"           {item['display']:<35} {item['confidence']*100:.1f}%")

if __name__ == "__main__":
    print("\n=== HealthAI X-Ray Quick Test ===")
    hc = xray_health_check()
    print(f"Mode: {hc['mode']} | Status: {hc['status']}")

    if len(sys.argv) > 1:
        test_image(sys.argv[1])
    else:
        images = glob.glob("*.png") + glob.glob("*.jpg") + glob.glob("*.jpeg")
        if not images:
            print("No images found in current directory.")
            print("Usage: python xray_quick_test.py path/to/xray.png")
        else:
            for img in images[:5]:  # test first 5
                test_image(img)
    print()
