"""
HealthAI Fix Checker
====================
Run this FIRST to find out exactly why the engine is offline.
It checks every possible cause and tells you exactly what to fix.

Run: python fix_checker.py
"""

import os, sys, json

print("=" * 60)
print("  HealthAI — Offline Engine Diagnosis")
print("=" * 60)

issues  = []
ok      = []

# ── 1. Check Python packages ───────────────────────────────────────────────
print("\n[1/6] Checking required packages...")
required = {
    "flask":        "pip install flask",
    "flask_cors":   "pip install flask-cors",
    "torch":        "pip install torch",
    "transformers": "pip install transformers",
    "sklearn":      "pip install scikit-learn",
    "numpy":        "pip install numpy",
}
for pkg, install_cmd in required.items():
    try:
        __import__(pkg)
        ok.append(f"  Package '{pkg}' — OK")
    except ImportError:
        issues.append(f"  MISSING: '{pkg}' — fix: {install_cmd}")

# ── 2. Check model files ───────────────────────────────────────────────────
print("[2/6] Checking model files...")
model_files = {
    "outputs_v4/best_model_v4.pt":               "v4 model weights",
    "outputs/best_model.pt":                      "v3 model weights (fallback)",
    "profiler_v4/tfidf_profiler_v4.pkl":          "v4 TF-IDF profiler",
    "profiler/tfidf_profiler.pkl":                "v3 TF-IDF profiler (fallback)",
    "outputs_v4/tokenizer_v4/tokenizer_config.json": "v4 tokenizer",
    "checkpoints/tokenizer/tokenizer_config.json":   "v3 tokenizer (fallback)",
}
found_model    = False
found_profiler = False
found_tokenizer= False

for path, desc in model_files.items():
    exists = os.path.exists(path)
    if exists:
        size = os.path.getsize(path)
        ok.append(f"  Found: {path} ({size/1e6:.1f} MB) — {desc}")
        if "model" in path:     found_model     = True
        if "profiler" in path:  found_profiler  = True
        if "tokenizer" in path: found_tokenizer = True
    else:
        print(f"  (not found) {path}")

if not found_model:
    issues.append("  MISSING: No model .pt file found anywhere. Run step6_train_phase2.py or step7b_retrain_v4.py")
if not found_profiler:
    issues.append("  MISSING: No TF-IDF profiler found. Run step3_tfidf.py or step7b_retrain_v4.py")
if not found_tokenizer:
    issues.append("  INFO: No local tokenizer — will download Bio_ClinicalBERT (~440MB). Needs internet.")

# ── 3. Check predict file ──────────────────────────────────────────────────
print("[3/6] Checking predict files...")
predict_files = [
    "healthai_predict_v4.py",
    "healthai_predict_v3.py",
    "healthai_predict.py",
]
found_predict = False
for f in predict_files:
    if os.path.exists(f):
        ok.append(f"  Found: {f}")
        found_predict = True
        break
if not found_predict:
    issues.append("  MISSING: No healthai_predict_v*.py file found. Download from the files provided.")

# ── 4. Check app.py ───────────────────────────────────────────────────────
print("[4/6] Checking app.py...")
if os.path.exists("app.py"):
    ok.append("  Found: app.py")
    # Check if it has CORS
    with open("app.py") as f:
        content = f.read()
    if "CORS" not in content and "flask_cors" not in content:
        issues.append("  WARNING: app.py does not have CORS enabled. Frontend JS calls will be blocked.")
    if "5000" not in content and "port" not in content.lower():
        issues.append("  WARNING: app.py port may not be 5000. Check what port your frontend is calling.")
else:
    issues.append("  MISSING: app.py not found in current folder.")

# ── 5. Check if port 5000 is in use ──────────────────────────────────────
print("[5/6] Checking port 5000...")
import socket
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.settimeout(1)
port_in_use = sock.connect_ex(("127.0.0.1", 5000)) == 0
sock.close()

if port_in_use:
    ok.append("  Port 5000 is open — something IS running on it.")
    print("  Something is running on port 5000.")
    print("  Try opening http://localhost:5000/health in your browser.")
    print("  If you see a response, Flask is running but your frontend URL may be wrong.")
else:
    issues.append("  Port 5000 is CLOSED — Flask is not running. Run: python app.py")

# ── 6. Check frontend API URL ─────────────────────────────────────────────
print("[6/6] Checking frontend for API URL...")
frontend_files = []
for root, dirs, files in os.walk("."):
    for f in files:
        if f.endswith((".html",".js")) and "node_modules" not in root:
            frontend_files.append(os.path.join(root, f))

for fpath in frontend_files[:20]:
    try:
        with open(fpath, encoding="utf-8", errors="ignore") as f:
            content = f.read()
        if "fetch(" in content or "axios" in content or "XMLHttpRequest" in content:
            # Extract fetch URLs
            import re
            urls = re.findall(r'fetch\(["\']([^"\']+)["\']', content)
            for url in urls:
                if "predict" in url or "health" in url or "chat" in url:
                    print(f"  Found API call in {fpath}: {url}")
                    if "localhost:5000" not in url and "127.0.0.1:5000" not in url:
                        issues.append(
                            f"  WRONG URL in {fpath}: '{url}'\n"
                            f"    Should be: http://localhost:5000/predict")
    except:
        pass

# ── Report ────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  DIAGNOSIS REPORT")
print("=" * 60)

if ok:
    print(f"\n  OK ({len(ok)} checks passed):")
    for item in ok:
        print(f"  {item}")

if issues:
    print(f"\n  PROBLEMS FOUND ({len(issues)}):")
    for i, item in enumerate(issues, 1):
        print(f"\n  Problem {i}: {item}")

    print("\n" + "=" * 60)
    print("  HOW TO FIX — in order:")
    print("=" * 60)

    step = 1
    for item in issues:
        if "MISSING" in item and "pip install" in item:
            pkg = item.split("pip install")[1].strip()
            print(f"\n  Step {step}: Open Command Prompt and run:")
            print(f"    pip install {pkg}")
            step += 1
        elif "model .pt" in item:
            print(f"\n  Step {step}: Model not trained yet.")
            print(f"    Run: python step6_train_phase2.py")
            print(f"    OR:  python step7b_retrain_v4.py")
            step += 1
        elif "profiler" in item:
            print(f"\n  Step {step}: TF-IDF profiler missing.")
            print(f"    Run: python step3_tfidf.py")
            step += 1
        elif "Port 5000 is CLOSED" in item:
            print(f"\n  Step {step}: Flask is not running.")
            print(f"    Open Command Prompt in your project folder and run:")
            print(f"    python app.py")
            step += 1
        elif "CORS" in item:
            print(f"\n  Step {step}: Add CORS to app.py.")
            print(f"    Run: pip install flask-cors")
            print(f"    Add to top of app.py:")
            print(f"      from flask_cors import CORS")
            print(f"      CORS(app)")
            step += 1
        elif "WRONG URL" in item:
            print(f"\n  Step {step}: Wrong API URL in frontend.")
            print(f"    Change the fetch URL to: http://localhost:5000/predict")
            step += 1
        else:
            print(f"\n  Step {step}: {item}")
            step += 1
else:
    print("\n  No problems found!")
    print("  If engine still shows offline, try:")
    print("  1. Stop and restart app.py")
    print("  2. Hard refresh your browser (Ctrl+Shift+R)")
    print("  3. Open http://localhost:5000/health in browser")

print("\n" + "=" * 60)
print("  After fixing all issues, run: python app.py")
print("  Then check: http://localhost:5000/health")
print("=" * 60)
