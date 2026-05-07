"""
run_ui.py — One-click launcher for the Keystroke Authentication UI.
Run this from your project root:  python run_ui.py
Then open:  http://127.0.0.1:5000
"""
import subprocess, sys, os, webbrowser, time
from pathlib import Path

def check_and_install(package, import_name=None):
    import_name = import_name or package
    try:
        __import__(import_name)
    except ImportError:
        print(f"  Installing {package}...")
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', package, '-q'])

print("\n" + "="*60)
print("  Keystroke Biometric Authentication — UI Launcher")
print("="*60)
print("\nChecking dependencies...")
for pkg, imp in [
    ('flask',       'flask'),
    ('flask-cors',  'flask_cors'),
    ('numpy',       'numpy'),
    ('scikit-learn','sklearn'),
    ('scipy',       'scipy'),
    ('joblib',      'joblib'),
]:
    check_and_install(pkg, imp)
print("  All dependencies OK ✓")

# Verify project folders exist
models_dir = Path('models')
live_dir   = Path('live_models')
live_dir.mkdir(parents=True, exist_ok=True)

if not models_dir.exists():
    print(f"\n  WARNING: models/ folder not found at {models_dir.absolute()}")
    print("  The UI will still work — enrollment trains fresh models in live_models/")
    print("  If you have trained models from notebook 04, make sure models/ is in")
    print("  the same folder as this script.")
else:
    files = list(models_dir.glob('*.pkl'))
    print(f"\n  Found {len(files)} model files in models/")

print(f"\n  Live models stored in: {live_dir.absolute()}")
print(f"\n  Starting Flask server...")
print(f"  Open your browser at: http://127.0.0.1:5000")
print("="*60 + "\n")

# Open browser after short delay
def open_browser():
    time.sleep(2)
    webbrowser.open('http://127.0.0.1:5000')

import threading
t = threading.Thread(target=open_browser, daemon=True)
t.start()

# Run the Flask app
os.chdir(Path(__file__).parent)
exec(open('app.py').read())
