# Keystroke Authentication — Real-Life Testing UI

A Flask + HTML dashboard to **enroll yourself** and **test impostor detection** live.

---

## How to Run

```bash
# From your project root (same folder as app.py)
pip install flask flask-cors scipy scikit-learn joblib
python run_ui.py
```

Then open **http://127.0.0.1:5000** in your browser.

---

## File Structure

Place these files in your project root:

```
your-project/
├── app.py                    ← Flask backend
├── run_ui.py                 ← One-click launcher
├── static/
│   └── index.html            ← The UI
├── models/                   ← Your trained Aalto models (from notebook 04)
│   ├── scaler_aalto.pkl
│   ├── clip_bounds_aalto.pkl
│   └── ...
└── live_models/              ← Auto-created — stores your personal enrollment
    └── user_demo/
        ├── ocsvm.pkl
        ├── scaler.pkl
        ├── clip_bounds.pkl
        └── threshold.json
```

---

## Step-by-Step Testing Protocol

### Step 1 — Enroll yourself
1. Open the UI → click **01 · Enroll**
2. Type your User ID (e.g. `alice`)
3. Type freely in the box for **3–5 minutes** — emails, sentences, anything
4. You need **at least 50 keystrokes** (the button activates after that)
5. Click **Train My Model** → wait 2–3 seconds
6. You should see: `✓ ENROLLED — X windows trained`

### Step 2 — Test yourself (genuine user)
1. Click **02 · Live Test**
2. Enter the same User ID you enrolled with
3. Start typing naturally in the test box
4. Every 20 keystrokes → the system scores your behavior
5. You should see **✓ ACCEPT** consistently

### Step 3 — Impostor test (the fun part)
1. While still logged in as yourself, hand the keyboard to a friend
2. Ask them to type normally in the test box
3. Watch the score drop — **⚠ ALERT** should appear within 60–90 seconds
4. The red bar fills up → ALERT triggers
5. Record: time to first ALERT, how many windows it took

### Step 4 — Try to fool the system
- Type very slowly or very fast (deliberate speed change)
- Type with one finger instead of your normal style
- Ask the friend to try to mimic your speed
- The system should still flag them because rhythm and dwell times are different

---

## API Endpoints (for your report)

| Endpoint | Method | What it does |
|---|---|---|
| `POST /enroll` | POST | Accept raw key events, train OC-SVM, save model |
| `POST /score` | POST | Score one window against enrolled model |
| `GET /status/<user_id>` | GET | Check if user is enrolled |
| `POST /reset/<user_id>` | POST | Clear score buffer (new session) |

---

## What to Record for Your Report

Create this table from your live tests:

| Test | User | Tester | Windows until ALERT | Final decision |
|---|---|---|---|---|
| Genuine | Alice | Alice | Never alerted | ACCEPT |
| Impostor | Alice | Bob | Window 3 | ALERT |
| Impostor | Alice | Carol | Window 4 | ALERT |
| Genuine tired | Alice | Alice (tired) | Never / Window 8 | ACCEPT / ALERT |

---

## Troubleshooting

**"Cannot connect to Flask server"** — Make sure `python app.py` is running first.

**"User not enrolled"** — Go to Enroll tab and train your model first.

**"Need more keystrokes"** — Type for longer during enrollment. Aim for 200+ keystrokes.

**Score never changes from ACCEPT for impostor** — The model might need more enrollment data.
Re-enroll with 5+ minutes of typing.

**ALERT fires for genuine user too often** — The model threshold is too strict.
This means your typing is inconsistent. Try enrolling with more keystrokes or 
on a different day when you are warmer.
