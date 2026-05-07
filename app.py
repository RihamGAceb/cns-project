"""
Keystroke Biometric Authentication — Flask Backend
Handles enrollment and live scoring using saved models.
"""
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import json
import time
from collections import deque
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
import threading

app = Flask(__name__, static_folder='static')
CORS(app)

# ── Paths ──────────────────────────────────────────────────────────────────────
MODELS_DIR  = Path('models')
LIVE_DIR    = Path('live_models')   # models trained from UI enrollment
LIVE_DIR.mkdir(parents=True, exist_ok=True)
STATS_FILE = Path('user_statistics.json')

# ── Feature column order (must match training) ─────────────────────────────────
FEAT_COLS = [
    'dwell_mean','dwell_std','dwell_median','dwell_iqr','dwell_skew',
    'flight_mean','flight_std','flight_median','flight_iqr','flight_skew',
    'dd_mean','dd_std','dd_median','dd_iqr','dd_skew',
    'dwell_cv','flight_cv','dd_cv','pause_rate','fast_rate','typing_speed'
]

# ── Load shared preprocessing artifacts ───────────────────────────────────────
try:
    scaler      = joblib.load(MODELS_DIR / 'scaler_aalto.pkl')
    clip_bounds = joblib.load(MODELS_DIR / 'clip_bounds_aalto.pkl')
    print("Loaded existing scaler and clip bounds from models/")
except Exception as e:
    scaler      = None
    clip_bounds = None
    print(f"Warning: Could not load scaler/clip_bounds: {e}")
    print("A new scaler will be fitted on enrollment data.")

# ── Load pre-trained mouse models (from notebook) ─────────
try:
    mouse_models_pretrained = joblib.load(
        MODELS_DIR / 'mouse_models_all_users.pkl'
    )
    mouse_scalers_pretrained = joblib.load(
        MODELS_DIR / 'mouse_scalers.pkl'
    )
    mouse_thresholds_pretrained = joblib.load(
        MODELS_DIR / 'mouse_thresholds.pkl'
    )
    print(f'Loaded pre-trained mouse models for '
          f'{len(mouse_models_pretrained)} users.')
except Exception as e:
    mouse_models_pretrained     = {}
    mouse_scalers_pretrained    = {}
    mouse_thresholds_pretrained = {}
    print(f'No pre-trained mouse models found: {e}')
    print('Mouse enrollment will train fresh models.')

# ── Load pre-trained keystroke models ─────────────────────
try:
    ks_models_pretrained = joblib.load(MODELS_DIR / 'ocsvm_models_aalto.pkl')
    print(f'Loaded pre-trained keystroke models for {len(ks_models_pretrained)} users.')
except Exception as e:
    ks_models_pretrained = {}
    print(f'No pre-trained keystroke models found: {e}')

# Mouse score buffers — same moving average logic as keystroke
mouse_score_buffers = {}
MOUSE_BUFFER_SIZE   = 5

# ── Session state: moving average buffer per user ─────────────────────────────
score_buffers = {}   # user_id -> deque of last N scores
BUFFER_SIZE   = 5    # number of windows to average

# ── Feature extraction ────────────────────────────────────────────────────────
def extract_features(keystrokes):
    """
    Extract one feature vector from a list of keystroke events.
    Each event: {letter, press_time, release_time} (timestamps in ms).
    Returns dict of 21 features or None if insufficient data.
    """
    if len(keystrokes) < 10:
        return None

    dwell  = np.array([k['release_time'] - k['press_time'] for k in keystrokes])
    press  = np.array([k['press_time']  for k in keystrokes])
    release= np.array([k['release_time'] for k in keystrokes])

    flight = press[1:]  - release[:-1]
    dd     = press[1:]  - press[:-1]

    # Filter bad values
    dwell  = dwell[(dwell > 0) & (dwell < 500)]
    flight = flight[(flight > -300) & (flight < 2000)]
    dd     = dd[(dd > 0) & (dd < 2000)]

    if len(dwell) < 5 or len(flight) < 3:
        return None

    duration_ms = press[-1] - press[0]
    if duration_ms <= 0:
        return None

    from scipy.stats import skew as scipy_skew
    def safe_skew(arr):
        return float(scipy_skew(arr)) if len(arr) > 2 else 0.0

    feats = {
        'dwell_mean':   float(np.mean(dwell)),
        'dwell_std':    float(np.std(dwell)),
        'dwell_median': float(np.median(dwell)),
        'dwell_iqr':    float(np.percentile(dwell,75) - np.percentile(dwell,25)),
        'dwell_skew':   safe_skew(dwell),
        'flight_mean':  float(np.mean(flight)),
        'flight_std':   float(np.std(flight)),
        'flight_median':float(np.median(flight)),
        'flight_iqr':   float(np.percentile(flight,75) - np.percentile(flight,25)),
        'flight_skew':  safe_skew(flight),
        'dd_mean':      float(np.mean(dd)),
        'dd_std':       float(np.std(dd)),
        'dd_median':    float(np.median(dd)),
        'dd_iqr':       float(np.percentile(dd,75) - np.percentile(dd,25)),
        'dd_skew':      safe_skew(dd),
        'dwell_cv':     float(np.std(dwell)/np.mean(dwell)) if np.mean(dwell)>0 else 0,
        'flight_cv':    float(np.std(flight)/abs(np.mean(flight))) if abs(np.mean(flight))>0 else 0,
        'dd_cv':        float(np.std(dd)/np.mean(dd)) if np.mean(dd)>0 else 0,
        'pause_rate':   float((flight > 300).mean()),
        'fast_rate':    float((flight < 50).mean()),
        'typing_speed': float(len(keystrokes) / duration_ms * 1000),
    }
    return feats


def extract_mouse_features(events):
    """
    Extract 21 behavioral features from a list of mouse events.
    Each event: {x, y, t, event_type} where t is timestamp in ms.
    Returns numpy array of 21 features or None if insufficient data.
    """
    moves = [e for e in events if e.get('event_type') == 'mousemove']
    if len(moves) < 5:
        return None

    x = np.array([e['x'] for e in moves], dtype=float)
    y = np.array([e['y'] for e in moves], dtype=float)
    t = np.array([e['t'] for e in moves], dtype=float) / 1000.0  # ms to seconds

    dx = np.diff(x)
    dy = np.diff(y)
    dt = np.diff(t)
    dt = np.where(dt == 0, 1e-6, dt)

    dist  = np.sqrt(dx**2 + dy**2)
    speed = dist / dt

    accel = np.diff(speed) / dt[:-1] if len(speed) > 1 else np.array([0.0])
    angles       = np.arctan2(dy, dx)
    angle_changes= np.abs(np.diff(angles)) if len(angles) > 1 else np.array([0.0])

    clicks    = [e for e in events if e.get('event_type') in ('mousedown','mouseup','click')]
    x_range   = float(x.max() - x.min())
    y_range   = float(y.max() - y.min())
    total_dist= float(dist.sum())
    duration  = float(t[-1] - t[0]) if len(t) > 1 else 1e-6
    avg_speed = total_dist / duration if duration > 0 else 0.0
    long_pauses = int(np.sum(dt > 0.5))
    avg_pause   = float(dt.mean())

    def safe_stats(arr):
        if len(arr) == 0:
            return [0.0, 0.0, 0.0, 0.0]
        return [float(np.mean(arr)), float(np.std(arr)),
                float(np.max(arr)),  float(np.min(arr))]

    feats = (
        safe_stats(speed) +
        safe_stats(accel) +
        safe_stats(angle_changes) + [0.0] +
        [x_range, y_range, total_dist, avg_speed] +
        [long_pauses, avg_pause] +
        [float(len(clicks)), float(len(moves))] +
        [duration]
    )
    return np.array(feats[:21], dtype=float)


def feats_to_scaled_array(feats_dict, local_scaler, local_clip):
    """Convert feature dict to scaled numpy array ready for model."""
    vec = np.array([[feats_dict.get(c, 0.0) for c in FEAT_COLS]])
    if local_clip:
        for j, c in enumerate(FEAT_COLS):
            if c in local_clip:
                lo, hi = local_clip[c]
                vec[0, j] = np.clip(vec[0, j], lo, hi)
    if local_scaler:
        vec = local_scaler.transform(vec)
    return vec


# ── Statistics Helpers ────────────────────────────────────────────────────────
def load_stats():
    if not STATS_FILE.exists():
        return {}
    try:
        with open(STATS_FILE, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading stats: {e}")
        return {}

def save_stats(stats):
    try:
        with open(STATS_FILE, 'w') as f:
            json.dump(stats, f, indent=2)
    except Exception as e:
        print(f"Error saving stats: {e}")


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')


@app.route('/enroll', methods=['POST'])
def enroll():
    """
    Accept enrollment keystrokes for a user.
    Extracts features from sliding windows, trains OC-SVM, saves model.
    """
    data    = request.json
    user_id = data.get('user_id', 'user_demo')
    events  = data.get('keystrokes', [])   # list of {letter, press_time, release_time}

    if len(events) < 50:
        return jsonify({
            'status': 'error',
            'message': f'Need at least 50 keystrokes, got {len(events)}. Keep typing!'
        }), 400

    # Sliding window: 20 keys, step 10
    WINDOW = 20
    STEP   = 10
    windows = []
    for start in range(0, len(events) - WINDOW + 1, STEP):
        w     = events[start:start + WINDOW]
        feats = extract_features(w)
        if feats:
            windows.append([feats[c] for c in FEAT_COLS])

    if len(windows) < 5:
        return jsonify({
            'status': 'error',
            'message': f'Only {len(windows)} valid windows extracted. Type more naturally.'
        }), 400

    X = np.array(windows)

    # Fit a fresh scaler on this user's enrollment data
    local_scaler = StandardScaler()
    X_scaled     = local_scaler.fit_transform(X)

    # Compute clip bounds from this user's enrollment data
    local_clip = {}
    for j, c in enumerate(FEAT_COLS):
        col_vals = X[:, j]
        lo, hi   = np.percentile(col_vals, [1, 99])
        local_clip[c] = (lo, hi)

    # Train OC-SVM
    clf = OneClassSVM(kernel='rbf', nu=0.05, gamma='auto')
    clf.fit(X_scaled)

    # Save model, scaler, and clip bounds for this user
    user_dir = LIVE_DIR / str(user_id)
    user_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf,          user_dir / 'ocsvm.pkl')
    joblib.dump(local_scaler, user_dir / 'scaler.pkl')
    joblib.dump(local_clip,   user_dir / 'clip_bounds.pkl')

    # Compute a self-EER estimate from enrollment data (leave-one-out approx)
    scores = clf.decision_function(X_scaled)
    mean_s = float(scores.mean())
    std_s  = float(scores.std())

    # Default threshold = mean score - 1 std
    threshold = mean_s - std_s
    with open(user_dir / 'threshold.json', 'w') as f:
        json.dump({'threshold': threshold, 'mean_score': mean_s, 'std_score': std_s}, f)

    # Reset score buffer for this user
    score_buffers[user_id] = deque(maxlen=BUFFER_SIZE)

    return jsonify({
        'status':    'enrolled',
        'user_id':   user_id,
        'windows':   len(windows),
        'keystrokes':len(events),
        'threshold': round(threshold, 4),
        'message':   f'Model trained on {len(windows)} windows from {len(events)} keystrokes.'
    })


@app.route('/score', methods=['POST'])
def score():
    """
    Score a window of live keystrokes against the enrolled user's model.
    Returns score, moving average, and decision (ACCEPT/ALERT).
    """
    data    = request.json
    user_id = data.get('user_id', 'user_demo')
    events  = data.get('keystrokes', [])

    # Load user model
    user_dir = LIVE_DIR / str(user_id)
    clf = None
    local_scaler = None
    local_clip = None
    thresh_data = None

    if (user_dir / 'ocsvm.pkl').exists():
        clf          = joblib.load(user_dir / 'ocsvm.pkl')
        local_scaler = joblib.load(user_dir / 'scaler.pkl')
        local_clip   = joblib.load(user_dir / 'clip_bounds.pkl')
        with open(user_dir / 'threshold.json') as f:
            thresh_data = json.load(f)
        threshold = thresh_data['threshold']
    elif user_id in ks_models_pretrained:
        # Fallback to pre-trained model
        clf = ks_models_pretrained[user_id]
        local_scaler = scaler      # Use global scaler
        local_clip = clip_bounds   # Use global clip bounds
        # Use a default threshold or look for one if available
        threshold = -0.05 # Default OC-SVM threshold
        thresh_data = {'mean_score': 0.0, 'std_score': 0.1, 'threshold': threshold}
    else:
        return jsonify({'status': 'error', 'message': 'User not enrolled'}), 404

    # Extract features
    feats = extract_features(events)
    if feats is None:
        return jsonify({
            'status': 'waiting',
            'message': f'Need more keystrokes ({len(events)} so far)'
        })

    # Scale and score
    X   = feats_to_scaled_array(feats, local_scaler, local_clip)
    raw = float(clf.decision_function(X)[0])

    # Normalize to 0-1 for display
    mean_s = thresh_data['mean_score']
    std_s  = thresh_data['std_score']
    normalized = float(1 / (1 + np.exp(-((raw - mean_s) / (std_s + 1e-6)))))

    # Moving average
    if user_id not in score_buffers:
        score_buffers[user_id] = deque(maxlen=BUFFER_SIZE)
    score_buffers[user_id].append(raw)
    avg_raw = float(np.mean(list(score_buffers[user_id])))
    avg_norm= float(1 / (1 + np.exp(-((avg_raw - mean_s) / (std_s + 1e-6)))))

    decision = 'ACCEPT' if avg_raw >= threshold else 'ALERT'

    return jsonify({
        'status':      'scored',
        'raw_score':   round(raw,       4),
        'norm_score':  round(normalized,4),
        'avg_raw':     round(avg_raw,   4),
        'avg_norm':    round(avg_norm,  4),
        'threshold':   round(threshold, 4),
        'decision':    decision,
        'windows_seen':len(score_buffers.get(user_id, [])),
        'keystrokes':  len(events),
        'features': {k: round(v, 2) for k, v in feats.items()}
    })


@app.route('/status/<user_id>', methods=['GET'])
def status(user_id):
    """Check if a user is enrolled for keystroke."""
    live_enrolled = (LIVE_DIR / str(user_id) / 'ocsvm.pkl').exists()
    pretrained_avail = user_id in ks_models_pretrained
    return jsonify({
        'user_id': user_id, 
        'enrolled': live_enrolled or pretrained_avail,
        'live': live_enrolled,
        'pretrained': pretrained_avail
    })


@app.route('/reset/<user_id>', methods=['POST'])
def reset(user_id):
    """Clear a user's score buffer (start fresh session)."""
    if user_id in score_buffers:
        score_buffers[user_id].clear()
    return jsonify({'status': 'reset', 'user_id': user_id})


@app.route('/mouse/enroll', methods=['POST'])
def mouse_enroll():
    """
    Accept mouse movement enrollment data.
    Trains a fresh IsolationForest for this user.
    Falls back to pre-trained model if insufficient live data.
    """
    data    = request.json
    user_id = data.get('user_id', 'user_demo')
    events  = data.get('events', [])

    moves = [e for e in events if e.get('event_type') == 'mousemove']

    if len(moves) < 20:
        return jsonify({
            'status':  'error',
            'message': f'Need at least 20 mouse movements, got {len(moves)}. '
                       f'Move your mouse around more during enrollment.'
        }), 400

    # Sliding window: 50 events, step 25
    WIN, STEP = 50, 25
    windows   = []
    for start in range(0, len(events) - WIN + 1, STEP):
        w    = events[start:start + WIN]
        feats= extract_mouse_features(w)
        if feats is not None:
            windows.append(feats)

    if len(windows) < 3:
        return jsonify({
            'status':  'error',
            'message': f'Only {len(windows)} valid windows. Move mouse more naturally.'
        }), 400

    X = np.array(windows)

    # Fit fresh scaler and model on this user's data
    from sklearn.preprocessing import StandardScaler
    local_scaler = StandardScaler()
    X_scaled     = local_scaler.fit_transform(X)

    from sklearn.ensemble import IsolationForest
    clf = IsolationForest(contamination=0.05, random_state=42)
    clf.fit(X_scaled)

    scores_train = clf.decision_function(X_scaled)
    threshold    = float(scores_train.mean() - scores_train.std())

    # Save to live_models folder
    user_dir = LIVE_DIR / f'mouse_{user_id}'
    user_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf,          user_dir / 'iso_forest.pkl')
    joblib.dump(local_scaler, user_dir / 'scaler.pkl')

    with open(user_dir / 'threshold.json', 'w') as f:
        json.dump({
            'threshold':   threshold,
            'mean_score':  float(scores_train.mean()),
            'std_score':   float(scores_train.std()),
        }, f)

    # Reset score buffer
    mouse_score_buffers[user_id] = deque(maxlen=MOUSE_BUFFER_SIZE)

    return jsonify({
        'status':    'enrolled',
        'user_id':   user_id,
        'windows':   len(windows),
        'movements': len(moves),
        'threshold': round(threshold, 4),
        'message':   f'Mouse model trained on {len(windows)} windows.'
    })


@app.route('/mouse/score', methods=['POST'])
def mouse_score():
    """
    Score a window of live mouse events against enrolled model.
    Returns score, moving average, and decision.
    """
    data    = request.json
    user_id = data.get('user_id', 'user_demo')
    events  = data.get('events', [])

    user_dir = LIVE_DIR / f'mouse_{user_id}'

    # Try live model first, then fall back to pre-trained
    if (user_dir / 'iso_forest.pkl').exists():
        clf          = joblib.load(user_dir / 'iso_forest.pkl')
        local_scaler = joblib.load(user_dir / 'scaler.pkl')
        with open(user_dir / 'threshold.json') as f:
            thresh_data = json.load(f)
    elif user_id in mouse_models_pretrained:
        clf          = mouse_models_pretrained[user_id].model
        local_scaler = mouse_scalers_pretrained[user_id]
        t            = mouse_thresholds_pretrained[user_id]
        thresh_data  = {'threshold': t, 'mean_score': t, 'std_score': 0.05}
    else:
        return jsonify({'status':'error','message':'User not enrolled for mouse'}), 404

    feats = extract_mouse_features(events)
    if feats is None:
        return jsonify({
            'status':  'waiting',
            'message': f'Need more mouse movement ({len(events)} events so far)'
        })

    X   = local_scaler.transform(feats.reshape(1, -1))
    raw = float(clf.decision_function(X)[0])

    mean_s = thresh_data['mean_score']
    std_s  = max(thresh_data['std_score'], 1e-6)
    norm   = float(1 / (1 + np.exp(-((raw - mean_s) / std_s))))
    thresh = thresh_data['threshold']

    if user_id not in mouse_score_buffers:
        mouse_score_buffers[user_id] = deque(maxlen=MOUSE_BUFFER_SIZE)
    mouse_score_buffers[user_id].append(raw)
    avg_raw  = float(np.mean(list(mouse_score_buffers[user_id])))
    avg_norm = float(1 / (1 + np.exp(-((avg_raw - mean_s) / std_s))))

    decision = 'ACCEPT' if avg_raw >= thresh else 'ALERT'

    return jsonify({
        'status':      'scored',
        'raw_score':   round(raw,      4),
        'norm_score':  round(norm,     4),
        'avg_raw':     round(avg_raw,  4),
        'avg_norm':    round(avg_norm, 4),
        'threshold':   round(thresh,   4),
        'decision':    decision,
        'windows_seen':len(mouse_score_buffers.get(user_id, [])),
        'n_events':    len(events),
    })


@app.route('/mouse/status/<user_id>', methods=['GET'])
def mouse_status(user_id):
    """Check if user has a mouse model (live or pre-trained)."""
    live_enrolled    = (LIVE_DIR / f'mouse_{user_id}' / 'iso_forest.pkl').exists()
    pretrained_avail = user_id in mouse_models_pretrained
    return jsonify({
        'user_id':          user_id,
        'live_enrolled':    live_enrolled,
        'pretrained':       pretrained_avail,
        'enrolled':         live_enrolled or pretrained_avail,
        'pretrained_users': list(mouse_models_pretrained.keys()),
    })


# ── Password & Stats Endpoints ────────────────────────────────────────────────

@app.route('/auth/password/save', methods=['POST'])
def save_password():
    data = request.json
    user_id = data.get('user_id')
    password_hash = data.get('password_hash')
    if not user_id or not password_hash:
        return jsonify({'status': 'error', 'message': 'Missing data'}), 400
    
    user_dir = LIVE_DIR / str(user_id)
    user_dir.mkdir(parents=True, exist_ok=True)
    with open(user_dir / 'password.json', 'w') as f:
        json.dump({'password_hash': password_hash}, f)
    return jsonify({'status': 'saved'})

@app.route('/auth/password/check', methods=['POST'])
def check_password():
    data = request.json
    user_id = data.get('user_id')
    password_hash = data.get('password_hash')
    
    user_dir = LIVE_DIR / str(user_id)
    pass_file = user_dir / 'password.json'
    if not pass_file.exists():
        return jsonify({'match': False, 'error': 'not enrolled'})
    
    with open(pass_file, 'r') as f:
        stored = json.load(f)
    
    match = (stored.get('password_hash') == password_hash)
    return jsonify({'match': match})

@app.route('/stats/users', methods=['GET'])
def get_stats_users():
    stats = load_stats()
    return jsonify({'users': list(stats.keys())})

@app.route('/stats/<user_id>', methods=['GET'])
def get_user_stats(user_id):
    stats = load_stats()
    if user_id not in stats:
        return jsonify({'error': 'user not found'}), 404
    return jsonify(stats[user_id])

@app.route('/stats/record', methods=['POST'])
def record_stat():
    data = request.json
    user_id = data.get('user_id')
    modality = data.get('modality') # 'keystroke' or 'mouse'
    score = data.get('score')
    features = data.get('features')
    
    if not user_id:
        return jsonify({'status': 'error'}), 400
        
    stats = load_stats()
    if user_id not in stats:
        stats[user_id] = {
            'user_id': user_id,
            'enrolled_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'keystroke_scores': [],
            'mouse_scores': [],
            'keystroke_features': {},
            'mouse_features': {},
            'total_keystroke_tests': 0,
            'total_mouse_tests': 0
        }
    
    if modality == 'keystroke':
        stats[user_id]['keystroke_scores'].append(score)
        stats[user_id]['keystroke_features'] = features
        stats[user_id]['total_keystroke_tests'] += 1
    elif modality == 'mouse':
        stats[user_id]['mouse_scores'].append(score)
        stats[user_id]['mouse_features'] = features
        stats[user_id]['total_mouse_tests'] += 1
        
    save_stats(stats)
    return jsonify({'status': 'recorded'})

@app.route('/stats/update', methods=['POST'])
def update_user_base_stats():
    data = request.json
    user_id = data.get('user_id')
    if not user_id:
        return jsonify({'status': 'error'}), 400
        
    stats = load_stats()
    stats[user_id] = {
        'user_id': user_id,
        'enrolled_at': data.get('enrolled_at', time.strftime('%Y-%m-%d %H:%M:%S')),
        'keystroke_scores': [],
        'mouse_scores': [],
        'keystroke_features': {},
        'mouse_features': {},
        'total_keystroke_tests': 0,
        'total_mouse_tests': 0
    }
    save_stats(stats)
    return jsonify({'status': 'updated'})


if __name__ == '__main__':
    print("\n" + "="*55)
    print("  Keystroke Authentication UI — Flask Backend")
    print("="*55)
    print(f"  Live models folder : {LIVE_DIR}")
    print(f"  Open in browser    : http://127.0.0.1:5000")
    print("="*55 + "\n")
    app.run(debug=True, port=5000)
