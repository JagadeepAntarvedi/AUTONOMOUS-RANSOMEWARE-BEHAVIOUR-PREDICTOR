import streamlit as st
st.set_page_config(page_title="Ransomware Monitor", page_icon="🛡️", layout="wide")
import pandas as pd
import os
import time
import joblib
import threading
import warnings
import psutil  # for detecting external drives

# -----------------------------
# Optional: sound alert setup
# -----------------------------
try:
    from playsound import playsound
    def play_alert_sound():
        threading.Thread(target=lambda: playsound("alert.mp3"), daemon=True).start()
    # Ensure page config is set before any Streamlit calls (decorators, caching, etc.)
except ImportError:
    def play_alert_sound():
        pass  # no sound if playsound not installed

# -----------------------------
# Load trained model
# -----------------------------
@st.cache_resource
def load_model():
    # Load the trained model. Keep this cached by Streamlit to avoid repeated disk reads.
    return joblib.load("ransomware_predictor.pkl")

# -----------------------------
# Extract file-level features
# -----------------------------
def extract_file_features(file_path):
    """Extract simple file-level features."""
    try:
        stats = os.stat(file_path)
        return {
            'file_size': stats.st_size,
            'access_time': stats.st_atime,
            'modify_time': stats.st_mtime,
            'extension': os.path.splitext(file_path)[1],
            'file_path_length': len(file_path)
        }
    except Exception:
        return None

# -----------------------------
# Detect drives (internal + external)
# -----------------------------
def get_all_drives():
    drives = []
    for part in psutil.disk_partitions(all=False):
        if os.name == "nt":  # Windows
            drives.append(part.device)
        else:
            drives.append(part.mountpoint)
    return sorted(drives)

# -----------------------------
# Streamlit UI setup
# -----------------------------

st.title("🛡️ Autonomous Ransomware Behavior Predictor")
st.caption("Detects ransomware-like behavior in real time before encryption begins.")

col_left, col_right = st.columns([2, 1], gap="large")

# -----------------------------
# -----------------------------
with col_right:
    st.subheader("⚙️ Settings & Stats")

    available_drives = get_all_drives()
    if not available_drives:
        st.warning("No drives detected. Please connect a storage device or refresh.")
    selected_drive = st.selectbox("📂 Select Drive to Scan", available_drives)

    subfolder = st.text_input("Optional: Enter subfolder path (leave blank for full drive)", value="").strip()
    if subfolder:
        folder_path = os.path.join(selected_drive, subfolder)
    else:
        folder_path = selected_drive

    start_btn = st.button("🚀 Start Scanning", use_container_width=True)
    stop_btn = st.button("🛑 Stop Scanning", use_container_width=True)

    st.divider()
    st.subheader("📊 Scan Statistics")

    total_files_placeholder = st.metric("Total Files Scanned", 0)
    suspicious_files_placeholder = st.metric("Suspicious Files", 0)
    safe_files_placeholder = st.metric("Safe Files", 0)

# -----------------------------
# Left panel – Live scanning logs
# -----------------------------
with col_left:
    st.subheader("📡 Real-Time Scanning Activity")
    scan_log = st.empty()
    progress = st.progress(0)
    alert_box = st.empty()

# -----------------------------
# Session states
# -----------------------------
for key, default in {
    "scanning": False,
    "logs": [],
    "total_scanned": 0,
    "suspicious_count": 0,
    "safe_count": 0
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# -----------------------------
# Start scanning logic
# -----------------------------
if start_btn:
    if not os.path.exists(folder_path):
        st.error("❌ Folder path not found. Please check and try again.")
    else:
        st.session_state.scanning = True
        st.success(f"✅ Monitoring started on: {folder_path}")
        # Lazy-load the model when scanning starts to avoid unpickle warnings at app startup
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                model = load_model()
                if w:
                    # Show the first warning (typically version mismatch) to the user
                    st.warning(f"Model load warning: {w[0].message}")
        except Exception as e:
            st.error(f"Failed to load model: {e}")
            st.session_state.scanning = False
            # Stop further processing
            raise
        seen_files = set()
        current_logs = []

        try:
            for root, _, files in os.walk(folder_path):
                if not st.session_state.scanning:
                    break

                for f in files:
                    if not st.session_state.scanning:
                        break

                    full_path = os.path.join(root, f)
                    if full_path not in seen_files:
                        seen_files.add(full_path)
                        st.session_state.total_scanned += 1

                        features = extract_file_features(full_path)
                        if features:
                            df = pd.DataFrame([features])
                            # Align with model features
                            for col in model.feature_names_in_:
                                if col not in df.columns:
                                    df[col] = 0
                            df = df[model.feature_names_in_]

                            pred = model.predict(df)[0]
                            result = "🚨 Suspicious" if pred == 1 else "✅ Safe"

                            if pred == 1:
                                st.session_state.suspicious_count += 1
                                play_alert_sound()
                                alert_box.warning(f"🚨 ALERT: Suspicious activity detected → {f}")
                            else:
                                st.session_state.safe_count += 1

                            log_entry = {"File": f, "Status": result, "Path": full_path}
                            st.session_state.logs.append(log_entry)
                            current_logs.append(log_entry)

                        # Update UI every few files
                        if len(current_logs) % 5 == 0:
                            df_log = pd.DataFrame(st.session_state.logs).tail(10)
                            scan_log.dataframe(df_log, use_container_width=True)
                            total_files_placeholder.metric("Total Files Scanned", st.session_state.total_scanned)
                            suspicious_files_placeholder.metric("Suspicious Files", st.session_state.suspicious_count)
                            safe_files_placeholder.metric("Safe Files", st.session_state.safe_count)
                            progress.progress((st.session_state.total_scanned % 100) / 100)
                            time.sleep(0.1)
        except Exception as e:
            st.error(f"⚠️ Error during scanning: {e}")

        # refresh UI safely without experimental_rerun
        st.session_state.scanning = False
        st.info("✅ Scanning completed or stopped.")

# -----------------------------
# Stop scanning logic
# -----------------------------
if stop_btn:
    st.session_state.scanning = False
    alert_box.empty()
    st.warning("🛑 Scanning stopped.")
