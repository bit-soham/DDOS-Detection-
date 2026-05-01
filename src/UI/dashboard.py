import streamlit as st
import pandas as pd
import pickle
import time
import os
import plotly.express as px  # For pretty graphs
import warnings

# --- FIX: SILENCE WARNINGS ---
warnings.filterwarnings("ignore", category=UserWarning)

# --- CONFIG 
# --- CONFIG ---
MODEL_FILE = "models/ddos_model.pkl"
ATTACK_LOG = "logs/kenjiro_safe.log"
BENIGN_LOG = "logs/benign_safe.log" # Or benign_safe.log

# Configure the page title and layout
st.set_page_config(
    page_title="AI DDoS Detection System",
    page_icon="🛡️",
    layout="wide"
)

# --- FUNCTIONS ---
@st.cache_resource
def load_model():
    """Loads the model once and keeps it in memory."""
    try:
        with open(MODEL_FILE, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

def load_data():
    """Loads and mixes attack/benign data for simulation."""
    # Helper to load a Zeek log
    def read_zeek(path, label):
        if not os.path.exists(path): return pd.DataFrame()
        try:
            # Parse headers manually
            cols = []
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    if line.startswith("#fields"):
                        cols = line.strip().split("\t")[1:]
                        break
            if not cols: return pd.DataFrame()
            
            df = pd.read_csv(path, sep='\t', comment='#', names=cols)
            # Sample to keep it fast
            if len(df) > 1000: df = df.sample(1000)
            df['label'] = label
            return df
        except:
            return pd.DataFrame()

    # Load both
    df_attack = read_zeek(ATTACK_LOG, "ATTACK")
    df_benign = read_zeek(BENIGN_LOG, "BENIGN")
    
    # Combine
    full_stream = pd.concat([df_attack, df_benign], ignore_index=True)
    full_stream = full_stream.sample(frac=1).reset_index(drop=True)
    return full_stream

def preprocess_row(row):
    """Prepares a single row for the model."""
    drop_cols = ['ts', 'uid', 'id.orig_h', 'id.orig_p', 'id.resp_h', 'id.resp_p', 'proto', 'label']
    feat = row.drop(labels=[c for c in drop_cols if c in row.index])
    feat = pd.to_numeric(feat, errors='coerce').fillna(0)
    return feat.values.reshape(1, -1)

# --- MAIN DASHBOARD UI ---
st.title("🛡️ Real-Time AI DDoS Detection System")
st.markdown("Monitoring network traffic for **Kenjiro Botnet** and **UDP Floods**...")

# 1. Load Resources
model = load_model()
data_stream = load_data()

if model is None or data_stream.empty:
    st.stop()

# 2. Setup Layout (Columns)
col1, col2 = st.columns([3, 1])

with col1:
    chart_placeholder = st.empty()
    
with col2:
    stats_placeholder = st.empty()

alert_placeholder = st.empty()

# 3. Session State for History (To draw the line graph)
if "history" not in st.session_state:
    st.session_state["history"] = []

# 4. Simulation Loop
start_button = st.button("Start Live Monitoring")

if start_button:
    for index, row in data_stream.iterrows():
        # Predict
        features = preprocess_row(row)
        pred = model.predict(features)[0]
        confidence = 0.99 # Mock confidence for demo
        
        # Determine Status
        is_attack = (pred == 1)
        status_text = "DDoS ATTACK DETECTED!" if is_attack else "Traffic Normal"
        color = "red" if is_attack else "green"
        
        # Update History for Graph (Keep last 50 points)
        st.session_state["history"].append(1 if is_attack else 0)
        if len(st.session_state["history"]) > 50:
            st.session_state["history"].pop(0)

        # --- UPDATE UI ELEMENTS ---
        
        # A. Big Alert Banner
        if is_attack:
            alert_placeholder.error(f"🚨 **ALERT:** {status_text} | IP: {row.get('id.orig_h', 'Unknown')}")
        else:
            alert_placeholder.success(f"✅ System Secure: {status_text}")

        # B. Live Chart
        with chart_placeholder:
            chart_data = pd.DataFrame(st.session_state["history"], columns=["Threat Level"])
            st.line_chart(chart_data)

        # C. Side Stats
        with stats_placeholder:
            st.metric(label="Current Flow Status", value="MALICIOUS" if is_attack else "SAFE")
            st.metric(label="Packet Size", value=f"{row.get('orig_bytes', 0)} bytes")
            st.metric(label="Duration", value=f"{row.get('duration', 0)} sec")

        # Slow down slightly so we can see it
        time.sleep(0.1)