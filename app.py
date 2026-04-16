import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import string
import os

# Set page configuration
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom CSS for a beautiful look
st.markdown("""
<style>
    .main {
        background-color: #0d1117;
        color: #c9d1d9;
        font-family: 'Inter', sans-serif;
    }
    .stTextInput>div>div>input, .stTextArea>div>div>textarea {
        background-color: #161b22;
        color: #c9d1d9;
        border: 1px solid #30363d;
        border-radius: 8px;
    }
    .stTextInput>div>div>input:focus, .stTextArea>div>div>textarea:focus {
        border-color: #58a6ff;
        box-shadow: 0 0 0 1px #58a6ff;
    }
    .stButton>button {
        background: linear-gradient(90deg, #238636 0%, #2ea043 100%);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.2s ease-in-out;
        width: 100%;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #2ea043 0%, #3fb950 100%);
        box-shadow: 0 4px 12px rgba(46, 160, 67, 0.4);
    }
    .spam-box {
        background-color: rgba(248, 81, 73, 0.1);
        border: 1px solid rgba(248, 81, 73, 0.4);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        color: #ff7b72;
        font-size: 24px;
        font-weight: bold;
        animation: pulse 2s infinite;
    }
    .ham-box {
        background-color: rgba(46, 160, 67, 0.1);
        border: 1px solid rgba(46, 160, 67, 0.4);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        color: #3fb950;
        font-size: 24px;
        font-weight: bold;
    }
    .score {
        font-size: 14px;
        color: #8b949e;
        margin-top: 5px;
    }
    @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(248, 81, 73, 0.4); }
        70% { box-shadow: 0 0 0 10px rgba(248, 81, 73, 0); }
        100% { box-shadow: 0 0 0 0 rgba(248, 81, 73, 0); }
    }
    h1 {
        text-align: center;
        background: -webkit-linear-gradient(#58a6ff, #a371f7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .subtitle {
        text-align: center;
        color: #8b949e;
        margin-bottom: 30px;
    }
</style>
""", unsafe_allow_html=True)

# Constants
MODEL_PATH = "spam_model.keras"
TOKENIZER_PATH = "tokenizer.pkl"
MAX_LEN = 100

@st.cache_resource
def load_assets():
    """Load model and tokenizer to avoid reloading on every interaction."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(TOKENIZER_PATH):
        return None, None
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(TOKENIZER_PATH, 'rb') as f:
        tokenizer = pickle.load(f)
    return model, tokenizer

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = " ".join(text.split())
    return text

# UI Header
st.markdown("<h1>🛡️ SMS Spam Detector</h1>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Powered by Bidirectional LSTM Neural Networks</div>", unsafe_allow_html=True)

# Load assets
model, tokenizer = load_assets()

if model is None or tokenizer is None:
    st.error("Model assets not found! Please ensure 'spam_model.keras' and 'tokenizer.pkl' exist in the directory.")
    st.stop()

# Input area
user_input = st.text_area("Enter your message below:", height=150, placeholder="e.g. WIN ₹5000 NOW!!! Click here to claim your prize...")

# Predict button
if st.button("Detect Spam or Ham"):
    if not user_input.strip():
        st.warning("Please enter a valid message.")
    else:
        with st.spinner("Analyzing message..."):
            # Preprocess
            cleaned = clean_text(user_input)
            sequence = tokenizer.texts_to_sequences([cleaned])
            padded = pad_sequences(sequence, maxlen=MAX_LEN, padding='post', truncating='post')
            
            # Predict
            prob = model.predict(padded)[0][0]
            is_spam = prob > 0.5
            
            # Display results
            if is_spam:
                st.markdown(f"""
                <div class='spam-box'>
                    ⚠️ SPAM DETECTED
                    <div class='score'>Confidence: {prob * 100:.2f}%</div>
                </div>
                """, unsafe_allow_html=True)
                st.snow() # fun effect
            else:
                st.markdown(f"""
                <div class='ham-box'>
                    ✅ NORMAL MESSAGE (HAM)
                    <div class='score'>Confidence (Spam Probability): {prob * 100:.2f}%</div>
                </div>
                """, unsafe_allow_html=True)
                st.balloons()
