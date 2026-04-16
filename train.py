import os
import zipfile
import requests
import string
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Bidirectional, Dense, Dropout
import matplotlib.pyplot as plt
import seaborn as sns

# Constants
DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
ZIP_PATH = "smsspamcollection.zip"
DATA_FILE = "SMSSpamCollection"
MODEL_PATH = "spam_model.keras"
TOKENIZER_PATH = "tokenizer.pkl"

MAX_WORDS = 10000
MAX_LEN = 100
EMBEDDING_DIM = 64

def download_and_extract_data():
    """Downloads the SMSSpamCollection dataset if not already present."""
    if not os.path.exists(DATA_FILE):
        print("Downloading dataset...")
        response = requests.get(DATA_URL)
        with open(ZIP_PATH, 'wb') as f:
            f.write(response.content)
        
        print("Extracting dataset...")
        with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
            zip_ref.extractall(".")
            
    print("Dataset ready.")

def load_data():
    """Loads and preprocesses the dataset."""
    df = pd.read_csv(DATA_FILE, sep='\t', names=['label', 'message'])
    
    # map label to binary
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    
    return df

def clean_text(text):
    """Basic text cleaning."""
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = " ".join(text.split()) # remove extra spaces
    return text

def create_model(vocab_size):
    """Builds the Bi-LSTM model architecture."""
    model = Sequential([
        Embedding(input_dim=vocab_size, output_dim=EMBEDDING_DIM, input_length=MAX_LEN),
        Bidirectional(LSTM(64, return_sequences=False)),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

def main():
    # 1. Download data
    download_and_extract_data()
    
    # 2. Load & Clean
    print("Loading and cleaning data...")
    df = load_data()
    df['clean_message'] = df['message'].apply(clean_text)
    
    # 3. Tokenization & Padding
    print("Tokenizing data...")
    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(df['clean_message'])
    
    vocab_size = min(MAX_WORDS, len(tokenizer.word_index) + 1)
    
    sequences = tokenizer.texts_to_sequences(df['clean_message'])
    X = pad_sequences(sequences, maxlen=MAX_LEN, padding='post', truncating='post')
    y = df['label'].values
    
    # Save Tokenizer
    with open(TOKENIZER_PATH, 'wb') as f:
        pickle.dump(tokenizer, f)
    
    # 4. Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 5. Build Model
    print("Building model...")
    model = create_model(vocab_size)
    model.summary()
    
    # 6. Train Model
    print("Training model...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=5,
        batch_size=32
    )
    
    # 7. Evaluate
    print("Evaluating model...")
    y_pred_probs = model.predict(X_test)
    y_pred = (y_pred_probs > 0.5).astype(int)
    
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['ham', 'spam']))
    
    # Save Model
    print("Saving model...")
    model.save(MODEL_PATH)
    print("Training complete! Model and tokenizer saved.")

if __name__ == "__main__":
    main()
