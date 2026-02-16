import os
import pickle
import numpy as np
import torch
import tensorflow as tf
from flask import Flask, request, jsonify, render_template
from transformers import BertTokenizer, BertForSequenceClassification
from tensorflow.keras.preprocessing.sequence import pad_sequences
import torch.nn.functional as F

# Initialize the Flask application
app = Flask(__name__)

# --- CONFIGURATION ---
CNN_MODEL_PATH = 'cnn_fake_news_detector_model.keras'
TOKENIZER_CNN_PATH = 'tokenizer_cnn.pkl'
BERT_MODEL_DIR = './bert_pytorch_fake_news_detector'
MAX_LENGTH_CNN = 2560
MAX_LENGTH_BERT = 512

# --- GLOBAL VARIABLES FOR MODELS (Load once at startup) ---
model_cnn = None
tokenizer_cnn = None
model_bert = None
tokenizer_bert = None
device = None

def load_models():
    """Load all models and tokenizers into memory once when the app starts."""
    global model_cnn, tokenizer_cnn, model_bert, tokenizer_bert, device

    # --- SETUP DEVICE FOR PYTORCH ---
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple MPS (GPU) for BERT prediction.")
    else:
        device = torch.device("cpu")
        print("Using CPU for BERT prediction.")

    # --- LOAD CNN MODEL AND TOKENIZER ---
    print("\n--- Loading CNN Model and Tokenizer ---")
    try:
        model_cnn = tf.keras.models.load_model(CNN_MODEL_PATH)
        with open(TOKENIZER_CNN_PATH, 'rb') as handle:
            tokenizer_cnn = pickle.load(handle)
        print("CNN components loaded successfully.")
    except Exception as e:
        print(f"FATAL: Error loading CNN components: {e}")
        print("Please ensure train_cnn.py has been run successfully.")
        
    # --- LOAD BERT MODEL AND TOKENIZER ---
    print("\n--- Loading BERT Model and Tokenizer ---")
    try:
        model_bert = BertForSequenceClassification.from_pretrained(BERT_MODEL_DIR)
        tokenizer_bert = BertTokenizer.from_pretrained(BERT_MODEL_DIR)
        model_bert.to(device)
        model_bert.eval()
        print("BERT components loaded successfully.")
    except Exception as e:
        print(f"FATAL: Error loading BERT components: {e}")
        print("Please ensure train_bert.py has been run successfully.")

# --- PREDICTION FUNCTIONS ---

def predict_news_cnn(article_text):
    if model_cnn is None or tokenizer_cnn is None:
        return "Error", 0.0
    processed_text = article_text[:MAX_LENGTH_CNN]
    sequence = tokenizer_cnn.texts_to_sequences([processed_text])
    padded_sequence = pad_sequences(sequence, maxlen=MAX_LENGTH_CNN, truncating='post')
    prediction_prob = model_cnn.predict(padded_sequence, verbose=0)[0][0]
    prediction_label = "Real" if prediction_prob > 0.5 else "Fake"
    return prediction_label, float(prediction_prob)

def predict_news_bert(article_text):
    if model_bert is None or tokenizer_bert is None:
        return "Error", 0.0
    inputs = tokenizer_bert(
        [article_text], max_length=MAX_LENGTH_BERT, padding='max_length',
        truncation=True, return_tensors='pt'
    )
    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)
    with torch.no_grad():
        outputs = model_bert(input_ids, attention_mask=attention_mask)
    
    probabilities = F.softmax(outputs.logits, dim=-1)[0]
    prediction_label = "Real" if torch.argmax(probabilities).item() == 1 else "Fake"
    prediction_prob_real = probabilities[1].item()
    return prediction_label, float(prediction_prob_real)

# --- API ENDPOINTS ---

@app.route('/')
def home():
    """Serve the main HTML page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle the prediction request from the frontend."""
    data = request.get_json()
    if not data or 'text' not in data or not data['text'].strip():
        return jsonify({'error': 'Please provide some text to analyze.'}), 400

    article_text = data['text']
    
    # Get predictions from both models
    cnn_label, cnn_prob = predict_news_cnn(article_text)
    bert_label, bert_prob = predict_news_bert(article_text)

    # Return results as JSON
    return jsonify({
        'cnn_prediction': {
            'label': cnn_label,
            'confidence_real': cnn_prob
        },
        'bert_prediction': {
            'label': bert_label,
            'confidence_real': bert_prob
        }
    })

# --- MAIN EXECUTION BLOCK ---
if __name__ == '__main__':
    # Load models on startup
    load_models()
    # Run the Flask app
    app.run(debug=True, port=5000)
