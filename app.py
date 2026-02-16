import os
import pickle
import numpy as np
import torch
import tensorflow as tf
from transformers import BertTokenizer, BertForSequenceClassification
from tensorflow.keras.preprocessing.sequence import pad_sequences
import torch.nn.functional as F

# --- CONFIGURATION ---
CNN_MODEL_PATH = 'cnn_fake_news_detector_model.keras'
TOKENIZER_CNN_PATH = 'tokenizer_cnn.pkl'
BERT_MODEL_DIR = './bert_pytorch_fake_news_detector'
MAX_LENGTH_CNN = 2560 # This must match the max_length used during CNN training
MAX_LENGTH_BERT = 512 # This must match the max_length used during BERT training

# --- SETUP DEVICE FOR PYTORCH ---
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using Apple MPS (GPU) for BERT prediction.")
elif torch.cuda.is_available(): # For NVIDIA GPUs (if applicable)
    device = torch.device("cuda")
    print("Using NVIDIA CUDA (GPU) for BERT prediction.")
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
    print(f"Error loading CNN components: {e}")
    print(f"Please ensure '{CNN_MODEL_PATH}' and '{TOKENIZER_CNN_PATH}' exist after running train_cnn.py.")
    exit()

# --- LOAD BERT MODEL AND TOKENIZER ---
print("\n--- Loading BERT Model and Tokenizer ---")
try:
    model_bert = BertForSequenceClassification.from_pretrained(BERT_MODEL_DIR)
    tokenizer_bert = BertTokenizer.from_pretrained(BERT_MODEL_DIR)
    model_bert.to(device)
    model_bert.eval()
    print("BERT components loaded successfully.")
except Exception as e:
    print(f"Error loading BERT components: {e}")
    print(f"Please ensure '{BERT_MODEL_DIR}' exists after running train_bert.py.")
    exit()


# --- PREDICTION FUNCTIONS ---

def predict_news_cnn(article_text):
    # Ensure text is truncated consistently with training for CNN
    processed_text = article_text[:MAX_LENGTH_CNN]
    sequence = tokenizer_cnn.texts_to_sequences([processed_text])
    padded_sequence = pad_sequences(sequence, maxlen=MAX_LENGTH_CNN, truncating='post')
    prediction_prob = model_cnn.predict(padded_sequence, verbose=0)[0][0]
    prediction_label = "Real" if prediction_prob > 0.5 else "Fake"
    return prediction_label, prediction_prob

def predict_news_bert(article_text):
    inputs = tokenizer_bert(
        [article_text], max_length=MAX_LENGTH_BERT, padding='max_length',
        truncation=True, return_tensors='pt'
    )
    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)
    with torch.no_grad():
        outputs = model_bert(input_ids, attention_mask=attention_mask)
    
    probabilities = F.softmax(outputs.logits, dim=-1)[0]
    # For a binary classification with 0=Fake, 1=Real, the highest probability indicates the class
    predicted_class_id = torch.argmax(probabilities).item()
    prediction_label = "Real" if predicted_class_id == 1 else "Fake"
    prediction_prob_real = probabilities[1].item() # Probability for the 'Real' class (label 1)
    return prediction_label, prediction_prob_real


# --- MAIN APPLICATION LOOP ---

if __name__ == "__main__":
    print("\n\n--- Combined Fake News Detector Prototype ---")
    print("Enter the text of a news article below to get predictions from both models.")
    print("Type 'exit' to quit.")

    while True:
        user_input = input("\n> Enter news article text: ")
        if user_input.lower() == 'exit':
            break
        if user_input:
            # Get CNN prediction
            cnn_label, cnn_prob = predict_news_cnn(user_input)
            print("\n--- CNN Model Prediction ---")
            print(f"  -> Prediction: {cnn_label} (Confidence for 'Real': {cnn_prob:.4f})")

            # Get BERT prediction
            bert_label, bert_prob = predict_news_bert(user_input)
            print("\n--- BERT Model Prediction ---")
            print(f"  -> Prediction: {bert_label} (Confidence for 'Real': {bert_prob:.4f})")
            print("-" * 30)
        else:
            print("Please enter some text.")