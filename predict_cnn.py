import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --- CONFIGURATION ---
# Define the paths to your saved model and tokenizer
CNN_MODEL_PATH = 'cnn_fake_news_detector_model.keras'
TOKENIZER_PATH = 'tokenizer_cnn.pkl'
MAX_LENGTH = 2560 # This must match the max_length used during training

# --- STEP 1: LOAD THE TRAINED MODEL AND TOKENIZER ---

# Load the trained CNN model
print(f"--- Loading CNN model from {CNN_MODEL_PATH} ---")
if os.path.exists(CNN_MODEL_PATH):
    model = tf.keras.models.load_model(CNN_MODEL_PATH)
    print("CNN model loaded successfully.")
else:
    print(f"Error: Model file not found at {CNN_MODEL_PATH}.")
    print("Please run main.py first to train and save the model.")
    exit()

# Load the saved tokenizer
print(f"--- Loading tokenizer from {TOKENIZER_PATH} ---")
if os.path.exists(TOKENIZER_PATH):
    with open(TOKENIZER_PATH, 'rb') as handle:
        tokenizer = pickle.load(handle)
    print("Tokenizer loaded successfully.\n")
else:
    print(f"Error: Tokenizer file not found at {TOKENIZER_PATH}.")
    print("Please run main.py first to fit and save the tokenizer.")
    exit()


# --- STEP 2: CREATE THE PREDICTION FUNCTION ---

def predict_news(article_text):
    """
    Takes a raw news article string and returns a prediction ('Real' or 'Fake')
    and the model's confidence probability.
    """
    # 1. Preprocess the text (truncate to max length)
    processed_text = article_text[:MAX_LENGTH]

    # 2. Convert text to a numerical sequence using the loaded tokenizer
    sequence = tokenizer.texts_to_sequences([processed_text])

    # 3. Pad the sequence to ensure it has the correct length
    padded_sequence = pad_sequences(sequence, maxlen=MAX_LENGTH, truncating='post')

    # 4. Make a prediction using the loaded model
    # The [0][0] is to extract the single probability value from the model's output
    prediction_prob = model.predict(padded_sequence, verbose=0)[0][0]

    # 5. Convert probability to a human-readable label
    if prediction_prob > 0.5:
        return "Real", prediction_prob
    else:
        return "Fake", prediction_prob


# --- STEP 3: RUN THE PREDICTOR (MAIN EXECUTION BLOCK) ---

if __name__ == "__main__":
    # Example with a sample fake news article
    sample_fake_article = "SHOCKING: Scientists admit that the moon is a hologram projected by NASA to hide a secret alien base. Insiders have leaked documents confirming this."
    prediction, probability = predict_news(sample_fake_article)
    print(f"Sample Article: '{sample_fake_article[:80]}...'")
    print(f"Prediction: {prediction}")
    print(f"Confidence (Real News Probability): {probability:.4f}\n")

    # Interactive loop for user input
    print("--- Real-Time Fake News Detector ---")
    print("Enter the text of a news article below (or type 'exit' to quit).")
    while True:
        user_input = input("\n> ")
        if user_input.lower() == 'exit':
            break
        if user_input:
            prediction, probability = predict_news(user_input)
            print(f"  -> Prediction: {prediction} (Confidence: {probability:.4f})")