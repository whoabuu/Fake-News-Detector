import os
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import torch.nn.functional as F

# --- CONFIGURATION ---
# IMPORTANT: This points to the final model trained on the combined Indian + Hoax dataset
FINAL_MODEL_DIR = './bert_final_model'
MAX_LENGTH = 512

# --- Step 1: Setup Device ---
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using Apple MPS (GPU) for prediction acceleration.")
else:
    device = torch.device("cpu")
    print("Using CPU for prediction.")

# --- Step 2: Load the Final Trained Model and Tokenizer ---
print(f"--- Loading FINAL model from {FINAL_MODEL_DIR} ---")
try:
    tokenizer = BertTokenizer.from_pretrained(FINAL_MODEL_DIR)
    model = BertForSequenceClassification.from_pretrained(FINAL_MODEL_DIR)
    model.to(device)
    model.eval() # Set the model to evaluation mode
    print("Final model loaded successfully.\n")
except Exception as e:
    print(f"Error: Could not load model from '{FINAL_MODEL_DIR}'.")
    print(f"Details: {e}")
    print("Please ensure you have run 'train_final.py' successfully.")
    exit()

# --- Step 3: Create the Prediction Function ---
def predict_news(article_text):
    """
    Takes a raw news article string, processes it, and returns a prediction.
    """
    # Tokenize the input text
    inputs = tokenizer(
        [article_text],
        max_length=MAX_LENGTH,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )

    # Move tensors to the correct device
    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)

    # Get prediction from the model
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
    
    # Convert model output (logits) to probabilities
    probabilities = F.softmax(outputs.logits, dim=-1)[0]

    # Determine the label and confidence
    prediction_id = torch.argmax(probabilities).item()
    prediction_label = "Real" if prediction_id == 1 else "Fake"
    confidence_real = probabilities[1].item() # Get the probability of the 'Real' class

    return prediction_label, confidence_real

# --- Step 4: Main Interactive Loop ---
if __name__ == "__main__":
    print("\n--- Final, Hoax-Aware BERT Detector ---")
    print("This model is trained on news articles AND WhatsApp-style hoaxes.")
    print("Testing on articles that previously failed...")

    # --- Automated Litmus Tests ---
    test_cases = {
        "Fake Laptop Scam (Should be FAKE)": "URGENT: The central government has just launched the 'Pradhan Mantri Laptop Sahayata Yojana 2025' for all students. Every student will receive a free HP laptop. Registration is mandatory and closes in 48 hours. Click the link and submit your Aadhar card number to confirm.",
        "Fake Leopard Hoax (Should be FAKE)": "Warning to all Nashik residents!! A leopard has escaped from the nearby forest reserve and was last spotted near the Godavari river ghats this morning. The forest department is trying to keep this quiet to avoid panic. Please forward to all your family groups in Nashik. Confirmed by an insider source.",
        "Real ISRO News (Should be REAL)": "The Indian Space Research Organisation (ISRO) has confirmed that its Chandrayaan-3 lander has successfully entered a new phase of its lunar orbit, bringing it closer to the Moon's surface. All systems on the spacecraft are reported to be functioning normally."
    }

    for name, text in test_cases.items():
        print(f"\n--- Testing: {name} ---")
        label, prob = predict_news(text)
        print(f"  -> Prediction: {label} (Confidence for 'Real': {prob:.4f})")

    # --- Interactive User Input ---
    print("\n--- Interactive Mode ---")
    print("Enter your own news article text below (or type 'exit' to quit).")
    while True:
        user_input = input("\n> ")
        if user_input.lower() == 'exit':
            break
        if user_input:
            prediction, probability = predict_news(user_input)
            print(f"  -> Prediction: {prediction} (Confidence for 'Real': {probability:.4f})")

