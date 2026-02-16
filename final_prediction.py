import os
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import torch.nn.functional as F

# --- CONFIGURATION ---
FINAL_MODEL_DIR = './bert_final_model'
MAX_LENGTH = 512

# --- Setup and Load Final Model ---
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"--- Loading FINAL model from {FINAL_MODEL_DIR} ---")
try:
    tokenizer = BertTokenizer.from_pretrained(FINAL_MODEL_DIR)
    model = BertForSequenceClassification.from_pretrained(FINAL_MODEL_DIR)
    model.to(device)
    model.eval()
    print("Final model loaded successfully.\n")
except Exception as e:
    print(f"Error: {e}. Please run finetune_hoax.py first.")
    exit()

# --- Prediction Function ---
def predict_news(article_text):
    inputs = tokenizer([article_text], max_length=MAX_LENGTH, padding='max_length', truncation=True, return_tensors='pt')
    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
    probabilities = F.softmax(outputs.logits, dim=-1)[0]
    prediction_label = "Real" if torch.argmax(probabilities).item() == 1 else "Fake"
    prediction_prob_real = probabilities[1].item()
    return prediction_label, prediction_prob_real

# --- Interactive Loop ---
if __name__ == "__main__":
    print("\n--- Final, Hoax-Aware BERT Detector ---")
    print("This model is trained on news articles AND WhatsApp-style hoaxes.")
    print("Enter text below (or type 'exit' to quit).")
    while True:
        user_input = input("\n> ")
        if user_input.lower() == 'exit':
            break
        if user_input:
            prediction, probability = predict_news(user_input)
            print(f"  -> Prediction: {prediction} (Confidence for 'Real': {probability:.4f})")
