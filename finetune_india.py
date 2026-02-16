import pandas as pd
import numpy as np
import os
import torch
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from torch.optim import AdamW
from transformers import BertTokenizer, BertForSequenceClassification, get_linear_schedule_with_warmup
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

# --- CONFIGURATION ---
ORIGINAL_BERT_MODEL_DIR = './bert_pytorch_fake_news_detector'
NEW_DATASET_PATH = 'news_dataset.csv'
FINETUNED_MODEL_OUTPUT_DIR = './bert_india_finetuned_model'

# Hyperparameters for fine-tuning
LEARNING_RATE = 2e-5 # A standard, stable learning rate for fine-tuning
BATCH_SIZE = 8
EPOCHS = 5 # Increase max epochs; Early Stopping will find the best one
PATIENCE = 1 # Stop after 1 epoch of no improvement

# --- Step 1: Load and Preprocess the New Dataset ---
print(f"--- Loading new dataset from {NEW_DATASET_PATH} ---")
df_india = pd.read_csv(NEW_DATASET_PATH)

print("--- Preprocessing the new dataset ---")
df_india.dropna(subset=['text', 'label'], inplace=True)
df_india['label'] = df_india['label'].map({'REAL': 1, 'FAKE': 0})
df_india.dropna(subset=['label'], inplace=True)
df_india['text'] = df_india['text'].astype(str)
df_india['label'] = df_india['label'].astype(int)

# --- NEW: Split the Indian dataset into training and validation sets ---
X = df_india['text'].values
y = df_india['label'].values
X_train_new, X_val_new, y_train_new, y_val_new = train_test_split(X, y, test_size=0.1, random_state=42, stratify=y)

print(f"Loaded {len(df_india)} new articles. Using {len(X_train_new)} for fine-tuning and {len(X_val_new)} for validation.\n")

# --- Step 2: Set up Device and Load EXISTING Model/Tokenizer ---
print(f"--- Loading existing model from {ORIGINAL_BERT_MODEL_DIR} ---")
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using Apple MPS (GPU) for acceleration.")
else:
    device = torch.device("cpu")
    print("Using CPU.")

tokenizer = BertTokenizer.from_pretrained(ORIGINAL_BERT_MODEL_DIR)
model = BertForSequenceClassification.from_pretrained(ORIGINAL_BERT_MODEL_DIR)
model.to(device)
print("Existing BERT model and tokenizer loaded successfully.\n")

# --- Step 3: Prepare DataLoaders for New Data ---
print("--- Preparing new data for fine-tuning ---")
train_encodings = tokenizer(list(X_train_new), max_length=512, padding='max_length', truncation=True, return_tensors='pt')
val_encodings = tokenizer(list(X_val_new), max_length=512, padding='max_length', truncation=True, return_tensors='pt')

train_dataset = TensorDataset(train_encodings['input_ids'], train_encodings['attention_mask'], torch.tensor(y_train_new, dtype=torch.long))
val_dataset = TensorDataset(val_encodings['input_ids'], val_encodings['attention_mask'], torch.tensor(y_val_new, dtype=torch.long))

train_loader = DataLoader(train_dataset, sampler=RandomSampler(train_dataset), batch_size=BATCH_SIZE)
val_loader = DataLoader(val_dataset, sampler=SequentialSampler(val_dataset), batch_size=BATCH_SIZE)
print("New DataLoaders created.\n")

# --- Step 4: Fine-Tune the Model on New Data ---
print("--- Starting fine-tuning on Indian news data ---")
optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
total_steps = len(train_loader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

best_val_loss = float('inf')
epochs_no_improve = 0

for epoch in range(EPOCHS):
    print(f"\n======== Fine-Tuning Epoch {epoch + 1} / {EPOCHS} ========")
    model.train()
    total_loss = 0
    for batch in train_loader:
        input_ids, attention_mask, labels = [b.to(device) for b in batch]
        model.zero_grad()
        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        total_loss += loss.item()
        loss.backward()
        optimizer.step()
        scheduler.step()
    avg_train_loss = total_loss / len(train_loader)
    print(f"  Average training loss: {avg_train_loss:.4f}")

    # --- Validation during fine-tuning ---
    model.eval()
    total_val_loss = 0
    for batch in val_loader:
        input_ids, attention_mask, labels = [b.to(device) for b in batch]
        with torch.no_grad():
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            total_val_loss += loss.item()
    avg_val_loss = total_val_loss / len(val_loader)
    print(f"  Validation Loss: {avg_val_loss:.4f}")

    # --- Early Stopping Logic based on Validation Loss ---
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        epochs_no_improve = 0
        print(f"  New best validation loss! Saving model to {FINETUNED_MODEL_OUTPUT_DIR}")
        os.makedirs(FINETUNED_MODEL_OUTPUT_DIR, exist_ok=True)
        model.save_pretrained(FINETUNED_MODEL_OUTPUT_DIR)
        tokenizer.save_pretrained(FINETUNED_MODEL_OUTPUT_DIR)
    else:
        epochs_no_improve += 1
        print(f"  No improvement in validation loss for {epochs_no_improve} epoch(s).")
    
    if epochs_no_improve >= PATIENCE:
        print(f"\nEarly stopping triggered after {epoch + 1} epochs.")
        break

print("\nFine-tuning complete!\n")

# --- Interactive Testing (using the best saved model) ---
print("--- Loading best fine-tuned model for interactive testing ---")
model = BertForSequenceClassification.from_pretrained(FINETUNED_MODEL_OUTPUT_DIR)
model.to(device)
model.eval()

def predict_news_bert(article_text):
    inputs = tokenizer([article_text], max_length=512, padding='max_length', truncation=True, return_tensors='pt')
    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
    probabilities = F.softmax(outputs.logits, dim=-1)[0]
    prediction_label = "Real" if torch.argmax(probabilities).item() == 1 else "Fake"
    prediction_prob_real = probabilities[1].item()
    return prediction_label, prediction_prob_real

print("\n--- Real-Time India-Tuned BERT Detector ---")
print("Enter your own news article below (or type 'exit' to quit).")
while True:
    user_input = input("\n> ")
    if user_input.lower() == 'exit':
        break
    if user_input:
        prediction, probability = predict_news_bert(user_input)
        print(f"  -> Prediction: {prediction} (Confidence for 'Real': {probability:.4f})")
