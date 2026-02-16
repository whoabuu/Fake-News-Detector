import pandas as pd
import os
import torch
from torch.utils.data import TensorDataset, DataLoader, RandomSampler
from torch.optim import AdamW
from transformers import BertTokenizer, BertForSequenceClassification, get_linear_schedule_with_warmup

# --- CONFIGURATION ---
INDIA_TUNED_MODEL_DIR = './bert_india_finetuned_model' # Your previous model
HOAX_DATASET_PATH = 'hoax_data.csv' # The new synthetic dataset
FINAL_MODEL_OUTPUT_DIR = './bert_final_model' # The final, most powerful model

LEARNING_RATE = 1e-5
BATCH_SIZE = 4
EPOCHS = 1 # Only one epoch is needed for this small, targeted training

# --- Setup Device and Load India-Tuned Model ---
print(f"--- Loading India-tuned model from {INDIA_TUNED_MODEL_DIR} ---")
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
tokenizer = BertTokenizer.from_pretrained(INDIA_TUNED_MODEL_DIR)
model = BertForSequenceClassification.from_pretrained(INDIA_TUNED_MODEL_DIR)
model.to(device)
print("Model loaded successfully.\n")

# --- Load and Prepare Hoax Dataset ---
print(f"--- Loading hoax dataset from {HOAX_DATASET_PATH} ---")
df_hoax = pd.read_csv(HOAX_DATASET_PATH)
df_hoax.dropna(inplace=True)
df_hoax['label'] = df_hoax['label'].map({'REAL': 1, 'FAKE': 0})
df_hoax.dropna(inplace=True)

X_hoax = df_hoax['text'].values
y_hoax = df_hoax['label'].values

hoax_encodings = tokenizer(list(X_hoax), max_length=512, padding='max_length', truncation=True, return_tensors='pt')
hoax_labels = torch.tensor(y_hoax, dtype=torch.long)
hoax_dataset = TensorDataset(hoax_encodings['input_ids'], hoax_encodings['attention_mask'], hoax_labels)
hoax_loader = DataLoader(hoax_dataset, sampler=RandomSampler(hoax_dataset), batch_size=BATCH_SIZE)
print("Hoax dataset prepared.\n")

# --- Final Fine-Tuning on Hoax Data ---
print("--- Starting final fine-tuning on hoax data ---")
optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
model.train()
for batch in hoax_loader:
    input_ids, attention_mask, labels = [b.to(device) for b in batch]
    model.zero_grad()
    outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
    loss = outputs.loss
    loss.backward()
    optimizer.step()

print("\nFinal fine-tuning complete!\n")

# --- Save the FINAL Model ---
print(f"--- Saving the final model to {FINAL_MODEL_OUTPUT_DIR} ---")
os.makedirs(FINAL_MODEL_OUTPUT_DIR, exist_ok=True)
model.save_pretrained(FINAL_MODEL_OUTPUT_DIR)
tokenizer.save_pretrained(FINAL_MODEL_OUTPUT_DIR)
print("Final model saved successfully.")
