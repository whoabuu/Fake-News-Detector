import pandas as pd
import os
import torch
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from torch.optim import AdamW
from transformers import BertTokenizer, BertForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split

# --- CONFIGURATION ---
ORIGINAL_BERT_MODEL_DIR = './bert_pytorch_fake_news_detector' # The model trained on WELFake
INDIA_NEWS_DATASET = 'news_dataset.csv'
HOAX_DATASET = 'hoax_data.csv'
FINAL_MODEL_OUTPUT_DIR = './bert_final_model'

LEARNING_RATE = 2e-5
BATCH_SIZE = 8
EPOCHS = 4 # Train for a few more epochs on this richer dataset
PATIENCE = 1

# --- Step 1: Load and Combine Datasets for Fine-Tuning ---
print("--- Loading and Combining Datasets ---")
df_india = pd.read_csv(INDIA_NEWS_DATASET)
df_hoax = pd.read_csv(HOAX_DATASET)

# Preprocess India News Dataset
df_india.dropna(subset=['text', 'label'], inplace=True)
df_india['label'] = df_india['label'].map({'REAL': 1, 'FAKE': 0})

# Preprocess Hoax Dataset
df_hoax.dropna(subset=['text', 'label'], inplace=True)
df_hoax['label'] = df_hoax['label'].map({'REAL': 1, 'FAKE': 0})

# Combine into a single fine-tuning dataframe
df_finetune = pd.concat([df_india, df_hoax], ignore_index=True)
df_finetune.dropna(subset=['label'], inplace=True)
df_finetune['text'] = df_finetune['text'].astype(str)
df_finetune['label'] = df_finetune['label'].astype(int)
print(f"Created a combined fine-tuning dataset with {len(df_finetune)} articles.")
print("Label distribution:")
print(df_finetune['label'].value_counts())

# --- Step 2: Split, Load Model, and Prepare DataLoaders ---
X = df_finetune['text'].values
y = df_finetune['label'].values
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.1, random_state=42, stratify=y)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

tokenizer = BertTokenizer.from_pretrained(ORIGINAL_BERT_MODEL_DIR)
model = BertForSequenceClassification.from_pretrained(ORIGINAL_BERT_MODEL_DIR)
model.to(device)

train_encodings = tokenizer(list(X_train), max_length=512, padding='max_length', truncation=True, return_tensors='pt')
val_encodings = tokenizer(list(X_val), max_length=512, padding='max_length', truncation=True, return_tensors='pt')

train_dataset = TensorDataset(train_encodings['input_ids'], train_encodings['attention_mask'], torch.tensor(y_train, dtype=torch.long))
val_dataset = TensorDataset(val_encodings['input_ids'], val_encodings['attention_mask'], torch.tensor(y_val, dtype=torch.long))

train_loader = DataLoader(train_dataset, sampler=RandomSampler(train_dataset), batch_size=BATCH_SIZE)
val_loader = DataLoader(val_dataset, sampler=SequentialSampler(val_dataset), batch_size=BATCH_SIZE)

# --- Step 3: Run the Final, Combined Fine-Tuning ---
print("\n--- Starting Final, Combined Fine-Tuning ---")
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

    # Validation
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

    # Early Stopping Logic
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        epochs_no_improve = 0
        print(f"  New best validation loss! Saving model to {FINAL_MODEL_OUTPUT_DIR}")
        os.makedirs(FINAL_MODEL_OUTPUT_DIR, exist_ok=True)
        model.save_pretrained(FINAL_MODEL_OUTPUT_DIR)
        tokenizer.save_pretrained(FINAL_MODEL_OUTPUT_DIR)
    else:
        epochs_no_improve += 1
        print(f"  No improvement in validation loss for {epochs_no_improve} epoch(s).")
    
    if epochs_no_improve >= PATIENCE:
        print(f"\nEarly stopping triggered after {epoch + 1} epochs.")
        break

print("\nFinal fine-tuning complete!")