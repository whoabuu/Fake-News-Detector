import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import torch
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from torch.optim import AdamW
from transformers import BertTokenizer, BertForSequenceClassification, get_linear_schedule_with_warmup

# --- CONFIGURATION FOR STABILITY ---
SAMPLED_DATASET_SIZE_PER_CLASS = 500 
BATCH_SIZE = 12 # Reduced batch size slightly for stability
LEARNING_RATE = 2e-5 # A common, stable learning rate for BERT
EPOCHS = 10
PATIENCE = 2

# --- DATA PREPARATION ---
print("--- Step 1: Loading Dataset ---")
if not os.path.exists('WELFake_Dataset.csv'):
    os.system('kaggle datasets download -d saurabhshahane/fake-news-classification')
    os.system('unzip -o fake-news-classification.zip')
else:
    print("Dataset already exists.")
df = pd.read_csv('WELFake_Dataset.csv')
print("Dataset loaded successfully.\n")

print("--- Step 2: Preprocessing Data ---")
if 'Unnamed: 0' in df.columns:
    df = df.drop('Unnamed: 0', axis=1)
df.dropna(inplace=True)
df['text'] = df['title'].astype(str) + " " + df['text'].astype(str)
df['text'] = df['text'].str[:2560]
df = df.drop('title', axis=1)
print("Data preprocessing complete.\n")

print("--- Step 3: Creating Sample and Splitting ---")
df_real = df[df['label'] == 1].sample(n=SAMPLED_DATASET_SIZE_PER_CLASS, random_state=42)
df_fake = df[df['label'] == 0].sample(n=SAMPLED_DATASET_SIZE_PER_CLASS, random_state=42)
df_balanced = pd.concat([df_real, df_fake])
X = df_balanced['text'].values
y = df_balanced['label'].values
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
print(f"Data splitting complete. Using {len(df_balanced)} total articles.\n")

# --- BERT MODEL SETUP (PYTORCH) ---
print("\n--- Starting BERT Model Development (PyTorch) ---")

if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using Apple MPS (GPU) for acceleration.")
else:
    device = torch.device("cpu")
    print("Using CPU.")

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
train_encodings = tokenizer(list(X_train), max_length=512, padding='max_length', truncation=True, return_tensors='pt')
val_encodings = tokenizer(list(X_val), max_length=512, padding='max_length', truncation=True, return_tensors='pt')
test_encodings = tokenizer(list(X_test), max_length=512, padding='max_length', truncation=True, return_tensors='pt')

train_dataset = TensorDataset(train_encodings['input_ids'], train_encodings['attention_mask'], torch.tensor(y_train, dtype=torch.long))
val_dataset = TensorDataset(val_encodings['input_ids'], val_encodings['attention_mask'], torch.tensor(y_val, dtype=torch.long))
test_dataset = TensorDataset(test_encodings['input_ids'], test_encodings['attention_mask'], torch.tensor(y_test, dtype=torch.long))
train_loader = DataLoader(train_dataset, sampler=RandomSampler(train_dataset), batch_size=BATCH_SIZE)
val_loader = DataLoader(val_dataset, sampler=SequentialSampler(val_dataset), batch_size=BATCH_SIZE)
test_loader = DataLoader(test_dataset, sampler=SequentialSampler(test_dataset), batch_size=BATCH_SIZE)

model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
model.to(device)
optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, eps=1e-8)
total_steps = len(train_loader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

# --- TRAINING LOOP (Full Precision - More Stable) ---
print("--- Training the BERT Model (Full Precision for Stability) ---")
seed_val = 42
np.random.seed(seed_val)
torch.manual_seed(seed_val)

best_val_accuracy = 0
epochs_no_improve = 0
bert_model_path = './bert_pytorch_fake_news_detector'

for epoch in range(EPOCHS):
    print(f"\n======== Epoch {epoch + 1} / {EPOCHS} ========")
    model.train()
    total_train_loss = 0
    for batch in train_loader:
        input_ids, attention_mask, labels = [b.to(device) for b in batch]
        model.zero_grad()
        
        # --- REMOVED MIXED PRECISION ---
        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        
        total_train_loss += loss.item()
        
        loss.backward() # Standard backward pass
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    avg_train_loss = total_train_loss / len(train_loader)
    print(f"\n  Average training loss: {avg_train_loss:.4f}")

    # --- Validation ---
    print("\nRunning Validation...")
    model.eval()
    total_eval_accuracy = 0
    for batch in val_loader:
        input_ids, attention_mask, labels = [b.to(device) for b in batch]
        with torch.no_grad():
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1)
        acc = (predictions == labels).cpu().numpy().mean()
        total_eval_accuracy += acc
    avg_val_accuracy = total_eval_accuracy / len(val_loader)
    print(f"  Validation Accuracy: {avg_val_accuracy:.4f}")

    # --- Early Stopping Logic ---
    if avg_val_accuracy > best_val_accuracy:
        best_val_accuracy = avg_val_accuracy
        epochs_no_improve = 0
        print(f"  New best validation accuracy! Saving model to {bert_model_path}")
        model.save_pretrained(bert_model_path)
        tokenizer.save_pretrained(bert_model_path)
    else:
        epochs_no_improve += 1
        print(f"  No improvement in validation accuracy for {epochs_no_improve} epoch(s).")
    
    if epochs_no_improve >= PATIENCE:
        print(f"\nEarly stopping triggered after {epoch + 1} epochs.")
        break

print("\nBERT model training complete!\n")

# --- EVALUATION ---
print("--- Loading best model and evaluating on Test Set ---")
model = BertForSequenceClassification.from_pretrained(bert_model_path)
model.to(device)
model.eval()
all_preds, all_labels = [], []
for batch in test_loader:
    input_ids, attention_mask, labels = [b.to(device) for b in batch]
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
    logits = outputs.logits
    predictions = torch.argmax(logits, dim=-1).cpu().numpy()
    all_preds.extend(predictions)
    all_labels.extend(labels.cpu().numpy())
accuracy_bert = accuracy_score(all_labels, all_preds)
print(f"\nBERT Model Final Test Accuracy: {accuracy_bert:.4f}\n")
print("BERT Model Final Classification Report:")
print(classification_report(all_labels, all_preds, target_names=['Fake', 'Real']))
