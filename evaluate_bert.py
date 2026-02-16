import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

import torch
from transformers import BertTokenizer, BertForSequenceClassification
import torch.nn.functional as F

# --- CONFIGURATION ---
DATASET_PATH = 'WELFake_Dataset.csv'
BERT_MODEL_DIR = './bert_pytorch_fake_news_detector'
MAX_LENGTH_BERT = 512 # Must match what was used during BERT training
MAX_LENGTH_CNN_FOR_DATA_CONSISTENCY = 2560 # Use CNN's max_length for initial text truncation to ensure same data
TEST_SIZE_FRACTION = 0.1 # This should match the effective test_size from your train scripts (0.2 * 0.5 = 0.1)
RANDOM_STATE = 42
SAMPLED_DATASET_SIZE_PER_CLASS = 15000 # Set this to the 'n' value you used in df.sample() in train_bert.py

# --- SETUP DEVICE FOR PYTORCH ---
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using Apple MPS (GPU) for BERT model evaluation.")
else:
    device = torch.device("cpu")
    print("Using CPU for BERT model evaluation.")


# --- STEP 1: LOAD AND PREPARE DATA (Identical to BERT training script) ---
print("--- Loading and Preparing Dataset for BERT Evaluation ---")
if not os.path.exists(DATASET_PATH):
    print(f"Error: Dataset not found at {DATASET_PATH}. Please download it first.")
    exit()

df = pd.read_csv(DATASET_PATH)
if 'Unnamed: 0' in df.columns:
    df = df.drop('Unnamed: 0', axis=1)
df.dropna(inplace=True)
df['text'] = df['title'].astype(str) + " " + df['text'].astype(str)
df['text'] = df['text'].str[:MAX_LENGTH_CNN_FOR_DATA_CONSISTENCY] # Truncate to same initial length as CNN
df = df.drop('title', axis=1)

# Apply the same sampling strategy as in your training scripts
if SAMPLED_DATASET_SIZE_PER_CLASS is not None:
    df_real = df[df['label'] == 1].sample(n=SAMPLED_DATASET_SIZE_PER_CLASS, random_state=RANDOM_STATE)
    df_fake = df[df['label'] == 0].sample(n=SAMPLED_DATASET_SIZE_PER_CLASS, random_state=RANDOM_STATE)
    df_balanced = pd.concat([df_real, df_fake])
else:
    df_balanced = df

X = df_balanced['text'].values
y = df_balanced['label'].values

# Re-create the same train/val/test split as during training
_, X_temp, _, y_temp = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
_, X_test, _, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=RANDOM_STATE, stratify=y_temp)

print(f"BERT Evaluation dataset size (X_test): {len(X_test)} samples.\n")


# --- STEP 2: LOAD BERT MODEL AND TOKENIZER ---
print("--- Loading BERT Model and Tokenizer ---")
try:
    model_bert = BertForSequenceClassification.from_pretrained(BERT_MODEL_DIR)
    tokenizer_bert = BertTokenizer.from_pretrained(BERT_MODEL_DIR)
    model_bert.to(device)
    model_bert.eval()
    print("BERT components loaded successfully.\n")
except Exception as e:
    print(f"Error loading BERT components: {e}")
    print(f"Ensure '{BERT_MODEL_DIR}' exists after running train_bert.py.")
    exit()


# --- STEP 3: EVALUATE BERT MODEL ---
print("====================================")
print("--- Evaluating BERT Model on X_test ---")
print("====================================")

# Preprocess X_test for BERT in batches
bert_batch_size = 16 # Can be adjusted based on your system's memory
num_test_samples = len(X_test)
all_preds_bert = []
all_labels_bert = []

# Prepare y_test as a PyTorch tensor for BERT evaluation
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

for i in range(0, num_test_samples, bert_batch_size):
    batch_texts = X_test[i : i + bert_batch_size]
    batch_labels = y_test_tensor[i : i + bert_batch_size]

    inputs = tokenizer_bert(
        list(batch_texts),
        max_length=MAX_LENGTH_BERT,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)

    with torch.no_grad():
        outputs = model_bert(input_ids, attention_mask=attention_mask)
    
    logits = outputs.logits
    predictions = torch.argmax(logits, dim=-1).cpu().numpy()
    
    all_preds_bert.extend(predictions)
    all_labels_bert.extend(batch_labels.cpu().numpy())

# Report results
accuracy_bert = accuracy_score(all_labels_bert, all_preds_bert)
print(f"BERT Model Accuracy: {accuracy_bert:.4f}")
print("BERT Model Classification Report:")
print(classification_report(all_labels_bert, all_preds_bert, target_names=['Fake', 'Real']))
print("\n--- BERT Evaluation Complete ---")