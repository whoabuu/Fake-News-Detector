import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from tensorflow.keras.preprocessing.sequence import pad_sequences
import tensorflow as tf

# --- CONFIGURATION ---
DATASET_PATH = 'WELFake_Dataset.csv'
CNN_MODEL_PATH = 'cnn_fake_news_detector_model.keras'
TOKENIZER_CNN_PATH = 'tokenizer_cnn.pkl'
MAX_LENGTH_CNN = 2560 # Must match what was used during CNN training

TEST_SIZE_FRACTION = 0.1 # This should match the effective test_size from your train scripts (0.2 * 0.5 = 0.1)
RANDOM_STATE = 42
SAMPLED_DATASET_SIZE_PER_CLASS = 15000 # Set this to the 'n' value you used in df.sample() in train_cnn.py

# --- STEP 1: LOAD AND PREPARE DATA (Identical to CNN training script) ---
print("--- Loading and Preparing Dataset for CNN Evaluation ---")
if not os.path.exists(DATASET_PATH):
    print(f"Error: Dataset not found at {DATASET_PATH}. Please download it first.")
    exit()

df = pd.read_csv(DATASET_PATH)
if 'Unnamed: 0' in df.columns:
    df = df.drop('Unnamed: 0', axis=1)
df.dropna(inplace=True)
df['text'] = df['title'].astype(str) + " " + df['text'].astype(str)
df['text'] = df['text'].str[:MAX_LENGTH_CNN] # Ensure consistency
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

print(f"CNN Evaluation dataset size (X_test): {len(X_test)} samples.\n")


# --- STEP 2: LOAD CNN MODEL AND TOKENIZER ---
print("--- Loading CNN Model and Tokenizer ---")
try:
    model_cnn = tf.keras.models.load_model(CNN_MODEL_PATH)
    with open(TOKENIZER_CNN_PATH, 'rb') as handle:
        tokenizer_cnn = pickle.load(handle)
    print("CNN components loaded successfully.")
except Exception as e:
    print(f"Error loading CNN components: {e}")
    print(f"Ensure '{CNN_MODEL_PATH}' and '{TOKENIZER_CNN_PATH}' exist after running train_cnn.py.")
    exit()


# --- STEP 3: EVALUATE CNN MODEL ---
print("====================================")
print("--- Evaluating CNN Model on X_test ---")
print("====================================")

# Preprocess X_test for CNN
X_test_sequences_cnn = tokenizer_cnn.texts_to_sequences(X_test)
X_test_padded_cnn = pad_sequences(X_test_sequences_cnn, maxlen=MAX_LENGTH_CNN, truncating='post')

# Make predictions
y_pred_probs_cnn = model_cnn.predict(X_test_padded_cnn, verbose=0)
y_pred_cnn = (y_pred_probs_cnn > 0.5).astype(int).flatten()

# Convert y_test to numpy array for comparison
y_test_np = np.array(y_test)

# Report results
accuracy_cnn = accuracy_score(y_test_np, y_pred_cnn)
print(f"CNN Model Accuracy: {accuracy_cnn:.4f}")
print("CNN Model Classification Report:")
print(classification_report(y_test_np, y_pred_cnn, target_names=['Fake', 'Real']))
print("\n--- CNN Evaluation Complete ---")