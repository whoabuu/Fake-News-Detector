import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense
import pickle
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense, Dropout

# --- PHASE 1: DATA PREPARATION (Duplicated for simplicity in separate files) ---

# Step 1: Download and Load the Dataset
print("--- Step 1: Downloading and Loading Dataset ---")
if not os.path.exists('WELFake_Dataset.csv'):
    os.system('kaggle datasets download -d saurabhshahane/fake-news-classification')
    os.system('unzip -o fake-news-classification.zip')
else:
    print("Dataset already exists.")

df = pd.read_csv('WELFake_Dataset.csv')
print("Dataset loaded successfully.\n")

# Step 2: Clean and Preprocess the Data
print("--- Step 2: Cleaning and Preprocessing Data ---")
if 'Unnamed: 0' in df.columns:
    df = df.drop('Unnamed: 0', axis=1)

df.dropna(inplace=True)
df['text'] = df['title'].astype(str) + " " + df['text'].astype(str)
df['text'] = df['text'].str[:2560]
df = df.drop('title', axis=1)
print("Data preprocessing complete.\n")

# Step 3: Create a Balanced Sample and Split
print("--- Step 3: Creating Balanced Sample and Splitting Data ---")
df_real = df[df['label'] == 1].sample(n=15000, random_state=42)
df_fake = df[df['label'] == 0].sample(n=15000, random_state=42)

df_balanced = pd.concat([df_real, df_fake])

X = df_balanced['text']
y = df_balanced['label']

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
print("Data splitting complete.\n")


# --- PHASE 2: CNN MODEL DEVELOPMENT & TRAINING ---

# Step 4: Tokenize the Text Data
print("--- Step 4: Tokenizing Text Data ---")
vocab_size = 10000
oov_token = "<OOV>"
max_length = 2560

tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_token)
tokenizer.fit_on_texts(X_train)

# Save the tokenizer AFTER it's been fitted
with open('tokenizer_cnn.pkl', 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
print("CNN Tokenizer saved to tokenizer_cnn.pkl\n")

# Now use the fitted tokenizer to create all sequences
X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train), maxlen=max_length, truncating='post')
X_val_seq = pad_sequences(tokenizer.texts_to_sequences(X_val), maxlen=max_length, truncating='post')
X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test), maxlen=max_length, truncating='post')
print("Tokenization complete.\n")

# Step 5: Build and Train the CNN Model
print("--- Step 5: Building and Training CNN Model ---")
embedding_dim = 128
model_cnn = Sequential([
    Embedding(input_dim=vocab_size, output_dim=embedding_dim),
    Conv1D(filters=128, kernel_size=5, activation='relu'),
    GlobalMaxPooling1D(),
    Dropout(0.5),
    Dense(64, activation='relu'),
    Dense(1, activation='sigmoid')
])

model_cnn.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model_cnn.summary()
early_stopping = EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)
history_cnn = model_cnn.fit(X_train_seq, y_train,
                            epochs=10,
                            validation_data=(X_val_seq, y_val),
                            verbose=1,
                            callbacks=[early_stopping])
print("CNN model training complete.\n")

# --- SAVE THE TRAINED CNN MODEL ---
print("--- Saving CNN Model ---")
cnn_model_path = 'cnn_fake_news_detector_model.keras'
model_cnn.save(cnn_model_path)
print(f"CNN model saved to {cnn_model_path}\n")


# --- PHASE 3: EVALUATION ---

# Step 6: Evaluate the CNN Model
print("--- Step 6: Evaluating CNN Model ---")
predictions_cnn_prob = model_cnn.predict(X_test_seq)
predictions_cnn = np.where(predictions_cnn_prob > 0.5, 1, 0)

accuracy_cnn = accuracy_score(y_test, predictions_cnn)
print(f"\nCNN Model Accuracy: {accuracy_cnn:.4f}\n")

print("CNN Model Classification Report:")
print(classification_report(y_test, predictions_cnn, target_names=['Fake', 'Real']))