import os
import numpy as np
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import torch.nn.functional as F # Import functional for softmax

# --- CONFIGURATION ---
# Define the path to your saved BERT model and tokenizer directory
BERT_MODEL_DIR = './bert_pytorch_fake_news_detector'
MAX_LENGTH = 512 # This must match the max_length used during BERT training

# Step 1: Set up the device (GPU/MPS for Mac, or CPU)
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using Apple MPS (GPU) for prediction acceleration.")
elif torch.cuda.is_available(): # For NVIDIA GPUs
    device = torch.device("cuda")
    print("Using NVIDIA CUDA (GPU) for prediction acceleration.")
else:
    device = torch.device("cpu")
    print("No GPU found, using CPU for prediction.")


# --- STEP 2: LOAD THE TRAINED BERT MODEL AND TOKENIZER ---

# Load the tokenizer
print(f"--- Loading BERT tokenizer from {BERT_MODEL_DIR} ---")
if os.path.exists(BERT_MODEL_DIR):
    tokenizer_bert = BertTokenizer.from_pretrained(BERT_MODEL_DIR)
    print("BERT tokenizer loaded successfully.")
else:
    print(f"Error: BERT model directory not found at {BERT_MODEL_DIR}.")
    print("Please run train_bert.py first to train and save the model and tokenizer.")
    exit()

# Load the model
print(f"--- Loading BERT model from {BERT_MODEL_DIR} ---")
# Use BertForSequenceClassification for loading, it handles loading from save_pretrained
model_bert = BertForSequenceClassification.from_pretrained(BERT_MODEL_DIR)
model_bert.to(device) # Move model to the same device as set up
model_bert.eval() # Set the model to evaluation mode (disables dropout, etc.)
print("BERT model loaded successfully.\n")


# --- STEP 3: CREATE THE PREDICTION FUNCTION ---

def predict_news_bert(article_text):
    """
    Takes a raw news article string and returns a prediction ('Real' or 'Fake')
    and the model's confidence probability for 'Real'.
    """
    # 1. Tokenize the input text using the loaded BERT tokenizer
    inputs = tokenizer_bert(
        [article_text],
        max_length=MAX_LENGTH,
        padding='max_length',
        truncation=True,
        return_tensors='pt' # 'pt' for PyTorch tensors
    )

    # Move inputs to the correct device
    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)

    # 2. Make a prediction using the loaded model
    with torch.no_grad(): # Disable gradient calculations for inference
        outputs = model_bert(input_ids, attention_mask=attention_mask)

    logits = outputs.logits
    
    # Apply softmax to get probabilities
    # Using F.softmax for clarity and consistency with PyTorch best practices
    probabilities = F.softmax(logits, dim=-1)[0] # [0] to get probabilities for the single input

    # 3. Get the predicted class (0 for Fake, 1 for Real) and its probability
    predicted_class_id = torch.argmax(probabilities).item() # .item() to get Python number from tensor
    prediction_label = "Real" if predicted_class_id == 1 else "Fake"
    prediction_prob_real = probabilities[1].item() # Probability of being 'Real'

    return prediction_label, prediction_prob_real


# --- STEP 4: RUN THE PREDICTOR (MAIN EXECUTION BLOCK) ---

if __name__ == "__main__":
    # Example with a sample fake news article
    sample_fake_article = """
    Donald Trump just couldn t wish all Americans a Happy New Year and leave it at that. Instead, he hadto give a shout out to his enemies, haters and  the very dishonest fake news media.  The former reality show star had just one job to do and he couldn t do it. As our Country rapidly grows stronger and smarter, I want to wish all of my friends, supporters, enemies, haters, and even the very dishonest Fake News Media, a Happy and Healthy New Year,  President Angry Pants tweeted.  2018 will be a great year for America! As our Country rapidly grows stronger and smarter, I want to wish all of my friends, supporters, enemies, haters, and even the very dishonest Fake News Media, a Happy and Healthy New Year. 2018 will be a great year for America!  Donald J. Trump (@realDonaldTrump) December 31, 2017Trump s tweet went down about as welll as you d expect.What kind of president sends a New Year s greeting like this despicable, petty, infantile gibberish? Only Trump! His lack of decency won t even allow him to rise above the gutter long enough to wish the American citizens a happy new year!  Bishop Talbert Swan (@TalbertSwan) December 31, 2017no one likes you  Calvin (@calvinstowell) December 31, 2017Your impeachment would make 2018 a great year for America, but I ll also accept regaining control of Congress.  Miranda Yaver (@mirandayaver) December 31, 2017Do you hear yourself talk? When you have to include that many people that hate you you have to wonder? Why do the they all hate me?  Alan Sandoval (@AlanSandoval13) December 31, 2017Who uses the word Haters in a New Years wish??  Marlene (@marlene399) December 31, 2017You can t just say happy new year?  Koren pollitt (@Korencarpenter) December 31, 2017Here s Trump s New Year s Eve tweet from 2016.Happy New Year to all, including to my many enemies and those who have fought me and lost so badly they just don t know what to do. Love!  Donald J. Trump (@realDonaldTrump) December 31, 2016This is nothing new for Trump. He s been doing this for years.Trump has directed messages to his  enemies  and  haters  for New Year s, Easter, Thanksgiving, and the anniversary of 9/11. pic.twitter.com/4FPAe2KypA  Daniel Dale (@ddale8) December 31, 2017Trump s holiday tweets are clearly not presidential.How long did he work at Hallmark before becoming President?  Steven Goodine (@SGoodine) December 31, 2017He s always been like this . . . the only difference is that in the last few years, his filter has been breaking down.  Roy Schulze (@thbthttt) December 31, 2017Who, apart from a teenager uses the term haters?  Wendy (@WendyWhistles) December 31, 2017he s a fucking 5 year old  Who Knows (@rainyday80) December 31, 2017So, to all the people who voted for this a hole thinking he would change once he got into power, you were wrong! 70-year-old men don t change and now he s a year older.Photo by Andrew Burton/Getty Images.
    """
    prediction, probability = predict_news_bert(sample_fake_article)
    print(f"Sample Article: '{sample_fake_article[:80]}...'")
    print(f"BERT Prediction: {prediction}")
    print(f"Confidence (Probability of being 'Real' News): {probability:.4f}\n")

    # Interactive loop for user input
    print("\n--- Real-Time BERT Fake News Detector ---")
    print("Enter the text of a news article below (or type 'exit' to quit).")
    while True:
        user_input = input("\n> ")
        if user_input.lower() == 'exit':
            break
        if user_input:
            prediction, probability = predict_news_bert(user_input)
            print(f"  -> Prediction: {prediction} (Confidence for 'Real': {probability:.4f})")
        else:
            print("Please enter some text.")