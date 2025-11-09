import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import string

# Download necessary NLTK data
nltk.download('punkt')
nltk.download('stopwords')

# Load dataset
df = pd.read_csv('phishing_email.csv')  # Make sure the CSV file is in the same directory

# Function to clean text
def clean_text(text):
    text = text.lower()  # Convert to lowercase
    text = ''.join([char for char in text if char not in string.punctuation])  # Remove punctuation
    words = word_tokenize(text)  # Tokenize
    stop_words = set(stopwords.words('english'))
    words = [word for word in words if word not in stop_words]  # Remove stopwords
    return ' '.join(words)

# Apply cleaning to dataset
df['cleaned_text'] = df['text_combined'].apply(clean_text)

# Save the cleaned data
df.to_csv('cleaned_dataset.csv', index=False)

print("Preprocessing complete! Cleaned data saved as cleaned_dataset.csv")
