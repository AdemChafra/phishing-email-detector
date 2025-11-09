import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import string

# Download necessary NLTK data
nltk.download('punkt')
nltk.download('stopwords')

# Load dataset
df = pd.read_csv('phishing_email.csv')  # Make sure this file is in the same directory

# Check column names
print("Columns in CSV:", df.columns)

# Ensure column names are correctly recognized
if 'text_combined' not in df.columns:
    raise KeyError("Column 'text_combined' not found! Check the CSV file for correct column name.")

# Function to clean text
def clean_text(text):
    if pd.isna(text):  # Handle missing values
        return ""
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

from sklearn.feature_extraction.text import TfidfVectorizer

# Convert text into numerical features
vectorizer = TfidfVectorizer(max_features=5000)  # Limit to 5000 most important words
X = vectorizer.fit_transform(df['cleaned_text']).toarray()  # Convert text to numerical format

# Extract labels (1 = Phishing, 0 = Legitimate)
y = df['label']

# Check data shape
print("Shape of feature matrix:", X.shape)
print("Shape of labels:", y.shape)

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Split dataset into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the model
model = LogisticRegression()
model.fit(X_train, y_train)

print("Model training complete!")

# Step 6: Evaluate the Model

# 1. Import the necessary evaluation metrics
from sklearn.metrics import accuracy_score, classification_report

# 2. Make predictions on the test data
y_pred = model.predict(X_test)

# 3. Print the accuracy score
print("Accuracy:", accuracy_score(y_test, y_pred))

# 4. Print the classification report
print("Classification Report:\n", classification_report(y_test, y_pred))

def predict_email(email_text):
    # Clean the email text
    cleaned_text = clean_text(email_text)
    
    # Convert the cleaned text into the numerical format
    features = vectorizer.transform([cleaned_text]).toarray()
    
    # Predict if the email is phishing or legitimate
    prediction = model.predict(features)
    
    # Return the result
    return "Phishing" if prediction == 1 else "Legitimate"
    
# Test with a phishing email
email = "Congratulations! You've won a free iPhone. Click here to claim your prize!"
print(predict_email(email))  # Expected output: Phishing

# Test with a legitimate email
email = "Your package has been shipped. Track it here."
print(predict_email(email))  # Expected output: Legitimate

import joblib

# Save the model
joblib.dump(model, 'phishing_email_model.pkl')

# Save the vectorizer (to transform new emails in the future)
joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')



