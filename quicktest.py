import joblib

# Load the trained model
model = joblib.load('phishing_email_model.pkl')

# Load the saved vectorizer
vectorizer = joblib.load('tfidf_vectorizer.pkl')

print("✅ Model and vectorizer loaded successfully!")

def predict_email(email_text):
    # Convert text to lowercase (basic preprocessing)
    cleaned_text = email_text.lower()
    
    # Transform the text into numerical format
    features = vectorizer.transform([cleaned_text]).toarray()
    
    # Predict phishing or legitimate
    prediction = model.predict(features)
    
    return "Phishing" if prediction == 1 else "Legitimate"

# Test with an example email
email = "Congratulations! You have won a lottery. Click this link to claim your prize."
print(f"Email: {email}")
print(f"Prediction: {predict_email(email)}")  # Expected Output: "Phishing"
print("nice")
