from flask import Flask, request, render_template, jsonify
import joblib

app = Flask(__name__)

# Load the model and vectorizer
model = joblib.load("phishing_email_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    email_text = data.get("email", "").lower()
    
    features = vectorizer.transform([email_text]).toarray()
    prediction = model.predict(features)[0]
    
    return jsonify({"prediction": "Phishing" if prediction == 1 else "Legitimate"})

if __name__ == "__main__":
    app.run(debug=True)
