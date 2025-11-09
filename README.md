# Phishing Email Detector

A Flask-based web app to detect phishing emails using a machine learning model.

## Project Structure
- `app.py` → Flask app
- `templates/` → HTML templates
- `cleaning.py`, `preprocess_&_training.py`, `quicktest.py` → scripts for preprocessing, training, and testing
- `phishing_email_model.pkl` and `tfidf_vectorizer.pkl` → trained model and vectorizer (included for immediate use)

## Dataset
The dataset used for training is a publicly available phishing email dataset.  
You can download it from Kaggle: [Phishing Email Dataset](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset)  
Place the CSV in the project folder before running the scripts.

## Notes
- `.pkl` files included so the app can run immediately.  
- CSV dataset is excluded from the repo to respect copyright.  
- Cleaned dataset can be regenerated using `cleaning.py`.
