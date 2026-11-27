import pickle
import re

# Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# SAME cleaning function used in training
def clean(text):
    text = str(text).lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

# Take input from user
news = input("Enter news: ")

# Clean text
news = clean(news)

# Transform
vec = vectorizer.transform([news])

# Predict
prediction = model.predict(vec)[0]

# Confidence score
confidence = max(model.predict_proba(vec)[0])

# Output
if confidence < 0.60:
    print("Prediction: Uncertain")
else:
    if prediction == 1:
        print("Prediction: Real")
    else:
        print("Prediction: Fake")

print("Confidence:", round(confidence * 100, 2), "%")