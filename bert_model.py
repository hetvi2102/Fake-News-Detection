from transformers import pipeline

# Load pretrained fake news classifier (or general classifier)
classifier = pipeline("text-classification", model="distilbert-base-uncased")

def predict_news(text):
    result = classifier(text)[0]
    
    label = result['label']
    score = result['score']
    
    return {
        "label": label,
        "confidence": score
    }

# test
if __name__ == "__main__":
    news = "Government announces new AI policy for India"
    print(predict_news(news))