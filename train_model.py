import pandas as pd
import re
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.calibration import CalibratedClassifierCV


print("Loading datasets...")

# Load datasets
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

# Assign labels
fake["label"] = 0
true["label"] = 1

# Combine datasets
df = pd.concat([fake, true])

# Shuffle dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Show label count
print(df["label"].value_counts())

# Fill missing values
df["title"] = df["title"].fillna("")
df["text"] = df["text"].fillna("")

# Combine text
df["content"] = df["title"].astype(str) + " " + df["text"].astype(str)

# Remove very large rows
df = df[df["content"].str.len() < 100000]

# Clean text
def clean(text):
    try:
        text = str(text)
        text = text.lower()
        text = re.sub(r"http\S+", "", text)
        text = re.sub(r"[^a-zA-Z ]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()
    except:
        return ""

print("Cleaning text...")

df["content"] = df["content"].apply(clean)

# Remove empty rows
df = df[df["content"] != ""]

print("Splitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    df["content"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

print("Vectorizing text...")

vectorizer = TfidfVectorizer(
    max_features=15000,      # increased
    ngram_range=(1, 2),
    stop_words="english",
    min_df=2                 # ignore rare noise words
)

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

print("Training model...")

model = SGDClassifier(
    loss="log_loss",
    max_iter=1000,
    class_weight="balanced",   # VERY IMPORTANT
    random_state=42
)

model.fit(X_train, y_train)

print("Evaluating model...")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", round(accuracy * 100, 2), "%")

cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

print("Saving model...")

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model and vectorizer saved successfully")