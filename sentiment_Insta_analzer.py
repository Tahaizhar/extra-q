import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


insta_data = {
    "post_text": [
        "This editing transition is mind-blowing! So smooth.",
        "Terrible audio quality, I can barely hear the dialogue.",
        "Your tutorials are always helpful, thanks for sharing!",
        "The pacing is too fast, I couldn't follow what you did.",
        "Amazing color grading! Love the moody aesthetic.",
        "The video is lagging so much, it's unwatchable.",
    ],
    "sentiment": ["positive", "negative", "positive", "negative", "positive", "negative"],
}

data = pd.DataFrame(insta_data)
data["cleaned_text"] = data["post_text"].apply(clean_text)

X = data["cleaned_text"]
y = data["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

vectorizer = TfidfVectorizer(ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(class_weight="balanced", random_state=42)
model.fit(X_train_vec, y_train)

predictions = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, predictions))

