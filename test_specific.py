import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Load model and vectorizer
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# Preprocessing function
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    words = text.split()
    stop_words = set(stopwords.words('english'))
    words = [w for w in words if w not in stop_words]
    lemmatizer = WordNetLemmatizer()
    words = [lemmatizer.lemmatize(w) for w in words]
    return ' '.join(words)

# Test the specific text
test_text = "Stock markets decline in early trade after two days of rally"
processed = preprocess_text(test_text)
tfidf = vectorizer.transform([processed])
prediction = model.predict(tfidf)[0]
probabilities = model.predict_proba(tfidf)[0]

print(f"Original text: {test_text}")
print(f"Processed text: {processed}")
print(f"Predicted category: {prediction}")
print("Probabilities:")
categories = model.classes_
for cat, prob in zip(categories, probabilities):
    print(f"  {cat}: {prob:.4f}")