import pickle

# Load model and vectorizer
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# Sample texts
samples = [
    "Apple announces new iPhone with advanced AI features Tech innovation",
    "President Biden signs new economic policy to boost business growth",
    "Manchester United wins championship in thrilling sports event",
    "Stock market reaches all-time high with business optimism"
]

# Preprocess and predict
for text in samples:
    tfidf = vectorizer.transform([text])
    pred = model.predict(tfidf)[0]
    print(f"Text: {text}")
    print(f"Predicted: {pred}")
    print("-" * 50)