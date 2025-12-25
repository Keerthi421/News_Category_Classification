import streamlit as st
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

with open('label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

# Download NLTK data if not present
try:
    import nltk
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    words = text.split()
    stop_words = set(stopwords.words('english'))
    words = [w for w in words if w not in stop_words]
    lemmatizer = WordNetLemmatizer()
    words = [lemmatizer.lemmatize(w) for w in words]
    return ' '.join(words)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box {
        background-color: #f0f8ff;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin-top: 1rem;
    }
    .confidence-bar {
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("ℹ️ About")
st.sidebar.markdown("""
This app classifies news articles into 16 categories using machine learning.

**Categories:**
- Business, Politics, Sports, Tech
- U.S. News, World News, Science
- Entertainment, Crime, Environment
- Wellness, Food & Drink, Travel
- Style & Beauty, Education, Media

**Model:** Logistic Regression with TF-IDF

""")

st.sidebar.markdown("---")
st.sidebar.markdown("**Example News:**")
st.sidebar.markdown("""
- "Apple announces new iPhone features" → TECH
- "Stock markets rally today" → BUSINESS
- "New health study reveals benefits" → WELLNESS
""")

# Main content
st.markdown('<h1 class="main-header">📰 News Category Classifier</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Enter news headline and description to classify into categories</p>', unsafe_allow_html=True)

# Input
news_text = st.text_area("📝 Enter News Text:", height=150, placeholder="Paste your news article headline and description here...")

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    classify_button = st.button(" Classify News", use_container_width=True)

if classify_button:
    if news_text.strip():
        # Preprocess
        processed = preprocess_text(news_text)
        # Vectorize
        tfidf = vectorizer.transform([processed])
        # Predict
        pred_encoded = model.predict(tfidf)[0]
        prediction = label_encoder.inverse_transform([pred_encoded])[0]
        
        # Get probabilities
        probabilities = model.predict_proba(tfidf)[0]
        categories = label_encoder.classes_
        
        # Top prediction
        top_index = probabilities.argmax()
        top_category = categories[top_index]
        top_prob = probabilities[top_index]
        
        # Display result
        st.markdown('<div class="result-box">', unsafe_allow_html=True)
        st.success(f"🎯 **Predicted Category: {prediction}**")
        
        st.markdown("### 📊 Confidence Score:")
        st.progress(top_prob, text=f"{top_category}: {top_prob:.1%}")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Show processed text
        with st.expander("🔍 See Processed Text"):
            st.write(f"**Original:** {news_text}")
            st.write(f"**Processed:** {processed}")
    else:
        st.error(" Please enter some news text to classify.")

# Footer
st.markdown("---")
st.markdown("Built with using Streamlit and Scikit-learn")