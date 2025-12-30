import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from src.preprocessing.text_preprocessing import preprocess_text

# Load model
model = joblib.load('models/lr_model.pkl')

st.title("Sentiment Analysis Dashboard")

text_input = st.text_area("Enter text for sentiment analysis:")

if st.button("Analyze"):
    processed = preprocess_text(text_input)
    # Assuming TF-IDF vectorizer
    vectorizer = joblib.load('models/vectorizer.pkl')
    features = vectorizer.transform([processed])
    prediction = model.predict(features)[0]
    sentiments = ['Positive', 'Negative', 'Neutral', 'Sarcasm']
    st.write(f"Predicted Sentiment: {sentiments[prediction]}")

# Placeholder for trends
st.subheader("Sentiment Trends")
# Dummy data
data = pd.DataFrame({'date': pd.date_range('2023-01-01', periods=10), 'positive': [10,12,15,11,14,16,13,17,19,18]})
st.line_chart(data.set_index('date'))

# Word Cloud
st.subheader("Word Cloud")
text = " ".join(["positive", "negative", "neutral", "sarcasm"] * 10)
wordcloud = WordCloud().generate(text)
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis("off")
st.pyplot(plt)