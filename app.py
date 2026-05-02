import streamlit as st
import pickle
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
# Load pipeline
with open("smote_pipeline.pkl", "rb") as f:
    smote_pipeline = pickle.load(f)

# Define label mapping
label_map = {
    -1: "Negative",
     0: "Neutral",
     1: "Positive"
}

st.title("Sentiment Analysis")
st.write("Enter text below to analyze sentiment:")

user_input = st.text_area("Your text:")

if st.button("Predict"):
    if user_input.strip():
        # Predict sentiment
        prediction = smote_pipeline.predict([user_input])[0]
        proba = smote_pipeline.predict_proba([user_input])[0]

        # Map numeric prediction to label
        sentiment_label = label_map.get(prediction, "Unknown")

        # Display results
        st.success(f"Prediction: {sentiment_label}")
        st.info(f"Confidence: {max(proba):.2f}")
    else:
        st.warning("Please enter some text before predicting.")
