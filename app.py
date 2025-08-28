import numpy as np 
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence 
from tensorflow.keras.models import load_model


vocabulary = imdb.get_word_index()
reverse_vocabulary = {value : key  for key, value in vocabulary.items()}
reverse_vocabulary 

model = load_model("best_model.h5")



# import streamlit as st
# # Cache model loading
# @st.cache_resource
# def load_sentiment_model():
#     return load_model("best_model.h5")
# model = load_sentiment_model()




def preprocessing(text):    ## converting sentence--> word --> vector --> padding
    words = text.lower().split()
    encoded = [vocabulary.get(word, 0) + 3 for word in words]
    padded = sequence.pad_sequences([encoded], maxlen=500)
    return padded

def predict_sentiment(review):
    input_matrix = preprocessing(review)
    prediction = model.predict(input_matrix)
    sentiment = "Positive" if prediction[0][0] > 0.5 else "Negative"
    return sentiment, prediction[0][0]

################################################# Streamlit App #############################################################

import streamlit as st
st.title("Movie Sentiment Analysis with RNN")
st.write("Enter a movie review to predict its sentiment:")

## user input
user_input = st.text_area("Movie Review:", "The movie was ok ok")

if st.button("Predict"):
    try:
        sentiment, confidence = predict_sentiment(user_input)
        st.write(f"Sentiment: {sentiment}")
        st.write(f"Confidence: {confidence:.2f}")

    except Exception as e:
        st.write(f"Error: {e}")

else:
    st.write("Please enter a review and click 'Predict' to see the sentiment analysis.")
