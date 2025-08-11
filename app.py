from flask import Flask, request, jsonify, send_from_directory
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import wordnet, stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from gensim.models import Word2Vec
from keras.preprocessing.sequence import pad_sequences
from keras.models import load_model
from sklearn.preprocessing import OneHotEncoder
import pickle
from flask_cors import CORS
import os

app = Flask(__name__)
CORS(app)

# Load the saved model
model = load_model('emotion_detection_model.h5')

# Load tokenizer
with open('tokenizer.pkl', 'rb') as tokenizer_file:
    tokenizer = pickle.load(tokenizer_file)

# Load encoder
with open('encoder.pkl', 'rb') as encoder_file:
    encoder = pickle.load(encoder_file)

# Initialize WordNet Lemmatizer
lemmatizer = WordNetLemmatizer()

# Text Preprocessing
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return tokens

# Serve the index.html on the root route
@app.route('/')
def serve_index():
    return send_from_directory(os.path.dirname(os.path.abspath(__file__)), 'index.html')

# Endpoint for prediction
@app.route('/detect', methods=['POST'])
def predict():
    data = request.get_json()
    text = data['text']
    
    preprocessed_input = preprocess_text(text)
    input_sequence = tokenizer.texts_to_sequences([preprocessed_input])
    padded_input_sequence = pad_sequences(input_sequence, maxlen=100)
    
    predicted_probabilities = model.predict(padded_input_sequence)
    predicted_label = encoder.inverse_transform(predicted_probabilities)[0]
    confidence_score = np.max(predicted_probabilities)
    
    return jsonify({'predicted_emotion': predicted_label[0], 'confidence_score': float(confidence_score)})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0')  # Allow access from outside the container
