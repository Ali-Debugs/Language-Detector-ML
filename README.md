# 🌍 Language Detector using Machine Learning

## 📌 Overview

This project implements a machine learning system that detects the
language of a given text input. It combines Natural Language Processing
(NLP), feature engineering, supervised learning models, and a
Flask-based web deployment for real-time inference.

Developed as a Semester Project for Artificial Intelligence (F5).

------------------------------------------------------------------------

## 🧠 Problem Statement

Automatically identify the language of short text using statistical and
deep learning techniques.

Applications: - Multilingual systems - Search engine preprocessing - NLP
pipelines - Chatbots - Content moderation systems

------------------------------------------------------------------------

## 📊 Dataset

-   Source: Kaggle language detection dataset
-   Multi-language corpus (English, French, Spanish, Urdu, etc.)
-   Cleaned and preprocessed before modeling

------------------------------------------------------------------------

## 🔍 Data Preprocessing

-   Removed missing values
-   Lowercased text
-   Removed punctuation using regex
-   Normalized whitespace
-   Encoded labels using LabelEncoder

------------------------------------------------------------------------

## 🧪 Feature Engineering

Used TF-IDF Vectorization (Character-level n-grams)

Configuration: - analyzer='char' - ngram_range=(1,3) - max_features=5000

Character n-grams capture linguistic patterns specific to each language.

------------------------------------------------------------------------

## 🤖 Models Implemented

### 1️⃣ Multinomial Naive Bayes (Baseline)

-   Efficient for sparse TF-IDF data
-   Lightweight and fast
-   Accuracy: 97.25%

### 2️⃣ Neural Network (Advanced Model)

Architecture: - Dense(512) + ReLU + Dropout(0.4) - Dense(256) + ReLU +
Dropout(0.3) - Softmax Output Layer

Optimizer: Adam\
Loss: Categorical Crossentropy\
Epochs: 12

Accuracy: 98.57%\
Validation Accuracy: 99%

------------------------------------------------------------------------

## 📈 Model Evaluation

-   Accuracy
-   Precision
-   Recall
-   F1-Score
-   Confusion Matrix
-   Loss & Accuracy Curves

The neural network slightly outperformed Naive Bayes by capturing more
complex character interactions.

------------------------------------------------------------------------

## 🌐 Deployment

The best-performing model was serialized using joblib and deployed
using:

-   Flask backend
-   REST API endpoint (/predict)
-   HTML frontend
-   JSON communication
-   CORS enabled

Architecture:

User Input → Flask API → TF-IDF Vectorizer → Model → Label Decoder →
JSON Response → Frontend

------------------------------------------------------------------------

## 🛠️ Technologies Used

-   Python
-   Flask
-   Flask-CORS
-   Scikit-learn
-   Keras / TensorFlow
-   Pandas
-   NumPy
-   Joblib
-   HTML/CSS
-   REST API principles
-   Git & GitHub

------------------------------------------------------------------------

## 🚀 How to Run Locally

1.  Clone the repository

2.  Create virtual environment:

    python -m venv venv\
    venv`\Scripts`{=tex}`\activate  `{=tex}

3.  Install dependencies:

    pip install -r requirements.txt

4.  Run server:

    python app.py

5.  Open browser:

    http://127.0.0.1:5000

------------------------------------------------------------------------

## 💡 Key Technical Learnings

Through this project:

-   Implemented TF-IDF feature extraction for text classification
-   Compared statistical and deep learning approaches
-   Serialized ML models for deployment
-   Built RESTful API using Flask
-   Integrated frontend and backend systems
-   Managed dependencies using virtual environments
-   Debugged model version compatibility issues
-   Structured a full-stack ML application

------------------------------------------------------------------------
