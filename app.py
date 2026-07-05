# all required fun done
import streamlit as st
import numpy as np
import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score
import joblib
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)

# Load data
@st.cache_data
def load_data():
    try:
        news_df = pd.read_csv('train.csv')
        news_df = news_df.fillna(' ')
        news_df['content'] = news_df['author'] + ' ' + news_df['title']
        return news_df
    except FileNotFoundError:
        logging.error("File not found")
        st.error("train.csv file not found.")
        return None

news_df = load_data()

# Define stemming function
ps = PorterStemmer()

def stemming(content):
    stemmed_content = re.sub('[^a-zA-Z]', ' ', content)
    stemmed_content = stemmed_content.lower()
    stemmed_content = stemmed_content.split()
    stemmed_content = [ps.stem(word) for word in stemmed_content if word not in stopwords.words('english')]
    return ' '.join(stemmed_content)

# Apply stemming function to content column
if news_df is not None:
    news_df['content'] = news_df['content'].apply(stemming)

    # Vectorize data
    X = news_df['content'].values
    y = news_df['label'].values
    vector = TfidfVectorizer()
    vector.fit(X)
    X = vector.transform(X)

    # Split data into train and test sets
    X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=2)

    # Train and cache the model
    @st.cache_resource
    def train_model():
        model = LogisticRegression()
        model.fit(X_train, Y_train)
        return model

    model = train_model()

    # Streamlit app UI
    st.title('Fake News Detector')
    input_text = st.text_input('Enter news Article')

    # Check and Predict
    if st.button('Submit'):
        if input_text.strip() == "":
            st.warning("Please enter some text before submitting.")
        else:
            # Check if news exists in dataset
            matched = news_df[news_df['content'].str.contains(input_text.strip(), case=False)]

            if matched.empty:
                st.warning("❗ This news does not exist in the dataset.")
            else:
                try:
                    input_data = vector.transform([input_text])
                    prediction = model.predict(input_data)
                    confidence = model.predict_proba(input_data)

                    if prediction[0] == 1:
                        st.error('The News is Fake 🛑')
                    else:
                        st.success('The News Is Real ✅')

                    st.info(f'Confidence Score: {confidence.max():.2f}')
                except Exception as e:
                    st.error(str(e))

    # Model Evaluation
    st.write('Model Evaluation')
    st.write('Accuracy:', accuracy_score(Y_test, model.predict(X_test)))
    st.write('Classification Report:')
    st.text(classification_report(Y_test, model.predict(X_test)))
    st.write('Confusion Matrix:')
    st.write(confusion_matrix(Y_test, model.predict(X_test)))

    # Additional Metrics
    st.write('Model Metrics')
    st.write('Precision:', precision_score(Y_test, model.predict(X_test)))
    st.write('Recall:', recall_score(Y_test, model.predict(X_test)))
    st.write('F1 Score:', f1_score(Y_test, model.predict(X_test)))

    # Model Info
    st.write('Model Parameters')
    st.write('Model:', model)
    st.write('Vectorizer:', vector)
else:
    st.stop()
