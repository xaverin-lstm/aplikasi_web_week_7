import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score
import nltk
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# Download stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('indonesian'))

# Fungsi Preprocessing Text
def preprocess_text(text):
    factory = StemmerFactory()
    stemmer = factory.create_stemmer()
    
    # Stemming
    text = stemmer.stem(text)
    
    # Remove stopwords
    words = text.split()
    words = [word for word in words if word.lower() not in stop_words]
    
    return ' '.join(words)

# Fungsi untuk melatih dan menganalisis dataset
def analyze_dataset(df):
    # Preprocessing kolom 'Text Tweet'
    df['Preprocessed_Comment'] = df['Instagram Comment Text'].apply(preprocess_text)
    st.write(df[['Instagram Comment Text', 'Preprocessed_Comment']])
    
    # Memisahkan fitur dan label
    X = df['Preprocessed_Comment']  # Text data
    y = df['Sentiment']  # Labels (negative, neutral, positive)

    # Vectorizing text data
    vectorizer = CountVectorizer()
    X_vectorized = vectorizer.fit_transform(X)
    
    # Split dataset menjadi training dan testing set
    X_train, X_test, y_train, y_test = train_test_split(X_vectorized, y, test_size=0.2, random_state=42)
    
    # Menggunakan algoritma Naive Bayes
    model = MultinomialNB()
    model.fit(X_train, y_train)
    
    # Prediksi hasil
    y_pred = model.predict(X_test)
    
    # Ambil unique labels dari y_test untuk memastikan hanya label yang ada dalam dataset yang digunakan
    unique_labels = sorted(y_test.unique())
    
    # Akurasi dan report klasifikasi
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, labels=unique_labels, target_names=unique_labels)
    
    return accuracy, report, model, vectorizer

# Fungsi untuk memprediksi sentiment dari input
def predict_sentiment(text, model, vectorizer):
    preprocessed_text = preprocess_text(text)
    vectorized_text = vectorizer.transform([preprocessed_text])
    prediction = model.predict(vectorized_text)
    return prediction[0]

# Main Streamlit App
def main():
    st.title("Streamlit Project")
    st.subheader("Sentiment Analysis menggunakan Scikit-learn and Naive Bayes")

    menu = ["Analyze Text", "About"]
    choice = st.sidebar.selectbox("Menu", menu)

    if choice == "Analyze Text":
        st.subheader("Analyze Text")
        
        # Form input untuk analisis teks
        with st.form("nlpForm"):
            raw_text = st.text_area("Masukkan Teks Disini")
            submit_button = st.form_submit_button(label='Analyze')
        
        if submit_button:
            # Load dataset dan model
            dataset_path = "dataset_cyberbully.csv"
            df = pd.read_csv(dataset_path)
            accuracy, report, model, vectorizer = analyze_dataset(df)
            
            # Prediksi sentimen teks input
            sentiment = predict_sentiment(raw_text, model, vectorizer)
            
            # Mapping hasil sentimen
            st.write(f"Sentiment: **{sentiment}**")
                
    else:
        st.subheader("About")
        st.write("Aplikasi Sentiment Analysis menggunakan Bahasa Indonesia dengan model Naive Bayes dan Scikit-learn.")

if __name__ == '__main__':
    main()
