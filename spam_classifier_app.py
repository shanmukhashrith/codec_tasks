import streamlit as st
import pandas as pd
import urllib.request
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

st.set_page_config(
    page_title="Spam Classifier AI",
    page_icon="📧",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS to make it look a bit more polished
st.markdown("""
    <style>
    .main {background-color: #f8f9fa;}
    .stTextArea textarea {border-radius: 10px; border: 2px solid #e0e0e0;}
    .stButton button {border-radius: 8px; width: 100%; font-weight: bold;}
    .spam-box {padding: 20px; border-radius: 10px; background-color: #ffebee; color: #c62828; text-align: center; font-weight: bold; border: 1px solid #ef9a9a;}
    .safe-box {padding: 20px; border-radius: 10px; background-color: #e8f5e9; color: #2e7d32; text-align: center; font-weight: bold; border: 1px solid #a5d6a7;}
    </style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """
    Downloads a classic public spam dataset if not present, and loads it into a Pandas DataFrame.
    Using @st.cache_data ensures we only download and load this once per session.
    """
    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
    file_path = "spam_data.tsv"
    
    if not os.path.exists(file_path):
        urllib.request.urlretrieve(url, file_path)
        
    # The dataset has two columns: 'label' (ham/spam) and 'message'
    df = pd.read_csv(file_path, sep='\t', header=None, names=['label', 'message'])
    
    # Convert labels to binary: 1 for spam, 0 for ham (safe)
    df['is_spam'] = df['label'].map({'spam': 1, 'ham': 0})
    return df

@st.cache_resource
def train_model(df):
    """
    Trains a Naive Bayes classifier using TF-IDF vectorization.
    Using @st.cache_resource ensures the model is only trained once when the app starts.
    """
    X = df['message']
    y = df['is_spam']
    
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create an NLP pipeline: 
    # 1. TfidfVectorizer converts text into a matrix of TF-IDF features.
    # 2. MultinomialNB is a great baseline algorithm for text classification.
    model = make_pipeline(TfidfVectorizer(stop_words='english'), MultinomialNB())
    
    # Train the model
    model.fit(X_train, y_train)
    
    # Calculate accuracy for display purposes
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    
    return model, accuracy

def main():
    st.title("📧 Spam Email & Message Classifier")
    st.write("Paste an email or text message below, and our Natural Language Processing (NLP) model will determine if it's **Spam** or **Safe**.")
    
    # Add a loading spinner while data downloads/trains
    with st.spinner("Loading dataset and training AI model (this only happens once)..."):
        df = load_data()
        model, accuracy = train_model(df)
        
    st.sidebar.title("🧠 Model Info")
    st.sidebar.info(f"**Algorithm:** Naive Bayes\n\n**Feature Extraction:** TF-IDF\n\n**Dataset Size:** {len(df)} messages\n\n**Test Accuracy:** {accuracy * 100:.2f}%")
    st.sidebar.markdown("---")
    st.sidebar.write("Developed for Codec Technologies Internship.")

    # User Input Area
    user_input = st.text_area("Enter your message here:", height=150, placeholder="e.g., 'CONGRATULATIONS! You have won a $1,000 Walmart gift card. Click here to claim...'")
    
    if st.button("Analyze Message"):
        if not user_input.strip():
            st.warning("Please enter some text to analyze.")
        else:
            # The pipeline automatically handles vectorization and prediction
            prediction = model.predict([user_input])[0]
            probabilities = model.predict_proba([user_input])[0]
            
            spam_prob = probabilities[1] * 100
            safe_prob = probabilities[0] * 100
            
            st.markdown("### Result:")
            
            if prediction == 1:
                st.markdown(f'<div class="spam-box">🚨 SPAM DETECTED<br><span style="font-size: 0.8em; font-weight: normal;">Confidence: {spam_prob:.2f}%</span></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="safe-box">✅ SAFE MESSAGE<br><span style="font-size: 0.8em; font-weight: normal;">Confidence: {safe_prob:.2f}%</span></div>', unsafe_allow_html=True)
                
            with st.expander("See Detailed Analysis"):
                st.write(f"- **Spam Probability:** {spam_prob:.2f}%")
                st.write(f"- **Safe Probability:** {safe_prob:.2f}%")
                st.progress(int(spam_prob))

if __name__ == "__main__":
    main()