import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import time

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

ps = PorterStemmer()

# Custom CSS for modern background and buttons
st.markdown("""
<style>
    /* Background with soft animated gradient */
    body {
        background: linear-gradient(135deg, #a18cd1, #fbc2eb);
        background-attachment: fixed;
        font-family: 'Segoe UI', sans-serif;
        color: #333;
    }

    /* Transparent overlay effect for depth */
    .stApp {
        background: radial-gradient(circle at top left, rgba(255,255,255,0.25), rgba(255,255,255,0) 70%),
                    radial-gradient(circle at bottom right, rgba(255,255,255,0.25), rgba(255,255,255,0) 70%);
    }

    /* Header */
    .main-header {
        background: linear-gradient(90deg, #6a11cb, #2575fc);
        padding: 2.5rem;
        border-radius: 18px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
        animation: fadeInDown 1s ease;
        box-shadow: 0 10px 30px rgba(0,0,0,0.15);
    }
    .main-header h1 {
        font-size: 2.8rem;
        font-weight: bold;
        margin-bottom: 0.3rem;
    }
    .main-header p {
        font-size: 1.2rem;
        opacity: 0.95;
        margin: 0;
    }

    /* Cards */
    .feature-box, .example-text, .info-section, .prediction-container {
        background: rgba(255, 255, 255, 0.85);
        backdrop-filter: blur(15px);
        -webkit-backdrop-filter: blur(15px);
        padding: 1.5rem;
        border-radius: 16px;
        border: 1px solid rgba(255,255,255,0.35);
        margin-bottom: 1rem;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    .feature-box:hover, .example-text:hover {
        transform: translateY(-6px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.18);
    }

    /* Prediction results */
    .spam-result {
        background: linear-gradient(135deg, #ff4e50, #f44336);
        color: white;
    }
    .ham-result {
        background: linear-gradient(135deg, #43e97b, #38f9d7);
        color: white;
    }

    /* Centered buttons with better styling */
    .stButton > button {
        background: linear-gradient(90deg, #6a11cb, #2575fc);
        color: white !important;
        border: none;
        padding: 0.9rem 2.5rem;
        border-radius: 30px;
        font-weight: 600;
        font-size: 1.15rem;
        transition: all 0.3s ease;
        box-shadow: 0 6px 18px rgba(0,0,0,0.2);
        width: 100%;
    }
    .stButton > button:hover {
        transform: scale(1.08);
        box-shadow: 0 8px 25px rgba(0,0,0,0.3);
    }

    /* Center columns for buttons */
    .button-row {
        display: flex;
        justify-content: center;
        gap: 1rem;
        margin-top: 1rem;
    }

    /* Animations */
    @keyframes fadeInDown { from { opacity: 0; transform: translateY(-40px);} to { opacity: 1; transform: translateY(0);} }
</style>
""", unsafe_allow_html=True)


def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)
    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)


@st.cache_resource
def load_models():
    try:
        model = pickle.load(open('model.pkl', 'rb'))
        tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
        return model, tfidf
    except FileNotFoundError:
        st.error("⚠️ Model files not found. Please ensure 'model.pkl' and 'vectorizer.pkl' are in the same directory.")
        st.stop()


def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🛡️ Smart Spam Detector</h1>
        <p>AI-powered Email & SMS Spam Classification</p>
    </div>
    """, unsafe_allow_html=True)

    # Load models
    model, tfidf = load_models()

    # Info Section
    st.markdown("""
    <div class="info-section">
        <h3>🎯 How It Works</h3>
        <p>Our AI uses Natural Language Processing + Machine Learning to analyze your text. 
        Just paste an email or SMS and get instant spam detection!</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("### 📝 Enter Your Text")
        input_text = st.text_area(
            "",
            height=150,
            placeholder="Paste your email or SMS here...",
            help="Enter the text to classify"
        )

        if input_text:
            char_count = len(input_text)
            word_count = len(input_text.split())
            st.markdown(f"""
            <div class="feature-box">
                <strong>📊 Text Stats:</strong><br>
                Characters: {char_count} | Words: {word_count}
            </div>
            """, unsafe_allow_html=True)

    with col2:
        st.markdown("### 💡 Examples")

        spam_example = "CONGRATULATIONS! You've won $1000! Click here to claim your prize!"
        ham_example = "Hey, are we still meeting tomorrow for lunch at 12?"

        st.markdown(f'<div class="example-text"><strong>🚨 Spam:</strong><br>"{spam_example}"</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="example-text"><strong>✅ Not Spam:</strong><br>"{ham_example}"</div>', unsafe_allow_html=True)

    # Button Row (Analyze + Clear)
    st.markdown('<div class="button-row">', unsafe_allow_html=True)
    colA, colB = st.columns([1, 1])
    with colA:
        predict_button = st.button("🔍 Analyze Text", use_container_width=True)
    with colB:
        clear_button = st.button("🗑️ Clear Text", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if predict_button and input_text.strip():
        with st.spinner("🤖 Analyzing your text..."):
            time.sleep(1)

            transform_sms = transform_text(input_text)
            vector_input = tfidf.transform([transform_sms])
            result = model.predict(vector_input)[0]

            try:
                proba = model.predict_proba(vector_input)[0]
                confidence = max(proba) * 100
            except:
                confidence = None

            if result == 1:
                st.markdown(f"""
                <div class="prediction-container spam-result">
                    <h2>🚨 SPAM DETECTED</h2>
                    <p>This looks like spam. Please be cautious.</p>
                    {f'<p><strong>Confidence:</strong> {confidence:.1f}%</p>' if confidence else ''}
                </div>
                """, unsafe_allow_html=True)
                st.warning("⚠️ Avoid clicking links or sharing personal info.")

            else:
                st.markdown(f"""
                <div class="prediction-container ham-result">
                    <h2>✅ LEGITIMATE MESSAGE</h2>
                    <p>This looks safe and not spam.</p>
                    {f'<p><strong>Confidence:</strong> {confidence:.1f}%</p>' if confidence else ''}
                </div>
                """, unsafe_allow_html=True)
                st.success("✨ Safe to read!")

    elif predict_button and not input_text.strip():
        st.error("📝 Please enter some text to analyze!")

    if clear_button:
        st.rerun()

    st.markdown("---")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""<div class="feature-box"><h4>🤖 AI-Powered</h4><p>Trained ML model for spam detection</p></div>""", unsafe_allow_html=True)

    with col2:
        st.markdown("""<div class="feature-box"><h4>⚡ Instant</h4><p>Real-time classification results</p></div>""", unsafe_allow_html=True)

    with col3:
        st.markdown("""<div class="feature-box"><h4>🔒 Private</h4><p>Text is processed locally, never stored</p></div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
