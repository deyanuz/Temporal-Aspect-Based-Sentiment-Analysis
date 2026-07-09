import streamlit as st
import re
import torch
import numpy as np
import joblib
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# --- Placeholder Normalizers ---
# TODO: Replace these with your actual imports (e.g., from banglanormalizer)
def clean_bn(text):
    return text

def bnorm(text):
    return text

# --- 1. Text Sanitization ---
def sanitize_review(text):
    """Cleans and standardizes the input review text."""
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# --- 2. Model Loading (Cached for performance) ---
@st.cache_resource
def load_acd_model():
    """
    Loads the Aspect Category Detection (ACD) model from the local ./acd directory.
    (KEPT UNCHANGED AS REQUESTED)
    """
    model_dir = "./acd"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval() 
    
    labels_list = [
        'অবস্থান', 'অভিজ্ঞতা', 'খাবার', 'খাবার_ব্রেকফাস্ট', 'খাবার_মূল্য',
        'চেক ইন/আউট', 'নিরাপত্তা', 'পরিচ্ছন্নতা', 'পরিবেশ', 'বাথরুম',
        'ভিউ', 'মূল্য', 'রুম', 'রুম সার্ভিস', 'রেকমেন্ডেশন', 'সার্ভিস',
        'সুবিধা', 'সুবিধা_রেস্টুরেন্ট', 'সুবিধা_সুইমিংপুল', 'স্টাফ',
        'হোটেল', 'হোটেল_প্রবেশগম্যতা', 'হোটেল_ম্যানেজমেন্ট', 'হোটেল_সাজসজ্জা'
    ]
    
    id2label = {idx: label for idx, label in enumerate(labels_list)}

    def predict(text, threshold=0.3):
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding="max_length").to(device)
        with torch.no_grad():
            logits = model(**inputs).logits
        probs = torch.sigmoid(logits.squeeze()).cpu().numpy()
        
        predicted_aspects = [
            id2label[idx] for idx, prob in enumerate(probs) if prob >= threshold
        ]
        return predicted_aspects
        
    return predict


@st.cache_resource
def load_acsd_model():
    """
    Loads the Pipeline (ACD -> ACSC) for Joint Aspect & Sentiment Detection.
    """
    acd_dir = "./acd"
    acsc_dir = "./acsc"  # Remember to change to "./asc" if your folder is missing the 'c'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load ACD Model & Tokenizer
    acd_tokenizer = AutoTokenizer.from_pretrained(acd_dir)
    acd_model = AutoModelForSequenceClassification.from_pretrained(acd_dir).to(device)
    acd_model.eval()
    
    acd_labels = [
        'অবস্থান', 'অভিজ্ঞতা', 'খাবার', 'খাবার_ব্রেকফাস্ট', 'খাবার_মূল্য',
        'চেক ইন/আউট', 'নিরাপত্তা', 'পরিচ্ছন্নতা', 'পরিবেশ', 'বাথরুম',
        'ভিউ', 'মূল্য', 'রুম', 'রুম সার্ভিস', 'রেকমেন্ডেশন', 'সার্ভিস',
        'সুবিধা', 'সুবিধা_রেস্টুরেন্ট', 'সুবিধা_সুইমিংপুল', 'স্টাফ',
        'হোটেল', 'হোটেল_প্রবেশগম্যতা', 'হোটেল_ম্যানেজমেন্ট', 'হোটেল_সাজসজ্জা'
    ]
    
    # 2. Load ACSC Model & Tokenizer
    acsc_tokenizer = AutoTokenizer.from_pretrained(acsc_dir)
    acsc_model = AutoModelForSequenceClassification.from_pretrained(acsc_dir).to(device)
    acsc_model.eval()
    
    # 3. Exact classes extracted from your LabelEncoder
    acsc_sentiment_labels = ['negative', 'neutral', 'positive']

    def predict_pipeline(text, acd_threshold=0.3, max_len=160):
        """Runs ACD then ACSC sequentially to return (Aspect, Sentiment) pairs."""
        
        # Step 1: Predict Aspects using ACD
        enc_acd = acd_tokenizer(text, padding=True, truncation=True, max_length=max_len, return_tensors='pt').to(device)
        with torch.no_grad():
            probs = torch.sigmoid(acd_model(**enc_acd).logits).cpu().numpy().squeeze()
            
        if probs.ndim == 0:
            probs = probs.unsqueeze(0)
            
        predicted_aspects = [acd_labels[idx] for idx, prob in enumerate(probs) if prob >= acd_threshold]
        
        # Step 2: Predict Sentiment for each extracted aspect using ACSC
        results = []
        for aspect in predicted_aspects:
            conditioned = f"[ASPECT] {aspect} [TEXT] {clean_bn(text)}"
            conditioned = bnorm(conditioned)
            
            enc_acsc = acsc_tokenizer(conditioned, truncation=True, max_length=max_len, return_tensors='pt').to(device)
            with torch.no_grad():
                logits = acsc_model(**enc_acsc).logits
                
            pred_idx = torch.argmax(logits, dim=1).item()
            sentiment = acsc_sentiment_labels[pred_idx]
            
            results.append((aspect, sentiment))
            
        return results
        
    return predict_pipeline

# Load the models into memory
acd_predictor = load_acd_model()
acsd_predictor = load_acsd_model()

# --- 3. UI Layout and Logic ---
st.set_page_config(page_title="ABSA Model Showcase", layout="centered")

st.title("📊 Aspect-Based Sentiment Analysis")
st.markdown("Enter a review below to detect aspects and sentiments.")

# Sidebar for Task Selection
st.sidebar.header("Configuration")
task_selection = st.sidebar.radio(
    "Select Task:",
    ("ACD (Aspect Category Detection)", "ACSD (Joint Aspect & Sentiment)")
)

# Optional: Add a threshold slider for ACD in the sidebar
if "ACD" in task_selection:
    acd_threshold = st.sidebar.slider("ACD Threshold", min_value=0.1, max_value=0.9, value=0.3, step=0.05)
elif "ACSD" in task_selection:
    acd_threshold = st.sidebar.slider("Pipeline ACD Threshold", min_value=0.1, max_value=0.9, value=0.3, step=0.05, 
                                       help="Threshold used in the first step (ACD) of the pipeline.")

# Main Input Area
user_input = st.text_area("Customer Review", height=150, placeholder="রিভিউ এখানে লিখুন...")

# Process and Predict
if st.button("Analyze Review", type="primary"):
    if not user_input.strip():
        st.warning("Please enter a review to analyze.")
    else:
        with st.spinner("Analyzing text..."):
            # We pass the original user_input to the pipeline because clean_bn() handles internal cleaning
            review_text = user_input 
            
            # Step 1: Route to the correct model based on UI selection
            if "ACD" in task_selection:
                st.subheader("Detected Aspect Categories:")
                clean_text = sanitize_review(review_text)
                prediction = acd_predictor(clean_text, threshold=acd_threshold) 
                
                if prediction:
                    for aspect in prediction:
                        st.markdown(f"- **{aspect}**")
                else:
                    st.info("No aspects detected.")
                    
            elif "ACSD" in task_selection:
                st.subheader("Detected Aspects & Sentiments:")
                
                # Pass the raw text and threshold to the pipeline
                prediction = acsd_predictor(review_text, acd_threshold=acd_threshold) 
                
                if prediction:
                    for aspect, sentiment in prediction:
                        # Add some visual flair based on sentiment polarity
                        if sentiment.lower() == "positive":
                            color = "green"
                            icon = "✅"
                        elif sentiment.lower() == "negative":
                            color = "red"
                            icon = "❌"
                        else:
                            color = "gray"
                            icon = "➖"
                            
                        st.markdown(f"{icon} **{aspect}**: :{color}[{sentiment}]")
                else:
                    st.info("No aspect-sentiment pairs detected.")

st.markdown("---")
st.caption("Temporal ABSA Framework Showcase")