import html
import json
import os
import pickle
import re
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["TRANSFORMERS_NO_TF"] = "1"

import contractions
import emoji
import nltk
import numpy as np
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

BASE_DIR = Path(__file__).resolve().parent
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
BERT_MODEL_DIR = SAVED_MODELS_DIR / "bert_sentiment_model"

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
MENTION_PATTERN = re.compile(r"@\w+")
HASHTAG_SYMBOL_PATTERN = re.compile(r"#(\w+)")
NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")
WHITESPACE_PATTERN = re.compile(r"\s+")
NEGATION_WORDS = {"not", "no", "nor", "never", "neither", "cannot"}

MODEL_OPTIONS = [
    "DistilBERT (Transformer)",
    "BiLSTM (Deep Learning)",
    "Simple RNN (Baseline)",
]


def _is_git_lfs_pointer(file_path: Path) -> bool:
    if not file_path.exists() or file_path.stat().st_size > 1024:
        return False
    try:
        header = file_path.read_bytes()[:64]
        return b"git-lfs.github.com/spec/v1" in header
    except OSError:
        return False


def _import_tokenizer_from_json():
    try:
        from tensorflow.keras.preprocessing.text import tokenizer_from_json
        return tokenizer_from_json
    except ImportError:
        pass
    try:
        from tf_keras.preprocessing.text import tokenizer_from_json
        return tokenizer_from_json
    except ImportError:
        pass
    from keras.src.legacy.preprocessing.text import tokenizer_from_json
    return tokenizer_from_json


def _import_pad_sequences():
    try:
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        return pad_sequences
    except ImportError:
        pass
    try:
        from tensorflow.keras.utils import pad_sequences
        return pad_sequences
    except ImportError:
        pass
    from tf_keras.preprocessing.sequence import pad_sequences
    return pad_sequences


@st.cache_resource
def init_nlp_tools() -> Tuple[set, WordNetLemmatizer]:
    for resource in ("punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"):
        nltk.download(resource, quiet=True)
    stop_words = set(stopwords.words("english")) - NEGATION_WORDS
    lemmatizer = WordNetLemmatizer()
    return stop_words, lemmatizer


def preprocess_for_rnn(text: str, stop_words: set, lemmatizer: WordNetLemmatizer) -> str:
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = HTML_TAG_PATTERN.sub(" ", text)
    text = URL_PATTERN.sub(" ", text)
    text = MENTION_PATTERN.sub(" ", text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = contractions.fix(text)
    text = text.lower()
    text = HASHTAG_SYMBOL_PATTERN.sub(r"\1", text)
    text = NON_ALPHA_PATTERN.sub(" ", text)
    text = WHITESPACE_PATTERN.sub(" ", text).strip()

    tokens = word_tokenize(text)
    cleaned_tokens = [
        lemmatizer.lemmatize(token)
        for token in tokens
        if token not in stop_words and len(token) > 1
    ]
    return " ".join(cleaned_tokens)


def preprocess_for_bert(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = URL_PATTERN.sub("", text)
    text = WHITESPACE_PATTERN.sub(" ", text).strip()
    return text


@st.cache_resource
def load_shared_config() -> Tuple[Dict, List[str]]:
    config_path = SAVED_MODELS_DIR / "sequence_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing configuration file: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    classes = config.get("classes")
    label_encoder_path = SAVED_MODELS_DIR / "label_encoder.pkl"
    if not classes and label_encoder_path.exists():
        if _is_git_lfs_pointer(label_encoder_path):
            raise RuntimeError("label_encoder.pkl is a Git LFS pointer, not binary weights.")
        with open(label_encoder_path, "rb") as f:
            label_encoder = pickle.load(f)
            classes = [str(c) for c in label_encoder.classes_]

    if not classes:
        raise ValueError("Class labels could not be loaded from configuration or label_encoder.pkl.")

    return config, classes


@st.cache_resource
def load_keras_tokenizer():
    json_path = SAVED_MODELS_DIR / "keras_tokenizer.json"
    pkl_path = SAVED_MODELS_DIR / "keras_tokenizer.pkl"

    if json_path.exists():
        tokenizer_from_json = _import_tokenizer_from_json()
        with open(json_path, "r", encoding="utf-8") as f:
            return tokenizer_from_json(f.read())

    if pkl_path.exists():
        if _is_git_lfs_pointer(pkl_path):
            raise RuntimeError("keras_tokenizer.pkl is a Git LFS pointer, not binary data.")
        with open(pkl_path, "rb") as f:
            return pickle.load(f)

    raise FileNotFoundError("Neither keras_tokenizer.json nor keras_tokenizer.pkl was found.")


@st.cache_resource
def load_keras_model(model_filename: str):
    import tensorflow as tf

    model_path = SAVED_MODELS_DIR / model_filename
    if not model_path.exists():
        raise FileNotFoundError(f"Missing Keras model file: {model_path}")
    if _is_git_lfs_pointer(model_path):
        raise RuntimeError(f"{model_filename} is a Git LFS pointer, not model weights.")

    return tf.keras.models.load_model(str(model_path), compile=False)


@st.cache_resource
def load_transformer_bundle():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not BERT_MODEL_DIR.exists():
        raise FileNotFoundError(f"Missing transformer model directory: {BERT_MODEL_DIR}")

    for weight_name in ("model.safetensors", "pytorch_model.bin"):
        weight_path = BERT_MODEL_DIR / weight_name
        if _is_git_lfs_pointer(weight_path):
            raise RuntimeError(f"{weight_name} is a Git LFS pointer, not actual model weights.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(BERT_MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(BERT_MODEL_DIR))
    model.to(device)
    model.eval()
    return tokenizer, model, device


def predict_with_keras(
    text: str,
    model_filename: str,
    config: Dict,
    classes: List[str],
    stop_words: set,
    lemmatizer: WordNetLemmatizer,
) -> Tuple[str, float, Dict[str, float], str]:
    pad_sequences = _import_pad_sequences()

    cleaned_text = preprocess_for_rnn(text, stop_words, lemmatizer)
    if not cleaned_text:
        raise ValueError("Input text contains no valid sentiment tokens after preprocessing.")

    tokenizer = load_keras_tokenizer()
    model = load_keras_model(model_filename)

    sequence = tokenizer.texts_to_sequences([cleaned_text])
    padded = pad_sequences(
        sequence,
        maxlen=int(config.get("max_len", 50)),
        padding=config.get("padding", "post"),
        truncating=config.get("truncating", "post"),
    )

    probs = model.predict(padded, verbose=0)[0]
    probs = np.asarray(probs, dtype=np.float64)
    probs = probs / np.sum(probs)

    pred_idx = int(np.argmax(probs))
    pred_label = classes[pred_idx]
    confidence = float(probs[pred_idx])
    prob_map = {classes[i]: float(probs[i]) for i in range(len(classes))}

    return pred_label, confidence, prob_map, cleaned_text


def predict_with_transformer(
    text: str,
    config: Dict,
    classes: List[str],
) -> Tuple[str, float, Dict[str, float], str]:
    import torch

    cleaned_text = preprocess_for_bert(text)
    if not cleaned_text:
        raise ValueError("Input text is empty after light normalization.")

    tokenizer, model, device = load_transformer_bundle()
    max_len = int(config.get("bert_max_len", 128))

    encoded = tokenizer(
        cleaned_text,
        truncation=True,
        max_length=max_len,
        padding=True,
        return_tensors="pt",
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}

    with torch.no_grad():
        outputs = model(**encoded)
        probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]

    pred_idx = int(np.argmax(probs))
    id2label = getattr(model.config, "id2label", None)
    if isinstance(id2label, dict) and len(id2label) == len(probs):
        ordered_classes = [
            str(id2label.get(i, id2label.get(str(i), classes[i])))
            for i in range(len(probs))
        ]
    else:
        ordered_classes = classes

    pred_label = ordered_classes[pred_idx]
    confidence = float(probs[pred_idx])
    prob_map = {ordered_classes[i]: float(probs[i]) for i in range(len(ordered_classes))}

    return pred_label, confidence, prob_map, cleaned_text


def inject_custom_styles() -> None:
    st.markdown(
        """
        <style>
            .stApp {
                background-color: #091124;
                color: #F4F7FB;
            }
            .block-container {
                max-width: 960px;
                padding-top: 2.2rem;
                padding-bottom: 3rem;
            }
            .hero-header {
                border-left: 4px solid #DA291C;
                padding-left: 1rem;
                margin-bottom: 1.8rem;
            }
            .hero-title {
                font-size: 2rem;
                font-weight: 800;
                letter-spacing: 0.03em;
                color: #FFFFFF;
                margin: 0;
            }
            .hero-subtitle {
                font-size: 0.95rem;
                color: #9FB3D1;
                margin-top: 0.35rem;
            }
            .result-card {
                background-color: #101C36;
                border: 1px solid #1E325C;
                border-radius: 6px;
                padding: 1.25rem 1.5rem;
                margin-top: 1.2rem;
            }
            .metric-label {
                font-size: 0.8rem;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                color: #8EA3C4;
                margin-bottom: 0.25rem;
            }
            .metric-value {
                font-size: 1.85rem;
                font-weight: 800;
                margin: 0;
            }
            .sentiment-positive { color: #22C55E; }
            .sentiment-neutral { color: #EAB308; }
            .sentiment-negative { color: #EF4444; }
            div.stButton > button {
                background-color: #DA291C;
                color: #FFFFFF;
                border: none;
                border-radius: 4px;
                font-weight: 700;
                letter-spacing: 0.04em;
                padding: 0.6rem 1.8rem;
                width: 100%;
            }
            div.stButton > button:hover {
                background-color: #B81F14;
                color: #FFFFFF;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="COVID-19 Sentiment Analysis",
        layout="centered",
    )
    inject_custom_styles()

    st.markdown(
        """
        <div class="hero-header">
            <p class="hero-title">COVID-19 TWEET SENTIMENT ANALYSIS</p>
            <p class="hero-subtitle">Sequence Deep Learning (Simple RNN / BiLSTM) vs. Transformer (DistilBERT)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        config, classes = load_shared_config()
        stop_words, lemmatizer = init_nlp_tools()
    except Exception as exc:
        st.error(f"Initialization error: {exc}")
        st.stop()

    selected_model = st.selectbox("Select Model Architecture", MODEL_OPTIONS)

    user_text = st.text_area(
        "Enter Tweet or Text",
        height=140,
        placeholder="Paste a tweet or statement to analyze its sentiment...",
    )

    predict_clicked = st.button("Predict Sentiment")

    if predict_clicked:
        if not user_text or not user_text.strip():
            st.warning("Please enter valid text before running inference.")
            return

        try:
            with st.spinner(f"Running inference with {selected_model}..."):
                if selected_model == "DistilBERT (Transformer)":
                    label, confidence, prob_map, processed_text = predict_with_transformer(
                        user_text, config, classes
                    )
                elif selected_model == "BiLSTM (Deep Learning)":
                    label, confidence, prob_map, processed_text = predict_with_keras(
                        user_text, "lstm_model.keras", config, classes, stop_words, lemmatizer
                    )
                else:
                    label, confidence, prob_map, processed_text = predict_with_keras(
                        user_text, "rnn_model.keras", config, classes, stop_words, lemmatizer
                    )

            sentiment_css = f"sentiment-{label.lower()}"
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="metric-label">Predicted Sentiment</div>
                        <p class="metric-value {sentiment_css}">{label.upper()}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with col2:
                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="metric-label">Confidence Score</div>
                        <p class="metric-value">{confidence * 100:.2f}%</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.subheader("Class Probabilities")
            prob_df = pd.DataFrame(
                {
                    "Sentiment": list(prob_map.keys()),
                    "Probability (%)": [round(v * 100, 2) for v in prob_map.values()],
                }
            ).sort_values(by="Probability (%)", ascending=False)

            for _, row in prob_df.iterrows():
                st.write(f"**{row['Sentiment']}**: {row['Probability (%)']:.2f}%")
                st.progress(min(max(float(row["Probability (%)"]) / 100.0, 0.0), 1.0))

            with st.expander("Inference Pipeline Inspection"):
                pipeline_desc = (
                    "Light Cleaning -> DistilBERT WordPiece Tokenizer -> Transformer Classifier"
                    if selected_model == "DistilBERT (Transformer)"
                    else "Full NLP Cleaning -> Keras Tokenizer -> Sequence Padding -> Recurrent Network"
                )
                st.write(f"**Active Pipeline:** {pipeline_desc}")
                st.code(processed_text, language="text")

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


if __name__ == "__main__":
    main()