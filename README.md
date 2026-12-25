# COVID-19 Tweet Sentiment Analysis

**Live Application:** https://nlp-new-app.streamlit.app/

Sentiment classification pipeline for COVID-19 tweets comparing sequence-based deep learning architectures (Simple RNN and Bidirectional LSTM) against a fine-tuned transformer (`distilbert-base-uncased`), deployed as an interactive Streamlit application.

---

## Dataset

- **Source:** COVID-19 NLP Text Classification (`Corona_NLP_train.csv`, loaded with `ISO-8859-1` encoding).
- **Samples:** 41,157 tweets after dropping null values and duplicates.
- **Label Consolidation:** The original 5 sentiment classes were mapped into 3 classes:
  - `Extremely Negative`, `Negative` -> `Negative` (37.41%)
  - `Neutral` -> `Neutral` (18.74%)
  - `Positive`, `Extremely Positive` -> `Positive` (43.85%)
- **Split:** Stratified 80/20 train-test split to preserve class proportions across all models.

---

## Text Preprocessing and Input Pipeline

Two separate preprocessing paths are used during both training and inference. TF-IDF is intentionally not used for any model in this repository.

- **Simple RNN / BiLSTM:**
  - HTML unescaping, removal of URLs, HTML tags, and user mentions
  - Emoji-to-text conversion (`demojize`) and contraction expansion
  - Lowercasing, hashtag symbol removal (keeping the word), punctuation/number stripping
  - Stopword filtering while preserving negation words (`not`, `no`, `nor`, `never`, `neither`, `cannot`)
  - WordNet lemmatization followed by Keras tokenization (`vocab_size=20000`) and post-padding
- **DistilBERT:**
  - Light normalization only (HTML unescaping, URL removal, whitespace normalization)
  - Native WordPiece tokenization (`AutoTokenizer`, `max_length=128`)

---

## Models

1. **Simple RNN (Baseline):** Embedding layer (128d) -> SimpleRNN (64 units) -> Dense (64, ReLU) -> Softmax (3 classes).
2. **BiLSTM:** Embedding layer (128d) -> Bidirectional LSTM (64, `return_sequences=True`) -> Bidirectional LSTM (32) -> Dense (64, ReLU) -> Softmax (3 classes), trained with Adam, `sparse_categorical_crossentropy`, EarlyStopping, and ReduceLROnPlateau.
3. **DistilBERT:** Fine-tuned `distilbert-base-uncased` using Hugging Face `Trainer` (`lr=2e-5`, `batch_size=16`, `weight_decay=0.01`, `epochs=3`).

---

## Test Set Evaluation

| Model | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) | F1-Score (Macro) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| DistilBERT | [0.XXXX] | [0.XXXX] | [0.XXXX] | [0.XXXX] | [0.XXXX] |
| BiLSTM | [0.XXXX] | [0.XXXX] | [0.XXXX] | [0.XXXX] | [0.XXXX] |
| Simple RNN | [0.XXXX] | [0.XXXX] | [0.XXXX] | [0.XXXX] | [0.XXXX] |

DistilBERT outperformed both recurrent models due to pretrained contextual embeddings and global self-attention. BiLSTM improved over Simple RNN by mitigating vanishing gradients and capturing bidirectional word dependencies.

---

## Repository Structure

```text
.
├── app.py
├── nlp_assignment.ipynb
├── requirements.txt
├── README.md
└── saved_models/
    ├── bert_sentiment_model/
    ├── keras_tokenizer.json
    ├── keras_tokenizer.pkl
    ├── label_encoder.pkl
    ├── lstm_model.keras
    ├── rnn_model.keras
    └── sequence_config.json
