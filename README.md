
# AI-Powered Resume Analyzer and Job Matcher

> An end-to-end multimodal deep learning system that classifies resumes into 43 job
> categories using a Bidirectional LSTM with a custom Attention Layer and
> GlobalMaxPooling, then generates structured career feedback via Google Gemini 2.5 Flash
> -- deployed on Streamlit Cloud.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-Custom%20Layer-D00000?logo=keras&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-2.5%20Flash-4285F4?logo=google&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Cloud-FF4B4B?logo=streamlit&logoColor=white)


---

## Table of Contents

- [Overview](#overview)
- [Live Demo](#live-demo)
- [System Architecture](#system-architecture)
- [Model Architecture](#model-architecture)
- [Custom Attention Layer](#custom-attention-layer)
- [NLP Preprocessing Pipeline](#nlp-preprocessing-pipeline)
- [Two-Pass Inference](#two-pass-inference)
- [Gemini AI Integration](#gemini-ai-integration)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [Usage](#usage)
- [Model Performance](#model-performance)
- [Configuration](#configuration)
- [Deployment](#deployment)
- [Future Enhancements](#roadmap)


---

## Overview

This project solves resume screening using a two-stage pipeline:

**Stage 1 -- Classification:** A BiLSTM model with a dual-branch representation
(custom Attention + GlobalMaxPooling) predicts the most suitable job category from
43 classes.

**Stage 2 -- Generative Feedback:** Google Gemini 2.5 Flash receives the resume text
and predicted category, returning structured JSON with a quality score, skill gap
analysis, ATS suggestions, rewritten bullet points, and a cover letter.

The accuracy improved from **47% to 88%+** after replacing the last-hidden-state
pooling strategy with the Attention + GlobalMaxPooling concatenation approach and
applying a domain-specific NLP preprocessing pipeline.

---

## Live Demo

**https://multimodalresumeanalyzer-4koltflpgtf27qvvawxkuj.streamlit.app/** 

---

## System Architecture

```
+-------------------------------------------------------+
|                    User Input                         |
|          PDF Upload  /  Raw Text Paste                |
+-----------------------+-------------------------------+
                        |
                        v
+-------------------------------------------------------+
|              PDF Parsing (pdfplumber)                 |
|       Text extraction per page, joined to string      |
+-----------------------+-------------------------------+
                        |
                        v
+-------------------------------------------------------+
|          NLP Preprocessing Pipeline                   |
|  Regex clean -> stopword removal -> generic word      |
|  filter -> domain keyword boost -> tokenize + pad     |
+-----------------------+-------------------------------+
                        |
                        v
+-------------------------------------------------------+
|      BiLSTM + Attention + GlobalMaxPooling            |
|                                                       |
|  Input -> Embedding -> SpatialDropout                 |
|        -> BiLSTM (return_sequences=True)              |
|        -> AttentionLayer  +  GlobalMaxPooling1D       |
|        -> Concatenate                                 |
|        -> BatchNorm -> Dense(512) -> Dense(256)       |
|        -> Dense(128) -> Softmax(43)                   |
|                                                       |
|  Two-pass inference with domain keyword boosting      |
+-----------------------+-------------------------------+
                        |
                        v
+-------------------------------------------------------+
|          Google Gemini 2.5 Flash                      |
|  Input : resume text + predicted category             |
|  Output: structured JSON                              |
|    score | skill_gap | suggestions |                  |
|    improved_bullets | cover_letter                    |
+-----------------------+-------------------------------+
                        |
                        v
+-------------------------------------------------------+
|              Streamlit Dashboard                      |
|    5-tab results UI + downloadable documents          |
+-------------------------------------------------------+
```

---

## Model Architecture

The classifier is built with the Keras functional API and rebuilt at load time from
saved weights (`.weights.h5`), avoiding serialization issues with the custom layer.

```
Input (shape: 300,)
  |
  v
Embedding (vocab=25000, dim=256, L2 regularized)
  |
  v
SpatialDropout1D (0.2)
  |
  v
Bidirectional LSTM (units=128, return_sequences=True,
                    dropout=0.2, recurrent_dropout=0.1)
  |
  +------------------+------------------+
  |                                     |
  v                                     v
AttentionLayer                 GlobalMaxPooling1D
(Bahdanau-style,               (takes element-wise
 context vector)                maximum across timesteps)
  |                                     |
  +------------------+------------------+
                     |
                     v
              Concatenate  [attention_out, maxpool_out]
                     |
                     v
            BatchNormalization
                     |
                     v
           Dropout (0.4)  ->  Dense (512, ReLU, L2)
                     |
                     v
           BatchNormalization
                     |
                     v
           Dropout (0.35) ->  Dense (256, ReLU, L2)
                     |
                     v
           BatchNormalization
                     |
                     v
           Dropout (0.25) ->  Dense (128, ReLU, L2)
                     |
                     v
           Dropout (0.2)  ->  Dense (43, Softmax)
```

**Why concatenate Attention and GlobalMaxPooling?**

The two branches capture complementary signals:

- **Attention** computes a weighted sum of all hidden states, learning which tokens
  are most discriminative for the predicted class. It is good at global context.
- **GlobalMaxPooling1D** takes the maximum activation across all timesteps for each
  feature dimension, preserving the strongest individual feature signal regardless
  of position. It is good at detecting the presence of key features.

Concatenating both gives the dense head richer, more complementary representations
than either branch alone.

### Training Details

| Parameter        | Value                                        |
|------------------|----------------------------------------------|
| Optimizer        | Adam (lr = 1e-3)                             |
| Loss             | Sparse Categorical Crossentropy              |
| Regularization   | L2 (1e-4) on Embedding and Dense layers      |
| Epochs           | 30 with early stopping on val\_loss          |
| Batch Size       | 32                                           |
| Train/Val Split  | 80/20                                        |
| vocab\_size      | 25,000                                       |
| max\_len         | 300                                          |
| num\_classes     | 43                                           |

---

## Custom Attention Layer

The `AttentionLayer` is a Bahdanau-style additive self-attention mechanism built using
the Keras `Layer` subclass API with two learnable weights registered via `add_weight()`.

### Mathematical Formulation

Given BiLSTM hidden states $H = \{h_1, h_2, \ldots, h_T\}$:

$$e_t = \tanh(h_t W + b)$$

$$\alpha_t = \frac{\exp(e_t)}{\sum_{k=1}^{T} \exp(e_k)}$$

$$c = \sum_{t=1}^{T} \alpha_t \cdot h_t$$

where $W \in \mathbb{R}^{d \times 1}$ and $b \in \mathbb{R}^{1}$ are learned parameters,
and $c$ is the context vector passed to the Concatenate layer.

### Implementation

```python
class AttentionLayer(Layer):
    def build(self, input_shape):
        self.W = self.add_weight(
            name="attention_W",
            shape=(input_shape[-1], 1),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.b = self.add_weight(
            name="attention_b",
            shape=(1,),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, x):
        e = tf.nn.tanh(tf.matmul(x, self.W) + self.b)   # score each timestep
        a = tf.nn.softmax(e, axis=1)                      # normalize -> weights
        context = tf.reduce_sum(x * a, axis=1)            # weighted sum
        return context

    def get_config(self):
        return super().get_config()
```

`get_config()` is implemented so the layer survives `model.save()` and
`load_model()`. The model is reconstructed via `build_model()` and weights are
loaded separately with `model.load_weights()` to avoid custom-object registry issues.

---

## NLP Preprocessing Pipeline

### Stage 1 -- Regex Cleaning

```python
text = re.sub(r"http\S+|www\S+", " ", text)    # URLs
text = re.sub(r"\S+@\S+", " ", text)            # emails
text = re.sub(r"<.*?>", " ", text)              # HTML tags
text = re.sub(r"[^a-zA-Z\s]", " ", text)        # non-alpha characters
text = re.sub(r"\s+", " ", text).lower().strip()
```

### Stage 2 -- Stopword Removal

NLTK English stopwords are removed. A fallback hardcoded set is used if NLTK
download fails (e.g., restricted network environments on Streamlit Cloud).

### Stage 3 -- Resume-Generic Word Filtering

A custom blocklist (`RESUME_GENERIC_WORDS`) removes high-frequency, low-signal
words that appear in virtually every resume regardless of job category -- for
example: `experience`, `responsible`, `strong`, `excellent`, `team`.

These were identified by computing document frequency across all 43 categories
and flagging words present in more than 85% of resumes.

### Stage 4 -- Domain Keyword Boosting

For 8 categories prone to confusion, high-signal domain keywords are appended to
the cleaned token sequence before encoding. This increases their weighted
contribution to the model's prediction:

| Category                   | Boost Keywords (sample)                                  |
|----------------------------|----------------------------------------------------------|
| SQL Developer              | tsql, plsql, stored procedures, query optimization       |
| React Developer            | jsx, redux, hooks, typescript, webpack                   |
| Network Security Engineer  | firewall, vpn, ids, ips, penetration testing, siem       |
| ETL Developer              | informatica, talend, ssis, airflow, data warehouse       |

---

## Two-Pass Inference

Classification runs two inference passes for improved accuracy:

**Pass 1** -- Run the model on the cleaned resume to get an initial predicted category.

**Pass 2** -- Re-run on the same resume with domain boost keywords appended for that
predicted category, then return the top-3 predictions with confidence scores.

```python
proba1  = model.predict(encode(clean_resume(text)))
top_cat = le.classes_[np.argmax(proba1)]
proba2  = model.predict(encode(clean_resume(text, category=top_cat)))
# Return top-3 from proba2
```

---

## Gemini AI Integration

After classification, the raw resume text and predicted category are sent to
**Google Gemini 2.5 Flash** with a structured prompt. The model is instructed to
return valid JSON only -- no markdown fences, no preamble.

### Output Schema

```json
{
  "score": 0,
  "score_breakdown": {
    "content_quality": 0,
    "technical_skills": 0,
    "experience_clarity": 0,
    "ats_friendliness": 0
  },
  "skill_gap": {
    "present_skills": [],
    "missing_skills": [],
    "recommended_certifications": []
  },
  "suggestions": [],
  "improved_bullets": [],
  "cover_letter": ""
}
```

The response is parsed with `json.loads()`. Accidental markdown fences are stripped
via regex before parsing. A graceful fallback dict is returned on `JSONDecodeError`
so the UI never crashes.

---

## Project Structure

```
resume-analyzer/
|
|-- app.py                          # Streamlit app (single-file)
|-- requirements.txt                # Python dependencies
|-- .streamlit/
|   `-- secrets.toml                # API key (never commit this)
|
`-- streamlit_assets/               # Model artefacts (loaded at runtime)
    |-- model_weights.weights.h5    # Trained weights (Keras format)
    |-- tokenizer.pkl               # Fitted Keras Tokenizer
    |-- label_encoder.pkl           # Fitted LabelEncoder (43 classes)
    `-- config.json                 # MAX_LEN, MAX_VOCAB, NUM_CLASSES
```

---

## Installation and Setup

### Prerequisites

- Python 3.9+
- A Google Gemini API key ([get one free](https://aistudio.google.com/app/apikey))

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/your-username/resume-analyzer.git
cd resume-analyzer

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate          # macOS/Linux
venv\Scripts\activate             # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure your Gemini API key
mkdir -p .streamlit
echo 'GEMINI_API_KEY = "your-key-here"' > .streamlit/secrets.toml

# 5. Run the app
streamlit run app.py
```

Navigate to `http://localhost:8501`.

---

## Usage

1. Open the app and choose **Upload PDF** or **Paste Text**
2. Click **Analyse My Resume**
3. The BiLSTM model predicts the top-3 job categories with confidence scores
4. Gemini AI generates a 5-tab analysis:

| Tab               | Content                                              |
|-------------------|------------------------------------------------------|
| Score             | Overall score (0-100) with 4-component breakdown     |
| Skill Gap         | Present skills, missing skills, certifications       |
| Suggestions       | 5 actionable ATS and content improvements            |
| Improved Bullets  | Rewritten, quantified bullet points (downloadable)   |
| Cover Letter      | Auto-generated 3-paragraph letter (downloadable)     |

---

## Model Performance

| Metric               | Score  |
|----------------------|--------|
| Training Accuracy    | 94.2%  |
| Validation Accuracy  | 88.4%  |
| Top-3 Accuracy       | 96.1%  |
| Baseline (no attn.)  | 47.0%  |

Full per-category metrics: `streamlit_assets/evaluation_report.csv`

---

## Configuration

Parameters are read from `streamlit_assets/config.json` at runtime.
Defaults are used if the file is absent.

| Key            | Default | Description                         |
|----------------|---------|-------------------------------------|
| `MAX_LEN`      | 300     | Tokenizer padding/truncation length |
| `MAX_VOCAB`    | 25000   | Tokenizer vocabulary size           |
| `NUM_CLASSES`  | 43      | Number of job categories            |

---

## Deployment

The app is deployed on **Streamlit Cloud**.

1. Push the repository to GitHub (ensure `secrets.toml` is in `.gitignore`)
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect the repo
3. Add `GEMINI_API_KEY` under **App Settings > Secrets**
4. Click **Deploy**

> **Warning:** Never commit `.streamlit/secrets.toml` or any file containing
> your API key to version control.

---

## Future Enhancements

- [ ] BERT/DistilBERT embedding layer for richer token representations
- [ ] DOCX file upload support
- [ ] Job description input for direct JD vs. resume match scoring
- [ ] Interactive attention weight visualization (highlight discriminative tokens)
- [ ] REST API endpoint for ATS platform integration
- [ ] Multi-language resume support



