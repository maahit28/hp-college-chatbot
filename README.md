# 🏔️ AI-Based Intelligent Enquiry Chatbot for HP Colleges
### Final Year Project — Complete Implementation

---

## 📁 Files Included

| File | Description |
|------|-------------|
| `app.py` | Main Streamlit chatbot application (complete) |
| `train_evaluate.py` | Standalone model training & evaluation script |
| `dataset.json` | Structured knowledge base (6 colleges, JSON format) |
| `requirements.txt` | Python dependencies |
| `Project_Report_HP_Chatbot.docx` | Full 8-chapter project report |

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Chatbot
```bash
streamlit run app.py
```
Open http://localhost:8501 in your browser.

### 3. Run Model Evaluation (optional)
```bash
python train_evaluate.py
```

---

## 🏫 Supported Colleges

1. **NIT Hamirpur** — National Institute of Technology
2. **IIT Mandi** — Indian Institute of Technology
3. **HPU Shimla** — Himachal Pradesh University
4. **Jaypee University Waknaghat** — Private Deemed University
5. **CSKHPKV Palampur** — Agriculture University
6. **JNGEC Mandi** — Government Engineering College

---

## 💬 Supported Intents

| Intent | Example Query |
|--------|---------------|
| greetings | "Hello", "Hi there", "Namaste" |
| fees | "What is the fee structure?", "How much does it cost?" |
| courses | "What courses are offered?", "Which branches are available?" |
| hostel | "Is hostel available?", "Tell me about accommodation" |
| placements | "What is the average package?", "Which companies recruit?" |
| contact | "What is the phone number?", "Email address?" |
| exit | "Bye", "Thanks", "Goodbye" |

---

## 🤖 ML Models

| Model | Accuracy | Notes |
|-------|----------|-------|
| Logistic Regression | ~95–97% | **Default / Recommended** |
| Multinomial Naive Bayes | ~92–94% | Faster, good for small data |

---

## ✨ Features

- ✅ Multi-college selection (dropdown)
- ✅ Two ML models with live switching
- ✅ Confidence score display
- ✅ Fallback for low-confidence queries
- ✅ College comparison table + charts
- ✅ Analytics dashboard (intent frequency)
- ✅ Chat history with session state
- ✅ Quick-intent buttons
- ✅ Clear chat functionality

---

## 🏗️ System Architecture

```
User Input
    ↓
Input Validation
    ↓
NLP Preprocessing (lowercase → punctuation removal → tokenize → stopwords)
    ↓
CountVectorizer (Bag of Words, bigrams)
    ↓
ML Model (LR or NB)
    ↓
Confidence Check (threshold = 0.30)
    ↓
Response Retrieval from Knowledge Base
    ↓
Chat Display
```

---

## 📊 Project Info

- **Language:** Python 3.10+
- **Framework:** Streamlit
- **NLP:** NLTK
- **ML:** Scikit-learn
- **Dataset:** ~420 patterns, 7 intents, 6 colleges
- **Report:** 8 chapters, ~8,000 words

---

*Final Year B.Tech CSE Project | Department of Computer Science | HP College*
