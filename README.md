# 🛡️ PhishGuard-AI

AI-powered phishing detection system that identifies malicious URLs and
emails before they can cause harm.

## About the Project
Phishing remains one of the most common cyber attacks, tricking users into
sharing passwords, banking details, and personal data. PhishGuard-AI uses
machine learning to analyze [URL features / email content] and classify
them as **legitimate** or **phishing** in real time.

## Key Features
- Detects phishing [URLs / emails] using a trained ML model
- Extracts features such as URL length, special characters, domain
  patterns, and suspicious keywords
- Gives a clear prediction with a confidence score
- Simple interface for testing any link or message

## Tech Stack
- **Language:** Python
- **ML/Libraries:** scikit-learn, pandas, NumPy
- **Interface:** [Flask / Streamlit / CLI]

## How It Works
1. Input a URL or message
2. Features are extracted from the input
3. The trained model predicts: Safe ✅ or Phishing ⚠️
4. The result is shown with a confidence score

## Getting Started
```bash
git clone https://github.com/prithiv1323/PhishGuard-AI.git
cd PhishGuard-AI
pip install -r requirements.txt
python app.py
```

## Future Improvements
- Browser extension for real-time protection
- Deep learning / LLM-based detection
- Larger and more recent training datasets

## Author
**M. Prithivraj** – [GitHub](https://github.com/prithiv1323)
