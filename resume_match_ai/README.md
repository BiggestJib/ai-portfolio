# 📄 Resume Match AI: Intelligent ATS Analyzer

> **Advanced Resume Optimization System**
> *Benchmarking Rule-Based NLP vs. LLM-Powered Analysis for Superior Job Matching.*

[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=for-the-badge&logo=openai&logoColor=white)](https://openai.com/)
[![NLP](https://img.shields.io/badge/NLP-Spacy%20%2B%20NLTK-blue?style=for-the-badge)](https://spacy.io/)

## 🎯 Executive Summary

**Resume Match AI** solves the "Black Box" problem of Applicant Tracking Systems (ATS). Most candidates fail not because of skills, but because of parsing errors or missing keywords.

This tool provides a **Comparative Analysis** engine that runs your resume against a Job Description using two distinct methods:
1.  **🧠 Rule-Based Engine:** Simulates older, rigid ATS systems (Regex, Keyword Frequency).
2.  **🤖 LLM Semantic Engine:** Simulates modern AI recruiters (Context, Soft Skills, Implied Experience).

By optimizing for *both*, candidates maximize their chances of getting hired.

## ✨ Key Features

### 1. 📊 Dual-Engine Analysis
*   **Side-by-Side Comparison:** See exactly what a "dumb" parser misses compared to an AI.
*   **Gap Analysis:** Identifies critical missing hard skills and soft skills.

### 2. 🔍 Intelligent Highlighting
*   **Visual Feedback:** Highlights matched keywords directly in your resume text.
*   **Section Parsing:** Automatically segments resumes into Experience, Education, and Projects for granular analysis.

### 3. ✅ ATS Compliance Check
*   **Formatting Audit:** Detects tables, columns, and complex fonts that break parsers.
*   **Readability Score:** Ensures your resume is human-readable as well as machine-readable.

### 4. 📝 Automated Reporting
*   **PDF Export:** Generates a detailed "Match Report" with actionable improvement tips.
*   **Scorecard:** Provides a 0-100% match score based on weighted criteria.

## 🛠️ Tech Stack

*   **Frontend:** Streamlit
*   **NLP Core:** Scikit-learn (Cosine Similarity), NLTK
*   **AI Core:** OpenAI GPT-4 / Groq Llama 3
*   **Document Processing:** PyPDF2, python-docx

## 🚀 Quick Start

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/yourusername/resume_match_ai.git
    cd resume_match_ai
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Set up Environment:**
    Create a `.env` file:
    ```bash
    OPENAI_API_KEY=your_key
    ```

4.  **Run the App:**
    ```bash
    streamlit run app.py
    ```

## 🤝 Contributing

Contributions are welcome! Please submit a Pull Request.

## 📄 License

MIT License.
