from utils.analysis import generate_match_feedback

resume = "Experienced data scientist with skills in Python, pandas, scikit-learn, and TensorFlow."
jd = "Looking for a machine learning engineer with experience in Python, deep learning, and PyTorch."

feedback = generate_match_feedback(resume, jd)
print("\n--- Feedback ---\n")
print(feedback)

from utils.analysis import extract_keywords_from_jd

jd = """
We are looking for a Machine Learning Engineer with experience in Python, deep learning, PyTorch,
Docker, Kubernetes, and cloud deployment (AWS or GCP). You should be comfortable working in Agile teams
and have excellent communication skills.
"""

keywords = extract_keywords_from_jd(jd)
print("🔍 Extracted Keywords:")
for k in keywords:
    print("-", k)