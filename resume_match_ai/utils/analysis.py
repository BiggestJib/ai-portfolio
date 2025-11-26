import os
import re
import json
from collections import Counter
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

# Define model and client
model = "openai/gpt-oss-20b"
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL")
)

# ============================================================
# 🔹 1. Resume vs Job Description Match Feedback
# ============================================================

def generate_match_feedback(resume_text, jd_text):
    """
    Sends resume and JD to LLM and gets back match analysis.
    """
    prompt = f"""
You are an expert technical recruiter and career advisor.

Compare the candidate's resume with the given job description and produce a detailed evaluation.

Your output must follow this structure clearly:

**Match Score:** (Give a number between 0–100%)

**Strengths / Match Points:**
- List key areas where the resume aligns well with the job description (skills, tools, experience, achievements).

**Weaknesses / Gaps:**
- List missing or weak areas that reduce alignment (skills, responsibilities, or qualifications not found).

**Improvement Suggestions:**
- Provide actionable steps to improve the resume for this specific job (e.g., add metrics, tailor language, highlight relevant tools).

Resume:
\"\"\"
{resume_text}
\"\"\"

Job Description:
\"\"\"
{jd_text}
\"\"\"
"""

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant for resume matching."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.4
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error generating feedback: {str(e)}"


# ============================================================
# 🔹 2. Extract Keywords from Job Description (Rule-based)
# ============================================================

def extract_keywords_from_jd(jd_text, max_keywords=15):
    """
    Enhanced rule-based extraction optimized for job descriptions.
    """
    # Expanded stopwords with job-specific terms
    stopwords = {
        "the", "and", "for", "with", "to", "of", "in", "on", "at", "by", "a", "an",
        "is", "are", "as", "be", "this", "that", "from", "using", "use", "job",
        "role", "responsibilities", "requirements", "must", "ability", "candidate",
        "skills", "position", "strong", "excellent", "knowledge", "experience",
        "team", "working", "good", "communication", "responsible", "will", "have",
        "work", "our", "you", "your", "we", "us", "their", "can", "should", "would",
        "including", "such", "other", "all", "also", "may", "through", "well"
    }
    
    # Preserve special tech characters
    clean_text = re.sub(r"[^\w\s\+#.\-]", " ", jd_text.lower())
    clean_text = re.sub(r"\s+", " ", clean_text).strip()
    
    # Extract single tokens
    words = re.findall(r"[\w\+#.\-]+", clean_text)
    filtered = [w for w in words if w not in stopwords and len(w) > 2]
    
    counts = Counter(filtered)
    
    # Multi-word technical phrases (expanded patterns)
    phrase_patterns = [
        r"\b([a-zA-Z]+\s+(?:learning|analysis|management|engineering|design|development|research|testing|automation|science|intelligence|processing|computing|analytics))\b",
        r"\b((?:machine|deep|data|business|software|cloud|web|mobile|full|front|back)\s+[a-zA-Z]+)\b",
        r"\b([a-zA-Z]+\s+(?:skills?|experience|framework|platform|tools?))\b",
        r"\b((?:project|product|team|technical|system|database|network|security)\s+(?:management|engineer|developer|analyst|administrator|architect))\b",
    ]
    
    for pattern in phrase_patterns:
        phrases = re.findall(pattern, clean_text)
        for p in phrases:
            clean_phrase = p.strip()
            if clean_phrase and clean_phrase not in stopwords:
                counts[clean_phrase] += 3  # Higher weight for phrases
    
    # Extract bigrams (2-word combinations)
    words_list = clean_text.split()
    bigrams = [f"{words_list[i]} {words_list[i+1]}" 
               for i in range(len(words_list)-1)
               if words_list[i] not in stopwords and words_list[i+1] not in stopwords]
    
    for bg in bigrams:
        if len(bg) > 6:  # filter very short bigrams
            counts[bg] += 1
    
    # Sort and deduplicate
    top_keywords = [kw for kw, _ in counts.most_common(max_keywords * 2)]
    
    # Title case and remove duplicates/substrings
    clean_keywords = []
    seen = set()
    for kw in top_keywords:
        kw_clean = kw.strip().title()
        if kw_clean.lower() not in seen:
            clean_keywords.append(kw_clean)
            seen.add(kw_clean.lower())
        if len(clean_keywords) >= max_keywords:
            break
    
    return clean_keywords


# ============================================================
# 🔹 3. Highlight Resume Keywords (Rule-based)
# ============================================================

def highlight_resume_keywords(resume_text, jd_keywords):
    """
    Highlights JD keywords found in resume text.
    Returns: (highlighted_html_resume, missing_keywords)
    """
    resume_lower = resume_text.lower()
    found_keywords = set()
    missing_keywords = []

    resume_clean = re.sub(r"[^\w\s]", "", resume_lower)

    for kw in jd_keywords:
        kw_clean = kw.lower().strip()
        if re.search(rf"\b{re.escape(kw_clean)}\b", resume_clean):
            found_keywords.add(kw)
        else:
            missing_keywords.append(kw)

    highlighted_text = resume_text
    for kw in sorted(found_keywords, key=lambda x: -len(x)):
        regex = re.compile(rf"(?i)\b({re.escape(kw)})\b")
        highlighted_text = regex.sub(
            r"<mark style='background-color: #ffd54f; padding: 2px;'>\1</mark>",
            highlighted_text
        )

    return highlighted_text, missing_keywords


# ============================================================
# 🔹 4. Basic ATS Readability Check (Rule-based)
# ============================================================

def check_ats_readability(resume_text):
    """
    Checks basic ATS-friendliness rules on plain resume text.
    """
    issues = []
    passes = []
    lower_text = resume_text.lower()

    # Section checks
    if "experience" in lower_text or "work history" in lower_text:
        passes.append("✔️ Contains 'Experience' section")
    else:
        issues.append("❌ Missing 'Experience' section")

    if "education" in lower_text or "qualification" in lower_text:
        passes.append("✔️ Contains 'Education' section")
    else:
        issues.append("❌ Missing 'Education' section")

    if "skills" in lower_text or "technical skills" in lower_text:
        passes.append("✔️ Contains 'Skills' section")
    else:
        issues.append("❌ Missing 'Skills' section")

    # Formatting checks
    if any(char in resume_text for char in ['|', '====', '____', '########']):
        issues.append("❌ May contain visual artifacts (tables, lines, ASCII designs)")
    else:
        passes.append("✔️ No obvious visual artifacts detected")

    # Length check
    word_count = len(resume_text.split())
    if word_count < 150:
        issues.append("❌ Resume is very short (under 150 words)")
    elif word_count > 1500:
        issues.append("❌ Resume is very long (over 1500 words)")
    else:
        passes.append(f"✔️ Reasonable length ({word_count} words)")

    # Contact info check
    if re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', resume_text):
        passes.append("✔️ Contains email address")
    else:
        issues.append("❌ No email address found")

    if re.search(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', resume_text):
        passes.append("✔️ Contains phone number")
    else:
        issues.append("❌ No phone number found")

    return {"passes": passes, "issues": issues}


# ============================================================
# 🔹 5. Semantic Section Extraction (Rule-based)
# ============================================================

def get_semantic_sections(resume_text):
    """
    Detects common sections in the resume text using heuristics.
    """
    known_sections = {
        "Summary": ["summary", "objective", "profile", "about me", "professional summary"],
        "Experience": ["experience", "work history", "employment", "work experience", "professional experience"],
        "Education": ["education", "academics", "qualifications", "academic background"],
        "Skills": ["skills", "technical skills", "technologies", "core competencies", "technical competencies"],
        "Projects": ["projects", "personal projects", "portfolio", "key projects"],
        "Certifications": ["certifications", "licenses", "credentials", "certificates"],
        "Achievements": ["achievements", "awards", "honors", "accomplishments"],
    }

    sections = {}
    current_section = None
    buffer = []

    lines = resume_text.splitlines()
    
    for i, line in enumerate(lines):
        stripped = line.strip()
        stripped_lower = stripped.lower()
        
        # Check if this line is a section header
        matched_section = None
        for section_name, aliases in known_sections.items():
            if any(alias == stripped_lower or (alias in stripped_lower and len(stripped) < 50) for alias in aliases):
                matched_section = section_name
                break
        
        if matched_section:
            # Save previous section
            if current_section and buffer:
                sections[current_section] = "\n".join(buffer).strip()
            
            # Start new section
            current_section = matched_section
            buffer = []
        else:
            # Add to current section
            if current_section and stripped:
                buffer.append(line)

    # Save last section
    if current_section and buffer:
        sections[current_section] = "\n".join(buffer).strip()

    return sections


# ============================================================
# 🔹 6. LLM-Based Tools (Enhanced with Better Error Handling)
# ============================================================

def llm_extract_keywords(jd_text: str, max_keywords: int = 20) -> list:
    """
    Extract keywords from job description using LLM.
    Returns a list of keywords or empty list on error.
    """
    prompt = f"""
You are a professional job description analyzer.

Extract {max_keywords} of the most relevant **skills and keywords** from the job description below.
Focus on: technical skills, tools, frameworks, soft skills, and role-specific requirements.

Return ONLY a valid JSON array of strings, nothing else. No explanations, no markdown.

Example format:
["Python", "Machine Learning", "Communication", "Project Management"]

Job Description:
{jd_text}
"""

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        
        text = response.choices[0].message.content.strip()
        
        # Try to extract JSON array from response
        # Handle cases where LLM wraps response in markdown code blocks
        if "```" in text:
            text = re.search(r'```(?:json)?\s*(\[.*?\])\s*```', text, re.DOTALL)
            if text:
                text = text.group(1)
        
        # Try JSON first (safer than eval)
        try:
            extracted = json.loads(text)
            if isinstance(extracted, list):
                return [str(item) for item in extracted[:max_keywords]]
        except json.JSONDecodeError:
            # Fallback to eval (with caution)
            extracted = eval(text)
            if isinstance(extracted, list):
                return [str(item) for item in extracted[:max_keywords]]
        
        return []
    except Exception as e:
        print(f"Error in llm_extract_keywords: {e}")
        return []


def llm_highlight_resume_keywords(resume_text: str, keywords: list) -> str:
    """
    Highlight keywords in resume using LLM.
    Returns markdown-formatted text with highlighted keywords.
    """
    if not keywords:
        return resume_text
    
    prompt = f"""
You are an AI resume reviewer.

Find and highlight the following keywords in the resume text below.
Use **double asterisks** around each matching keyword to make it bold in Markdown.
Do NOT alter, paraphrase, or change the original resume text in any way.
Only add ** markers around the keywords when they appear.

Keywords to highlight:
{', '.join(keywords)}

Resume:
{resume_text}

Return the resume with keywords highlighted using **keyword** format.
"""

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Error in llm_highlight_resume_keywords: {e}")
        return resume_text


def llm_ats_check(resume_text: str) -> str:
    """
    Perform comprehensive ATS check using LLM.
    Returns detailed analysis report.
    """
    prompt = f"""
You are an experienced ATS (Applicant Tracking System) and HR expert.

Review the following resume and provide a structured analysis of its ATS compatibility.

Your response must include:

**1. Formatting & Structure Issues:**
- Identify any use of tables, graphics, columns, or irregular formatting that ATS systems struggle with.

**2. Section Completeness:**
- Check for: Contact Info, Summary/Objective, Skills, Experience, Education
- Mention missing or weak sections.

**3. Content Quality:**
- Language clarity (active vs passive voice)
- Use of action verbs and metrics/achievements
- Keyword optimization
- Consistency in dates and formatting

**4. Overall ATS Readability Score:** X/100

**5. Top 3 Improvement Suggestions:**
- Provide specific, actionable recommendations.

Resume:
{resume_text}
"""

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error performing ATS check: {str(e)}"


def llm_section_classifier(resume_text: str) -> dict:
    """
    Extract and classify resume sections using LLM.
    Returns dictionary with section names as keys and content as values.
    """
    prompt = f"""
You are an expert resume analyzer.

Analyze the following resume and extract content into these standard sections:
- Summary
- Skills
- Experience
- Education
- Certifications
- Projects
- Other

For each section, extract ONLY the relevant content (not the section headers).
Return the result as a valid JSON object with section names as keys.

If a section doesn't exist or is empty, use an empty string "" for that key.

Example format:
{{
    "Summary": "Experienced software engineer with 5 years...",
    "Skills": "Python, Java, AWS, Docker...",
    "Experience": "Software Engineer at ABC Corp (2020-2023)...",
    "Education": "B.S. Computer Science, XYZ University...",
    "Certifications": "AWS Certified Solutions Architect...",
    "Projects": "Built a machine learning model...",
    "Other": ""
}}

Resume:
{resume_text}

Return ONLY the JSON object, no explanations or markdown.
"""

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        
        text = response.choices[0].message.content.strip()
        
        # Remove markdown code blocks if present
        if "```" in text:
            match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
            if match:
                text = match.group(1)
        
        # Try JSON first
        try:
            sections = json.loads(text)
            if isinstance(sections, dict):
                # Filter out empty sections
                return {k: v for k, v in sections.items() if v and v.strip()}
        except json.JSONDecodeError:
            # Fallback to eval
            sections = eval(text)
            if isinstance(sections, dict):
                return {k: v for k, v in sections.items() if v and v.strip()}
        
        return {}
    except Exception as e:
        print(f"Error in llm_section_classifier: {e}")
        return {}


# ============================================================
# 🔹 7. Utility Functions
# ============================================================

def safe_llm_call(func, *args, **kwargs):
    """
    Wrapper for safe LLM calls with error handling.
    """
    try:
        return func(*args, **kwargs)
    except Exception as e:
        print(f"LLM call failed: {e}")
        return None