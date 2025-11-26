import streamlit as st
import PyPDF2
import docx
import tempfile
from io import BytesIO
from utils.analysis import (
    generate_match_feedback,
    extract_keywords_from_jd,
    highlight_resume_keywords,
    check_ats_readability,
    get_semantic_sections,
    llm_extract_keywords,
    llm_highlight_resume_keywords,
    llm_ats_check,
    llm_section_classifier
)
# from utils.pdf_generator import PDFReport
from utils.pdf_generator import generate_pdf

# ============================================================
# Page Configuration
# ============================================================
st.set_page_config(
    page_title="ATS Resume Analyzer Pro",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# Custom CSS
# ============================================================
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .rule-based-card {
        background-color: #f7f7f7;
        padding: 15px;
        border-radius: 8px;
        color: #2e7d32;
        border-left: 4px solid #4CAF50;
        margin: 10px 0;
    }
    .llm-card {
        background-color: #f0f9ff;
        padding: 15px;
        border-radius: 8px;
        color: #0d47a1;
        border-left: 4px solid #2196F3;
        margin: 10px 0;
    }
    .comparison-header {
        font-size: 1.3rem;
        font-weight: 600;
        margin-bottom: 10px;
    }
    .method-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 10px;
    }
    .badge-rule {
        background-color: #4CAF50;
        color: white;
    }
    .badge-llm {
        background-color: #2196F3;
        color: white;
    }
    .section-content {
        background-color: #fafafa;
        color: #333;
        padding: 12px;
        border-radius: 6px;
        border: 1px solid #e0e0e0;
        margin: 8px 0;
        font-family: monospace;
        font-size: 0.9rem;
        max-height: 300px;
        overflow-y: auto;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# Helper Functions
# ============================================================

def extract_text_from_pdf(file):
    """Extract text from PDF file."""
    try:
        pdf_reader = PyPDF2.PdfReader(file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        return text.strip()
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        return None

def extract_text_from_docx(file):
    """Extract text from DOCX file."""
    try:
        doc = docx.Document(file)
        text = "\n".join([para.text for para in doc.paragraphs])
        return text.strip()
    except Exception as e:
        st.error(f"Error reading DOCX: {e}")
        return None

def extract_text_from_txt(file):
    """Extract text from TXT file."""
    try:
        return file.read().decode("utf-8").strip()
    except Exception as e:
        st.error(f"Error reading TXT: {e}")
        return None

# ============================================================
# Main App
# ============================================================

def main():
    # Header
    st.markdown('<h1 class="main-header">📄 ATS Resume Analyzer Pro</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Compare Rule-Based vs LLM-Enhanced Analysis</p>', unsafe_allow_html=True)
    
    # Sidebar Configuration
    with st.sidebar:
        st.image("https://img.icons8.com/clouds/200/resume.png", width=150)
        st.title("⚙️ Configuration")
        
        analysis_mode = st.radio(
            "Analysis Mode:",
            ["🔄 Compare Both", "🧠 Rule-Based Only", "🤖 LLM Only"],
            help="Choose whether to compare both methods or use one"
        )
        
        st.markdown("---")
        st.subheader("📊 Features")
        enable_keyword_extraction = st.checkbox("Keyword Extraction", value=True)
        enable_resume_highlighting = st.checkbox("Resume Highlighting", value=True)
        enable_ats_check = st.checkbox("ATS Readability Check", value=True)
        enable_section_extraction = st.checkbox("Section Extraction", value=True)
        enable_match_feedback = st.checkbox("Match Feedback", value=True)
        
        st.markdown("---")
        show_debug = st.checkbox("🐛 Show Debug Info", value=False)
        
        st.markdown("---")
        st.info("💡 **Tip:** Upload both resume and job description for complete analysis")
    
    # File Upload Section
    st.markdown("### 📤 Upload Documents")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 📝 Resume")
        resume_file = st.file_uploader(
            "Upload Resume (PDF, DOCX, TXT)",
            type=["pdf", "docx", "txt"],
            key="resume"
        )
    
    with col2:
        st.markdown("#### 💼 Job Description")
        jd_file = st.file_uploader(
            "Upload Job Description (PDF, DOCX, TXT)",
            type=["pdf", "docx", "txt"],
            key="jd"
        )
    
    # Alternative text input
    with st.expander("📝 Or paste text directly"):
        col1, col2 = st.columns(2)
        with col1:
            resume_text_input = st.text_area("Paste Resume Text", height=200, key="resume_text")
        with col2:
            jd_text_input = st.text_area("Paste Job Description Text", height=200, key="jd_text")
    
    # Extract text from files
    resume_text = None
    jd_text = None
    
    if resume_file:
        if resume_file.type == "application/pdf":
            resume_text = extract_text_from_pdf(resume_file)
        elif resume_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            resume_text = extract_text_from_docx(resume_file)
        elif resume_file.type == "text/plain":
            resume_text = extract_text_from_txt(resume_file)
    elif resume_text_input.strip():
        resume_text = resume_text_input.strip()
    
    if jd_file:
        if jd_file.type == "application/pdf":
            jd_text = extract_text_from_pdf(jd_file)
        elif jd_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            jd_text = extract_text_from_docx(jd_file)
        elif jd_file.type == "text/plain":
            jd_text = extract_text_from_txt(jd_file)
    elif jd_text_input.strip():
        jd_text = jd_text_input.strip()
    
    # Validate inputs
    if not resume_text and not jd_text:
        st.info("👆 Please upload or paste at least one document to begin analysis")
        return
    
    st.success("✅ Documents loaded successfully!")
    
    if show_debug:
        with st.expander("🐛 Debug Information"):
            st.write(f"Resume length: {len(resume_text) if resume_text else 0} chars")
            st.write(f"JD length: {len(jd_text) if jd_text else 0} chars")
            st.write(f"Analysis mode: {analysis_mode}")
    
    # ============================================================
    # 1. KEYWORD EXTRACTION
    # ============================================================
    if jd_text and enable_keyword_extraction:
        st.markdown("---")
        st.markdown("## 📌 Keyword Extraction from Job Description")
        
        rb_keywords = []
        llm_keywords = []
        
        with st.spinner("Extracting keywords..."):
            if analysis_mode in ["🔄 Compare Both", "🧠 Rule-Based Only"]:
                rb_keywords = extract_keywords_from_jd(jd_text, max_keywords=15)
                if show_debug:
                    st.write(f"Rule-based found: {len(rb_keywords)} keywords")
            
            if analysis_mode in ["🔄 Compare Both", "🤖 LLM Only"]:
                llm_keywords = llm_extract_keywords(jd_text, max_keywords=20)
                if show_debug:
                    st.write(f"LLM found: {len(llm_keywords)} keywords")
        
        if analysis_mode == "🔄 Compare Both":
            if not rb_keywords and not llm_keywords:
                st.warning("⚠️ No keywords extracted by either method")
            else:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown('<div class="comparison-header">🧠 Rule-Based Extraction</div>', unsafe_allow_html=True)
                    st.markdown('<span class="method-badge badge-rule">Frequency + Patterns</span>', unsafe_allow_html=True)
                    if rb_keywords:
                        st.markdown(f"""
                        <div class='rule-based-card'>
                            <strong>Keywords ({len(rb_keywords)}):</strong><br>
                            {', '.join([f'<span style="background:#e8f5e9; color:#333;padding:3px 8px;border-radius:4px;margin:2px;display:inline-block">{kw}</span>' for kw in rb_keywords])}
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.warning("No keywords extracted")
                
                with col2:
                    st.markdown('<div class="comparison-header">🤖 LLM-Enhanced Extraction</div>', unsafe_allow_html=True)
                    st.markdown('<span class="method-badge badge-llm">AI-Powered</span>', unsafe_allow_html=True)
                    if llm_keywords:
                        st.markdown(f"""
                        <div class='llm-card'>
                            <strong>Keywords ({len(llm_keywords)}):</strong><br>
                            {', '.join([f'<span style="background:#e3f2fd; color:#333;padding:3px 8px;border-radius:4px;margin:2px;display:inline-block">{kw}</span>' for kw in llm_keywords])}
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.warning("No keywords extracted (LLM may have failed)")
                
                # Comparison metrics
                if rb_keywords and llm_keywords:
                    st.markdown("#### 📊 Comparison Insights")
                    col1, col2, col3 = st.columns(3)
                    
                    rb_set = set([k.lower() for k in rb_keywords])
                    llm_set = set([k.lower() for k in llm_keywords])
                    overlap = rb_set.intersection(llm_set)
                    
                    with col1:
                        st.metric("Common Keywords", len(overlap))
                    with col2:
                        st.metric("Rule-Based Only", len(rb_set - llm_set))
                    with col3:
                        st.metric("LLM Only", len(llm_set - rb_set))
            
        elif analysis_mode == "🧠 Rule-Based Only":
            if rb_keywords:
                st.markdown(f"""
                <div class='rule-based-card'>
                    <span class="method-badge badge-rule">Frequency + Patterns</span><br>
                    <strong>Extracted Keywords ({len(rb_keywords)}):</strong><br>
                    {', '.join([f'<span style="background:#e8f5e9; color:#333;padding:3px 8px;border-radius:4px;margin:2px;display:inline-block">{kw}</span>' for kw in rb_keywords])}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.warning("No keywords extracted")
        
        else:  # LLM Only
            if llm_keywords:
                st.markdown(f"""
                <div class='llm-card'>
                    <span class="method-badge badge-llm">AI-Powered</span><br>
                    <strong>Extracted Keywords ({len(llm_keywords)}):</strong><br>
                    {', '.join([f'<span style="background:#e3f2fd; color:#333;padding:3px 8px;border-radius:4px;margin:2px;display:inline-block">{kw}</span>' for kw in llm_keywords])}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.error("❌ LLM keyword extraction failed. Please check your API configuration.")
    
    # ============================================================
    # 2. RESUME HIGHLIGHTING
    # ============================================================
    if resume_text and jd_text and enable_resume_highlighting:
        st.markdown("---")
        st.markdown("## 🎯 Resume Keyword Highlighting")
        
        # Ensure we have keywords from previous step
        if not rb_keywords and not llm_keywords:
            st.warning("⚠️ No keywords available for highlighting. Run keyword extraction first.")
        else:
            with st.spinner("Highlighting resume keywords..."):
                rb_highlighted = None
                rb_missing = []
                llm_highlighted = None
                
                if analysis_mode in ["🔄 Compare Both", "🧠 Rule-Based Only"] and rb_keywords:
                    rb_highlighted, rb_missing = highlight_resume_keywords(resume_text, rb_keywords)
                
                if analysis_mode in ["🔄 Compare Both", "🤖 LLM Only"] and llm_keywords:
                    llm_highlighted = llm_highlight_resume_keywords(resume_text, llm_keywords)
            
            if analysis_mode == "🔄 Compare Both":
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown('<div class="comparison-header">🧠 Rule-Based Highlighting</div>', unsafe_allow_html=True)
                    if rb_highlighted:
                        with st.expander("View Highlighted Resume", expanded=False):
                            st.markdown(f'<div style="background:white; color:#333;padding:15px;border-radius:8px;max-height:400px;overflow-y:auto">{rb_highlighted}</div>', unsafe_allow_html=True)
                        st.markdown(f"**✅ Found:** {len(rb_keywords) - len(rb_missing)} keywords")
                        st.markdown(f"**❌ Missing:** {len(rb_missing)} keywords")
                        if rb_missing:
                            st.warning(f"Missing: {', '.join(rb_missing[:5])}{'...' if len(rb_missing) > 5 else ''}")
                    else:
                        st.warning("No highlighting available")
                
                with col2:
                    st.markdown('<div class="comparison-header">🤖 LLM-Enhanced Highlighting</div>', unsafe_allow_html=True)
                    if llm_highlighted:
                        with st.expander("View Highlighted Resume", expanded=False):
                            st.markdown(llm_highlighted)
                    else:
                        st.warning("LLM highlighting failed")
            
            elif analysis_mode == "🧠 Rule-Based Only":
                if rb_highlighted:
                    with st.expander("📄 View Highlighted Resume", expanded=True):
                        st.markdown(f'<div style="background:white;padding:15px;border-radius:8px">{rb_highlighted}</div>', unsafe_allow_html=True)
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Keywords Found", len(rb_keywords) - len(rb_missing))
                    with col2:
                        st.metric("Keywords Missing", len(rb_missing))
                    if rb_missing:
                        st.warning(f"**Missing Keywords:** {', '.join(rb_missing)}")
            
            else:  # LLM Only
                if llm_highlighted:
                    with st.expander("📄 View Highlighted Resume", expanded=True):
                        st.markdown(llm_highlighted)
                else:
                    st.error("LLM highlighting failed")
    
    # ============================================================
    # 3. ATS READABILITY CHECK
    # ============================================================
    if resume_text and enable_ats_check:
        st.markdown("---")
        st.markdown("## 🔍 ATS Readability Check")
        
        with st.spinner("Analyzing ATS compatibility..."):
            rb_ats = None
            llm_ats = None
            
            if analysis_mode in ["🔄 Compare Both", "🧠 Rule-Based Only"]:
                rb_ats = check_ats_readability(resume_text)
            
            if analysis_mode in ["🔄 Compare Both", "🤖 LLM Only"]:
                llm_ats = llm_ats_check(resume_text)
        
        if analysis_mode == "🔄 Compare Both":
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown('<div class="comparison-header">🧠 Rule-Based Check</div>', unsafe_allow_html=True)
                st.markdown('<span class="method-badge badge-rule">Heuristic Rules</span>', unsafe_allow_html=True)
                
                if rb_ats and rb_ats['passes']:
                    st.success("**✅ Passes:**")
                    for p in rb_ats['passes']:
                        st.write(p)
                
                if rb_ats and rb_ats['issues']:
                    st.error("**❌ Issues:**")
                    for i in rb_ats['issues']:
                        st.write(i)
            
            with col2:
                st.markdown('<div class="comparison-header">🤖 LLM Analysis</div>', unsafe_allow_html=True)
                st.markdown('<span class="method-badge badge-llm">AI-Powered</span>', unsafe_allow_html=True)
                if llm_ats:
                    st.markdown(llm_ats)
                else:
                    st.error("LLM analysis failed")
        
        elif analysis_mode == "🧠 Rule-Based Only":
            if rb_ats:
                if rb_ats['passes']:
                    st.success("**✅ Passes:**")
                    for p in rb_ats['passes']:
                        st.write(p)
                
                if rb_ats['issues']:
                    st.error("**❌ Issues:**")
                    for i in rb_ats['issues']:
                        st.write(i)
        
        else:  # LLM Only
            if llm_ats:
                st.markdown(llm_ats)
            else:
                st.error("LLM analysis failed")
    
    # ============================================================
    # 4. SECTION EXTRACTION
    # ============================================================
    if resume_text and enable_section_extraction:
        st.markdown("---")
        st.markdown("## 📋 Resume Section Extraction")
        
        with st.spinner("Extracting sections..."):
            rb_sections = None
            llm_sections = None
            
            if analysis_mode in ["🔄 Compare Both", "🧠 Rule-Based Only"]:
                rb_sections = get_semantic_sections(resume_text)
                if show_debug:
                    st.write(f"Rule-based found {len(rb_sections)} sections")
            
            if analysis_mode in ["🔄 Compare Both", "🤖 LLM Only"]:
                llm_sections = llm_section_classifier(resume_text)
                if show_debug:
                    st.write(f"LLM found {len(llm_sections)} sections")
        
        if analysis_mode == "🔄 Compare Both":
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown('<div class="comparison-header">🧠 Rule-Based Sections</div>', unsafe_allow_html=True)
                st.markdown('<span class="method-badge badge-rule">Pattern Matching</span>', unsafe_allow_html=True)
                if rb_sections:
                    for section, content in rb_sections.items():
                        with st.expander(f"📑 {section}", expanded=False):
                            st.markdown(f'<div class="section-content">{content[:500]}{"..." if len(content) > 500 else ""}</div>', unsafe_allow_html=True)
                else:
                    st.warning("No sections detected")
            
            with col2:
                st.markdown('<div class="comparison-header">🤖 LLM Sections</div>', unsafe_allow_html=True)
                st.markdown('<span class="method-badge badge-llm">AI Classification</span>', unsafe_allow_html=True)
                if llm_sections:
                    for section, content in llm_sections.items():
                        if content and content.strip():
                            with st.expander(f"📑 {section}", expanded=False):
                                st.markdown(f'<div class="section-content">{content[:500]}{"..." if len(content) > 500 else ""}</div>', unsafe_allow_html=True)
                else:
                    st.warning("⚠️ LLM section extraction failed. This might be due to API issues.")
                    st.info("💡 Try using Rule-Based mode or check your API configuration.")
        
        elif analysis_mode == "🧠 Rule-Based Only":
            if rb_sections:
                for section, content in rb_sections.items():
                    with st.expander(f"📑 {section}", expanded=False):
                        st.markdown(f'<div class="section-content">{content}</div>', unsafe_allow_html=True)
            else:
                st.warning("No sections detected")
        
        else:  # LLM Only
            if llm_sections:
                for section, content in llm_sections.items():
                    if content and content.strip():
                        with st.expander(f"📑 {section}", expanded=False):
                            st.markdown(f'<div class="section-content">{content}</div>', unsafe_allow_html=True)
            else:
                st.error("❌ LLM section extraction failed. Please check your API configuration.")
    
    # ============================================================
    # 5. MATCH FEEDBACK (Always LLM, but cache via session_state)
    # ============================================================

    if resume_text and jd_text and enable_match_feedback:
        st.markdown("---")
        st.markdown("## 📊 Resume-JD Match Analysis")
        st.info("🤖 This feature uses LLM for comprehensive analysis")

        # Check if files changed
        files_changed = False
        if "last_resume_name" not in st.session_state:
            st.session_state.last_resume_name = resume_file.name
            files_changed = True
        elif st.session_state.last_resume_name != resume_file.name:
            st.session_state.last_resume_name = resume_file.name
            files_changed = True
        
        if "last_jd_name" not in st.session_state:
            st.session_state.last_jd_name = jd_file.name
            files_changed = True
        elif st.session_state.last_jd_name != jd_file.name:
            st.session_state.last_jd_name = jd_file.name
            files_changed = True

        # Clear cache if files changed
        if files_changed:
            if "feedback" in st.session_state:
                del st.session_state.feedback
            if "pdf_bytes" in st.session_state:
                del st.session_state.pdf_bytes

        # Generate feedback once
        if "feedback" not in st.session_state:

            with st.spinner("Generating match feedback..."):
                feedback = generate_match_feedback(resume_text, jd_text)
                st.session_state.feedback = feedback
                st.session_state.feedback_generated = True 

        feedback = st.session_state.feedback
        # Only show spinner message on first generation
        if st.session_state.get("feedback_generated"):
            st.success("✅ Analysis complete!")

        if feedback and not feedback.startswith("Error"):
            st.markdown(f"""
            <div style='background:linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                        padding:20px;border-radius:10px;color:white;box-shadow:0 4px 6px rgba(0,0,0,0.2)'>
            {feedback}
            </div>
            """, unsafe_allow_html=True)

            # -- PDF Export Section --
            st.markdown("### 📥 Download Report")

            if resume_file.name and jd_file.name:
                # Generate PDF bytes once and cache
                if "pdf_bytes" not in st.session_state:
                    pdf_path = generate_pdf(resume_file.name, jd_file.name, feedback)
                    with open(pdf_path, "rb") as f:
                        st.session_state.pdf_bytes = f.read()
                
                st.download_button(
                    label="📄 Download Match Report as PDF",
                    data=st.session_state.pdf_bytes,
                    file_name="match_report.pdf",
                    mime="application/pdf",
                    key="download_pdf_button"
                )
        else:
            st.error(f"Failed to generate match feedback: {feedback}")
if __name__ == "__main__":
    main()