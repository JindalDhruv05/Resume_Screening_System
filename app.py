import streamlit as st
import pandas as pd
import time
from src.parser import extract_text
from src.model import ResumeMatcher

# Configure Page
st.set_page_config(
    page_title="Deep Learning Resume Screening",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Look
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background-color: #0d1117;
        color: #c9d1d9;
    }
    
    /* Header Gradient */
    .title-text {
        background: linear-gradient(90deg, #58a6ff, #bd56eb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem !important;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    
    /* Metric Card styling */
    div[data-testid="metric-container"] {
        background-color: #161b22;
        border: 1px solid #30363d;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        transition: transform 0.2s ease-in-out;
    }
    div[data-testid="metric-container"]:hover {
        transform: translateY(-5px);
    }
    
    /* Resume Card Hover */
    .resume-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 15px;
        transition: all 0.3s ease;
    }
    .resume-card:hover {
        border-color: #58a6ff;
        box-shadow: 0 4px 20px rgba(88, 166, 255, 0.15);
    }
    
    /* Progress bar */
    .stProgress .st-bo {
        background-color: #21262d;
    }
    .stProgress .st-bp {
        background: linear-gradient(90deg, #58a6ff, #bd56eb);
    }
    
    hr {
        border-color: #30363d;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    # Cache the model to prevent reloading on every UI interaction
    return ResumeMatcher()

# Render Header
st.markdown('<h1 class="title-text">AI Resume Screening System</h1>', unsafe_allow_html=True)
st.markdown("**Automated Candidate Filtering Using Deep Learning (BERT Siamese Networks)**")

# Initialize Model
with st.spinner("Loading AI Model (BERT)..."):
    matcher = load_model()

# Sidebar for controls
with st.sidebar:
    st.header("Upload Data")
    job_description = st.text_area(
        "Job Description", 
        height=250, 
        placeholder="Paste the job description here..."
    )
    uploaded_files = st.file_uploader(
        "Upload Resumes (PDF/DOCX)", 
        type=['pdf', 'docx'], 
        accept_multiple_files=True
    )
    
    analyze_btn = st.button("Run AI Screening 🚀", use_container_width=True, type='primary')

# Main Body
if analyze_btn:
    if not job_description:
        st.warning("⚠️ Please provide a Job Description.")
    elif not uploaded_files:
        st.warning("⚠️ Please upload at least one Resume.")
    else:
        # Processing Phase
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        parsed_resumes = []
        filenames = []
        
        # 1. Parsing Document
        total_files = len(uploaded_files)
        for i, file in enumerate(uploaded_files):
            status_text.text(f"Parsing document {i+1}/{total_files}: {file.name}")
            text = extract_text(file, file.name)
            parsed_resumes.append(text)
            filenames.append(file.name)
            progress_bar.progress((i + 1) / (total_files + 2))  # Leave space for inference
            
        # 2. AI Inference
        status_text.text("🤖 Generating Semantic Embeddings and Ranking...")
        start_time = time.time()
        ranked_indices, scores = matcher.rank_resumes(job_description, parsed_resumes)
        end_time = time.time()
        
        progress_bar.progress(1.0)
        status_text.success(f"✅ Screening complete in {end_time - start_time:.2f} seconds!")
        time.sleep(1)
        status_text.empty()
        progress_bar.empty()
        
        # 3. Present Results
        st.subheader("Top Ranked Candidates")
        
        cols = st.columns(3)
        cols[0].metric("Total Resumes Evaluated", len(uploaded_files))
        cols[1].metric("Processing Time", f"{end_time - start_time:.2f} s")
        cols[2].metric("Highest Match", f"{scores[0]*100:.1f}%" if len(scores) > 0 else "0%")
        
        st.divider()
        
        for rank, idx in enumerate(ranked_indices):
            filename = filenames[idx]
            score = scores[idx] * 100
            
            # Use color mapping for score badge
            badge_color = "#2ea043" if score > 75 else "#d29922" if score > 50 else "#f85149"
            
            card_html = f"""
            <div class="resume-card">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <h3 style="margin:0; font-size:1.2rem;">#{rank+1} - {filename}</h3>
                    <div style="background-color: {badge_color}20; border: 1px solid {badge_color}; color: {badge_color}; padding: 4px 12px; border-radius: 20px; font-weight: bold;">
                        {score:.1f}% Match
                    </div>
                </div>
                <p style="color: #8b949e; margin-top: 10px; font-size: 0.9rem;">
                    Preview: {parsed_resumes[idx][:150]}...
                </p>
            </div>
            """
            st.markdown(card_html, unsafe_allow_html=True)

else:
    # Blank State
    st.info("👈 Paste a Job Description and Upload Resumes in the sidebar to begin screening.")
    
    st.markdown("### How it works:")
    st.markdown("""
    1. **Text Extraction Pipeline:** Extracts raw text from complex PDF and DOCX formats.
    2. **Deep Learning Embeddings:** Uses a fine-tuned BERT architecture (SentenceTransformer Siamese Network) to generate high-dimensional vectors for both the CV and Job Description.
    3. **Semantic Similarity:** Computes Cosine Similarity to find resumes that capture the *meaning* rather than just exact keywords.
    """)
