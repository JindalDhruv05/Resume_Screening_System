# Deep Learning Resume Screening System

An AI-powered, end-to-end recruitment platform that automates HR resume screening using Semantic Deep Learning. Built as a 3rd Year B.Tech AI Semester Project.

## Overview
Traditional Applicant Tracking Systems (ATS) rely on exact keyword matching (TF-IDF/Regex), causing them to miss highly qualified candidates who use different terminology (e.g., rejecting a "Java Developer" when searching for a "Software Engineer"). 

This project solves that flaw by implementing a **Siamese Neural Network (SentenceTransformers/BERT)**. The model "reads" the resumes, understands the contextual meaning of the candidate's experience, and ranks them against the Job Description using Cosine Similarity. 

## Features
*   **Deep Learning Semantic Match:** Fine-tuned `all-MiniLM-L6-v2` architecture for deep context understanding.
*   **Contrastive Fine-Tuning:** Custom training loop trained on a 2,400+ dataset of professional resumes using `MultipleNegativesRankingLoss`.
*   **Multi-Format Document Parsing:** Natively handles unstructured data by extracting raw text from `.pdf` and `.docx` files.
*   **Interactive UI:** Premium Dark-Mode Streamlit dashboard for real-time inference and demonstration.
*   **Automated Evaluation:** Built-in benchmarking scripts to prove deep learning superiority over traditional Machine Learning baselines (TF-IDF).

## Tech Stack
*   **Backend:** PyTorch, Transformers, SentenceTransformers, Scikit-Learn
*   **Frontend:** Streamlit
*   **Data Processing:** Pandas, PyPDF2, python-docx, Spacy, RegEx

## Installation

1. **Clone the repository and enter the directory:**
   ```bash
   cd DL_Resume_Screening
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   # Windows:
   .\venv\Scripts\activate
   # Mac/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: If you have an NVIDIA GPU, ensure you install the PyTorch CUDA wheels to enable hardware acceleration).*

## Usage Guide

### 1. Run the Web Application
To start the interactive UI where you can upload real resumes and test the ranking:
```bash
streamlit run app.py
```
This will launch a local server at `http://localhost:8501`.

### 2. Fine-Tune the Model (Training)
To retrain the Siamese Network on the Kaggle dataset:
```bash
python -m src.model ./Resume/Resume.csv
```
This will run the contrastive learning loop for 3 epochs. The final optimized weights will be exported to the `fine_tuned_resume_model_v2` directory.

### 3. Run the Evaluation Benchmark
To prove the model's accuracy against baselines:
```bash
python -m src.evaluate
```
This will load a test set, evaluate the TF-IDF Baseline vs Base BERT vs Fine-Tuned BERT, print the comparative confidence metrics, and generate an `evaluation_chart.png` bar chart.

## Project Structure
```text
DL_Resume_Screening/
│
├── app.py                     # Streamlit frontend application
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
├── Demonstration_Prep_Guide.md# Team guide and Viva Q&A cheat sheet
│
├── src/                       # Core source code
│   ├── parser.py              # PDF and DOCX text extraction logic
│   ├── model.py               # Siamese network architecture and training loop
│   └── evaluate.py            # Benchmarking and chart generation scripts
│
├── data/                      # Directory for raw test resumes (PDFs)
├── Resume/                    # Directory for the Kaggle CSV dataset
└── fine_tuned_resume_model_v2/# Exported PyTorch model weights
```
