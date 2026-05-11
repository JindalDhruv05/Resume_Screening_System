import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.model import ResumeMatcher

def evaluate_models(csv_path="./Resume/Resume.csv"):
    print("Loading test data...")
    df = pd.read_csv(csv_path)
    
    # Let's select 10 distinct categories for a robust test
    test_categories = df['Category'].unique()[:10]
    
    # Create a test set: 1 true resume per category
    test_resumes = []
    test_labels = []
    for cat in test_categories:
        res_text = df[df['Category'] == cat]['Resume_str'].dropna().iloc[0]
        test_resumes.append(res_text)
        test_labels.append(cat)
        
    queries = [f"Looking for an experienced {cat} professional with a strong background." for cat in test_categories]
    
    print("\n--- Initializing Models ---")
    print("1. Traditional ML Baseline (TF-IDF)")
    tfidf = TfidfVectorizer(stop_words='english')
    # Fit TF-IDF on all test resumes
    tfidf_matrix = tfidf.fit_transform(test_resumes)
    
    print("2. BASE Deep Learning Model (all-MiniLM-L6-v2)")
    base_matcher = ResumeMatcher(model_name='all-MiniLM-L6-v2')
    
    print("3. FINE-TUNED Deep Learning Model (fine_tuned_resume_model)")
    try:
        tuned_matcher = ResumeMatcher(model_name='fine_tuned_resume_model')
    except Exception as e:
        print(f"Error loading fine-tuned model: {e}")
        return
        
    print("\n" + "="*60)
    print("EVALUATION RESULTS: CONFIDENCE SCORES")
    print("="*60)
    
    tfidf_scores_list = []
    base_scores_list = []
    tuned_scores_list = []
    
    for i, query in enumerate(queries):
        true_cat = test_labels[i]
        
        # TF-IDF Baseline
        query_vec = tfidf.transform([query])
        tfidf_sim = cosine_similarity(query_vec, tfidf_matrix)[0]
        tfidf_top_idx = tfidf_sim.argsort()[::-1][0]
        tfidf_score = tfidf_sim[tfidf_top_idx] * 100
        
        # Base Model
        base_indices, base_scores = base_matcher.rank_resumes(query, test_resumes)
        base_score = base_scores[0] * 100
            
        # Tuned Model
        tuned_indices, tuned_scores = tuned_matcher.rank_resumes(query, test_resumes)
        tuned_score = tuned_scores[0] * 100
        
        # Store for averaging
        tfidf_scores_list.append(tfidf_score)
        base_scores_list.append(base_score)
        tuned_scores_list.append(tuned_score)
        
        print(f"Query [{true_cat}]:")
        print(f"  -> TF-IDF Confidence:   {tfidf_score:.1f}%")
        print(f"  -> Base DL Confidence:  {base_score:.1f}%")
        print(f"  -> Tuned DL Confidence: {tuned_score:.1f}%\n")
            
    # Calculate Averages
    avg_tfidf = np.mean(tfidf_scores_list)
    avg_base = np.mean(base_scores_list)
    avg_tuned = np.mean(tuned_scores_list)
    
    print("="*60)
    print(f"AVERAGE MATCH CONFIDENCE (HIGHER IS BETTER):")
    print(f"TF-IDF Baseline: {avg_tfidf:.1f}%")
    print(f"Base DL Model:   {avg_base:.1f}%")
    print(f"Tuned DL Model:  {avg_tuned:.1f}%")
    print("="*60)
    
    # Generate Chart
    print("\nGenerating performance chart...")
    models = ['TF-IDF Baseline', 'Base BERT', 'Fine-Tuned BERT']
    scores = [avg_tfidf, avg_base, avg_tuned]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, scores, color=['#e74c3c', '#3498db', '#2ecc71'])
    plt.ylim(0, 100)
    plt.ylabel('Average Match Confidence (%)', fontsize=12)
    plt.title('Model Performance Comparison: Resume Ranking Confidence', fontsize=14, pad=15)
    
    # Add value labels on top of bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
                
    # Save the chart
    chart_path = "evaluation_chart.png"
    plt.savefig(chart_path, bbox_inches='tight', dpi=300)
    print(f"Chart successfully saved to {chart_path}!")

if __name__ == "__main__":
    evaluate_models()
