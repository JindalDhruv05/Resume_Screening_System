import torch
from sentence_transformers import SentenceTransformer, InputExample, losses
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from torch.utils.data import DataLoader
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import re
import spacy

# Load spaCy for basic NLP steps (optional text cleaning)
try:
    nlp = spacy.load('en_core_web_sm')
except:
    nlp = None

class ResumeMatcher:
    def __init__(self, model_name='fine_tuned_resume_model'):
        """
        Initialize the model.
        Uses CUDA if an RTX 3050 (or any compatible GPU) is available.
        """
        import os
        # Prioritize the v2 model if it exists
        if model_name == 'fine_tuned_resume_model' and os.path.exists("fine_tuned_resume_model_v2"):
            model_name = "fine_tuned_resume_model_v2"
            
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading SentenceTransformer model on {self.device}...")
        self.model = SentenceTransformer(model_name, device=self.device)
        
    def clean_text(self, text):
        """
        Basic cleaning function for text before embedding.
        """
        # Remove special characters
        text = re.sub(r'[^a-zA-Z0-9\s.,]', '', text)
        # Convert to lowercase
        text = text.lower()
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def get_embeddings(self, texts):
        """
        Generate sentence embeddings for a list of texts.
        """
        # Clean text
        cleaned_texts = [self.clean_text(t) for t in texts]
        # Encode on GPU if available
        embeddings = self.model.encode(cleaned_texts, convert_to_tensor=False)
        return embeddings

    def rank_resumes(self, job_description, resume_texts):
        """
        Rank a set of resumes against a job description.
        Returns indices of ranked resumes and their similarity scores.
        """
        if not resume_texts or not job_description:
            return [], []
            
        jd_embedding = self.get_embeddings([job_description])[0]
        resume_embeddings = self.get_embeddings(resume_texts)
        
        # Calculate Cosine Similarities between JD and all Resumes
        scores = cosine_similarity([jd_embedding], resume_embeddings)[0]
        
        # Sort indices by descending score
        ranked_indices = scores.argsort()[::-1]
        ranked_scores = scores[ranked_indices]
        
        return ranked_indices, ranked_scores

    def train_fine_tune(self, csv_path, epochs=1, batch_size=16):
        """
        Demonstrates how to fine-tune the BERT Siamese network.
        This uses the provided Kaggle Resume dataset CSV.
        In a real scenario, you'd pair "Job Descriptions" with "Resumes".
        For demonstration with Kaggle Resume dataset, we make positive pairs
        of Resumes belonging to the same Category.
        """
        print(f"Loading dataset from {csv_path}...")
        df = pd.read_csv(csv_path)
        
        # Expected columns: Category, Resume_str
        # We'll create positive pairs from the same job category
        # using MultipleNegativesRankingLoss
        
        train_examples = []
        categories = df['Category'].unique()
        
        for cat in categories:
            cat_resumes = df[df['Category'] == cat]['Resume_str'].dropna().tolist()
            # Create synthetic positive pairs (Assume resumes in same class are "similar")
            # In a real model, this should be (JD, Resume)
            for i in range(len(cat_resumes) - 1):
                clean_r1 = self.clean_text(cat_resumes[i])
                clean_r2 = self.clean_text(cat_resumes[i+1])
                # Using 2048 character limit (approx 512 tokens for BERT)
                train_examples.append(InputExample(texts=[clean_r1[:2048], clean_r2[:2048]]))
                
        print(f"Prepared {len(train_examples)} training pairs (Full Dataset).")
        train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)
        
        # MultipleNegativesRankingLoss pushes matching pairs together and random pairs apart
        train_loss = losses.MultipleNegativesRankingLoss(self.model)

        print("Starting fine-tuning...")
        self.model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            epochs=epochs,
            warmup_steps=100,
            show_progress_bar=True
        )
        
        # Save model to a new folder to avoid Windows file-lock collisions with Streamlit
        save_path = "fine_tuned_resume_model_v2"
        self.model.save(save_path)
        print(f"Fine-tuning complete. Model saved to {save_path}")

# Standalone execution for the training script
if __name__ == "__main__":
    import sys
    csv_path = "../Resume/Resume.csv"
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
        
    matcher = ResumeMatcher()
    matcher.train_fine_tune(csv_path=csv_path, epochs=3)
