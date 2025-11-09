import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

class SemanticSearch:
    def __init__(self, csv_path='agentic_ai_articles.csv', model_name='all-MiniLM-L6-v2', threshold=0.6):
        # Load the model once
        self.model = SentenceTransformer(model_name)
        self.threshold = threshold  # semantic relevance threshold

        # Load and clean the CSV
        self.df = pd.read_csv(csv_path)
        if 'Review' not in self.df.columns:
            raise ValueError("CSV must have a column named 'Review'")
        self.df['Review'] = self.df['Review'].fillna('')

        # Precompute embeddings for all reviews
        self.review_embeddings = self.model.encode(self.df['Review'].tolist(), convert_to_tensor=True)

    def __call__(self, query, top_n=20):
        # Encode the query
        query_embedding = self.model.encode([query], convert_to_tensor=True)

        # Compute cosine similarity
        cos_scores = cosine_similarity(query_embedding, self.review_embeddings)[0]

        # Filter by threshold (≥ 0.6)
        high_score_indices = [i for i, score in enumerate(cos_scores) if score >= self.threshold]

        # Sort remaining scores in descending order
        top_indices = sorted(high_score_indices, key=lambda i: cos_scores[i], reverse=True)[:top_n]

        # Return as a list of dictionaries
        results = []
        for i in top_indices:
            result = {
                "semantic_relevance_score": round(float(cos_scores[i]), 4),
                "title": self.df.iloc[i].get('Title', ''),
                "abstract": self.df.iloc[i]['Review']
            }
            results.append(result)

        return results
