"""
Document Intelligence Library - Classification & Vector DB Components
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import json


# ============================================================================
# CLASSIFICATION CLASSES
# ============================================================================

class SectionClassifier:
    """Multi-method section classification: Zero-shot + KNN + Ensemble."""
    
    def __init__(self, config):
        """
        Args:
            config: ClassificationConfig instance
        """
        self.config = config
        self.embed_model = None
        self.zero_shot_classifier = None
        self.knn_model = None
        self.label_encoder = None
        self.trained = False
        
    def initialize_models(self):
        """Lazy initialization of models."""
        if self.embed_model is None:
            from sentence_transformers import SentenceTransformer
            self.embed_model = SentenceTransformer(self.config.embedding_model)
        
        if self.zero_shot_classifier is None:
            from transformers import pipeline
            self.zero_shot_classifier = pipeline(
                "zero-shot-classification",
                model=self.config.zero_shot_model,
                device_map="auto"
            )
    
    def embed_texts(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """Convert texts to embeddings."""
        self.initialize_models()
        
        return self.embed_model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
            normalize_embeddings=True
        )
    
    def zero_shot_classify(self, texts: List[str], 
                          labels: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        Zero-shot classification of texts.
        
        Args:
            texts: List of text strings
            labels: Classification labels (uses config default if None)
            
        Returns:
            List of dicts with 'role' and 'confidence'
        """
        self.initialize_models()
        
        if labels is None:
            labels = self.config.section_roles
        
        from tqdm import tqdm
        
        results = []
        batch_size = self.config.zero_shot_batch_size
        
        for i in tqdm(range(0, len(texts), batch_size), desc="Zero-shot classification"):
            batch = [
                text[:self.config.zero_shot_max_length] 
                for text in texts[i:i+batch_size]
            ]
            
            outputs = self.zero_shot_classifier(batch, labels, multi_label=False)
            
            # Normalize to list
            if isinstance(outputs, dict):
                outputs = [outputs]
            
            for out in outputs:
                results.append({
                    "role": out["labels"][0],
                    "confidence": float(out["scores"][0])
                })
        
        return results
    
    def train_knn(self, X_train: np.ndarray, y_train: List[str],
                  X_test: Optional[np.ndarray] = None,
                  y_test: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Train KNN classifier on embeddings.
        
        Args:
            X_train: Training embeddings
            y_train: Training labels
            X_test: Optional test embeddings
            y_test: Optional test labels
            
        Returns:
            Training results dict
        """
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.metrics import accuracy_score, classification_report
        
        results = {"k_used": self.config.knn_n_neighbors}
        
        if self.config.knn_auto_tune and X_test is not None and y_test is not None:
            # Auto-tune: find optimal k
            print(f"Auto-tuning k from 1 to {self.config.knn_max_k}...")
            k_results = []
            
            for k in range(1, self.config.knn_max_k + 1):
                knn = KNeighborsClassifier(
                    n_neighbors=k,
                    metric=self.config.knn_metric
                )
                knn.fit(X_train, y_train)
                preds = knn.predict(X_test)
                acc = accuracy_score(y_test, preds)
                k_results.append((k, acc))
                print(f"  k={k}, accuracy={acc:.4f}")
            
            best_k = max(k_results, key=lambda x: x[1])[0]
            results["k_used"] = best_k
            results["k_search_results"] = k_results
            print(f"\nBest k found: {best_k}")
        else:
            # Use specified k
            print(f"Using k={self.config.knn_n_neighbors} (auto_tune disabled)")
        
        # Train final model with chosen k
        self.knn_model = KNeighborsClassifier(
            n_neighbors=results["k_used"],
            metric=self.config.knn_metric
        )
        self.knn_model.fit(X_train, y_train)
        
        # Evaluate if test data provided
        if X_test is not None and y_test is not None:
            predictions = self.knn_model.predict(X_test)
            results["test_accuracy"] = accuracy_score(y_test, predictions)
            results["classification_report"] = classification_report(
                y_test, predictions, output_dict=True
            )
        
        self.trained = True
        return results
    
    def predict_knn(self, text: str) -> Dict[str, Any]:
        """KNN prediction for a single text."""
        if not self.trained:
            raise RuntimeError("KNN model not trained. Call train_knn() first.")
        
        emb = self.embed_texts([text], show_progress=False)
        dist, idx = self.knn_model.kneighbors(emb, return_distance=True)
        
        role = self.knn_model.predict(emb)[0]
        confidence = 1 / (1 + dist[0].mean())
        
        return {
            "role": role,
            "confidence": float(confidence),
            "nearest_distances": dist[0].tolist()
        }
    
    def predict_zero_shot_single(self, text: str, 
                                 labels: Optional[List[str]] = None) -> Dict[str, Any]:
        """Zero-shot prediction for single text."""
        self.initialize_models()
        
        if labels is None:
            labels = self.config.section_roles
        
        snippet = text[:self.config.zero_shot_max_length]
        result = self.zero_shot_classifier(snippet, labels, multi_label=False)
        
        return {
            "role": result["labels"][0],
            "confidence": float(result["scores"][0]),
            "all_scores": {
                label: float(score) 
                for label, score in zip(result["labels"], result["scores"])
            }
        }
    
    def ensemble_predict(self, text: str, 
                        labels: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Ensemble prediction combining zero-shot and KNN.
        
        Args:
            text: Input text
            labels: Classification labels
            
        Returns:
            Dict with final role, confidence, and component predictions
        """
        zs_pred = self.predict_zero_shot_single(text, labels)
        knn_pred = self.predict_knn(text)
        
        # Choose prediction with higher confidence
        if zs_pred["confidence"] >= knn_pred["confidence"]:
            final_role = zs_pred["role"]
            final_confidence = zs_pred["confidence"]
            method = "zero_shot"
        else:
            final_role = knn_pred["role"]
            final_confidence = knn_pred["confidence"]
            method = "knn"
        
        return {
            "role": final_role,
            "confidence": final_confidence,
            "method": method,
            "zero_shot_prediction": zs_pred,
            "knn_prediction": knn_pred
        }
    
    def save_model(self, filepath: str):
        """Save trained model."""
        import pickle
        
        if not self.trained:
            raise RuntimeError("No trained model to save")
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            "knn_model": self.knn_model,
            "config": self.config
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    @classmethod
    def load_model(cls, filepath: str):
        """Load trained model."""
        import pickle
        
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        classifier = cls(model_data["config"])
        classifier.knn_model = model_data["knn_model"]
        classifier.trained = True
        
        return classifier


# ============================================================================
# VECTOR DATABASE CLASSES
# ============================================================================

class VectorDatabase:
    """Vector database for semantic search and retrieval."""
    
    def __init__(self, config, embed_model=None):
        """
        Args:
            config: VectorDBConfig instance
            embed_model: Optional pre-initialized embedding model
        """
        self.config = config
        self.embed_model = embed_model
        self.client = None
        self.collection = None
        
    def initialize(self):
        """Initialize ChromaDB client and collection."""
        import chromadb
        
        if self.config.persist:
            self.client = chromadb.PersistentClient(path=self.config.db_path)
        else:
            self.client = chromadb.Client()
        
        self.collection = self.client.get_or_create_collection(
            name=self.config.collection_name,
            metadata={"hnsw:space": self.config.distance_metric}
        )
    
    def add_documents(self, embeddings: np.ndarray, 
                     documents: List[str],
                     metadata: List[Dict[str, Any]],
                     ids: Optional[List[str]] = None):
        """
        Add documents to vector database.
        
        Args:
            embeddings: Document embeddings
            documents: Document texts
            metadata: Document metadata
            ids: Optional custom IDs
        """
        if self.collection is None:
            self.initialize()
        
        if ids is None:
            ids = [f"id_{i}" for i in range(len(embeddings))]
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=documents,
            metadatas=metadata
        )
    
    def search(self, query: Union[str, np.ndarray], 
              top_k: Optional[int] = None,
              filter_metadata: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """
        Semantic search in vector database.
        
        Args:
            query: Query text or embedding
            top_k: Number of results
            filter_metadata: Optional metadata filters
            
        Returns:
            List of results with document, metadata, and distance
        """
        if self.collection is None:
            self.initialize()
        
        if top_k is None:
            top_k = self.config.default_top_k
        
        # Convert query to embedding if needed
        if isinstance(query, str):
            if self.embed_model is None:
                raise RuntimeError("Embedding model required for text queries")
            query_emb = self.embed_model.encode([query], convert_to_numpy=True)
        else:
            query_emb = query.reshape(1, -1) if query.ndim == 1 else query
        
        # Query database
        results = self.collection.query(
            query_embeddings=query_emb.tolist(),
            n_results=top_k,
            where=filter_metadata
        )
        
        # Format results
        output = []
        for doc, meta, dist in zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        ):
            output.append({
                "document": doc,
                "metadata": meta,
                "distance": dist,
                "similarity": 1 - dist  # Convert distance to similarity
            })
        
        return output
    
    def count(self) -> int:
        """Get total number of documents."""
        if self.collection is None:
            self.initialize()
        return self.collection.count()
    
    def delete_collection(self):
        """Delete the collection."""
        if self.client and self.collection:
            self.client.delete_collection(self.collection.name)


# ============================================================================
# ANALYSIS UTILITIES
# ============================================================================

class DocumentAnalyzer:
    """High-level analyzer combining classification and retrieval."""
    
    def __init__(self, classifier: SectionClassifier, 
                 vector_db: VectorDatabase):
        """
        Args:
            classifier: Trained SectionClassifier
            vector_db: Initialized VectorDatabase
        """
        self.classifier = classifier
        self.vector_db = vector_db
    
    def analyze_section(self, text: str, 
                       top_k: int = 5,
                       use_ensemble: bool = True) -> Dict[str, Any]:
        """
        Comprehensive analysis of a text section.
        
        Args:
            text: Section text
            top_k: Number of similar sections to retrieve
            use_ensemble: Use ensemble prediction
            
        Returns:
            Analysis results with prediction and similar sections
        """
        # Prediction
        if use_ensemble:
            prediction = self.classifier.ensemble_predict(text)
        else:
            prediction = self.classifier.predict_knn(text)
        
        # Semantic search
        similar_sections = self.vector_db.search(text, top_k=top_k)
        
        return {
            "input_text": text[:200] + "..." if len(text) > 200 else text,
            "prediction": prediction,
            "similar_sections": similar_sections
        }
    
    def batch_analyze(self, texts: List[str], 
                     show_progress: bool = True) -> List[Dict[str, Any]]:
        """Analyze multiple sections."""
        from tqdm import tqdm
        
        results = []
        iterator = tqdm(texts) if show_progress else texts
        
        for text in iterator:
            results.append(self.analyze_section(text))
        
        return results
    
    def find_similar_sections(self, text: str, 
                             role: Optional[str] = None,
                             top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Find similar sections, optionally filtered by role.
        
        Args:
            text: Query text
            role: Optional role filter
            top_k: Number of results
            
        Returns:
            List of similar sections
        """
        filter_metadata = {"role": role} if role else None
        return self.vector_db.search(text, top_k=top_k, filter_metadata=filter_metadata)


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def save_sections_to_jsonl(sections: List[Dict[str, Any]], filepath: str):
    """Save sections to JSONL file."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w') as f:
        for section in sections:
            f.write(json.dumps(section) + "\n")


def load_sections_from_jsonl(filepath: str) -> List[Dict[str, Any]]:
    """Load sections from JSONL file."""
    sections = []
    
    with open(filepath, 'r') as f:
        for line in f:
            sections.append(json.loads(line))
    
    return sections


def visualize_k_search(k_results: List[Tuple[int, float]], 
                      save_path: Optional[str] = None):
    """
    Visualize KNN k-value search results.
    
    Args:
        k_results: List of (k, accuracy) tuples
        save_path: Optional path to save plot
    """
    import matplotlib.pyplot as plt
    
    k_vals = [x[0] for x in k_results]
    acc_vals = [x[1] for x in k_results]
    
    plt.figure(figsize=(10, 6))
    plt.plot(k_vals, acc_vals, marker='o', linewidth=2, markersize=8)
    plt.xlabel('k value', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('KNN Performance vs k Value', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    # Highlight best k
    best_k = max(k_results, key=lambda x: x[1])[0]
    best_acc = max(k_results, key=lambda x: x[1])[1]
    plt.axvline(x=best_k, color='r', linestyle='--', alpha=0.5, 
                label=f'Best k={best_k} (acc={best_acc:.4f})')
    plt.legend()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def print_classification_report(report: Dict[str, Any]):
    """Pretty print classification report."""
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    
    print(f"\nOverall Accuracy: {report.get('accuracy', 'N/A'):.4f}")
    
    print("\nPer-Class Metrics:")
    print("-"*60)
    print(f"{'Class':<30} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-"*60)
    
    for label, metrics in report.items():
        if label in ['accuracy', 'macro avg', 'weighted avg']:
            continue
        
        if isinstance(metrics, dict):
            print(f"{label:<30} {metrics['precision']:<12.4f} "
                  f"{metrics['recall']:<12.4f} {metrics['f1-score']:<12.4f}")
    
    print("-"*60)
    
    # Macro and weighted averages
    for avg_type in ['macro avg', 'weighted avg']:
        if avg_type in report:
            metrics = report[avg_type]
            print(f"{avg_type:<30} {metrics['precision']:<12.4f} "
                  f"{metrics['recall']:<12.4f} {metrics['f1-score']:<12.4f}")
    
    print("="*60 + "\n")
