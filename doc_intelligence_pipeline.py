"""
Document Intelligence Library - Main Pipeline
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import json
from sklearn.model_selection import train_test_split

# Import library components
from doc_intelligence_library import (
    PipelineConfig, FilterConfig, SectionConfig, 
    ClassificationConfig, VectorDBConfig,
    DocumentFilter, SectionSplitter
)

from doc_intelligence_classification import (
    SectionClassifier, VectorDatabase, DocumentAnalyzer,
    save_sections_to_jsonl, load_sections_from_jsonl,
    visualize_k_search, print_classification_report
)


# ============================================================================
# MAIN PIPELINE CLASS
# ============================================================================

class DocumentIntelligencePipeline:
    """
    Complete end-to-end pipeline for document intelligence.
    
    This pipeline:
    1. Filters documents by language, keywords, semantics, and zero-shot
    2. Splits documents into logical sections
    3. Classifies sections using zero-shot + KNN ensemble
    4. Builds a vector database for semantic search
    5. Provides analysis and retrieval capabilities
    """
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        """
        Initialize pipeline with configuration.
        
        Args:
            config: PipelineConfig instance (creates default if None)
        """
        self.config = config or PipelineConfig()
        
        # Components
        self.filter = DocumentFilter(self.config.filter_config)
        self.splitter = SectionSplitter(self.config.section_config)
        self.classifier = SectionClassifier(self.config.classification_config)
        self.vector_db = None
        self.analyzer = None
        
        # Data storage
        self.filtered_documents = []
        self.sections = []
        self.embeddings = None
        self.training_results = {}
        
        # Setup output directory
        Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)
    
    def _log(self, message: str):
        """Internal logging."""
        if self.config.verbose:
            print(f"[Pipeline] {message}")
    
    # ========================================================================
    # STEP 1: DOCUMENT FILTERING
    # ========================================================================
    
    def filter_documents(self, documents: List[Dict[str, str]], 
                        max_docs: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Filter documents through language, keyword, semantic, and zero-shot checks.
        
        Args:
            documents: List of dicts with 'text' and optionally 'title'
            max_docs: Maximum documents to keep
            
        Returns:
            Filtered documents with metadata
        """
        self._log("Starting document filtering...")
        
        max_docs = max_docs or self.config.max_documents
        self.filtered_documents = self.filter.filter_corpus(documents, max_docs)
        
        self._log(f"Filtered {len(self.filtered_documents)} documents from {len(documents)}")
        
        if self.config.save_intermediate:
            output_path = Path(self.config.output_dir) / "filtered_documents.jsonl"
            save_sections_to_jsonl(self.filtered_documents, str(output_path))
            self._log(f"Saved filtered documents to {output_path}")
        
        return self.filtered_documents
    
    # ========================================================================
    # STEP 2: SECTION SPLITTING
    # ========================================================================
    
    def split_sections(self, documents: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        """
        Split documents into logical sections.
        
        Args:
            documents: Optional document list (uses filtered_documents if None)
            
        Returns:
            List of section dicts
        """
        self._log("Splitting documents into sections...")
        
        docs = documents if documents is not None else self.filtered_documents
        
        if not docs:
            raise ValueError("No documents to split. Run filter_documents() first.")
        
        self.sections = self.splitter.process_corpus(docs)
        
        self._log(f"Created {len(self.sections)} sections from {len(docs)} documents")
        
        if self.config.save_intermediate:
            output_path = Path(self.config.output_dir) / "sections_raw.jsonl"
            save_sections_to_jsonl(self.sections, str(output_path))
            self._log(f"Saved sections to {output_path}")
        
        return self.sections
    
    # ========================================================================
    # STEP 3: INITIAL ZERO-SHOT LABELING
    # ========================================================================
    
    def label_sections_zero_shot(self, sections: Optional[List[Dict[str, Any]]] = None,
                                 labels: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        Label sections using zero-shot classification (weak labels).
        
        Args:
            sections: Optional section list (uses self.sections if None)
            labels: Optional custom labels
            
        Returns:
            Sections with zero-shot predictions
        """
        self._log("Labeling sections with zero-shot classifier...")
        
        secs = sections if sections is not None else self.sections
        
        if not secs:
            raise ValueError("No sections to label. Run split_sections() first.")
        
        texts = [s["section"] for s in secs]
        predictions = self.classifier.zero_shot_classify(texts, labels)
        
        # Merge predictions with sections
        labeled_sections = []
        for section, pred in zip(secs, predictions):
            labeled = section.copy()
            labeled["role"] = pred["role"]
            labeled["role_confidence"] = pred["confidence"]
            labeled_sections.append(labeled)
        
        self.sections = labeled_sections
        
        self._log(f"Labeled {len(self.sections)} sections")
        
        if self.config.save_intermediate:
            output_path = Path(self.config.output_dir) / "sections_labeled.jsonl"
            save_sections_to_jsonl(self.sections, str(output_path))
            self._log(f"Saved labeled sections to {output_path}")
        
        return self.sections
    
    # ========================================================================
    # STEP 4: EMBEDDING GENERATION
    # ========================================================================
    
    def generate_embeddings(self, sections: Optional[List[Dict[str, Any]]] = None) -> np.ndarray:
        """
        Generate embeddings for all sections.
        
        Args:
            sections: Optional section list (uses self.sections if None)
            
        Returns:
            Embeddings array
        """
        self._log("Generating embeddings...")
        
        secs = sections if sections is not None else self.sections
        
        if not secs:
            raise ValueError("No sections to embed. Run split_sections() first.")
        
        texts = [s["section"] for s in secs]
        self.embeddings = self.classifier.embed_texts(texts, show_progress=True)
        
        self._log(f"Generated embeddings with shape {self.embeddings.shape}")
        
        if self.config.save_intermediate:
            output_path = Path(self.config.output_dir) / "embeddings.npy"
            np.save(output_path, self.embeddings)
            self._log(f"Saved embeddings to {output_path}")
        
        return self.embeddings
    
    # ========================================================================
    # STEP 5: KNN TRAINING
    # ========================================================================
    
    def train_knn(self, embeddings: Optional[np.ndarray] = None,
                  labels: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Train KNN classifier on embeddings.
        
        Args:
            embeddings: Optional embeddings (uses self.embeddings if None)
            labels: Optional labels (extracts from sections if None)
            
        Returns:
            Training results
        """
        self._log("Training KNN classifier...")
        
        embs = embeddings if embeddings is not None else self.embeddings
        
        if embs is None:
            raise ValueError("No embeddings available. Run generate_embeddings() first.")
        
        if labels is None:
            labels = [s["role"] for s in self.sections]
        
        # Train/test split
        X_train, X_test, y_train, y_test, train_idx, test_idx = train_test_split(
            embs, labels, 
            list(range(len(labels))),
            test_size=self.config.classification_config.test_size,
            random_state=self.config.classification_config.random_state
        )
        
        self._log(f"Split: {len(X_train)} train, {len(X_test)} test samples")
        
        # Train
        results = self.classifier.train_knn(X_train, y_train, X_test, y_test)
        
        self._log(f"Best k: {results['k_used']}")
        self._log(f"Test accuracy: {results.get('test_accuracy', 'N/A'):.4f}")
        
        # Store results
        self.training_results = {
            **results,
            "train_indices": train_idx,
            "test_indices": test_idx,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test
        }
        
        # Print detailed report
        if "classification_report" in results:
            print_classification_report(results["classification_report"])
        
        # Visualize k search
        if "k_search_results" in results:
            plot_path = Path(self.config.output_dir) / "k_search_plot.png"
            visualize_k_search(results["k_search_results"], str(plot_path))
            self._log(f"Saved k-search plot to {plot_path}")
        
        # Save model
        if self.config.save_intermediate:
            model_path = Path(self.config.output_dir) / "knn_model.pkl"
            self.classifier.save_model(str(model_path))
            self._log(f"Saved KNN model to {model_path}")
        
        return results
    
    # ========================================================================
    # STEP 6: VECTOR DATABASE SETUP
    # ========================================================================
    
    def build_vector_db(self, embeddings: Optional[np.ndarray] = None,
                       sections: Optional[List[Dict[str, Any]]] = None) -> VectorDatabase:
        """
        Build vector database for semantic search.
        
        Args:
            embeddings: Optional embeddings (uses training set if None)
            sections: Optional sections (uses training set if None)
            
        Returns:
            VectorDatabase instance
        """
        self._log("Building vector database...")
        
        # Use training data by default
        if embeddings is None:
            if "X_train" not in self.training_results:
                raise ValueError("No training data. Run train_knn() first.")
            embeddings = self.training_results["X_train"]
            
            # Get corresponding sections
            train_indices = self.training_results["train_indices"]
            sections = [self.sections[i] for i in train_indices]
        
        if sections is None:
            sections = self.sections
        
        # Initialize database
        self.vector_db = VectorDatabase(
            self.config.vectordb_config,
            embed_model=self.classifier.embed_model
        )
        self.vector_db.initialize()
        
        # Prepare data
        documents = [s["section"] for s in sections]
        metadatas = [
            {
                "role": s["role"],
                "title": s.get("title", ""),
                "heading": s.get("heading", ""),
                "doc_id": s.get("doc_id", -1)
            }
            for s in sections
        ]
        
        # Add to database
        self.vector_db.add_documents(embeddings, documents, metadatas)
        
        self._log(f"Added {self.vector_db.count()} documents to vector database")
        
        return self.vector_db
    
    # ========================================================================
    # STEP 7: ANALYZER SETUP
    # ========================================================================
    
    def setup_analyzer(self) -> DocumentAnalyzer:
        """
        Setup document analyzer for end-to-end analysis.
        
        Returns:
            DocumentAnalyzer instance
        """
        if self.vector_db is None:
            raise ValueError("Vector DB not initialized. Run build_vector_db() first.")
        
        self.analyzer = DocumentAnalyzer(self.classifier, self.vector_db)
        self._log("Document analyzer ready")
        
        return self.analyzer
    
    # ========================================================================
    # CONVENIENCE METHODS
    # ========================================================================
    
    def run_full_pipeline(self, documents: List[Dict[str, str]], 
                         max_docs: Optional[int] = None) -> DocumentAnalyzer:
        """
        Run complete pipeline from documents to analyzer.
        
        Args:
            documents: Input documents
            max_docs: Maximum documents to process
            
        Returns:
            Ready-to-use DocumentAnalyzer
        """
        self._log("=" * 70)
        self._log("STARTING FULL PIPELINE")
        self._log("=" * 70)
        
        # Step 1: Filter
        self.filter_documents(documents, max_docs)
        
        # Step 2: Split
        self.split_sections()
        
        # Step 3: Label
        self.label_sections_zero_shot()
        
        # Step 4: Embed
        self.generate_embeddings()
        
        # Step 5: Train KNN
        self.train_knn()
        
        # Step 6: Build DB
        self.build_vector_db()
        
        # Step 7: Setup Analyzer
        self.setup_analyzer()
        
        self._log("=" * 70)
        self._log("PIPELINE COMPLETE")
        self._log("=" * 70)
        
        return self.analyzer
    
    def analyze_new_document(self, text: str, 
                            title: str = "New Document") -> Dict[str, Any]:
        """
        Analyze a completely new document end-to-end.
        
        Args:
            text: Document text
            title: Document title
            
        Returns:
            Analysis results for each section
        """
        if self.analyzer is None:
            raise ValueError("Analyzer not ready. Run full pipeline first.")
        
        # Split into sections
        sections = self.splitter.split_document(text)
        
        # Analyze each section
        results = {
            "title": title,
            "total_sections": len(sections),
            "sections": []
        }
        
        for section in sections:
            analysis = self.analyzer.analyze_section(
                section["content"],
                use_ensemble=True
            )
            
            results["sections"].append({
                "heading": section["heading"],
                "content": section["content"],
                "analysis": analysis
            })
        
        return results
    
    def save_pipeline_state(self, filepath: str):
        """Save complete pipeline state."""
        state = {
            "config": self.config.to_dict(),
            "num_filtered_docs": len(self.filtered_documents),
            "num_sections": len(self.sections),
            "training_results": {
                k: v for k, v in self.training_results.items()
                if k not in ["X_train", "X_test"]  # Don't save large arrays
            }
        }
        
        with open(filepath, 'w') as f:
            json.dump(state, f, indent=2)
        
        self._log(f"Saved pipeline state to {filepath}")
    
    def export_results_summary(self, filepath: str):
        """Export comprehensive results summary."""
        summary = {
            "pipeline_config": self.config.to_dict(),
            "filtering_stats": {
                "total_filtered": len(self.filtered_documents),
                "avg_sections_per_doc": len(self.sections) / max(len(self.filtered_documents), 1)
            },
            "section_stats": {
                "total_sections": len(self.sections),
                "roles_distribution": self._get_role_distribution()
            },
            "training_stats": {
                "best_k": self.training_results.get("best_k"),
                "test_accuracy": self.training_results.get("test_accuracy"),
                "train_size": len(self.training_results.get("X_train", [])),
                "test_size": len(self.training_results.get("X_test", []))
            },
            "vector_db_stats": {
                "total_vectors": self.vector_db.count() if self.vector_db else 0
            }
        }
        
        with open(filepath, 'w') as f:
            json.dump(summary, f, indent=2)
        
        self._log(f"Exported results summary to {filepath}")
    
    def _get_role_distribution(self) -> Dict[str, int]:
        """Get distribution of roles in sections."""
        from collections import Counter
        roles = [s.get("role", "Unknown") for s in self.sections]
        return dict(Counter(roles))


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================

def create_default_pipeline(output_dir: str = "./output") -> DocumentIntelligencePipeline:
    """
    Create pipeline with default configuration.
    
    Args:
        output_dir: Output directory path
        
    Returns:
        Configured pipeline
    """
    config = PipelineConfig(output_dir=output_dir)
    return DocumentIntelligencePipeline(config)


def create_custom_pipeline(
    section_roles: Optional[List[str]] = None,
    embedding_model: str = "intfloat/e5-small-v2",
    max_documents: Optional[int] = None,
    output_dir: str = "./output"
) -> DocumentIntelligencePipeline:
    """
    Create pipeline with custom configuration.
    
    Args:
        section_roles: Custom section role labels
        embedding_model: Embedding model name
        max_documents: Maximum documents to process
        output_dir: Output directory
        
    Returns:
        Configured pipeline
    """
    config = PipelineConfig(
        classification_config=ClassificationConfig(
            section_roles=section_roles or ClassificationConfig().section_roles,
            embedding_model=embedding_model
        ),
        max_documents=max_documents,
        output_dir=output_dir
    )
    
    return DocumentIntelligencePipeline(config)


def load_pipeline_from_checkpoint(model_path: str, 
                                  config_path: str) -> DocumentIntelligencePipeline:
    """
    Load a saved pipeline from checkpoint.
    
    Args:
        model_path: Path to saved KNN model
        config_path: Path to saved configuration
        
    Returns:
        Loaded pipeline
    """
    # Load config
    config = PipelineConfig.load(config_path)
    
    # Create pipeline
    pipeline = DocumentIntelligencePipeline(config)
    
    # Load classifier
    pipeline.classifier = SectionClassifier.load_model(model_path)
    
    return pipeline


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    print("Document Intelligence Library - Pipeline Module")
    print("=" * 70)
    print("\nThis module provides the main DocumentIntelligencePipeline class")
    print("for end-to-end document processing and analysis.")
    print("\nExample usage:")
    print("""
    from doc_intelligence_pipeline import create_default_pipeline
    
    # Create pipeline
    pipeline = create_default_pipeline()
    
    # Run on your documents
    documents = [
        {"text": "...", "title": "Document 1"},
        {"text": "...", "title": "Document 2"}
    ]
    
    analyzer = pipeline.run_full_pipeline(documents, max_docs=100)
    
    # Analyze new text
    result = analyzer.analyze_section("The contractor shall...")
    print(result)
    """)
