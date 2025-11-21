"""
Document Intelligence Library
==============================
A flexible library for processing, classifying, and analyzing document sections
using semantic embeddings, zero-shot classification, and KNN models.

Author: Harsh
Version: 1.0.0
"""

import re
import json
import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# CONFIGURATION CLASSES
# ============================================================================

@dataclass
class FilterConfig:
    """Configuration for document filtering."""
    
    # Language detection
    target_language: str = "en"
    
    # Keyword filtering
    core_legal_terms: List[str] = field(default_factory=lambda: [
        "contract", "agreement", "clause", "section", "article",
        "terms", "conditions", "binding", "liability", "statute",
        "regulation", "ordinance", "compliance", "obligation"
    ])
    
    procurement_terms: List[str] = field(default_factory=lambda: [
        "solicitation", "rfp", "rfq", "invitation to bid",
        "procurement", "acquisition", "award notice", "contract award",
        "bidding", "tender", "proposal", "vendor", "offeror",
        "government contract", "federal contracting"
    ])
    
    domain_specific_terms: List[str] = field(default_factory=lambda: [
        "federal government", "federal agency", "fema", "doj", "dod", "gsa",
        "usda", "department of", "federal register",
        "contracting officer", "contracting specialist"
    ])
    
    contextual_terms: List[str] = field(default_factory=lambda: [
        "lawsuit", "litigation", "appeal", "settlement",
        "court ruling", "ruling", "order", "injunction", "hearing", "judge"
    ])
    
    # Scoring thresholds
    keyword_score_threshold: int = 2
    semantic_similarity_threshold: float = 0.45
    
    # Semantic anchors for domain relevance
    semantic_anchors: List[str] = field(default_factory=lambda: [
        "This document is about government procurement and contracts.",
        "This text describes a federal acquisition or solicitation process.",
        "This text outlines legal terms and conditions of a contract."
    ])
    
    # Zero-shot classification labels
    zero_shot_positive_label: str = "legal procurement document"
    zero_shot_negative_label: str = "not legal / unrelated"
    
    # Structural markers (optional)
    use_structural_check: bool = False
    structural_markers: List[str] = field(default_factory=lambda: [
        "section 1.", "section 2.", "article i", "article ii",
        "whereas", "hereinafter", "hereby", "thereof",
        "contracting officer", "offeror shall", "the contractor shall"
    ])


@dataclass
class SectionConfig:
    """Configuration for section splitting."""
    
    # Heading detection patterns
    heading_patterns: List[str] = field(default_factory=lambda: [
        r"^\s*[A-Z][A-Z\s]{3,}$",                           # ALL CAPS heading
        r"^\s*([A-Z][a-z]+ )+(Section|Clause|Article)\b",  # "Pricing Section"
        r"^\s*(Section|Article)\s+\d+(\.\d+)*",            # Section 1, Section 1.1
        r"^\s*\d+\.\s+[A-Z].*",                             # 1. Title..., 2. Scope...
        r"^\s*[IVXLCDM]+\.\s+[A-Z].*",                      # I. PURPOSE, II. SCOPE
        r"^\s*[A-Z][\w\s]+:",                               # "Scope of Work:"
    ])
    
    # Semantic splitting cues
    semantic_cues: List[str] = field(default_factory=lambda: [
        "scope of work", "contractor shall", "the contractor must",
        "evaluation criteria", "award criteria", "pricing", "cost proposal",
        "terms and conditions", "compliance", "representations", "certifications"
    ])
    
    # Content thresholds
    min_section_length: int = 80
    min_paragraph_length: int = 40
    max_caps_words: int = 12
    
    # Fallback section naming
    unknown_heading_prefix: str = "UNKNOWN"
    semantic_section_prefix: str = "S"


@dataclass
class ClassificationConfig:
    """Configuration for section classification."""
    
    # Section roles (can be customized per domain)
    section_roles: List[str] = field(default_factory=lambda: [
        "Instructions to Offerors",
        "Evaluation / Award Criteria",
        "Pricing / Cost / CLIN",
        "SOW / Scope / Technical",
        "Terms and Conditions",
        "Representations and Certifications",
        "Administrative / General Info",
        "Definitions / Acronyms",
        "Other / Miscellaneous"
    ])
    
    # Model configurations
    embedding_model: str = "intfloat/e5-small-v2"
    zero_shot_model: str = "typeform/distilbert-base-uncased-mnli"
    
    # KNN parameters
    knn_max_k: int = 25
    knn_auto_tune: bool = True
    knn_default_k: int = 5
    
    # Zero-shot parameters
    zero_shot_batch_size: int = 8
    zero_shot_max_length: int = 800
    
    # Training split
    test_size: float = 0.2
    random_state: int = 42


@dataclass
class VectorDBConfig:
    """Configuration for vector database."""
    
    db_path: str = "./vector_db"
    collection_name: str = "document_sections"
    distance_metric: str = "cosine"  # cosine, l2, ip
    persist: bool = True
    
    # Search parameters
    default_top_k: int = 5


@dataclass
class PipelineConfig:
    """Master configuration for the entire pipeline."""
    
    filter_config: FilterConfig = field(default_factory=FilterConfig)
    section_config: SectionConfig = field(default_factory=SectionConfig)
    classification_config: ClassificationConfig = field(default_factory=ClassificationConfig)
    vectordb_config: VectorDBConfig = field(default_factory=VectorDBConfig)
    
    # General settings
    max_documents: Optional[int] = None
    verbose: bool = True
    save_intermediate: bool = True
    output_dir: str = "./output"
    
    def save(self, filepath: str):
        """Save configuration to JSON file."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, filepath: str):
        """Load configuration from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        return cls.from_dict(data)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'filter_config': asdict(self.filter_config),
            'section_config': asdict(self.section_config),
            'classification_config': asdict(self.classification_config),
            'vectordb_config': asdict(self.vectordb_config),
            'max_documents': self.max_documents,
            'verbose': self.verbose,
            'save_intermediate': self.save_intermediate,
            'output_dir': self.output_dir
        }
    
    @classmethod
    def from_dict(cls, data: Dict):
        """Create from dictionary."""
        return cls(
            filter_config=FilterConfig(**data.get('filter_config', {})),
            section_config=SectionConfig(**data.get('section_config', {})),
            classification_config=ClassificationConfig(**data.get('classification_config', {})),
            vectordb_config=VectorDBConfig(**data.get('vectordb_config', {})),
            max_documents=data.get('max_documents'),
            verbose=data.get('verbose', True),
            save_intermediate=data.get('save_intermediate', True),
            output_dir=data.get('output_dir', './output')
        )


# ============================================================================
# DOCUMENT PROCESSING CLASSES
# ============================================================================

class DocumentFilter:
    """Filter documents based on language, keywords, semantics, and zero-shot."""
    
    def __init__(self, config: FilterConfig):
        self.config = config
        self.embed_model = None
        self.anchor_embedding = None
        self.zero_shot_classifier = None
        
    def initialize_models(self):
        """Lazy initialization of models."""
        if self.embed_model is None:
            from sentence_transformers import SentenceTransformer
            self.embed_model = SentenceTransformer(
                self.config.semantic_anchors[0] if hasattr(self.config, 'embedding_model_override') 
                else "intfloat/e5-small-v2"
            )
            
            # Compute anchor embedding
            anchor_embs = self.embed_model.encode(
                self.config.semantic_anchors, 
                convert_to_numpy=True
            )
            self.anchor_embedding = anchor_embs.mean(axis=0)
        
        if self.zero_shot_classifier is None:
            from transformers import pipeline
            self.zero_shot_classifier = pipeline(
                "zero-shot-classification",
                model="typeform/distilbert-base-uncased-mnli",
                device_map="auto"
            )
    
    def is_target_language(self, text: str) -> bool:
        """Check if text is in target language."""
        try:
            from langdetect import detect
            return detect(text) == self.config.target_language
        except:
            return False
    
    def compute_keyword_score(self, text: str) -> int:
        """Compute keyword relevance score."""
        text_lower = text.lower()
        score = 0
        
        if any(term in text_lower for term in self.config.core_legal_terms):
            score += 1
        if any(term in text_lower for term in self.config.procurement_terms):
            score += 2
        if any(term in text_lower for term in self.config.domain_specific_terms):
            score += 2
        if any(term in text_lower for term in self.config.contextual_terms):
            score += 1
            
        return score
    
    def passes_keyword_filter(self, text: str) -> bool:
        """Check if text passes keyword threshold."""
        score = self.compute_keyword_score(text)
        return score >= self.config.keyword_score_threshold
    
    def is_semantically_relevant(self, text: str) -> bool:
        """Check semantic similarity to anchor texts."""
        self.initialize_models()
        
        emb = self.embed_model.encode([text], convert_to_numpy=True)[0]
        similarity = np.dot(emb, self.anchor_embedding) / (
            np.linalg.norm(emb) * np.linalg.norm(self.anchor_embedding)
        )
        return similarity >= self.config.semantic_similarity_threshold
    
    def passes_zero_shot(self, text: str) -> bool:
        """Zero-shot classification check."""
        self.initialize_models()
        
        snippet = text[:800]  # Use prefix for speed
        labels = [
            self.config.zero_shot_positive_label,
            self.config.zero_shot_negative_label
        ]
        
        result = self.zero_shot_classifier(snippet, labels, multi_label=False)
        return result["labels"][0] == self.config.zero_shot_positive_label
    
    def passes_structural_check(self, text: str) -> bool:
        """Optional structural marker check."""
        if not self.config.use_structural_check:
            return True
        
        text_lower = text.lower()
        return any(marker in text_lower for marker in self.config.structural_markers)
    
    def filter_document(self, document: Dict[str, str]) -> Tuple[bool, Dict[str, Any]]:
        """
        Filter a single document through all checks.
        
        Args:
            document: Dict with 'text' and optionally 'title' keys
            
        Returns:
            (passes: bool, metadata: dict with filter results)
        """
        text = document.get("text", "")
        title = document.get("title", "")
        combined = f"{title}\n\n{text}".strip()
        
        metadata = {
            "has_content": bool(combined),
            "language_check": False,
            "keyword_check": False,
            "semantic_check": False,
            "zero_shot_check": False,
            "structural_check": False
        }
        
        if not combined:
            return False, metadata
        
        # Language check
        metadata["language_check"] = self.is_target_language(combined)
        if not metadata["language_check"]:
            return False, metadata
        
        # Keyword check
        metadata["keyword_check"] = self.passes_keyword_filter(combined)
        if not metadata["keyword_check"]:
            return False, metadata
        
        # Semantic check
        metadata["semantic_check"] = self.is_semantically_relevant(combined)
        if not metadata["semantic_check"]:
            return False, metadata
        
        # Zero-shot check
        metadata["zero_shot_check"] = self.passes_zero_shot(combined)
        if not metadata["zero_shot_check"]:
            return False, metadata
        
        # Optional structural check
        metadata["structural_check"] = self.passes_structural_check(combined)
        if not metadata["structural_check"]:
            return False, metadata
        
        return True, metadata
    
    def filter_corpus(self, documents: List[Dict[str, str]], 
                     max_docs: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Filter a corpus of documents.
        
        Args:
            documents: List of document dicts
            max_docs: Maximum documents to collect (None for all)
            
        Returns:
            List of filtered documents with metadata
        """
        from tqdm import tqdm
        
        filtered = []
        
        for doc in tqdm(documents, desc="Filtering documents"):
            passes, metadata = self.filter_document(doc)
            
            if passes:
                filtered_doc = doc.copy()
                filtered_doc["filter_metadata"] = metadata
                filtered.append(filtered_doc)
                
                if max_docs and len(filtered) >= max_docs:
                    break
        
        return filtered


class SectionSplitter:
    """Split documents into logical sections."""
    
    def __init__(self, config: SectionConfig):
        self.config = config
    
    def is_heading(self, line: str) -> bool:
        """Check if a line is a heading."""
        line_strip = line.strip()
        
        if len(line_strip) < 4:
            return False
        
        # Pattern matching
        for pattern in self.config.heading_patterns:
            if re.match(pattern, line_strip):
                return True
        
        # ALL CAPS heuristic
        if (line_strip.isupper() and 
            len(line_strip.split()) <= self.config.max_caps_words):
            return True
        
        return False
    
    def split_by_headings(self, text: str) -> List[Dict[str, str]]:
        """Split document by detected headings."""
        lines = text.split("\n")
        sections = []
        current_heading = self.config.unknown_heading_prefix
        current_buffer = []
        
        for line in lines:
            clean = line.strip()
            if not clean:
                continue
            
            if self.is_heading(clean):
                # Save previous section
                if current_buffer:
                    sections.append({
                        "heading": current_heading,
                        "content": " ".join(current_buffer)
                    })
                
                # Start new section
                current_heading = clean
                current_buffer = []
            else:
                current_buffer.append(clean)
        
        # Final flush
        if current_buffer:
            sections.append({
                "heading": current_heading,
                "content": " ".join(current_buffer)
            })
        
        # Filter short sections
        sections = [
            sec for sec in sections
            if len(sec["content"]) >= self.config.min_section_length
        ]
        
        return sections
    
    def split_by_semantics(self, text: str) -> List[str]:
        """Split by semantic cues when headings aren't present."""
        paragraphs = [
            p.strip() for p in text.split("\n\n")
            if len(p.strip()) >= self.config.min_paragraph_length
        ]
        
        sections = []
        buffer = []
        
        for para in paragraphs:
            lower = para.lower()
            
            # Check if paragraph contains semantic cues
            if any(cue in lower for cue in self.config.semantic_cues):
                if buffer:
                    sections.append(" ".join(buffer))
                buffer = [para]
            else:
                buffer.append(para)
        
        if buffer:
            sections.append(" ".join(buffer))
        
        return sections
    
    def split_document(self, text: str) -> List[Dict[str, str]]:
        """
        Split document using heading detection, fall back to semantic split.
        
        Args:
            text: Document text
            
        Returns:
            List of sections with heading and content
        """
        # Try heading-based split first
        sections = self.split_by_headings(text)
        
        # If we got meaningful sections, use them
        if len(sections) > 1:
            return sections
        
        # Otherwise, use semantic splitting
        semantic_sections = self.split_by_semantics(text)
        
        return [
            {
                "heading": f"{self.config.semantic_section_prefix}_{i}",
                "content": content
            }
            for i, content in enumerate(semantic_sections)
        ]
    
    def process_corpus(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process entire corpus into sections.
        
        Args:
            documents: List of document dicts with 'text' field
            
        Returns:
            List of section dicts with doc_id, title, heading, content
        """
        from tqdm import tqdm
        
        all_sections = []
        
        for doc_id, doc in enumerate(tqdm(documents, desc="Splitting sections")):
            text = doc.get("text", "")
            title = doc.get("title", "Untitled")
            
            sections = self.split_document(text)
            
            for section in sections:
                all_sections.append({
                    "doc_id": doc_id,
                    "title": title,
                    "heading": section["heading"],
                    "section": section["content"]
                })
        
        return all_sections


# Save point - will continue with classification and vector DB components
