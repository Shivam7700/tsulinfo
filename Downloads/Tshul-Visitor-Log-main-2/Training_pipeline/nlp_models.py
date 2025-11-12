"""
Modular NLP Model Handlers
Each model type is independent and can be imported separately
"""

import torch
import streamlit as st
from transformers import pipeline
from typing import List, Dict


class SentimentAnalyzer:
    """Sentiment Analysis - Optimized for PyTorch"""
    
    @staticmethod
    @st.cache_resource
    def load_model():
        device = 0 if torch.cuda.is_available() else -1
        return pipeline(
            "sentiment-analysis",
            model="nlptown/bert-base-multilingual-uncased-sentiment",
            device=device,
            framework="pt",  #PyTorch
            truncation=True,
            max_length=512,
            batch_size = 8
        )
    
    def __init__(self):
        self.model = self.load_model()
    
    def analyze_batch(self, texts: List[str]) -> List[Dict]:
        """Analyze sentiment for batch of texts"""
        if not texts:
            return []
        
        results = self.model(texts)
        formatted = []
        
        for result in results:
            stars = int(result['label'].split()[0])
            
            # Fixed Hindi text encoding
            if stars >= 4:
                category = "सकारात्मक (Positive)"
            elif stars == 3:
                category = "तटस्थ (Neutral)"
            else:
                category = "नकारात्मक (Negative)"
            
            formatted.append({
                "raw_label": result['label'],
                "category": category,
                "stars": stars,
                "confidence": round(result['score'], 4)
            })
        
        return formatted


class FastMultilingualClassifier:
    """
    Fast Multilingual Zero-Shot Classification
    Uses Facebook's BART model for reliable zero-shot classification
    Supports multilingual + code-mixed text (English + Nepali)
    """
    
    @staticmethod
    @st.cache_resource
    def load_model():
        device = 0 if torch.cuda.is_available() else -1
        
        # Using facebook/bart-large-mnli - standard for zero-shot
        # For faster performance, can switch to distilbart
        return pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
            device=device,
            framework="pt",  # Explicitly use PyTorch
            truncation=True,
            max_length=512,
            batch_size = 8
        )
    
    def __init__(self):
        self.model = self.load_model()
    
    def classify_batch(self, texts: List[str], categories: List[str]) -> List[Dict]:
        """
        Classify batch of texts against categories
        Processes texts efficiently with proper batching
        """
        if not texts or not categories:
            return [{"top_category": "", "top_score": 0, "labels": [], "scores": []} 
                   for _ in texts]
        
        try:
            # Process batch with proper error handling
            results = self.model(texts, categories, multi_label=False)
            
            # Handle single text vs batch
            if not isinstance(results, list):
                results = [results]
            
            formatted = []
            for result in results:
                formatted.append({
                    "labels": result['labels'],
                    "scores": [round(score, 4) for score in result['scores']],
                    "top_category": result['labels'][0],
                    "top_score": round(result['scores'][0], 4)
                })
            
            return formatted
        
        except Exception as e:
            st.warning(f"Classification error: {str(e)}")
            return [{"top_category": "", "top_score": 0, "labels": [], "scores": []} 
                   for _ in texts]


class NamedEntityRecognizer:
    """Named Entity Recognition - Optimized for PyTorch"""
    
    @staticmethod
    @st.cache_resource
    def load_model():
        device = 0 if torch.cuda.is_available() else -1
        return pipeline(
            "ner",
            model="Davlan/xlm-roberta-base-ner-hrl",
            grouped_entities=True,
            device=device,
            framework="pt",
            aggregation_strategy="simple" # Explicitly use PyTorch
            
        )
    
    def __init__(self):
        self.model = self.load_model()
    
    def extract_batch(self, texts: List[str]) -> List[List[Dict]]:
        """Extract entities from batch of texts"""
        if not texts:
            return []
        
        all_entities = []
        for text in texts:
            try:
                entities = self.model(text)
                formatted = []
                
                for entity in entities:
                    formatted.append({
                        "text": entity['word'],
                        "type": entity['entity_group'],
                        "confidence": round(entity['score'], 4)
                    })
                
                all_entities.append(formatted)
            except Exception as e:
                st.warning(f"NER error: {str(e)}")
                all_entities.append([])
        
        return all_entities


class GPUUtil:
    """GPU Utility for monitoring and configuration"""
    
    @staticmethod
    def get_gpu_info() -> Dict:
        """Get GPU availability and info"""
        cuda_available = torch.cuda.is_available()
        
        info = {
            "available": cuda_available,
            "device_name": torch.cuda.get_device_name(0) if cuda_available else "CPU",
            "device_count": torch.cuda.device_count() if cuda_available else 0,
        }
        
        if cuda_available:
            info["memory_allocated"] = torch.cuda.memory_allocated() / 1e9  # GB
            info["memory_reserved"] = torch.cuda.memory_reserved() / 1e9  # GB
        
        return info
    
    @staticmethod
    def clear_cache():
        """Clear GPU cache"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    @staticmethod
    def set_seed(seed: int = 42):
        """Set random seed for reproducibility"""
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)