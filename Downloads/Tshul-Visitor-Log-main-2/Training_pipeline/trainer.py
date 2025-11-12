"""
Multilingual NLP Analysis System
Supports: Nepali, English, Hindi, and code-mixed text
"""

from transformers import pipeline
import pandas as pd
from typing import List, Dict
import warnings
warnings.filterwarnings('ignore')

class MultilingualNLPAnalyzer:
    """
    A comprehensive NLP analyzer supporting sentiment analysis,
    text classification, and named entity recognition.
    """
    
    def __init__(self):
        """Initialize all three models"""
        print("Loading models... This may take a few minutes on first run.")
        
        # 1. Sentiment Analysis Model
        print("📊 Loading Sentiment Analysis model...")
        self.sentiment_analyzer = pipeline(
            "sentiment-analysis",
            model="nlptown/bert-base-multilingual-uncased-sentiment"
        )
        
        # 2. Zero-Shot Classification Model
        print("🏷️  Loading Text Classification model...")
        self.text_classifier = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli"
        )
        
        # 3. Named Entity Recognition Model
        print("👤 Loading NER model...")
        self.ner_analyzer = pipeline(
            "ner",
            model="Davlan/xlm-roberta-base-ner-hrl",
            tokenizer="Davlan/xlm-roberta-base-ner-hrl",
            grouped_entities=True,
            use_fast=False  
        )
        
        print("✅ All models loaded successfully!\n")
    
    def analyze_sentiment(self, text: str) -> Dict:
        """
        Analyze sentiment of the text
        Returns: Dictionary with sentiment label and score
        """
        result = self.sentiment_analyzer(text)[0]
        
        # Map stars to categories
        stars = int(result['label'].split()[0])
        if stars >= 4:
            category = "Positive"
        elif stars == 3:
            category = "Neutral"
        else:
            category = "Negative"
        
        return {
            "raw_label": result['label'],
            "category": category,
            "confidence": round(result['score'], 4)
        }
    
    def classify_text(self, text: str, categories: List[str] = None) -> Dict:
        """
        Classify text into categories using zero-shot learning
        Args:
            text: Input text
            categories: List of possible categories (in Nepali or any language)
        Returns: Dictionary with labels and scores
        """
        if categories is None:
            # Default Nepali categories
            categories = ["राजनीति", "खेलकुद", "प्रविधि", "मनोरञ्जन", "व्यापार"]
        
        result = self.text_classifier(text, categories)
        
        return {
            "labels": result['labels'],
            "scores": [round(score, 4) for score in result['scores']],
            "top_category": result['labels'][0],
            "top_score": round(result['scores'][0], 4)
        }
    
    def extract_entities(self, text: str) -> List[Dict]:
        """
        Extract named entities from text
        Returns: List of entities with type and score
        """
        entities = self.ner_analyzer(text)
        
        formatted_entities = []
        for entity in entities:
            formatted_entities.append({
                "text": entity['word'],
                "type": entity['entity_group'],
                "confidence": round(entity['score'], 4),
                "start": entity.get('start', 0),
                "end": entity.get('end', 0)
            })
        
        return formatted_entities
    
    def analyze_all(self, text: str, categories: List[str] = None) -> Dict:
        """
        Perform all three analyses on the text
        Args:
            text: Input text
            categories: Optional list of categories for classification (in Nepali or any language)
        Returns: Dictionary with all analysis results
        """
        print(f"\n{'='*60}")
        print(f"Analyzing: {text[:100]}..." if len(text) > 100 else f"Analyzing: {text}")
        print(f"{'='*60}")
        
        sentiment = self.analyze_sentiment(text)
        classification = self.classify_text(text, categories)
        entities = self.extract_entities(text)
        
        results = {
            "text": text,
            "sentiment": sentiment,
            "classification": classification,
            "entities": entities
        }
        
        self._print_results(results)
        return results
    
    def _print_results(self, results: Dict):
        """Pretty print the analysis results"""
        print("\n📊 SENTIMENT ANALYSIS")
        print(f"   Category: {results['sentiment']['category']}")
        print(f"   Rating: {results['sentiment']['raw_label']}")
        print(f"   Confidence: {results['sentiment']['confidence']:.2%}")
        
        print("\n🏷️  TEXT CLASSIFICATION")
        print(f"   Top Category: {results['classification']['top_category']}")
        print(f"   Confidence: {results['classification']['top_score']:.2%}")
        print("   All Categories:")
        for label, score in zip(results['classification']['labels'][:3], 
                                results['classification']['scores'][:3]):
            print(f"      • {label}: {score:.2%}")
        
        print("\n👤 NAMED ENTITIES")
        if results['entities']:
            for entity in results['entities']:
                print(f"   • {entity['text']} ({entity['type']}) - {entity['confidence']:.2%}")
        else:
            print("   No entities found")
        
        print(f"\n{'='*60}\n")
    
    def batch_analyze(self, texts: List[str], categories: List[str] = None) -> pd.DataFrame:
        """
        Analyze multiple texts and return results as DataFrame
        Args:
            texts: List of texts to analyze
            categories: Optional list of categories for classification (in Nepali or any language)
        Returns: Pandas DataFrame with all results
        """
        results = []
        
        for i, text in enumerate(texts, 1):
            print(f"\n[{i}/{len(texts)}] Processing...")
            analysis = self.analyze_all(text, categories)
            
            results.append({
                "text": text,
                "sentiment_category": analysis['sentiment']['category'],
                "sentiment_confidence": analysis['sentiment']['confidence'],
                "top_category": analysis['classification']['top_category'],
                "category_confidence": analysis['classification']['top_score'],
                "entities": ", ".join([e['text'] for e in analysis['entities']]),
                "entity_count": len(analysis['entities'])
            })
        
        return pd.DataFrame(results)


# Example usage and testing
if __name__ == "__main__":
    # Initialize analyzer
    analyzer = MultilingualNLPAnalyzer()
    
    # Test samples
    test_texts = [
        "Maile yesto ramro khana kabhi khayeko chhaina. यो एकदम राम्रो छ!",
        "Ram lives in Kathmandu and works at OpenAI. He loves technology.",
        "Modi visited Nepal for a SAARC meeting in Kathmandu.",
        "The movie was terrible. I wasted my money and time.",
        "Cristiano Ronaldo scored an amazing goal for Manchester United!"
    ]
    
    print("\n" + "="*60)
    print("MULTILINGUAL NLP ANALYSIS SYSTEM")
    print("="*60)
    
    # Single text analysis with default Nepali categories
    print("\n🔍 SINGLE TEXT ANALYSIS EXAMPLES (Nepali Categories)\n")
    for text in test_texts[:3]:
        analyzer.analyze_all(text)
    
    # Batch analysis with default Nepali categories
    print("\n📦 BATCH ANALYSIS (Nepali Categories)\n")
    df_results = analyzer.batch_analyze(test_texts)
    
    print("\n📊 RESULTS SUMMARY")
    print(df_results.to_string(index=False))
    
    # Save to CSV
    df_results.to_csv("nlp_analysis_results.csv", index=False)
    print("\n✅ Results saved to 'nlp_analysis_results.csv'")
    
    # Custom Nepali categories example
    print("\n🎯 CUSTOM NEPALI CATEGORIES EXAMPLE")
    custom_text = "The new iPhone has amazing camera features and battery life."
    custom_categories = ["स्मार्टफोन", "ल्यापटप", "गेमिङ", "सामान"]
    analyzer.analyze_all(custom_text, custom_categories)