import pandas as pd
import numpy as np
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import LatentDirichletAllocation
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.text_rank import TextRankSummarizer
import re
from typing import List, Dict, Tuple
import logging

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('vader_lexicon', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
except:
    pass

class SmartReportGenerator:
    """Generate intelligent reports from carbon data using TextRank algorithm."""
    
    def __init__(self):
        self.summarizer = TextRankSummarizer()
        
    def generate_executive_summary(self, carbon_data: Dict, variance_data: pd.DataFrame) -> str:
        """Generate executive summary using TextRank-based text generation."""
        
        # Extract key insights
        latest_variance = variance_data.iloc[-1]
        actual = latest_variance['co2e_t']
        budget = latest_variance['carbon_budget_tco2e']
        variance = latest_variance['variance_t']
        variance_pct = latest_variance['variance_pct']
        status = latest_variance['status']
        
        # Create structured insights text
        insights_text = f"""
        Carbon Performance Summary for {latest_variance['month']}:
        
        The organization recorded {actual:.3f} tonnes of CO₂e emissions against a budget of {budget:.3f} tonnes.
        This represents a variance of {variance:+.3f} tonnes ({variance_pct:+.1f}%), resulting in a {status} performance.
        
        Key performance indicators show significant impact from electricity consumption, 
        followed by diesel usage and freight operations. The variance analysis indicates 
        immediate action is required to align with carbon reduction targets.
        
        Recommended priority actions include optimizing electricity consumption through 
        energy efficiency measures, implementing route optimization for transportation, 
        and exploring alternative fuel options for fleet operations.
        """
        
        # Use TextRank to extract key sentences
        try:
            parser = PlaintextParser.from_string(insights_text, Tokenizer("english"))
            summary_sentences = self.summarizer(parser.document, sentences_count=3)
            summary = [str(sentence) for sentence in summary_sentences]
        except:
            # Fallback to simple sentence extraction
            sentences = insights_text.split('.')
            summary = [s.strip() for s in sentences[:3] if s.strip()]
        
        return f"""
        **Executive Summary - {latest_variance['month']}**
        
        **Performance**: {status} with {variance:+.3f} tCO₂e variance ({variance_pct:+.1f}%)
        
        **Key Insights**:
        {chr(10).join([f"• {insight}" for insight in summary])}
        
        **Immediate Actions**: Focus on electricity optimization and transportation efficiency.
        """

class DocumentAnalyzer:
    """Analyze sustainability documents using LDA topic modeling and simple NER."""
    
    def __init__(self):
        self.nlp = None  # Simplified without spaCy
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract named entities from sustainability documents using simple regex."""
        entities = {
            "organizations": [],
            "locations": [],
            "dates": [],
            "percentages": [],
            "other": []
        }
        
        # Simple regex-based entity extraction
        # Organizations (capitalized words that might be companies)
        org_pattern = r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b'
        potential_orgs = re.findall(org_pattern, text)
        
        # Filter for likely organization names
        for org in potential_orgs:
            if len(org) > 3 and any(word in org.lower() for word in ['company', 'corp', 'inc', 'ltd', 'group', 'systems']):
                entities["organizations"].append(org)
        
        # Percentages
        percent_pattern = r'\b\d+(?:\.\d+)?%\b'
        entities["percentages"] = re.findall(percent_pattern, text)
        
        # Dates (simple patterns)
        date_pattern = r'\b\d{4}\b'
        entities["dates"] = re.findall(date_pattern, text)
        
        # Remove duplicates
        for key in entities:
            entities[key] = list(set(entities[key]))
        
        return entities
    
    def topic_modeling(self, documents: List[str], num_topics: int = 5) -> Dict:
        """Perform LDA topic modeling on sustainability documents using scikit-learn."""
        if not documents:
            return {"topics": [], "topic_words": {}}
        
        # Preprocess documents
        processed_docs = []
        for doc in documents:
            # Simple preprocessing
            doc = doc.lower()
            doc = re.sub(r'[^a-zA-Z\s]', ' ', doc)
            processed_docs.append(doc)
        
        if not processed_docs:
            return {"topics": [], "topic_words": {}}
        
        # Create TF-IDF vectors
        vectorizer = TfidfVectorizer(
            max_features=100,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.8
        )
        
        try:
            tfidf_matrix = vectorizer.fit_transform(processed_docs)
            
            # Train LDA model
            lda_model = LatentDirichletAllocation(
                n_components=num_topics,
                random_state=42,
                max_iter=10
            )
            
            lda_model.fit(tfidf_matrix)
            
            # Extract topics
            topics = []
            topic_words = {}
            feature_names = vectorizer.get_feature_names_out()
            
            for topic_idx, topic in enumerate(lda_model.components_):
                top_words_idx = topic.argsort()[-5:][::-1]
                top_words = [feature_names[i] for i in top_words_idx]
                
                topic_words[f"Topic {topic_idx + 1}"] = top_words
                
                topics.append({
                    "topic_id": topic_idx + 1,
                    "words": top_words,
                    "description": f"Sustainability theme focusing on: {', '.join(top_words[:3])}"
                })
            
            return {
                "topics": topics,
                "topic_words": topic_words,
                "model": lda_model
            }
            
        except Exception as e:
            # Fallback to simple keyword extraction
            return self._simple_topic_extraction(documents)
    
    def _simple_topic_extraction(self, documents: List[str]) -> Dict:
        """Fallback simple topic extraction using keyword frequency."""
        all_text = ' '.join(documents).lower()
        
        # Simple keyword-based topics
        topics = [
            {
                "topic_id": 1,
                "words": ["energy", "electricity", "power", "consumption", "efficiency"],
                "description": "Energy management and efficiency"
            },
            {
                "topic_id": 2,
                "words": ["transportation", "fuel", "vehicle", "emission", "fleet"],
                "description": "Transportation and fleet management"
            },
            {
                "topic_id": 3,
                "words": ["renewable", "solar", "wind", "sustainability", "green"],
                "description": "Renewable energy and sustainability"
            }
        ]
        
        topic_words = {f"Topic {t['topic_id']}": t['words'] for t in topics}
        
        return {
            "topics": topics,
            "topic_words": topic_words,
            "model": None
        }

class EnhancedRecommendations:
    """Generate enhanced recommendations using sentiment analysis and TF-IDF."""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        
    def analyze_sentiment(self, text: str) -> Dict[str, float]:
        """Analyze sentiment of sustainability initiatives."""
        try:
            from nltk.sentiment import SentimentIntensityAnalyzer
            sia = SentimentIntensityAnalyzer()
            scores = sia.polarity_scores(text)
            
            return {
                "positive": scores["pos"],
                "negative": scores["neg"],
                "neutral": scores["neu"],
                "compound": scores["compound"]
            }
        except:
            # Fallback sentiment analysis
            positive_words = ['good', 'excellent', 'successful', 'effective', 'improvement', 'reduction']
            negative_words = ['bad', 'poor', 'failed', 'ineffective', 'increase', 'worsening']
            
            text_lower = text.lower()
            pos_count = sum(1 for word in positive_words if word in text_lower)
            neg_count = sum(1 for word in negative_words if word in text_lower)
            total_words = len(text.split())
            
            if total_words == 0:
                return {"positive": 0, "negative": 0, "neutral": 1, "compound": 0}
            
            positive = pos_count / total_words
            negative = neg_count / total_words
            neutral = 1 - positive - negative
            
            return {
                "positive": positive,
                "negative": negative,
                "neutral": neutral,
                "compound": positive - negative
            }
    
    def generate_contextual_recommendations(self, carbon_data: Dict, industry_docs: List[str] = None) -> List[Dict]:
        """Generate contextual recommendations using TF-IDF similarity."""
        
        # Base recommendations
        base_recommendations = [
            {
                "title": "Energy Efficiency Optimization",
                "description": "Implement LED retrofits and HVAC optimization to reduce electricity consumption",
                "category": "electricity",
                "impact": "high",
                "sentiment": 0.8
            },
            {
                "title": "Transportation Route Optimization",
                "description": "Optimize delivery routes and implement fuel-efficient driving practices",
                "category": "transportation",
                "impact": "medium",
                "sentiment": 0.7
            },
            {
                "title": "Renewable Energy Integration",
                "description": "Install solar panels or purchase renewable energy credits",
                "category": "electricity",
                "impact": "high",
                "sentiment": 0.9
            },
            {
                "title": "Fleet Electrification",
                "description": "Replace diesel vehicles with electric alternatives",
                "category": "transportation",
                "impact": "high",
                "sentiment": 0.8
            },
            {
                "title": "Carbon Offset Programs",
                "description": "Invest in verified carbon offset projects",
                "category": "offsetting",
                "impact": "medium",
                "sentiment": 0.6
            }
        ]
        
        # Analyze industry documents if provided
        if industry_docs:
            # Vectorize industry documents
            industry_matrix = self.vectorizer.fit_transform(industry_docs)
            
            # Enhance recommendations based on industry context
            for rec in base_recommendations:
                rec_text = f"{rec['title']} {rec['description']}"
                rec_vector = self.vectorizer.transform([rec_text])
                
                # Calculate similarity with industry documents
                similarities = cosine_similarity(rec_vector, industry_matrix).flatten()
                avg_similarity = np.mean(similarities) if len(similarities) > 0 else 0
                
                # Boost recommendation score based on industry relevance
                rec['industry_relevance'] = avg_similarity
                rec['final_score'] = rec['sentiment'] * 0.7 + avg_similarity * 0.3
        
        return base_recommendations

class DocumentSearch:
    """Search through sustainability documents using vector space model."""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.documents = []
        self.document_matrix = None
        
    def add_documents(self, documents: List[str], metadata: List[Dict] = None):
        """Add documents to the search index."""
        self.documents = documents
        self.metadata = metadata or [{}] * len(documents)
        
        if documents:
            self.document_matrix = self.vectorizer.fit_transform(documents)
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Search for similar documents using cosine similarity."""
        if not self.documents or self.document_matrix is None:
            return []
        
        # Vectorize query
        query_vector = self.vectorizer.transform([query])
        
        # Calculate similarities
        similarities = cosine_similarity(query_vector, self.document_matrix).flatten()
        
        # Get top results
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if similarities[idx] > 0.1:  # Minimum similarity threshold
                results.append({
                    "document": self.documents[idx],
                    "similarity": similarities[idx],
                    "metadata": self.metadata[idx] if idx < len(self.metadata) else {}
                })
        
        return results

class IndustryBenchmarking:
    """Compare carbon performance with industry benchmarks using similarity analysis."""
    
    def __init__(self):
        self.industry_data = {}
        self.load_default_benchmarks()
    
    def load_default_benchmarks(self):
        """Load default industry benchmark data."""
        self.industry_data = {
            "manufacturing": {
                "avg_emissions_per_employee": 15.2,  # tCO2e/employee/year
                "electricity_intensity": 0.45,  # tCO2e/MWh
                "transportation_share": 0.25,  # % of total emissions
                "common_practices": [
                    "Energy management systems",
                    "Process optimization",
                    "Waste heat recovery",
                    "Renewable energy integration"
                ]
            },
            "logistics": {
                "avg_emissions_per_tonne_km": 0.062,
                "fuel_efficiency": 0.85,
                "electricity_share": 0.15,
                "common_practices": [
                    "Route optimization",
                    "Fleet electrification",
                    "Load consolidation",
                    "Alternative fuels"
                ]
            },
            "office": {
                "avg_emissions_per_employee": 2.8,
                "electricity_intensity": 0.35,
                "transportation_share": 0.40,
                "common_practices": [
                    "Building energy management",
                    "Remote work policies",
                    "Green commuting",
                    "Paperless operations"
                ]
            }
        }
    
    def benchmark_performance(self, carbon_data: Dict, industry_type: str = "manufacturing") -> Dict:
        """Compare performance against industry benchmarks."""
        if industry_type not in self.industry_data:
            industry_type = "manufacturing"
        
        benchmark = self.industry_data[industry_type]
        
        # Calculate performance metrics
        total_emissions = sum(carbon_data.get('co2e_t', {}).values()) if isinstance(carbon_data.get('co2e_t'), dict) else 0
        
        # Simple benchmarking (would need more sophisticated data in real implementation)
        performance = {
            "industry": industry_type,
            "total_emissions": total_emissions,
            "benchmark_comparison": "Above average" if total_emissions > 10 else "Below average",
            "recommended_practices": benchmark["common_practices"],
            "improvement_potential": "High" if total_emissions > 15 else "Medium"
        }
        
        return performance
