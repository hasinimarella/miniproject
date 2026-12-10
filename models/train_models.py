# Government Hospital Sentiment Analysis System - Model Training Scripts
# Use this file to train models locally with your hospital data

import json
import pickle
import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
import os

class GovernmentHospitalModelTrainer:
    """Train all models for government hospital sentiment analysis"""
    
    def __init__(self, data_folder='data'):
        self.data_folder = data_folder
        self.scaler = StandardScaler()
        
    def load_hospital_data(self):
        """Load all hospital data from JSON files"""
        try:
            with open(f'{self.data_folder}/sample_reviews.json', 'r', encoding='utf-8') as f:
                self.reviews = json.load(f)['reviews']
            
            with open(f'{self.data_folder}/doctor_metrics.json', 'r', encoding='utf-8') as f:
                self.doctors = json.load(f)['doctors']
            
            with open(f'{self.data_folder}/complaints_database.json', 'r', encoding='utf-8') as f:
                self.complaints = json.load(f)['complaints']
            
            with open(f'{self.data_folder}/facility_data.json', 'r', encoding='utf-8') as f:
                self.facilities = json.load(f)['facilities']
            
            print("✓ Data loaded successfully")
        except FileNotFoundError as e:
            print(f"✗ Error loading data: {e}")
    
    def train_burnout_predictor(self):
        """Train burnout risk prediction model"""
        print("\n[Training] Burnout Predictor Model...")
        
        X = []
        y = []
        
        for doctor in self.doctors:
            features = [
                doctor['consultation_time_avg'],
                doctor['complaints_count'],
                doctor['duty_hours_weekly'],
                doctor['sick_leave_count_annual'],
                doctor['patient_satisfaction']
            ]
            X.append(features)
            y.append(doctor['burnout_score'])
        
        X = np.array(X)
        y = np.array(y)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train gradient boosting model
        self.burnout_model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42
        )
        
        # Convert continuous burnout_score to binary classification (LOW/HIGH risk)
        y_binary = (y > 50).astype(int)
        self.burnout_model.fit(X_scaled, y_binary)
        
        # Save model
        os.makedirs('models', exist_ok=True)
        with open('models/burnout_predictor.pkl', 'wb') as f:
            pickle.dump({
                'model': self.burnout_model,
                'scaler': self.scaler
            }, f)
        
        print("✓ Burnout predictor trained and saved")
        return self.burnout_model
    
    def train_issue_clustering_model(self):
        """Train issue clustering model for complaint grouping"""
        print("\n[Training] Issue Clustering Model...")
        
        # Extract complaint descriptions
        complaint_texts = [c['description'] for c in self.complaints]
        
        # TF-IDF vectorization
        vectorizer = TfidfVectorizer(max_features=100, ngram_range=(1, 2))
        tfidf_matrix = vectorizer.fit_transform(complaint_texts)
        
        # Train KMeans
        self.clustering_model = KMeans(n_clusters=5, random_state=42, n_init=10)
        self.clustering_model.fit(tfidf_matrix)
        
        # Save model
        with open('models/issue_clustering_model.pkl', 'wb') as f:
            pickle.dump({
                'model': self.clustering_model,
                'vectorizer': vectorizer
            }, f)
        
        print("✓ Issue clustering model trained and saved")
        return self.clustering_model
    
    def train_complaint_classifier(self):
        """Train complaint category classifier"""
        print("\n[Training] Complaint Classifier Model...")
        
        X = []
        y = []
        
        for complaint in self.complaints:
            X.append(complaint['description'])
            y.append(complaint['category'])
        
        # TF-IDF vectorization
        vectorizer = TfidfVectorizer(max_features=200)
        X_tfidf = vectorizer.fit_transform(X)
        
        # Train classifier
        self.complaint_classifier = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42
        )
        
        # Convert categories to numeric
        categories = list(set(y))
        y_numeric = np.array([categories.index(cat) for cat in y])
        
        self.complaint_classifier.fit(X_tfidf, y_numeric)
        
        # Save model
        with open('models/complaint_classifier.pkl', 'wb') as f:
            pickle.dump({
                'model': self.complaint_classifier,
                'vectorizer': vectorizer,
                'categories': categories
            }, f)
        
        print("✓ Complaint classifier trained and saved")
        return self.complaint_classifier
    
    def train_all_models(self):
        """Train all models"""
        print("=" * 60)
        print("Government Hospital Model Training Pipeline")
        print("=" * 60)
        
        self.load_hospital_data()
        self.train_burnout_predictor()
        self.train_issue_clustering_model()
        self.train_complaint_classifier()
        
        print("\n" + "=" * 60)
        print("✓ All models trained successfully!")
        print("=" * 60)

if __name__ == "__main__":
    trainer = GovernmentHospitalModelTrainer()
    trainer.train_all_models()
    
    print("\nModels available in 'models/' folder:")
    print("  - burnout_predictor.pkl")
    print("  - issue_clustering_model.pkl")
    print("  - complaint_classifier.pkl")
    print("  - model_config.json")
