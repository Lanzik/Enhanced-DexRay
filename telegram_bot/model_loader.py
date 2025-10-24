"""
Model Loader for DexRay Telegram Bot
Handles loading and managing trained models
"""
import os
import pickle
import logging
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict, Any

import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import LabelEncoder

from config import Config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelLoader:
    """Handles loading and managing DexRay models"""
    
    def __init__(self):
        self.binary_model = None
        self.family_model = None
        self.family_encoder = None
        self.models_loaded = False
        
        # Model metadata
        self.binary_classes = ['Goodware', 'Malware']
        self.family_classes = []
        
    def load_models(self) -> bool:
        """Load all required models"""
        try:
            logger.info("🔄 Loading DexRay models...")
            
            # Load binary model
            if not self._load_binary_model():
                return False
                
            # Load family model and encoder
            if not self._load_family_model():
                return False
                
            self.models_loaded = True
            logger.info("✅ All models loaded successfully!")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error loading models: {str(e)}")
            return False
    
    def _load_binary_model(self) -> bool:
        """Load binary classification model"""
        try:
            if not Config.BINARY_MODEL_PATH.exists():
                logger.error(f"❌ Binary model not found: {Config.BINARY_MODEL_PATH}")
                return False
                
            # Try loading as .keras first, then as .h5
            try:
                self.binary_model = keras.models.load_model(Config.BINARY_MODEL_PATH)
            except Exception as e:
                logger.warning(f"Failed to load as .keras, trying as .h5: {str(e)}")
                # Load as HDF5 format
                self.binary_model = keras.models.load_model(str(Config.BINARY_MODEL_PATH), compile=False)
                # Recompile the model
                from tensorflow.keras.optimizers import Adam
                self.binary_model.compile(
                    optimizer=Adam(learning_rate=0.0005),
                    loss='binary_crossentropy',
                    metrics=['accuracy']
                )
            logger.info(f"✅ Binary model loaded: {Config.BINARY_MODEL_PATH}")
            
            # Print model summary
            logger.info(f"📊 Binary model parameters: {self.binary_model.count_params():,}")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Error loading binary model: {str(e)}")
            return False
    
    def _load_family_model(self) -> bool:
        """Load family classification model and encoder"""
        try:
            # Load family model
            if not Config.FAMILY_MODEL_PATH.exists():
                logger.error(f"❌ Family model not found: {Config.FAMILY_MODEL_PATH}")
                return False
                
            self.family_model = keras.models.load_model(Config.FAMILY_MODEL_PATH)
            logger.info(f"✅ Family model loaded: {Config.FAMILY_MODEL_PATH}")
            
            # Load label encoder
            if not Config.FAMILY_ENCODER_PATH.exists():
                logger.error(f"❌ Family encoder not found: {Config.FAMILY_ENCODER_PATH}")
                return False
                
            with open(Config.FAMILY_ENCODER_PATH, 'rb') as f:
                self.family_encoder = pickle.load(f)
                
            self.family_classes = list(self.family_encoder.classes_)
            logger.info(f"✅ Family encoder loaded with {len(self.family_classes)} classes")
            logger.info(f"📋 Family classes: {self.family_classes}")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Error loading family model: {str(e)}")
            return False
    
    def predict_binary(self, features: np.ndarray) -> Dict[str, Any]:
        """Predict binary classification (malware/goodware)"""
        if not self.models_loaded or self.binary_model is None:
            raise RuntimeError("Binary model not loaded")
            
        try:
            # Make prediction
            prediction = self.binary_model.predict(features, verbose=0)
            probability = float(prediction[0][0])
            
            # Determine class
            is_malware = probability > 0.5
            predicted_class = 'Malware' if is_malware else 'Goodware'
            confidence = probability if is_malware else (1 - probability)
            
            result = {
                'class': predicted_class,
                'confidence': float(confidence),
                'probability': float(probability),
                'is_malware': is_malware
            }
            
            logger.info(f"🔍 Binary prediction: {predicted_class} ({confidence:.2%})")
            return result
            
        except Exception as e:
            logger.error(f"❌ Error in binary prediction: {str(e)}")
            raise
    
    def predict_family(self, features: np.ndarray) -> Dict[str, Any]:
        """Predict malware family classification"""
        if not self.models_loaded or self.family_model is None:
            raise RuntimeError("Family model not loaded")
            
        try:
            # Make prediction
            predictions = self.family_model.predict(features, verbose=0)
            probabilities = predictions[0]
            
            # Get top predictions
            top_indices = np.argsort(probabilities)[::-1][:3]  # Top 3
            
            results = []
            for i, idx in enumerate(top_indices):
                family_name = self.family_classes[idx]
                confidence = float(probabilities[idx])
                
                results.append({
                    'rank': i + 1,
                    'family': family_name,
                    'confidence': confidence
                })
            
            # Main prediction
            main_result = {
                'predicted_family': results[0]['family'],
                'confidence': results[0]['confidence'],
                'top_predictions': results,
                'all_probabilities': probabilities.tolist()
            }
            
            logger.info(f"🏷️ Family prediction: {results[0]['family']} ({results[0]['confidence']:.2%})")
            return main_result
            
        except Exception as e:
            logger.error(f"❌ Error in family prediction: {str(e)}")
            raise
    
    def predict_complete(self, binary_features: np.ndarray, family_features: np.ndarray = None) -> Dict[str, Any]:
        """Complete prediction using both models with appropriate features"""
        if not self.models_loaded:
            raise RuntimeError("Models not loaded")
            
        try:
            # Binary prediction with 32000 features
            binary_result = self.predict_binary(binary_features)
            
            result = {
                'binary': binary_result,
                'family': None,
                'analysis_type': 'binary_only'
            }
            
            # If malware detected, run family classification
            if binary_result['is_malware'] and family_features is not None:
                try:
                    family_result = self.predict_family(family_features)
                    result['family'] = family_result
                    result['analysis_type'] = 'complete'
                    logger.info("✅ Complete analysis performed")
                except Exception as e:
                    logger.warning(f"⚠️ Family prediction failed: {str(e)}")
                    result['analysis_type'] = 'binary_only'
            else:
                logger.info("ℹ️ Goodware detected - skipping family analysis")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ Error in complete prediction: {str(e)}")
            raise
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about loaded models"""
        if not self.models_loaded:
            return {'loaded': False}
            
        return {
            'loaded': True,
            'binary_model': {
                'parameters': self.binary_model.count_params() if self.binary_model else 0,
                'classes': self.binary_classes
            },
            'family_model': {
                'parameters': self.family_model.count_params() if self.family_model else 0,
                'classes': self.family_classes,
                'num_classes': len(self.family_classes)
            }
        }

# Global model loader instance
model_loader = ModelLoader()

def initialize_models() -> bool:
    """Initialize models on startup"""
    return model_loader.load_models()

def get_model_loader() -> ModelLoader:
    """Get the global model loader instance"""
    return model_loader
