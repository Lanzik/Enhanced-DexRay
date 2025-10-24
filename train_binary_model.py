#!/usr/bin/env python3
"""
DexRay Binary Classification Model Trainer

آموزش مدل طبقه‌بندی باینری (بدافزار در مقابل نرم‌افزار خوب)
- استفاده از معماری Conv1D اصلی DexRay
- پردازش کامل دیتاست APK
"""

import os
import sys
import json
import numpy as np
import tensorflow as tf
from pathlib import Path
from PIL import Image
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Dense, Flatten, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical
from datetime import datetime
import pickle

class BinaryModelTrainer:
    def __init__(self, config_path="config/original_dexray_config.json"):
        """Initialize binary model trainer"""
        self.config_path = config_path
        self.load_config()
        self.setup_directories()
        
        print("🔬 DexRay Binary Classification Model Trainer")
        print("=" * 60)
        print("📋 Training Process:")
        print("   🎯 Binary Classification (Malware vs Goodware)")
        print("   🏗️ Conv1D Architecture with Feature Extraction")
        print("   📊 Complete Dataset Processing")
        print("=" * 60)
        
    def load_config(self):
        """Load configuration"""
        try:
            with open(self.config_path, 'r') as f:
                self.config = json.load(f)
        except FileNotFoundError:
            print(f"❌ Config file not found: {self.config_path}")
            sys.exit(1)
    
    def setup_directories(self):
        """Create necessary directories"""
        Path("models").mkdir(exist_ok=True)
        Path("family_models").mkdir(exist_ok=True)
        Path("results").mkdir(exist_ok=True)
        Path("family_results").mkdir(exist_ok=True)
    
    def get_all_apk_files(self):
        """Get all APK files for binary classification"""
        print(f"\n📁 Scanning ALL APK files for binary classification...")
        
        malware_dir = Path("data/raw_apks/malware")
        goodware_dir = Path("data/raw_apks/goodware")
        
        all_files = []
        
        # Get malware files
        malware_files = list(malware_dir.glob("*.apk"))
        for apk_file in malware_files:
            all_files.append({
                'file_path': str(apk_file),
                'file_name': apk_file.name,
                'label': 'malware',
                'binary_label': 1
            })
        
        # Get goodware files
        goodware_files = list(goodware_dir.glob("*.apk"))
        for apk_file in goodware_files:
            all_files.append({
                'file_path': str(apk_file),
                'file_name': apk_file.name,
                'label': 'goodware',
                'binary_label': 0
            })
        
        df = pd.DataFrame(all_files)
        
        print(f"✅ Found {len(df)} total APK files:")
        print(f"   🦠 Malware: {len(malware_files)}")
        print(f"   ✅ Goodware: {len(goodware_files)}")
        
        return df
    
    def get_family_labeled_files(self):
        """Get malware files with family labels"""
        print(f"\n🏷️ Scanning malware files with family labels...")
        
        labels_file = "../family_classification/malware_families.labels"
        
        if not Path(labels_file).exists():
            print(f"❌ Labels file not found: {labels_file}")
            return None
        
        available_samples = []
        apk_dir = Path("data/raw_apks/malware")
        
        # Get all available APK files
        apk_files = {f.stem.lower(): f.name for f in apk_dir.glob("*.apk")}
        
        # Read labels and match with available files
        with open(labels_file, 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    hash_name = parts[0].strip().lower()
                    family = parts[1].strip()
                    
                    # Skip SINGLETON entries
                    if not family.startswith('SINGLETON:') and hash_name in apk_files:
                        available_samples.append({
                            'hash': hash_name,
                            'family': family,
                            'apk_file': apk_files[hash_name],
                            'file_path': f"data/raw_apks/malware/{apk_files[hash_name]}"
                        })
        
        df = pd.DataFrame(available_samples)
        
        if len(df) > 0:
            family_counts = df['family'].value_counts()
            print(f"✅ Found {len(df)} malware files with family labels:")
            print(f"   📊 Families: {len(family_counts)}")
            for family, count in family_counts.items():
                print(f"     {family}: {count} samples")
        
        return df
    
    def apk_to_image(self, apk_path):
        """Convert APK to grayscale image"""
        try:
            with open(apk_path, 'rb') as f:
                apk_bytes = f.read()
            
            img_size = self.config['preprocessing']['image_size']
            total_pixels = img_size * img_size
            
            if len(apk_bytes) > total_pixels:
                apk_bytes = apk_bytes[:total_pixels]
            else:
                apk_bytes = apk_bytes + b'\x00' * (total_pixels - len(apk_bytes))
            
            img_array = np.frombuffer(apk_bytes, dtype=np.uint8)
            img_array = img_array.reshape((img_size, img_size))
            
            return img_array
            
        except Exception as e:
            print(f"❌ Error converting {apk_path}: {e}")
            return None
    
    def preprocess_image(self, img_array):
        """Preprocess image for model input"""
        img_flattened = img_array.flatten().reshape(-1, 1)
        img_normalized = img_flattened.astype(np.float32) / 255.0
        return img_normalized
    
    def load_binary_data(self, df, max_samples_per_class=None):
        """Load data for binary classification"""
        print(f"\n🖼️ Loading data for binary classification...")
        
        if max_samples_per_class:
            # Balance dataset
            malware_samples = df[df['binary_label'] == 1].sample(
                min(max_samples_per_class, len(df[df['binary_label'] == 1])), 
                random_state=42
            )
            goodware_samples = df[df['binary_label'] == 0].sample(
                min(max_samples_per_class, len(df[df['binary_label'] == 0])), 
                random_state=42
            )
            df_balanced = pd.concat([malware_samples, goodware_samples], ignore_index=True)
            print(f"📊 Using balanced dataset: {len(df_balanced)} samples")
        else:
            df_balanced = df
            print(f"📊 Using all data: {len(df_balanced)} samples")
        
        images = []
        labels = []
        
        for idx, row in df_balanced.iterrows():
            apk_path = row['file_path']
            binary_label = row['binary_label']
            
            img_array = self.apk_to_image(apk_path)
            if img_array is not None:
                img_processed = self.preprocess_image(img_array)
                images.append(img_processed)
                labels.append(binary_label)
                
                if len(images) % 50 == 0:
                    print(f"   Loaded {len(images)} images...")
        
        if len(images) == 0:
            print("❌ No images loaded!")
            return None, None
        
        images = np.array(images)
        labels = np.array(labels)
        
        print(f"✅ Loaded {len(images)} images for binary classification")
        print(f"   🦠 Malware: {np.sum(labels == 1)}")
        print(f"   ✅ Goodware: {np.sum(labels == 0)}")
        
        return images, labels
    
    def load_family_data(self, df, max_per_family=10, min_per_family=2):
        """Load data for family classification"""
        print(f"\n🖼️ Loading data for family classification...")
        
        # Filter families with enough samples
        family_counts = df['family'].value_counts()
        valid_families = family_counts[family_counts >= min_per_family].index
        
        print(f"📊 Filtering families with at least {min_per_family} samples:")
        print(f"   Total families: {len(family_counts)}")
        print(f"   Valid families: {len(valid_families)}")
        
        # Balance families
        balanced_samples = []
        
        for family in valid_families:
            family_samples = df[df['family'] == family]
            samples_to_take = min(len(family_samples), max_per_family)
            selected_samples = family_samples.sample(samples_to_take, random_state=42)
            balanced_samples.append(selected_samples)
            print(f"   {family}: {len(selected_samples)} samples")
        
        df_balanced = pd.concat(balanced_samples, ignore_index=True)
        
        images = []
        labels = []
        
        for idx, row in df_balanced.iterrows():
            apk_path = row['file_path']
            family = row['family']
            
            img_array = self.apk_to_image(apk_path)
            if img_array is not None:
                img_processed = self.preprocess_image(img_array)
                images.append(img_processed)
                labels.append(family)
                
                if len(images) % 10 == 0:
                    print(f"   Loaded {len(images)} images...")
        
        if len(images) == 0:
            print("❌ No images loaded!")
            return None, None, None
        
        images = np.array(images)
        
        # Encode labels
        label_encoder = LabelEncoder()
        labels_encoded = label_encoder.fit_transform(labels)
        labels_categorical = to_categorical(labels_encoded)
        
        print(f"✅ Loaded {len(images)} images for {len(label_encoder.classes_)} families")
        
        return images, labels_categorical, label_encoder
    
    def create_binary_model(self, input_shape):
        """Create binary classification model (original DexRay)"""
        model = Sequential([
            Conv1D(filters=64, kernel_size=12, activation='relu', input_shape=input_shape),
            MaxPooling1D(pool_size=4),
            Dropout(0.2),
            
            Conv1D(filters=128, kernel_size=8, activation='relu'),
            MaxPooling1D(pool_size=4),
            Dropout(0.2),
            
            Conv1D(filters=256, kernel_size=4, activation='relu'),
            MaxPooling1D(pool_size=2),
            Dropout(0.3),
            
            Flatten(),
            Dense(512, activation='relu'),
            Dropout(0.5),
            Dense(256, activation='relu'),
            Dropout(0.4),
            Dense(1, activation='sigmoid')  # Binary classification
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.0005),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"🏗️ Binary classification model created")
        print(f"   Input shape: {input_shape}")
        print(f"   Parameters: {model.count_params():,}")
        
        return model
    
    def create_family_model(self, input_shape, num_classes):
        """Create family classification model - simplified for small datasets"""
        model = Sequential([
            Conv1D(filters=32, kernel_size=12, activation='relu', input_shape=input_shape),
            MaxPooling1D(pool_size=4),
            Dropout(0.3),
            
            Conv1D(filters=64, kernel_size=8, activation='relu'),
            MaxPooling1D(pool_size=4),
            Dropout(0.3),
            
            Flatten(),
            Dense(128, activation='relu'),
            Dropout(0.5),
            
            Dense(64, activation='relu'),
            Dropout(0.4),
            
            Dense(num_classes, activation='softmax')  # Multi-class classification
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.0005),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"🏗️ Family classification model created")
        print(f"   Input shape: {input_shape}")
        print(f"   Classes: {num_classes}")
        print(f"   Parameters: {model.count_params():,}")
        
        return model
    
    def train_binary_model(self, model, X_train, y_train, X_val, y_val, epochs=100):
        """Train binary classification model"""
        print(f"\n🎯 Training binary classification model for {epochs} epochs...")
        
        callbacks = [
            EarlyStopping(
                monitor='val_accuracy',
                patience=20,
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                filepath='models/complete_binary_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=8,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        history = model.fit(
            X_train, y_train,
            batch_size=16,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        print(f"✅ Binary model training completed!")
        return history
    
    def train_family_model(self, model, X_train, y_train, X_val, y_val, label_encoder, epochs=100):
        """Train family classification model"""
        print(f"\n🎯 Training family classification model for {epochs} epochs...")
        
        callbacks = [
            EarlyStopping(
                monitor='val_accuracy',
                patience=25,
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                filepath='family_models/complete_family_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=10,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        history = model.fit(
            X_train, y_train,
            batch_size=8,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        # Save label encoder
        with open('family_models/complete_family_label_encoder.pkl', 'wb') as f:
            pickle.dump(label_encoder, f)
        
        print(f"✅ Family model training completed!")
        return history
    
    def evaluate_binary_model(self, model, X_test, y_test):
        """Evaluate binary classification model"""
        print(f"\n📊 Evaluating binary classification model...")
        
        y_pred_proba = model.predict(X_test, verbose=0)
        y_pred = (y_pred_proba > 0.5).astype(int).flatten()
        
        test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
        
        print(f"📈 Binary Model Results:")
        print(f"   Accuracy: {test_accuracy:.4f}")
        print(f"   Loss: {test_loss:.4f}")
        
        print(f"\n📋 Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['Goodware', 'Malware']))
        
        print(f"\n🎯 Confusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(f"   True Negatives (Goodware): {cm[0,0]}")
        print(f"   False Positives: {cm[0,1]}")
        print(f"   False Negatives: {cm[1,0]}")
        print(f"   True Positives (Malware): {cm[1,1]}")
        
        # Save results
        results = {
            'accuracy': float(test_accuracy),
            'loss': float(test_loss),
            'confusion_matrix': cm.tolist(),
            'timestamp': datetime.now().isoformat()
        }
        
        with open('results/complete_binary_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        return results
    
    def evaluate_family_model(self, model, X_test, y_test, label_encoder):
        """Evaluate family classification model"""
        print(f"\n📊 Evaluating family classification model...")
        
        y_pred_proba = model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
        y_true = np.argmax(y_test, axis=1)
        
        test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
        
        print(f"📈 Family Model Results:")
        print(f"   Accuracy: {test_accuracy:.4f}")
        print(f"   Loss: {test_loss:.4f}")
        
        class_names = label_encoder.classes_
        
        # Get unique classes in predictions and true labels
        unique_true = np.unique(y_true)
        unique_pred = np.unique(y_pred)
        all_unique = np.unique(np.concatenate([unique_true, unique_pred]))
        
        # Create labels list for only classes that appear in test set
        labels_in_test = [i for i in all_unique if i < len(class_names)]
        target_names_filtered = [class_names[i] for i in labels_in_test]
        
        print(f"\n📋 Classification Report:")
        if len(labels_in_test) > 1:
            print(classification_report(y_true, y_pred, labels=labels_in_test, target_names=target_names_filtered, zero_division=0))
        else:
            print(f"⚠️ Only one class in test set: {target_names_filtered[0] if target_names_filtered else 'Unknown'}")
            print(f"   Test accuracy: {test_accuracy:.4f}")
        
        print(f"\n🏷️ Family distribution in test set:")
        for i in labels_in_test:
            family_name = class_names[i] if i < len(class_names) else f"Unknown_{i}"
            count_true = np.sum(y_true == i)
            count_pred = np.sum(y_pred == i)
            print(f"   {family_name}: {count_true} true, {count_pred} predicted")
        
        # Save results
        results = {
            'accuracy': float(test_accuracy),
            'loss': float(test_loss),
            'families': class_names.tolist(),
            'num_families': len(class_names),
            'timestamp': datetime.now().isoformat()
        }
        
        with open('family_results/complete_family_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        return results
    
    def run_complete_pipeline(self, epochs=100, max_binary_samples=None, max_family_samples=10):
        """Run complete DexRay pipeline"""
        try:
            print("🚀 Starting Complete DexRay Pipeline")
            
            # Step 1: Binary Classification
            print(f"\n" + "="*60)
            print("1️⃣ BINARY CLASSIFICATION (Malware vs Goodware)")
            print("="*60)
            
            # Get all APK files
            all_df = self.get_all_apk_files()
            
            # Load binary data
            binary_images, binary_labels = self.load_binary_data(all_df, max_binary_samples)
            
            if binary_images is None:
                return
            
            # Split binary data (80% train, 10% val, 10% test)
            X_train_bin, X_temp_bin, y_train_bin, y_temp_bin = train_test_split(
                binary_images, binary_labels, test_size=0.2, random_state=42, stratify=binary_labels
            )
            
            X_val_bin, X_test_bin, y_val_bin, y_test_bin = train_test_split(
                X_temp_bin, y_temp_bin, test_size=0.5, random_state=42, stratify=y_temp_bin
            )
            
            print(f"\n📊 Binary data splits:")
            print(f"   Training: {len(X_train_bin)} samples")
            print(f"   Validation: {len(X_val_bin)} samples")
            print(f"   Test: {len(X_test_bin)} samples")
            
            # Create and train binary model
            input_shape = (X_train_bin.shape[1], X_train_bin.shape[2])
            binary_model = self.create_binary_model(input_shape)
            binary_history = self.train_binary_model(
                binary_model, X_train_bin, y_train_bin, X_val_bin, y_val_bin, epochs
            )
            
            # Evaluate binary model
            binary_results = self.evaluate_binary_model(binary_model, X_test_bin, y_test_bin)
            
            # Step 2: Family Classification
            print(f"\n" + "="*60)
            print("2️⃣ FAMILY CLASSIFICATION (Malware families)")
            print("="*60)
            
            # Get family labeled files
            family_df = self.get_family_labeled_files()
            
            if family_df is None or len(family_df) == 0:
                print("❌ No family labeled data available")
                return
            
            # Load family data with better filtering
            family_images, family_labels, family_encoder = self.load_family_data(
                family_df, max_per_family=max_family_samples, min_per_family=1
            )
            
            if family_images is None:
                return
            
            # Split family data (80% train, 10% val, 10% test)
            X_train_fam, X_temp_fam, y_train_fam, y_temp_fam = train_test_split(
                family_images, family_labels, test_size=0.2, random_state=42
            )
            
            X_val_fam, X_test_fam, y_val_fam, y_test_fam = train_test_split(
                X_temp_fam, y_temp_fam, test_size=0.5, random_state=42
            )
            
            print(f"\n📊 Family data splits:")
            print(f"   Training: {len(X_train_fam)} samples")
            print(f"   Validation: {len(X_val_fam)} samples")
            print(f"   Test: {len(X_test_fam)} samples")
            
            # Create and train family model
            input_shape = (X_train_fam.shape[1], X_train_fam.shape[2])
            num_classes = family_labels.shape[1]
            family_model = self.create_family_model(input_shape, num_classes)
            family_history = self.train_family_model(
                family_model, X_train_fam, y_train_fam, X_val_fam, y_val_fam, family_encoder, epochs
            )
            
            # Evaluate family model
            family_results = self.evaluate_family_model(
                family_model, X_test_fam, y_test_fam, family_encoder
            )
            
            # Final Summary
            print(f"\n" + "="*60)
            print("🎉 COMPLETE PIPELINE RESULTS")
            print("="*60)
            print(f"📊 Binary Classification:")
            print(f"   Accuracy: {binary_results['accuracy']:.4f}")
            print(f"   Model: models/complete_binary_model.h5")
            
            print(f"\n🏷️ Family Classification:")
            print(f"   Accuracy: {family_results['accuracy']:.4f}")
            print(f"   Families: {family_results['num_families']}")
            print(f"   Model: family_models/complete_family_model.h5")
            print(f"   Encoder: family_models/complete_family_label_encoder.pkl")
            
        except Exception as e:
            print(f"❌ Pipeline failed: {e}")
            raise

def main():
    """Main function"""
    trainer = BinaryModelTrainer()
    
    # Run binary model training
    trainer.run_complete_pipeline(
        epochs=100,
        max_binary_samples=None,  # Use all data for binary classification
        max_family_samples=10     # Limit family samples for balance
    )

if __name__ == "__main__":
    main()
