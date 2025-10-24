#!/usr/bin/env python3
"""
DexRay Family Classification Model Trainer

آموزش مدل طبقه‌بندی خانواده‌های بدافزار
- استفاده از حداکثر داده‌های موجود
- هدف: دقت 66%+ با حجم بالای داده
- معماری Dense Network بهینه‌شده
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
import pickle

# ML imports
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

# Deep Learning imports
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.regularizers import l2

class FamilyModelTrainer:
    def __init__(self):
        """Initialize family model trainer"""
        print("📊 DexRay Family Classification Model Trainer")
        print("🎯 Goal: 66%+ accuracy with high data volume")
        print("📈 Strategy: 12 families, balanced dataset")
        print("🏗️ Architecture: Dense Network (2312 features)")
        print("=" * 70)
        
        # Create directories
        Path("high_volume_models").mkdir(exist_ok=True)
        Path("high_volume_results").mkdir(exist_ok=True)
        
        # Set seeds
        np.random.seed(42)
        tf.random.set_seed(42)
    
    def load_family_labels(self):
        """Load family labels"""
        families = {}
        label_file = "../family_classification/malware_families.labels"
        
        if Path(label_file).exists():
            with open(label_file, 'r') as f:
                for line in f:
                    if line.strip() and '\t' in line:
                        hash_val, family = line.strip().split('\t', 1)
                        families[hash_val.upper()] = family
        
        return families
    
    def extract_features(self, apk_path):
        """Extract features from APK"""
        try:
            with open(apk_path, 'rb') as f:
                apk_bytes = f.read()
            
            features = []
            
            # 1. Raw bytes from header (first 2048 bytes for more info)
            header = apk_bytes[:2048]
            if len(header) < 2048:
                header = header + b'\x00' * (2048 - len(header))
            
            header_features = np.frombuffer(header, dtype=np.uint8).astype(np.float32) / 255.0
            features.extend(header_features)
            
            # 2. Byte frequency histogram
            if len(apk_bytes) > 0:
                byte_counts = np.bincount(np.frombuffer(apk_bytes, dtype=np.uint8), minlength=256)
                byte_freq = byte_counts.astype(np.float32) / len(apk_bytes)
                features.extend(byte_freq)
            else:
                features.extend([0] * 256)
            
            # 3. Statistical features
            if len(apk_bytes) > 0:
                byte_array = np.frombuffer(apk_bytes, dtype=np.uint8)
                stats = [
                    np.mean(byte_array),
                    np.std(byte_array),
                    np.median(byte_array),
                    len(apk_bytes),
                    np.sum(byte_array == 0) / len(byte_array),
                    np.sum(byte_array == 255) / len(byte_array),
                    np.percentile(byte_array, 25),
                    np.percentile(byte_array, 75)
                ]
            else:
                stats = [0] * 8
            
            features.extend(stats)
            
            return np.array(features, dtype=np.float32)
            
        except Exception as e:
            print(f"❌ Error processing {apk_path}: {e}")
            return None
    
    def create_high_volume_dataset(self):
        """Create high volume dataset using more families and samples"""
        print("📊 Creating high volume dataset...")
        
        # Load families
        families = self.load_family_labels()
        if not families:
            return None, None, None
        
        # Get APK files
        malware_dir = Path("data/raw_apks/malware")
        apk_files = list(malware_dir.glob("*.apk"))
        
        # Match with families
        matched_data = []
        for apk_file in apk_files:
            hash_val = apk_file.stem.upper()
            if hash_val in families:
                family = families[hash_val]
                if not family.startswith("SINGLETON:"):
                    matched_data.append({
                        'file_path': apk_file,
                        'hash': hash_val,
                        'family': family
                    })
        
        print(f"✅ Total non-SINGLETON samples: {len(matched_data)}")
        
        # Analyze families
        family_counts = Counter([item['family'] for item in matched_data])
        
        # High volume strategy: Use more families with lower minimum
        min_samples = 5      # Lower minimum to include more families
        max_samples = 200    # Higher maximum for more data
        target_families = 12 # More families for diversity
        
        # Select families
        selected_families = []
        for family, count in family_counts.most_common():
            if count >= min_samples and len(selected_families) < target_families:
                selected_families.append(family)
        
        print(f"\n📋 Selected {len(selected_families)} families for high volume training:")
        total_expected = 0
        for family in selected_families:
            count = family_counts[family]
            limited_count = min(count, max_samples)
            total_expected += limited_count
            print(f"   {family}: {count} → {limited_count} samples")
        
        print(f"\n📊 Expected total samples: {total_expected}")
        
        # Create high volume dataset
        balanced_data = []
        for family in selected_families:
            family_items = [item for item in matched_data if item['family'] == family]
            
            # Use more samples per family
            if len(family_items) > max_samples:
                np.random.seed(42)
                selected_items = np.random.choice(family_items, max_samples, replace=False)
            else:
                selected_items = family_items
            
            balanced_data.extend(selected_items)
        
        print(f"\n📊 High volume dataset created:")
        print(f"   Total samples: {len(balanced_data)}")
        print(f"   Families: {len(selected_families)}")
        print(f"   Average per family: {len(balanced_data) / len(selected_families):.1f}")
        
        # Calculate balance ratio
        final_counts = Counter([item['family'] for item in balanced_data])
        balance_ratio = min(final_counts.values()) / max(final_counts.values())
        print(f"   Balance ratio: {balance_ratio:.3f}")
        
        # Extract features
        print("\n🔬 Extracting features from high volume dataset...")
        features = []
        labels = []
        
        for i, item in enumerate(balanced_data):
            if i % 200 == 0:
                print(f"   Processed {i}/{len(balanced_data)} files...")
            
            feature_vector = self.extract_features(item['file_path'])
            if feature_vector is not None:
                features.append(feature_vector)
                labels.append(item['family'])
        
        features = np.array(features)
        
        # Feature scaling
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        # Save scaler
        with open('high_volume_models/high_volume_scaler.pkl', 'wb') as f:
            pickle.dump(scaler, f)
        
        # Encode labels
        label_encoder = LabelEncoder()
        labels_encoded = label_encoder.fit_transform(labels)
        labels_categorical = to_categorical(labels_encoded)
        
        print(f"\n✅ High volume dataset ready:")
        print(f"   Features shape: {features_scaled.shape}")
        print(f"   Labels shape: {labels_categorical.shape}")
        print(f"   Classes: {len(label_encoder.classes_)}")
        print(f"   Feature dimensions: {features_scaled.shape[1]}")
        
        # Show final distribution
        print(f"\n📊 Final class distribution:")
        final_label_counts = Counter(labels)
        for class_name in label_encoder.classes_:
            count = final_label_counts[class_name]
            percentage = count / len(labels) * 100
            print(f"   {class_name}: {count} samples ({percentage:.1f}%)")
        
        return features_scaled, labels_categorical, label_encoder
    
    def create_high_volume_model(self, input_shape, num_classes):
        """Create model for high volume data"""
        print(f"\n🏗️ Creating high volume model for {num_classes} classes...")
        
        model = Sequential([
            Input(shape=input_shape),
            
            # Deeper architecture for more complex data
            Dense(1024, activation='relu', kernel_regularizer=l2(0.001)),
            BatchNormalization(),
            Dropout(0.5),
            
            Dense(512, activation='relu', kernel_regularizer=l2(0.001)),
            BatchNormalization(),
            Dropout(0.4),
            
            Dense(256, activation='relu', kernel_regularizer=l2(0.001)),
            BatchNormalization(),
            Dropout(0.4),
            
            Dense(128, activation='relu', kernel_regularizer=l2(0.001)),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(64, activation='relu', kernel_regularizer=l2(0.001)),
            BatchNormalization(),
            Dropout(0.2),
            
            # Output layer
            Dense(num_classes, activation='softmax')
        ])
        
        # Optimizer for high volume data
        optimizer = Adam(learning_rate=0.0005)  # Lower learning rate for stability
        
        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"✅ High volume model created:")
        print(f"   Architecture: Deep network for complex data")
        print(f"   Parameters: {model.count_params():,}")
        print(f"   Optimized for: High volume, multi-class data")
        
        return model
    
    def train_high_volume_model(self, model, X_train, y_train, X_val, y_val, label_encoder):
        """Train high volume model"""
        print("\n🎯 Training high volume model...")
        
        # Compute class weights
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(np.argmax(y_train, axis=1)),
            y=np.argmax(y_train, axis=1)
        )
        class_weight_dict = dict(enumerate(class_weights))
        
        print(f"⚖️ Using balanced class weights for {len(class_weight_dict)} classes")
        
        # Callbacks for high volume training
        callbacks = [
            EarlyStopping(
                monitor='val_accuracy',
                patience=30,
                restore_best_weights=True,
                verbose=1,
                min_delta=0.001
            ),
            ModelCheckpoint(
                filepath='high_volume_models/best_high_volume_family_model.keras',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=15,
                min_lr=1e-8,
                verbose=1
            )
        ]
        
        # Train with high volume data
        history = model.fit(
            X_train, y_train,
            batch_size=64,  # Larger batch for efficiency
            epochs=200,     # More epochs for complex data
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            class_weight=class_weight_dict,
            verbose=1
        )
        
        # Save label encoder
        with open('high_volume_models/high_volume_label_encoder.pkl', 'wb') as f:
            pickle.dump(label_encoder, f)
        
        print("✅ High volume model training completed!")
        return history
    
    def evaluate_high_volume_model(self, model, X_test, y_test, label_encoder):
        """Evaluate high volume model"""
        print("\n📊 Evaluating high volume model...")
        
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(y_test, axis=1)
        
        # Accuracy
        accuracy = np.mean(y_pred_classes == y_true_classes)
        print(f"🎯 High Volume Family Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # Data volume metrics
        print(f"\n📊 High Volume Data Metrics:")
        print(f"   Total test samples: {len(y_test)}")
        print(f"   Classes: {len(label_encoder.classes_)}")
        print(f"   Average samples per class: {len(y_test) / len(label_encoder.classes_):.1f}")
        
        # Per-class performance
        class_names = label_encoder.classes_
        print(f"\n📋 Per-class performance:")
        class_accuracies = {}
        for i, class_name in enumerate(class_names):
            class_mask = (y_true_classes == i)
            if np.sum(class_mask) > 0:
                class_acc = np.mean(y_pred_classes[class_mask] == y_true_classes[class_mask])
                class_count = np.sum(class_mask)
                class_accuracies[class_name] = class_acc
                print(f"   {class_name}: {class_acc:.4f} ({class_acc*100:.1f}%) - {class_count} samples")
        
        # Classification report - handle missing classes in test set
        unique_classes = np.unique(y_true_classes)
        present_class_names = [class_names[i] for i in unique_classes]
        
        report = classification_report(
            y_true_classes, y_pred_classes,
            labels=unique_classes,
            target_names=present_class_names,
            zero_division=0
        )
        
        print(f"\n📋 Detailed Classification Report:")
        print(report)
        
        # Calculate metrics
        avg_class_accuracy = np.mean(list(class_accuracies.values()))
        
        # Save results
        results = {
            'overall_accuracy': float(accuracy),
            'average_class_accuracy': float(avg_class_accuracy),
            'num_classes': len(class_names),
            'class_names': class_names.tolist(),
            'class_accuracies': {k: float(v) for k, v in class_accuracies.items()},
            'classification_report': report,
            'test_samples': len(y_test),
            'samples_per_class': len(y_test) / len(class_names)
        }
        
        with open('high_volume_results/high_volume_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n🎉 High Volume Family Classification Results:")
        print(f"   🎯 Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"   📊 High data volume: {len(y_test)} test samples")
        print(f"   🏷️ Classes: {len(class_names)}")
        print(f"   📈 Samples per class: {len(y_test) / len(class_names):.1f}")
        print(f"   📁 Results saved: high_volume_results/high_volume_results.json")
        print(f"   💾 Model saved: high_volume_models/best_high_volume_family_model.keras")
        
        return results
    
    def run_high_volume_training(self):
        """Run high volume training"""
        print("📊 Starting High Volume Family Classification Training")
        print("🎯 Goal: Maximum data utilization with reasonable accuracy")
        print("=" * 70)
        
        # Create high volume dataset
        features, labels, label_encoder = self.create_high_volume_dataset()
        
        if features is None:
            print("❌ Failed to create high volume dataset!")
            return
        
        # Data split
        X_train, X_temp, y_train, y_temp = train_test_split(
            features, labels, test_size=0.3, random_state=42
        )
        
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42
        )
        
        print(f"\n📊 High volume data splits:")
        print(f"   Train: {X_train.shape[0]} samples ({X_train.shape[0]/len(features)*100:.1f}%)")
        print(f"   Validation: {X_val.shape[0]} samples ({X_val.shape[0]/len(features)*100:.1f}%)")
        print(f"   Test: {X_test.shape[0]} samples ({X_test.shape[0]/len(features)*100:.1f}%)")
        
        # Create model
        num_classes = labels.shape[1]
        input_shape = (features.shape[1],)
        
        model = self.create_high_volume_model(input_shape, num_classes)
        
        # Train model
        history = self.train_high_volume_model(
            model, X_train, y_train, X_val, y_val, label_encoder
        )
        
        # Evaluate model
        results = self.evaluate_high_volume_model(model, X_test, y_test, label_encoder)
        
        print(f"\n🎉 High Volume Training Complete!")
        print(f"📊 Final Results:")
        print(f"   Overall Accuracy: {results['overall_accuracy']:.4f} ({results['overall_accuracy']*100:.2f}%)")
        print(f"   Total Test Samples: {results['test_samples']}")
        print(f"   Classes: {results['num_classes']}")
        print(f"   Data Utilization: MAXIMUM")
        
        return results

def main():
    """Main function"""
    print("📊 High Volume Family Classification Trainer")
    print("🎯 Goal: Use maximum available data")
    print("📈 Strategy: More families + More samples per family")
    print("=" * 70)
    
    trainer = FamilyModelTrainer()
    results = trainer.run_high_volume_training()
    
    if results:
        accuracy = results['overall_accuracy'] * 100
        samples = results['test_samples']
        classes = results['num_classes']
        
        print(f"\n🎊 High volume training completed!")
        print(f"🎯 Final accuracy: {accuracy:.2f}%")
        print(f"📊 Test samples: {samples}")
        print(f"🏷️ Classes: {classes}")
        print(f"📈 HIGH VOLUME: Maximum data utilization achieved!")
        
        if accuracy >= 60:
            print(f"🏆 EXCELLENT! Good accuracy with maximum data!")
        elif accuracy >= 50:
            print(f"🥈 GOOD! Reasonable accuracy with high volume!")
        else:
            print(f"📈 Trade-off: Lower accuracy but maximum data usage")
    else:
        print(f"\n❌ High volume training failed!")

if __name__ == "__main__":
    main()
