#!/usr/bin/env python3
"""
Setup script to copy trained models to telegram bot directory
"""
import os
import shutil
from pathlib import Path

def setup_models():
    """Copy trained models to bot models directory"""
    
    # Paths
    base_dir = Path(__file__).parent.parent
    bot_models_dir = Path(__file__).parent / "models"
    
    # Create models directory
    bot_models_dir.mkdir(exist_ok=True)
    
    print("🔍 Looking for trained models...")
    
    # Look for binary model
    binary_model_paths = [
        base_dir / "models" / "best_binary_model.keras",
        base_dir / "best_binary_model.keras",
        base_dir / "results_2000" / "best_binary_model.keras"
    ]
    
    binary_model_found = False
    for path in binary_model_paths:
        if path.exists():
            dest = bot_models_dir / "best_binary_model.keras"
            shutil.copy2(path, dest)
            print(f"✅ Binary model copied: {path} -> {dest}")
            binary_model_found = True
            break
    
    if not binary_model_found:
        print("❌ Binary model not found! Please train the binary model first.")
        print("   Expected locations:")
        for path in binary_model_paths:
            print(f"   - {path}")
    
    # Look for family model
    family_model_paths = [
        base_dir / "models" / "best_family_model.keras",
        base_dir / "best_family_model.keras",
        base_dir / "family_models" / "best_family_model.keras"
    ]
    
    family_model_found = False
    for path in family_model_paths:
        if path.exists():
            dest = bot_models_dir / "best_family_model.keras"
            shutil.copy2(path, dest)
            print(f"✅ Family model copied: {path} -> {dest}")
            family_model_found = True
            break
    
    if not family_model_found:
        print("❌ Family model not found! Please train the family model first.")
        print("   Expected locations:")
        for path in family_model_paths:
            print(f"   - {path}")
    
    # Look for label encoder
    encoder_paths = [
        base_dir / "models" / "family_label_encoder.pkl",
        base_dir / "family_label_encoder.pkl",
        base_dir / "family_models" / "family_label_encoder.pkl"
    ]
    
    encoder_found = False
    for path in encoder_paths:
        if path.exists():
            dest = bot_models_dir / "family_label_encoder.pkl"
            shutil.copy2(path, dest)
            print(f"✅ Label encoder copied: {path} -> {dest}")
            encoder_found = True
            break
    
    if not encoder_found:
        print("❌ Label encoder not found! Please train the family model first.")
        print("   Expected locations:")
        for path in encoder_paths:
            print(f"   - {path}")
    
    # Summary
    print("\n📊 Setup Summary:")
    print(f"   Binary Model: {'✅' if binary_model_found else '❌'}")
    print(f"   Family Model: {'✅' if family_model_found else '❌'}")
    print(f"   Label Encoder: {'✅' if encoder_found else '❌'}")
    
    if binary_model_found and family_model_found and encoder_found:
        print("\n🎉 All models setup successfully!")
        print("   You can now run the telegram bot:")
        print("   python bot_handlers.py")
    else:
        print("\n⚠️ Some models are missing. Please train them first:")
        if not binary_model_found:
            print("   - Run binary training: python complete_dexray_pipeline.py")
        if not family_model_found or not encoder_found:
            print("   - Run family training: python high_volume_trainer.py")
    
    return binary_model_found and family_model_found and encoder_found

if __name__ == "__main__":
    setup_models()
