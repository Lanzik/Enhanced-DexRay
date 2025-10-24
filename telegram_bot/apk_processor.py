"""
APK Processor for DexRay Telegram Bot
Handles APK file processing and feature extraction
"""
import os
import tempfile
import logging
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import hashlib

# APK processing
from androguard.core.apk import APK

from config import Config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class APKProcessor:
    """Handles APK file processing and feature extraction"""
    
    def __init__(self):
        self.temp_dir = Config.TEMP_DIR
        self.temp_dir.mkdir(exist_ok=True)
        
    def validate_apk_file(self, file_path: str, file_size: int) -> Tuple[bool, str]:
        """Validate APK file"""
        try:
            # Check file size
            if file_size > Config.MAX_FILE_SIZE:
                return False, Config.ERROR_MESSAGES['file_too_large']
            
            # Check file extension
            if not any(file_path.lower().endswith(ext) for ext in Config.SUPPORTED_EXTENSIONS):
                return False, Config.ERROR_MESSAGES['invalid_format']
            
            # Try to parse as APK
            try:
                apk = APK(file_path)
                if not apk.is_valid_APK():
                    return False, "❌ فایل APK معتبر نیست"
            except Exception as e:
                return False, f"❌ خطا در تجزیه APK: {str(e)}"
            
            return True, "✅ فایل معتبر است"
            
        except Exception as e:
            logger.error(f"Error validating APK: {str(e)}")
            return False, Config.ERROR_MESSAGES['processing_error']
    
    def extract_apk_info(self, file_path: str) -> Dict[str, Any]:
        """Extract basic APK information"""
        try:
            apk = APK(file_path)
            
            # Basic info
            info = {
                'package_name': apk.get_package(),
                'app_name': apk.get_app_name(),
                'version_name': apk.get_androidversion_name(),
                'version_code': apk.get_androidversion_code(),
                'min_sdk': apk.get_min_sdk_version(),
                'target_sdk': apk.get_target_sdk_version(),
                'permissions': apk.get_permissions(),
                'activities': apk.get_activities(),
                'services': apk.get_services(),
                'receivers': apk.get_receivers(),
                'file_size': os.path.getsize(file_path)
            }
            
            # Calculate file hash
            with open(file_path, 'rb') as f:
                file_hash = hashlib.sha256(f.read()).hexdigest()
            info['sha256'] = file_hash
            
            return info
            
        except Exception as e:
            logger.error(f"Error extracting APK info: {str(e)}")
            return {}
    
    def extract_dex_bytes(self, apk_path: str) -> bytes:
        """Extract DEX bytecode from APK"""
        try:
            apk = APK(apk_path)
            dex_data = b''
            
            # Get all DEX files
            for dex_file in apk.get_dex():
                if isinstance(dex_file, bytes):
                    dex_data += dex_file
                else:
                    # If it's a DalvikVMFormat object
                    dex_data += dex_file.get_raw()
            
            logger.info(f"📊 Extracted {len(dex_data)} bytes of DEX data")
            return dex_data
            
        except Exception as e:
            logger.error(f"Error extracting DEX bytes: {str(e)}")
            return b''
    
    def extract_features_binary_compatible(self, apk_path: str) -> Optional[np.ndarray]:
        """Extract features compatible with binary model (4096 features with 1 channel)"""
        try:
            # Extract DEX bytes (like original DexRay)
            dex_bytes = self.extract_dex_bytes(apk_path)
            
            if len(dex_bytes) == 0:
                # Fallback to raw APK bytes if no DEX found
                with open(apk_path, 'rb') as f:
                    dex_bytes = f.read()
            
            # Create exactly 4096 features to match binary model
            target_features = 4096
            
            if len(dex_bytes) >= target_features:
                # Use first 4096 bytes directly
                features = np.frombuffer(dex_bytes[:target_features], dtype=np.uint8).astype(np.float32) / 255.0
            else:
                # Pad with zeros if file is smaller
                features = np.frombuffer(dex_bytes, dtype=np.uint8).astype(np.float32) / 255.0
                padding = np.zeros(target_features - len(features), dtype=np.float32)
                features = np.concatenate([features, padding])
            
            # Reshape to (batch_size, 4096, 1) for Conv1D
            features = features.reshape(1, 4096, 1)
            
            logger.info(f"✅ Extracted {features.shape} features (binary compatible)")
            return features
            
        except Exception as e:
            logger.error(f"❌ Error extracting binary compatible features: {str(e)}")
            return None
    
    def extract_features_high_volume(self, apk_path: str) -> Optional[np.ndarray]:
        """Extract features using High Volume method (for family model)"""
        try:
            with open(apk_path, 'rb') as f:
                apk_bytes = f.read()
            
            features = []
            
            # 1. Raw bytes from header (first 2048 bytes)
            header = apk_bytes[:2048]
            if len(header) < 2048:
                header = header + b'\x00' * (2048 - len(header))
            
            header_features = np.frombuffer(header, dtype=np.uint8).astype(np.float32) / 255.0
            features.extend(header_features)
            
            # 2. Byte frequency histogram (256 features)
            if len(apk_bytes) > 0:
                byte_counts = np.bincount(np.frombuffer(apk_bytes, dtype=np.uint8), minlength=256)
                byte_freq = byte_counts.astype(np.float32) / len(apk_bytes)
                features.extend(byte_freq)
            else:
                features.extend([0] * 256)
            
            # 3. Statistical features (8 features)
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
            
            # Total: 2048 + 256 + 8 = 2312 features
            feature_array = np.array(features, dtype=np.float32)
            
            logger.info(f"✅ Extracted {len(feature_array)} features (family compatible)")
            return feature_array.reshape(1, -1)  # Add batch dimension
            
        except Exception as e:
            logger.error(f"❌ Error extracting features: {str(e)}")
            return None
    
    def extract_features_image_based(self, apk_path: str) -> Optional[np.ndarray]:
        """Extract image-based features (for binary model)"""
        try:
            # Extract DEX bytes
            dex_data = self.extract_dex_bytes(apk_path)
            
            if len(dex_data) == 0:
                logger.warning("No DEX data found, using full APK")
                with open(apk_path, 'rb') as f:
                    dex_data = f.read()
            
            # Convert to grayscale image
            img_size = Config.IMG_SIZE
            total_pixels = img_size * img_size
            
            if len(dex_data) > total_pixels:
                dex_data = dex_data[:total_pixels]
            else:
                dex_data = dex_data + b'\x00' * (total_pixels - len(dex_data))
            
            # Create image array
            img_array = np.frombuffer(dex_data, dtype=np.uint8)
            img_array = img_array.reshape((img_size, img_size))
            
            # Normalize and prepare for model
            img_flattened = img_array.flatten().reshape(-1, 1)
            img_normalized = img_flattened.astype(np.float32) / 255.0
            img_batch = np.expand_dims(img_normalized, axis=0)
            
            logger.info(f"✅ Created {img_size}x{img_size} image from DEX data")
            return img_batch
            
        except Exception as e:
            logger.error(f"❌ Error creating image features: {str(e)}")
            return None
    
    def process_apk_file(self, file_path: str, user_id: int) -> Dict[str, Any]:
        """Complete APK processing pipeline"""
        try:
            logger.info(f"🔄 Processing APK for user {user_id}: {file_path}")
            
            # Validate file
            file_size = os.path.getsize(file_path)
            is_valid, message = self.validate_apk_file(file_path, file_size)
            
            if not is_valid:
                return {
                    'success': False,
                    'error': message,
                    'features': None,
                    'apk_info': None
                }
            
            # Extract APK information
            apk_info = self.extract_apk_info(file_path)
            
            # Extract features for both models
            binary_features = self.extract_features_binary_compatible(file_path)
            family_features = self.extract_features_high_volume(file_path)
            
            if binary_features is None:
                return {
                    'success': False,
                    'error': Config.ERROR_MESSAGES['processing_error'],
                    'features': None,
                    'apk_info': apk_info
                }
            
            result = {
                'success': True,
                'binary_features': binary_features,
                'family_features': family_features,
                'apk_info': apk_info,
                'binary_feature_count': binary_features.shape[1] if binary_features is not None else 0,
                'family_feature_count': family_features.shape[1] if family_features is not None else 0,
                'processing_method': 'dual_extraction'
            }
            
            logger.info(f"✅ APK processed successfully: {binary_features.shape} binary + {family_features.shape[1] if family_features is not None else 0} family features")
            return result
            
        except Exception as e:
            logger.error(f"❌ Error processing APK: {str(e)}")
            return {
                'success': False,
                'error': Config.ERROR_MESSAGES['processing_error'],
                'features': None,
                'apk_info': None
            }
    
    def cleanup_temp_files(self, user_id: int):
        """Clean up temporary files for a user"""
        try:
            user_temp_pattern = f"user_{user_id}_*"
            temp_files = list(self.temp_dir.glob(user_temp_pattern))
            
            for temp_file in temp_files:
                try:
                    temp_file.unlink()
                    logger.info(f"🗑️ Cleaned up temp file: {temp_file}")
                except Exception as e:
                    logger.warning(f"⚠️ Could not delete temp file {temp_file}: {e}")
                    
        except Exception as e:
            logger.error(f"❌ Error cleaning up temp files: {str(e)}")
    
    def get_temp_file_path(self, user_id: int, filename: str) -> str:
        """Get temporary file path for user"""
        safe_filename = "".join(c for c in filename if c.isalnum() or c in ('-', '_', '.'))
        temp_filename = f"user_{user_id}_{safe_filename}"
        return str(self.temp_dir / temp_filename)

# Global processor instance
apk_processor = APKProcessor()

def get_apk_processor() -> APKProcessor:
    """Get the global APK processor instance"""
    return apk_processor
