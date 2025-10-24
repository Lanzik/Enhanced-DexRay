#!/usr/bin/env python3
"""
Enhanced APK to Image Converter
Advanced converter with multiple representation methods and preprocessing options
"""

import os
import sys
import argparse
import numpy as np
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from PIL import Image, ImageEnhance
import cv2
from androguard.core.bytecodes.apk import APK
from androguard.core.bytecodes.dvm import DalvikVMFormat
from androguard.core.analysis.analysis import Analysis
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import math

class EnhancedAPKToImage:
    """Enhanced APK to Image converter with multiple representation methods"""
    
    def __init__(self, output_dir: str, image_size: int = 256, 
                 representation: str = 'grayscale', normalize: bool = True):
        self.output_dir = Path(output_dir)
        self.image_size = image_size
        self.representation = representation
        self.normalize = normalize
        self.setup_logging()
        
        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / 'metadata').mkdir(exist_ok=True)
        
    def setup_logging(self):
        """Setup logging configuration"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
    
    def extract_dex_bytes(self, apk: APK) -> bytes:
        """Extract all DEX file bytes from APK"""
        dex_data = bytes()
        try:
            for dex_file in apk.get_dex():
                dex_data += dex_file
        except Exception as e:
            self.logger.warning(f"Error extracting DEX files: {e}")
            # Fallback to file-based extraction
            for file_name in apk.get_files():
                if file_name.endswith('.dex'):
                    dex_data += apk.get_file(file_name)
        return dex_data
    
    def extract_metadata(self, apk: APK) -> Dict:
        """Extract comprehensive metadata from APK"""
        metadata = {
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
            'providers': apk.get_providers(),
            'file_count': len(apk.get_files()),
            'dex_files': [f for f in apk.get_files() if f.endswith('.dex')],
            'native_libs': [f for f in apk.get_files() if f.startswith('lib/')],
            'assets': [f for f in apk.get_files() if f.startswith('assets/')],
            'resources': [f for f in apk.get_files() if f.startswith('res/')],
        }
        
        # Calculate file size statistics
        total_size = 0
        for file_name in apk.get_files():
            try:
                file_data = apk.get_file(file_name)
                total_size += len(file_data)
            except:
                pass
        
        metadata['total_size'] = total_size
        metadata['permission_count'] = len(metadata['permissions'])
        metadata['activity_count'] = len(metadata['activities'])
        metadata['service_count'] = len(metadata['services'])
        
        return metadata
    
    def create_grayscale_image(self, data: bytes) -> np.ndarray:
        """Create grayscale image from bytes"""
        if len(data) == 0:
            return np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        
        # Calculate target size
        target_pixels = self.image_size * self.image_size
        
        if len(data) > target_pixels:
            # Downsample data
            step = len(data) // target_pixels
            data = data[::step][:target_pixels]
        elif len(data) < target_pixels:
            # Pad with zeros
            padding = target_pixels - len(data)
            data = data + b'\x00' * padding
        
        # Convert to numpy array and reshape
        img_array = np.frombuffer(data[:target_pixels], dtype=np.uint8)
        img_array = img_array.reshape(self.image_size, self.image_size)
        
        if self.normalize:
            # Enhance contrast
            img_array = cv2.equalizeHist(img_array)
        
        return img_array
    
    def create_rgb_image(self, data: bytes) -> np.ndarray:
        """Create RGB image from bytes with different channel representations"""
        if len(data) == 0:
            return np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        
        target_pixels = self.image_size * self.image_size
        
        # Create three different representations for RGB channels
        channels = []
        
        # Channel 1: Original bytes
        if len(data) >= target_pixels:
            channel1 = np.frombuffer(data[:target_pixels], dtype=np.uint8)
        else:
            padded_data = data + b'\x00' * (target_pixels - len(data))
            channel1 = np.frombuffer(padded_data, dtype=np.uint8)
        
        # Channel 2: Entropy-based representation
        entropy_data = self.calculate_local_entropy(data, window_size=256)
        if len(entropy_data) >= target_pixels:
            channel2 = entropy_data[:target_pixels]
        else:
            channel2 = np.pad(entropy_data, (0, target_pixels - len(entropy_data)), 'constant')
        
        # Channel 3: Frequency domain representation
        freq_data = self.frequency_representation(data, target_pixels)
        channel3 = freq_data
        
        # Reshape channels
        channels = [
            channel1.reshape(self.image_size, self.image_size),
            channel2.reshape(self.image_size, self.image_size),
            channel3.reshape(self.image_size, self.image_size)
        ]
        
        # Stack channels
        rgb_image = np.stack(channels, axis=2)
        
        if self.normalize:
            # Normalize each channel independently
            for i in range(3):
                rgb_image[:, :, i] = cv2.equalizeHist(rgb_image[:, :, i])
        
        return rgb_image
    
    def calculate_local_entropy(self, data: bytes, window_size: int = 256) -> np.ndarray:
        """Calculate local entropy of byte sequence"""
        if len(data) == 0:
            return np.array([0])
        
        entropy_values = []
        for i in range(0, len(data), window_size):
            window = data[i:i+window_size]
            if len(window) == 0:
                entropy_values.append(0)
                continue
            
            # Calculate byte frequency
            byte_counts = np.bincount(window, minlength=256)
            probabilities = byte_counts / len(window)
            
            # Calculate entropy
            entropy = -np.sum(probabilities * np.log2(probabilities + 1e-10))
            entropy_values.append(int(entropy * 32))  # Scale to 0-255
        
        return np.array(entropy_values, dtype=np.uint8)
    
    def frequency_representation(self, data: bytes, target_size: int) -> np.ndarray:
        """Create frequency domain representation"""
        if len(data) == 0:
            return np.zeros(target_size, dtype=np.uint8)
        
        # Convert to float array
        float_data = np.frombuffer(data, dtype=np.uint8).astype(np.float32)
        
        # Apply FFT
        fft_data = np.fft.fft(float_data)
        magnitude = np.abs(fft_data)
        
        # Resize to target size
        if len(magnitude) > target_size:
            step = len(magnitude) // target_size
            magnitude = magnitude[::step][:target_size]
        else:
            magnitude = np.pad(magnitude, (0, target_size - len(magnitude)), 'constant')
        
        # Normalize to 0-255
        if magnitude.max() > 0:
            magnitude = (magnitude / magnitude.max() * 255).astype(np.uint8)
        else:
            magnitude = magnitude.astype(np.uint8)
        
        return magnitude
    
    def create_multi_scale_image(self, data: bytes) -> np.ndarray:
        """Create multi-scale representation"""
        scales = [64, 128, 256]  # Different scales
        multi_scale_data = []
        
        for scale in scales:
            if len(data) >= scale * scale:
                scale_data = data[:scale*scale]
                scale_array = np.frombuffer(scale_data, dtype=np.uint8).reshape(scale, scale)
                # Resize to common size
                resized = cv2.resize(scale_array, (self.image_size//len(scales), self.image_size))
                multi_scale_data.append(resized)
        
        if multi_scale_data:
            return np.concatenate(multi_scale_data, axis=1)
        else:
            return np.zeros((self.image_size, self.image_size), dtype=np.uint8)
    
    def process_single_apk(self, apk_path: str, label: str = None) -> Dict:
        """Process single APK file"""
        result = {
            'apk_path': apk_path,
            'success': False,
            'image_path': None,
            'metadata_path': None,
            'error': None,
            'label': label
        }
        
        try:
            # Load APK
            apk = APK(apk_path)
            apk_name = Path(apk_path).stem
            
            # Extract DEX bytes
            dex_data = self.extract_dex_bytes(apk)
            
            if len(dex_data) == 0:
                raise Exception("No DEX data found in APK")
            
            # Create image based on representation type
            if self.representation == 'grayscale':
                image_array = self.create_grayscale_image(dex_data)
                image = Image.fromarray(image_array, mode='L')
            elif self.representation == 'rgb':
                image_array = self.create_rgb_image(dex_data)
                image = Image.fromarray(image_array, mode='RGB')
            elif self.representation == 'multi_scale':
                image_array = self.create_multi_scale_image(dex_data)
                image = Image.fromarray(image_array, mode='L')
            else:
                raise Exception(f"Unknown representation type: {self.representation}")
            
            # Save image
            if label:
                label_dir = self.output_dir / label
                label_dir.mkdir(exist_ok=True)
                image_path = label_dir / f"{apk_name}.png"
            else:
                image_path = self.output_dir / f"{apk_name}.png"
            
            image.save(image_path)
            result['image_path'] = str(image_path)
            
            # Extract and save metadata
            metadata = self.extract_metadata(apk)
            metadata['dex_size'] = len(dex_data)
            metadata['image_representation'] = self.representation
            metadata['image_size'] = self.image_size
            metadata['apk_hash'] = hashlib.sha256(open(apk_path, 'rb').read()).hexdigest()
            
            metadata_path = self.output_dir / 'metadata' / f"{apk_name}.json"
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2, default=str)
            
            result['metadata_path'] = str(metadata_path)
            result['success'] = True
            
            self.logger.info(f"Successfully processed: {apk_name}")
            
        except Exception as e:
            result['error'] = str(e)
            self.logger.error(f"Error processing {apk_path}: {e}")
        
        return result
    
    def batch_process(self, apk_list: List[str], labels: List[str] = None, 
                     max_workers: int = 4) -> Dict:
        """Process multiple APK files"""
        
        if labels and len(labels) != len(apk_list):
            raise ValueError("Labels list must have same length as APK list")
        
        results = {
            'successful': [],
            'failed': [],
            'total': len(apk_list)
        }
        
        self.logger.info(f"Starting batch processing of {len(apk_list)} APKs")
        
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            # Submit processing tasks
            future_to_apk = {}
            for i, apk_path in enumerate(apk_list):
                label = labels[i] if labels else None
                future = executor.submit(self.process_single_apk, apk_path, label)
                future_to_apk[future] = apk_path
            
            # Process completed tasks
            with tqdm(total=len(apk_list), desc="Processing APKs") as pbar:
                for future in as_completed(future_to_apk):
                    result = future.result()
                    
                    if result['success']:
                        results['successful'].append(result)
                    else:
                        results['failed'].append(result)
                    
                    pbar.update(1)
                    pbar.set_postfix({
                        'Success': len(results['successful']),
                        'Failed': len(results['failed'])
                    })
        
        self.logger.info(f"Batch processing completed: {len(results['successful'])} successful, {len(results['failed'])} failed")
        return results

def main():
    parser = argparse.ArgumentParser(description="Enhanced APK to Image Converter")
    parser.add_argument("-i", "--input", required=True, 
                       help="Input APK file or directory containing APKs")
    parser.add_argument("-o", "--output", required=True,
                       help="Output directory for images")
    parser.add_argument("-s", "--size", type=int, default=256,
                       help="Image size (default: 256)")
    parser.add_argument("-r", "--representation", choices=['grayscale', 'rgb', 'multi_scale'],
                       default='grayscale', help="Image representation type")
    parser.add_argument("-l", "--labels-file", help="File containing labels for APKs")
    parser.add_argument("-w", "--workers", type=int, default=4,
                       help="Number of parallel workers")
    parser.add_argument("--no-normalize", action="store_true",
                       help="Skip image normalization")
    
    args = parser.parse_args()
    
    # Initialize converter
    converter = EnhancedAPKToImage(
        output_dir=args.output,
        image_size=args.size,
        representation=args.representation,
        normalize=not args.no_normalize
    )
    
    # Prepare APK list
    input_path = Path(args.input)
    if input_path.is_file():
        apk_list = [str(input_path)]
    elif input_path.is_dir():
        apk_list = [str(p) for p in input_path.glob("*.apk")]
    else:
        print(f"Error: Input path {args.input} not found")
        sys.exit(1)
    
    # Load labels if provided
    labels = None
    if args.labels_file:
        with open(args.labels_file, 'r') as f:
            labels = [line.strip() for line in f]
    
    print(f"Found {len(apk_list)} APK files to process")
    
    # Process APKs
    results = converter.batch_process(apk_list, labels, args.workers)
    
    # Save results
    results_file = Path(args.output) / "conversion_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Print summary
    print(f"\nConversion Summary:")
    print(f"Total APKs: {results['total']}")
    print(f"Successful: {len(results['successful'])}")
    print(f"Failed: {len(results['failed'])}")
    print(f"Results saved to: {results_file}")

if __name__ == "__main__":
    main() 