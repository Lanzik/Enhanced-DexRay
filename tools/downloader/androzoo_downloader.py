#!/usr/bin/env python3
"""
Enhanced AndroZoo APK Downloader
Advanced downloader with batch processing, error handling, and progress tracking
"""

import requests
import os
import sys
import time
import hashlib
import argparse
from pathlib import Path
from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from tqdm import tqdm
import json

class AndroZooDownloader:
    """Advanced AndroZoo API downloader with enhanced features"""
    
    def __init__(self, api_key: str, base_url: str = "https://androzoo.uni.lu/api/download"):
        self.api_key = api_key
        self.base_url = base_url
        self.session = requests.Session()
        self.setup_logging()
        
    def setup_logging(self):
        """Setup logging configuration"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('download.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def verify_hash(self, file_path: str, expected_hash: str) -> bool:
        """Verify downloaded file hash"""
        sha256_hash = hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(chunk)
            return sha256_hash.hexdigest().upper() == expected_hash.upper()
        except Exception as e:
            self.logger.error(f"Hash verification failed for {file_path}: {e}")
            return False
    
    def download_apk(self, sha256_hash: str, output_dir: str, 
                     max_retries: int = 3, verify_hash: bool = True) -> Dict:
        """Download single APK with retry mechanism"""
        result = {
            'hash': sha256_hash,
            'success': False,
            'file_path': None,
            'error': None,
            'size': 0
        }
        
        output_path = os.path.join(output_dir, f"{sha256_hash}.apk")
        
        # Skip if file already exists and is valid
        if os.path.exists(output_path):
            if not verify_hash or self.verify_hash(output_path, sha256_hash):
                result['success'] = True
                result['file_path'] = output_path
                result['size'] = os.path.getsize(output_path)
                self.logger.info(f"File already exists: {sha256_hash}")
                return result
            else:
                os.remove(output_path)
                self.logger.warning(f"Removed corrupted file: {sha256_hash}")
        
        for attempt in range(max_retries):
            try:
                params = {
                    'apikey': self.api_key,
                    'sha256': sha256_hash
                }
                
                response = self.session.get(self.base_url, params=params, 
                                          stream=True, timeout=300)
                
                if response.status_code == 200:
                    os.makedirs(output_dir, exist_ok=True)
                    
                    with open(output_path, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=8192):
                            if chunk:
                                f.write(chunk)
                    
                    # Verify download
                    if verify_hash and not self.verify_hash(output_path, sha256_hash):
                        os.remove(output_path)
                        raise Exception("Hash verification failed")
                    
                    result['success'] = True
                    result['file_path'] = output_path
                    result['size'] = os.path.getsize(output_path)
                    self.logger.info(f"Successfully downloaded: {sha256_hash}")
                    return result
                    
                elif response.status_code == 404:
                    result['error'] = "APK not found in AndroZoo"
                    self.logger.warning(f"APK not found: {sha256_hash}")
                    return result
                    
                else:
                    raise Exception(f"HTTP {response.status_code}: {response.text}")
                    
            except Exception as e:
                self.logger.error(f"Attempt {attempt + 1} failed for {sha256_hash}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                else:
                    result['error'] = str(e)
        
        return result
    
    def batch_download(self, hash_list: List[str], output_dir: str, 
                      max_workers: int = 4, progress_file: str = None) -> Dict:
        """Download multiple APKs with parallel processing"""
        
        results = {
            'successful': [],
            'failed': [],
            'total': len(hash_list),
            'total_size': 0
        }
        
        # Load previous progress if exists
        completed_hashes = set()
        if progress_file and os.path.exists(progress_file):
            with open(progress_file, 'r') as f:
                progress_data = json.load(f)
                completed_hashes = set(progress_data.get('completed', []))
        
        # Filter out already completed downloads
        remaining_hashes = [h for h in hash_list if h not in completed_hashes]
        
        self.logger.info(f"Starting batch download: {len(remaining_hashes)} remaining out of {len(hash_list)} total")
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit download tasks
            future_to_hash = {
                executor.submit(self.download_apk, hash_val, output_dir): hash_val 
                for hash_val in remaining_hashes
            }
            
            # Process completed downloads with progress bar
            with tqdm(total=len(remaining_hashes), desc="Downloading APKs") as pbar:
                for future in as_completed(future_to_hash):
                    result = future.result()
                    
                    if result['success']:
                        results['successful'].append(result)
                        results['total_size'] += result['size']
                        completed_hashes.add(result['hash'])
                    else:
                        results['failed'].append(result)
                    
                    pbar.update(1)
                    pbar.set_postfix({
                        'Success': len(results['successful']), 
                        'Failed': len(results['failed'])
                    })
                    
                    # Save progress periodically
                    if progress_file and len(results['successful']) % 10 == 0:
                        self.save_progress(progress_file, completed_hashes, results)
        
        # Save final progress
        if progress_file:
            self.save_progress(progress_file, completed_hashes, results)
        
        self.logger.info(f"Batch download completed: {len(results['successful'])} successful, {len(results['failed'])} failed")
        return results
    
    def save_progress(self, progress_file: str, completed_hashes: set, results: Dict):
        """Save download progress to file"""
        progress_data = {
            'completed': list(completed_hashes),
            'successful_count': len(results['successful']),
            'failed_count': len(results['failed']),
            'total_size_mb': results['total_size'] / (1024 * 1024),
            'timestamp': time.time()
        }
        
        with open(progress_file, 'w') as f:
            json.dump(progress_data, f, indent=2)

def load_hash_list(file_path: str) -> List[str]:
    """Load hash list from file"""
    hashes = []
    with open(file_path, 'r') as f:
        for line in f:
            hash_val = line.strip().upper()
            if hash_val and len(hash_val) == 64:  # SHA256 length
                hashes.append(hash_val)
    return hashes

def main():
    parser = argparse.ArgumentParser(description="Enhanced AndroZoo APK Downloader")
    parser.add_argument("-k", "--api-key", required=True, help="AndroZoo API key")
    parser.add_argument("-f", "--hash-file", required=True, help="File containing SHA256 hashes")
    parser.add_argument("-o", "--output-dir", required=True, help="Output directory for APKs")
    parser.add_argument("-w", "--workers", type=int, default=4, help="Number of parallel workers")
    parser.add_argument("-p", "--progress-file", help="Progress tracking file")
    parser.add_argument("--no-verify", action="store_true", help="Skip hash verification")
    
    args = parser.parse_args()
    
    # Load hash list
    try:
        hash_list = load_hash_list(args.hash_file)
        print(f"Loaded {len(hash_list)} hashes from {args.hash_file}")
    except Exception as e:
        print(f"Error loading hash file: {e}")
        sys.exit(1)
    
    # Initialize downloader
    downloader = AndroZooDownloader(args.api_key)
    
    # Start batch download
    results = downloader.batch_download(
        hash_list=hash_list,
        output_dir=args.output_dir,
        max_workers=args.workers,
        progress_file=args.progress_file
    )
    
    # Print summary
    print(f"\nDownload Summary:")
    print(f"Total APKs: {results['total']}")
    print(f"Successful: {len(results['successful'])}")
    print(f"Failed: {len(results['failed'])}")
    print(f"Total Size: {results['total_size'] / (1024**3):.2f} GB")
    
    # Save detailed results
    results_file = os.path.join(args.output_dir, "download_results.json")
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Detailed results saved to: {results_file}")

if __name__ == "__main__":
    main() 