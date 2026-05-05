#!/usr/bin/env python3
"""
Utility script for managing the T5 model
"""

import os
import sys
from huggingface_hub import snapshot_download
from pathlib import Path

MODEL_NAME = "minhtoan/t5-finetune-cnndaily-news"

def download_model(cache_dir=None):
    """Download model and save to cache directory"""
    print(f"🔄 Downloading model: {MODEL_NAME}")
    print("-" * 60)
    
    try:
        if cache_dir:
            cache_dir = Path(cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Download the model
        model_path = snapshot_download(
            MODEL_NAME,
            cache_dir=cache_dir,
            resume_download=True
        )
        
        print(f"✅ Model downloaded successfully!")
        print(f"📂 Location: {model_path}")
        
        # Get directory size
        total_size = 0
        for dirpath, dirnames, filenames in os.walk(model_path):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                if os.path.exists(filepath):
                    total_size += os.path.getsize(filepath)
        
        size_mb = total_size / (1024 * 1024)
        print(f"💾 Total size: {size_mb:.2f} MB")
        
        return model_path
    
    except Exception as e:
        print(f"❌ Error downloading model: {e}")
        return None

def get_model_info():
    """Print model information"""
    print(f"\n📋 Model Information:")
    print(f"   Name: {MODEL_NAME}")
    print(f"   Hub: https://huggingface.co/{MODEL_NAME}")
    print(f"   Task: Text Summarization")
    print(f"   Dataset: CNN/Daily Mail")

def main():
    """Main function"""
    if len(sys.argv) > 1:
        if sys.argv[1] == "download":
            # Download to custom directory if specified
            cache_dir = sys.argv[2] if len(sys.argv) > 2 else None
            download_model(cache_dir)
        elif sys.argv[1] == "info":
            get_model_info()
        else:
            print("Usage: python utils.py [download|info] [cache_dir]")
    else:
        # Default: download to default cache
        download_model()
        get_model_info()

if __name__ == "__main__":
    main()
