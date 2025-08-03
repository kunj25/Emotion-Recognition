#!/usr/bin/env python3
"""
Setup script for Emotion Recognition Project
This script handles all setup requirements and error resolution.
"""

import os
import sys
import subprocess
import requests
import zipfile
import shutil

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 7):
        print("Error: Python 3.7 or higher is required!")
        return False
    print(f"✓ Python version {sys.version_info.major}.{sys.version_info.minor} is compatible")
    return True

def install_dependencies():
    """Install required dependencies"""
    print("\n📦 Installing dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ Dependencies installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing dependencies: {e}")
        return False

def download_dataset():
    """Download the FER2013 dataset"""
    print("\n📥 Downloading FER2013 dataset...")
    
    if os.path.exists("fer2013.csv"):
        print("✓ Dataset already exists!")
        return True
    
    # Try multiple sources for the dataset
    urls = [
        "https://raw.githubusercontent.com/muxspace/facial_expressions/master/fer2013.csv",
        "https://www.dropbox.com/s/iexno5ryzap22hx/fer2013.csv?dl=1"
    ]
    
    for url in urls:
        try:
            print(f"Trying to download from: {url}")
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            
            with open("fer2013.csv", 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            print("✓ Dataset downloaded successfully!")
            return True
            
        except Exception as e:
            print(f"Failed to download from {url}: {e}")
            continue
    
    print("❌ Could not download dataset automatically.")
    print("Please manually download fer2013.csv from:")
    print("https://www.kaggle.com/datasets/msambare/fer2013")
    print("Place the file in this directory.")
    return False

def train_model():
    """Train the emotion recognition model"""
    print("\n🤖 Training emotion recognition model...")
    
    if not os.path.exists("fer2013.csv"):
        print("❌ Dataset not found! Please download fer2013.csv first.")
        return False
    
    try:
        subprocess.check_call([sys.executable, "model_maker.py"])
        print("✓ Model trained successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error training model: {e}")
        return False

def test_setup():
    """Test the complete setup"""
    print("\n🧪 Testing setup...")
    
    # Test model loading
    try:
        import tensorflow as tf
        import cv2
        import numpy as np
        
        if os.path.exists("emotion_model.h5"):
            model = tf.keras.models.load_model("emotion_model.h5")
            dummy_input = np.random.random((1, 48, 48, 1)).astype('float32')
            prediction = model.predict(dummy_input, verbose=0)
            print("✓ Model test successful!")
        else:
            print("⚠️  Model file not found. Run training first.")
        
        print("✓ All imports successful!")
        return True
        
    except Exception as e:
        print(f"❌ Setup test failed: {e}")
        return False

def main():
    """Main setup function"""
    print("🚀 Setting up Emotion Recognition Project...")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Install dependencies
    if not install_dependencies():
        return False
    
    # Download dataset
    if not download_dataset():
        print("⚠️  Dataset download failed. You may need to download manually.")
    
    # Train model (only if dataset exists)
    if os.path.exists("fer2013.csv"):
        if not train_model():
            print("⚠️  Model training failed. Using existing model if available.")
    else:
        print("⚠️  Skipping model training - dataset not available.")
    
    # Test setup
    if not test_setup():
        print("⚠️  Setup test failed. Some components may not work correctly.")
    
    print("\n" + "=" * 50)
    print("🎉 Setup complete!")
    print("\n📋 Next steps:")
    print("1. Run 'python main.py' for basic face detection")
    print("2. Run 'python main_with_emotion.py' for emotion recognition")
    print("3. Run 'python test_model.py' to test the model")
    print("\n💡 Tips:")
    print("- Make sure your webcam is connected and accessible")
    print("- Press 'q' to exit the webcam feed")
    print("- The model can recognize 7 emotions: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral")
    
    return True

if __name__ == "__main__":
    main() 