#!/usr/bin/env python3
"""
Create a sample dataset for testing the emotion recognition model
This generates a small synthetic dataset in the correct format
"""

import pandas as pd
import numpy as np
import os

def create_sample_dataset():
    """
    Create a small sample dataset in FER2013 format for testing
    """
    print("Creating sample dataset for testing...")
    
    # Sample data structure
    # emotion: 0=Angry, 1=Disgust, 2=Fear, 3=Happy, 4=Sad, 5=Surprise, 6=Neutral
    # pixels: space-separated pixel values (48x48 = 2304 pixels)
    
    sample_data = []
    
    # Generate some sample entries
    emotions = [0, 1, 2, 3, 4, 5, 6]  # All emotion types
    emotion_names = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    
    for emotion in emotions:
        # Create 10 samples for each emotion
        for i in range(10):
            # Generate random pixel values (48x48 grayscale image)
            pixels = np.random.randint(0, 256, 48*48)
            pixel_string = ' '.join(map(str, pixels))
            
            sample_data.append({
                'emotion': emotion,
                'pixels': pixel_string,
                'Usage': 'Training'  # All samples for training
            })
    
    # Create DataFrame
    df = pd.DataFrame(sample_data)
    
    # Save to CSV
    df.to_csv('fer2013_sample.csv', index=False)
    
    print(f"Sample dataset created with {len(sample_data)} samples")
    print("Dataset saved as 'fer2013_sample.csv'")
    print("\nNote: This is a synthetic dataset for testing only.")
    print("For real training, download the full FER2013 dataset from:")
    print("https://www.kaggle.com/datasets/msambare/fer2013")
    
    return True

if __name__ == "__main__":
    create_sample_dataset() 