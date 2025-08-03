import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import os

# Load and preprocess dataset
def load_fer2013_data(csv_path):
    """Load and preprocess the FER2013 dataset"""
    try:
        print(f"Loading dataset from: {csv_path}")
        data = pd.read_csv(csv_path)
        print(f"Dataset loaded successfully! Shape: {data.shape}")
        
        # Check if required columns exist
        if 'pixels' not in data.columns or 'emotion' not in data.columns:
            print("Error: Dataset must contain 'pixels' and 'emotion' columns")
            return None, None
        
        pixels = data['pixels'].tolist()
        images = np.array([np.fromstring(p, sep=' ') for p in pixels], dtype=np.float32)
        images = images.reshape(-1, 48, 48, 1) / 255.0  # Normalize pixel values
        labels = to_categorical(data['emotion'], num_classes=7)
        
        print(f"Processed {len(images)} images")
        return images, labels
        
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None, None

def create_model():
    """Create the CNN model architecture"""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(7, activation='softmax')  # 7 classes for emotions
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def main():
    """Main training function"""
    print("🤖 Emotion Recognition Model Training")
    print("=" * 50)
    
    # Try different dataset files
    dataset_files = ['fer2013.csv', 'fer2013_sample.csv']
    images, labels = None, None
    
    for csv_path in dataset_files:
        if os.path.exists(csv_path):
            print(f"Found dataset: {csv_path}")
            images, labels = load_fer2013_data(csv_path)
            if images is not None:
                break
    
    if images is None:
        print("❌ No valid dataset found!")
        print("\nTo create a sample dataset, run:")
        print("python create_sample_dataset.py")
        print("\nOr download the full FER2013 dataset from:")
        print("https://www.kaggle.com/datasets/msambare/fer2013")
        return
    
    # Split data into training and validation sets
    print("Splitting data into training and validation sets...")
    X_train, X_val, y_train, y_val = train_test_split(images, labels, test_size=0.2, random_state=42)
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    
    # Create and train model
    print("\nCreating model...")
    model = create_model()
    
    print("Model architecture:")
    model.summary()
    
    # Train Model
    print("\nTraining model...")
    print("This may take a few minutes...")
    
    history = model.fit(
        X_train, y_train, 
        validation_data=(X_val, y_val), 
        epochs=10,  # Reduced epochs for sample dataset
        batch_size=32,
        verbose=1
    )
    
    # Save the trained model
    model.save('emotion_model.h5')
    print("\n✅ Model has been saved as 'emotion_model.h5'")
    
    # Plot training history
    try:
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(history.history['accuracy'], label='Training Accuracy')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig('training_history.png')
        plt.show()
        
        print("📊 Training history plot saved as 'training_history.png'")
        
    except Exception as e:
        print(f"Could not create training plot: {e}")
    
    print("\n🎉 Training complete!")
    print("You can now use the model with:")
    print("python main_with_emotion.py")

if __name__ == "__main__":
    main() 