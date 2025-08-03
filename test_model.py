import tensorflow as tf
import numpy as np
import os

def test_emotion_model():
    """
    Test the emotion recognition model with a dummy input
    """
    model_path = 'emotion_model.h5'
    
    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found!")
        return False
    
    try:
        # Load the model
        print("Loading emotion recognition model...")
        model = tf.keras.models.load_model(model_path)
        print("Model loaded successfully!")
        
        # Create a dummy input (48x48 grayscale image)
        dummy_input = np.random.random((1, 48, 48, 1)).astype('float32')
        
        # Make prediction
        print("Testing model with dummy input...")
        prediction = model.predict(dummy_input, verbose=0)
        
        # Get emotion labels
        emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        
        # Get predicted emotion
        emotion_idx = np.argmax(prediction[0])
        emotion = emotion_labels[emotion_idx]
        confidence = prediction[0][emotion_idx]
        
        print(f"Model test successful!")
        print(f"Predicted emotion: {emotion}")
        print(f"Confidence: {confidence:.4f}")
        print(f"All predictions: {prediction[0]}")
        
        return True
        
    except Exception as e:
        print(f"Error testing model: {e}")
        return False

if __name__ == "__main__":
    test_emotion_model() 