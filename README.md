# Emotion Recognition

![image](https://github.com/user-attachments/assets/7cf85eef-9ca7-472c-b092-f2cefafd3d15)

## Overview

**Emotion Recognition** is a cutting-edge deep learning project designed to detect and classify human emotions based on facial expressions. Using a Convolutional Neural Network (CNN), the model is trained on the FER2013 dataset and can accurately recognize seven distinct emotions:  
**Angry**, **Disgust**, **Fear**, **Happy**, **Sad**, **Surprise**, and **Neutral**.

## Features

- **Real-Time Emotion Detection**: Analyze emotions live using webcam input.  
- **High Accuracy**: Powered by TensorFlow and trained on a robust dataset.  
- **User-Friendly Interface**: Simple, intuitive design for seamless interaction.  

## Technologies Used

- **Programming Language**: Python  
- **Libraries and Frameworks**:  
  - TensorFlow  
  - OpenCV  
  - NumPy  
  - Matplotlib  
  - Pandas  
  - scikit-learn  

---

## Quick Start

### Option 1: Automatic Setup (Recommended)
Run the automated setup script that handles everything:
```bash
python setup.py
```

### Option 2: Manual Setup

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/AnubhavChaturvedi-GitHub/Emotion-Recognition.git
   cd Emotion-Recognition
   ```

2. **Create a Virtual Environment** *(Optional but Recommended)*:
   ```bash
   python -m venv venv
   source venv/bin/activate  # For Windows: venv\Scripts\activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Download Dataset** (if needed):
   ```bash
   python download_dataset.py
   ```

---

## Usage

### Basic Face Detection
Start the webcam-based face detection system:
```bash
python main.py
```

### Emotion Recognition
Start the webcam-based emotion detection system:
```bash
python main_with_emotion.py
```

### Test the Model
Test the trained model with dummy data:
```bash
python test_model.py
```

### Train New Model
Train the CNN model on the FER2013 dataset:
```bash
python model_maker.py
```

---
![image](https://github.com/user-attachments/assets/cc596ba5-18c9-4a21-9fa4-c6e4b2ffcc68)

## Troubleshooting

### Common Issues and Solutions

1. **"No such file or directory: 'fer2013.csv'"**
   - **Solution**: Run `python download_dataset.py` or manually download from Kaggle
   - **Alternative**: The model file `emotion_model.h5` is already included, so you can skip training

2. **Webcam not opening**
   - **Solution**: Check if webcam is connected and not used by other applications
   - **Alternative**: Try changing the camera index in the code (e.g., `cv2.VideoCapture(1)`)

3. **Model loading errors**
   - **Solution**: Run `python test_model.py` to verify model integrity
   - **Alternative**: Retrain the model with `python model_maker.py`

4. **Import errors**
   - **Solution**: Install dependencies with `pip install -r requirements.txt`
   - **Alternative**: Install packages individually as needed

### Performance Tips

- **GPU Acceleration**: Install TensorFlow-GPU for better performance
- **Camera Quality**: Better lighting and camera quality improve accuracy
- **Face Position**: Position your face clearly in the camera view

---

## Contributing

Contributions are welcome! If you have any ideas for improvements or new features, feel free to submit an issue or open a pull request.

---

## License

This project is for educational and research purposes only. Dataset and models are sourced from publicly available repositories under their respective licenses.


---

## Acknowledgements

- **FER2013 Dataset**: A publicly available dataset for emotion recognition.  
- **OpenCV**: For real-time video processing.  
- **TensorFlow**: For deep learning model training and inference.  

