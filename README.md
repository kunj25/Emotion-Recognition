😃 Emotion Recognition using Deep Learning

<img width="860" height="439" alt="389175415-7cf85eef-9ca7-472c-b092-f2cefafd3d15" src="https://github.com/user-attachments/assets/8a74abc0-6414-4583-bfaa-76ea50bc8d3e" />



🧠 Overview
Emotion Recognition is a deep learning-based project that detects and classifies human emotions from facial expressions using a Convolutional Neural Network (CNN). The system is trained on the FER2013 dataset and is capable of recognizing the following seven emotions:


😠 Angry 🤢 Disgust 😨 Fear 😄 Happy 😢 Sad 😲 Surprise 😐 Neutral



🔍 Features
✅ Real-Time Emotion Detection via webcam
📈 High Accuracy with a pre-trained CNN model using TensorFlow
🖥️ Simple GUI/CLI Interface for ease of use
🔧 Custom Training support using FER2013 dataset



🛠️ Tech Stack
 Language: Python
 Libraries/Frameworks:
 TensorFlow
 OpenCV
 NumPy
 Matplotlib
 Pandas
 scikit-learn

🚀 Getting Started

📦 Option 1: Automatic Setup (Recommended)

     python setup.py

🛠️ Option 2: Manual Setup

1. Clone the Repository
      
      git clone https://github.com/AnubhavChaturvedi-GitHub/Emotion-Recognition.git
      
      cd Emotion-Recognition

3. (Optional) Create Virtual Environment

      python -m venv venv
      
      source venv/bin/activate      Windows: venv\Scripts\activate

5. Install Dependencies

      pip install -r requirements.txt
      
6.  Download Dataset

      python download_dataset.py

      
🧪 Usage Guide
▶️ Real-Time Emotion Recognition

    python main_with_emotion.py

🎥 Webcam-Based Face Detection Only

    python main.py

🧬 Test the Pretrained Model

    python test_model.py

📚 Train the CNN Model

    python model_maker.py


🛠️ Troubleshooting


| Issue                   | Solution                                                                   |
| ----------------------- | -------------------------------------------------------------------------- |
| `fer2013.csv` not found | Run `python download_dataset.py` or manually download it                   |
| Webcam not working      | Ensure camera is connected or change index (e.g. `cv2.VideoCapture(1)`)    |
| Model loading errors    | Run `python test_model.py` to check model or retrain with `model_maker.py` |
| Import/Module errors    | Reinstall packages using `pip install -r requirements.txt`                 |




💡 Tips for Best Performance
Use TensorFlow-GPU for faster training
Use a high-quality webcam with good lighting
Keep your face centered and clearly visible



🤝 Contributing
We welcome contributions! Feel free to fork the repo, submit issues, or create pull requests to improve the project.



📌 License
This project is for educational and research purposes only. Dataset and models are sourced from publicly available repositories under their respective licenses.
