import requests
import os

def download_fer2013_dataset():
    """
    Download the FER2013 dataset from a reliable source
    """
    url = "https://raw.githubusercontent.com/muxspace/facial_expressions/master/fer2013.csv"
    filename = "fer2013.csv"
    
    print("Downloading FER2013 dataset...")
    print("This may take a few minutes depending on your internet connection...")
    
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        with open(filename, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        print(f"Dataset downloaded successfully as '{filename}'")
        print(f"File size: {os.path.getsize(filename) / (1024*1024):.2f} MB")
        
    except requests.exceptions.RequestException as e:
        print(f"Error downloading dataset: {e}")
        print("\nAlternative: You can manually download the dataset from:")
        print("https://www.kaggle.com/datasets/msambare/fer2013")
        print("Place the 'fer2013.csv' file in this directory.")
        return False
    
    return True

if __name__ == "__main__":
    download_fer2013_dataset() 