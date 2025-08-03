#!/usr/bin/env python3
"""
Emotion Recognition Demo
This script demonstrates all the working features of the project.
"""

import os
import sys
import time

def print_banner():
    """Print a nice banner"""
    print("=" * 60)
    print("🎭 EMOTION RECOGNITION PROJECT DEMO")
    print("=" * 60)
    print()

def check_files():
    """Check if all required files exist"""
    print("📁 Checking project files...")
    
    files_to_check = [
        ("emotion_model.h5", "Trained model"),
        ("main.py", "Basic face detection"),
        ("main_with_emotion.py", "Emotion recognition"),
        ("test_model.py", "Model testing"),
        ("requirements.txt", "Dependencies"),
        ("README.md", "Documentation")
    ]
    
    all_good = True
    for filename, description in files_to_check:
        if os.path.exists(filename):
            print(f"✅ {filename} - {description}")
        else:
            print(f"❌ {filename} - {description} (MISSING)")
            all_good = False
    
    print()
    return all_good

def test_model():
    """Test the emotion recognition model"""
    print("🧪 Testing emotion recognition model...")
    try:
        import subprocess
        result = subprocess.run([sys.executable, "test_model.py"], 
                              capture_output=True, text=True, timeout=30)
        if result.returncode == 0:
            print("✅ Model test successful!")
            return True
        else:
            print(f"❌ Model test failed: {result.stderr}")
            return False
    except Exception as e:
        print(f"❌ Model test error: {e}")
        return False

def show_usage():
    """Show usage instructions"""
    print("🚀 USAGE INSTRUCTIONS:")
    print("-" * 40)
    print("1. Basic Face Detection:")
    print("   python main.py")
    print("   (Press 'q' to exit)")
    print()
    print("2. Emotion Recognition:")
    print("   python main_with_emotion.py")
    print("   (Press 'q' to exit)")
    print()
    print("3. Test Model:")
    print("   python test_model.py")
    print()
    print("4. Setup (if needed):")
    print("   python setup.py")
    print()

def main():
    """Main demo function"""
    print_banner()
    
    # Check files
    if not check_files():
        print("⚠️  Some files are missing. Run 'python setup.py' to fix.")
        return
    
    # Test model
    if not test_model():
        print("⚠️  Model test failed. Check the error messages above.")
        return
    
    print("🎉 All tests passed! The project is ready to use.")
    print()
    
    # Show usage
    show_usage()
    
    print("💡 TROUBLESHOOTING:")
    print("- If webcam doesn't open, check if it's connected and not in use")
    print("- If model doesn't load, run 'python test_model.py' to verify")
    print("- For any issues, check the README.md file for detailed instructions")
    print()
    print("🎯 Ready to detect emotions! Try running 'python main_with_emotion.py'")

if __name__ == "__main__":
    main() 