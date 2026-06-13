import requests
import json
from PIL import Image
import io
import os

def test_api_with_image(image_path, api_url="http://localhost:8000/predict"):
    """Test the API with a local image file."""
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return
    
    try:
        # Open and prepare the image
        with open(image_path, 'rb') as f:
            files = {'file': (os.path.basename(image_path), f, 'image/jpeg')}
            
            # Send the request
            response = requests.post(api_url, files=files)
            
            # Print the result
            if response.status_code == 200:
                result = response.json()
                print(f"✅ Success! Result: {json.dumps(result, indent=2)}")
            else:
                print(f"❌ Error: {response.status_code} - {response.text}")
    
    except Exception as e:
        print(f"❌ Exception: {str(e)}")

def test_api_health(api_url="http://localhost:8000/health"):
    """Test the health endpoint."""
    try:
        response = requests.get(api_url)
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Health check passed: {json.dumps(result, indent=2)}")
        else:
            print(f"❌ Health check failed: {response.status_code} - {response.text}")
    except Exception as e:
        print(f"❌ Health check exception: {str(e)}")

if __name__ == "__main__":
    # Test health endpoint
    print("Testing health endpoint...")
    test_api_health()
    
    # Test with a sample image
    print("\nTesting prediction endpoint...")
    # Replace with an actual image path from your dataset
    test_image_path = "Datasets/00001.png"  # Change this to a valid image path
    test_api_with_image(test_image_path)