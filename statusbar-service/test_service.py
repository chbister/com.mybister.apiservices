import io
import requests
from PIL import Image

def test_health():
    url = "http://localhost:8001/health"
    try:
        response = requests.get(url)
        print(f"Health check status: {response.status_code}")
        print(f"Health check response: {response.json()}")
    except Exception as e:
        print(f"Health check failed: {e}")

def test_edit_statusbar():
    url = "http://localhost:8001/v1/statusbar/edit"
    
    # Create a dummy image (1080x1920, solid blue)
    img = Image.new('RGB', (1080, 1920), color=(73, 109, 137))
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='PNG')
    img_byte_arr.seek(0)
    
    files = {
        'image': ('test.png', img_byte_arr, 'image/png')
    }
    data = {
        'time': '12:34',
        'platform': 'ios'
    }
    
    try:
        response = requests.post(url, files=files, data=data)
        print(f"Edit statusbar status: {response.status_code}")
        if response.status_code == 200:
            modified_img = Image.open(io.BytesIO(response.content))
            print(f"Modified image size: {modified_img.size}")
            modified_img.save('output_test.png')
            print("Saved modified image to output_test.png")
        else:
            print(f"Response: {response.text}")
    except Exception as e:
        print(f"Edit statusbar failed: {e}")

if __name__ == "__main__":
    # This script assumes the service is running on localhost:8000
    # You can run it with: python3 app/main.py and then run this script in another terminal
    # Or just run it after starting the service in docker.
    test_health()
    test_edit_statusbar()
