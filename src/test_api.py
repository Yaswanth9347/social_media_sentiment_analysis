#test_api.py
import requests

url = "http://127.0.0.1:5000/predict"
data = {"text": "This is a great product and works perfectly!"}

response = requests.post(url, json=data)
print("Response from API:", response.json())
