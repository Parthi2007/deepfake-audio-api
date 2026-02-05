# Deepfake Audio Detection API

This API detects whether an audio sample is AI-generated or Human-produced using the `mo-thecreator/Deepfake-audio-detection` model.

## Tech Stack
- **Backend:** Python / FastAPI
- **ML:** HuggingFace Transformers
- **Server:** Uvicorn

## Setup & Running Locally

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Server:**
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000
   ```

## API Usage

### Endpoint: `POST /detect`
**Header:**
`X-API-Key: mysecret123`

**Request Body:**
```json
{
  "audio_base64": "<base64_encoded_mp3_data>"
}
```

**Response:**
```json
{
  "result": "AI_GENERATED",
  "confidence": 0.9854
}
```

## Curl Example
```bash
curl -X POST http://localhost:8000/detect \
     -H "Content-Type: application/json" \
     -H "X-API-Key: mysecret123" \
     -d '{"audio_base64": "UklGRiQAAABXQVZFZm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQAAAAA="}'
```
*(Note: The base64 above is a dummy tiny wav header for illustration)*

## Deployment Instructions

### 1. Render
- Connect your GitHub repo.
- Select **Web Service**.
- Build Command: `pip install -r requirements.txt`
- Start Command: `uvicorn main:app --host 0.0.0.0 --port 8000`
- Add Environment Variables if needed (though the key is hardcoded in this template).

### 2. Railway
- Connect your GitHub repo.
- Railway will automatically detect the `Dockerfile` or `requirements.txt`.
- It will deploy and provide a public URL.

### 3. HuggingFace Spaces
- Create a new Space.
- Select **Docker** as the Space SDK.
- Upload the contents of the `app/` directory (including `Dockerfile`, `main.py`, and `requirements.txt`).
- HuggingFace will build the container and host the API.

## Sample Base64 Request
You can generate a base64 string from an MP3 file using Python:
```python
import base64

with open("sample.mp3", "rb") as f:
    encoded = base64.b64encode(f.read()).decode()
    print(encoded)
```
