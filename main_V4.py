import os
import time
import base64
import uuid
from datetime import datetime
from io import BytesIO

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# AI Libraries
from google import genai
import google.generativeai as genai_config
from openai import OpenAI
from transformers import pipeline
from PIL import Image
import scipy
import numpy as np

# Load environment variables
load_dotenv()

# API Keys
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY_3")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

if not GOOGLE_API_KEY:
    print("WARNING: GOOGLE_API_KEY_2 not found in .env file")
if not OPENAI_API_KEY:
    print("WARNING: OPENAI_API_KEY not found in .env file")

# Initialize clients
gemini_client = genai.Client(api_key=GOOGLE_API_KEY) if GOOGLE_API_KEY else None
genai_config.configure(api_key=GOOGLE_API_KEY) if GOOGLE_API_KEY else None
openai_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

# Load music generation model (this might take time on first run)
print("Loading MusicGen model...")
music_synthesiser = pipeline("text-to-audio", "facebook/musicgen-small")
print("MusicGen model loaded successfully!")

# Create FastAPI app
app = FastAPI(
    title="Unified AI Generation API",
    description="Text-to-Image, Text-to-Video, Text-to-Music, Text-to-Speech, and Image Editing",
    version="1.0.0"
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create output directories
OUTPUT_DIRS = {
    "images": "generated_images",
    "videos": "generated_videos",
    "music": "generated_music",
    "audio": "generated_audio",
    "edited": "edited_images"
}

for dir_path in OUTPUT_DIRS.values():
    os.makedirs(dir_path, exist_ok=True)

# Mount static file directories
app.mount("/generated_images", StaticFiles(directory=OUTPUT_DIRS["images"]), name="generated_images")
app.mount("/generated_videos", StaticFiles(directory=OUTPUT_DIRS["videos"]), name="generated_videos")
app.mount("/generated_music", StaticFiles(directory=OUTPUT_DIRS["music"]), name="generated_music")
app.mount("/generated_audio", StaticFiles(directory=OUTPUT_DIRS["audio"]), name="generated_audio")
app.mount("/edited_images", StaticFiles(directory=OUTPUT_DIRS["edited"]), name="edited_images")

# Video generation status tracker
video_status = {}
music_status = {}

# Request Models
class TextPrompt(BaseModel):
    prompt: str

class VideoRequest(BaseModel):
    prompt: str
    aspect_ratio: str = "16:9"  # Default to landscape

class TTSRequest(BaseModel):
    prompt: str
    voice: str = "alloy"
    model: str = "gpt-4o-mini-tts"

# ============================================================
# TEXT-TO-IMAGE ENDPOINT
# ============================================================

@app.post("/generate-image/")
async def generate_image(request: TextPrompt):
    """Generate an image from text prompt using Gemini"""
    if not request.prompt:
        raise HTTPException(status_code=400, detail="Prompt is required")
    
    if not gemini_client:
        raise HTTPException(status_code=500, detail="Gemini API key not configured")

    try:
        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash-image-preview",
            contents=[request.prompt],
        )

        image_bytes = None
        for part in response.candidates[0].content.parts:
            if part.inline_data is not None:
                image_bytes = part.inline_data.data
                break

        if not image_bytes:
            text_response = response.candidates[0].content.parts[0].text if response.candidates[0].content.parts else "No response"
            return JSONResponse(
                status_code=200,
                content={"message": "No image generated", "text_response": text_response}
            )

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"generated_{timestamp}.png"
        filepath = os.path.join(OUTPUT_DIRS["images"], filename)
        image = Image.open(BytesIO(image_bytes))
        image.save(filepath)

        return {
                "message": "Image generated successfully",
                "image_url": f"/generated_images/{filename}",
                "filename": filename
            }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================
# TEXT-TO-VIDEO ENDPOINTS
# ============================================================

def generate_video_task(job_id: str, prompt: str, aspect_ratio: str):
    """Background task for video generation"""
    try:
        video_status[job_id] = {
            "status": "processing", 
            "message": "Video generation started",
            "aspect_ratio": aspect_ratio
        }
        
        operation = gemini_client.models.generate_videos(
            model="veo-3.0-generate-001",
            prompt=prompt,
            config={
                "aspect_ratio": aspect_ratio
            }
        )
        
        while not operation.done:
            video_status[job_id] = {
                "status": "processing", 
                "message": "Waiting for video generation...",
                "aspect_ratio": aspect_ratio
            }
            time.sleep(10)
            operation = gemini_client.operations.get(operation)
        
        generated_video = operation.response.generated_videos[0]
        gemini_client.files.download(file=generated_video.video)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"video_{timestamp}_{job_id[:8]}_{aspect_ratio.replace(':', 'x')}.mp4"
        filepath = os.path.join(OUTPUT_DIRS["videos"], filename)
        generated_video.video.save(filepath)
        
        video_status[job_id] = {
            "status": "completed",
            "message": "Video generated successfully",
            "video_url": f"/generated_videos/{filename}",
            "filename": filename,
            "aspect_ratio": aspect_ratio
        }
        
    except Exception as e:
        video_status[job_id] = {
            "status": "failed",
            "message": f"Error: {str(e)}",
            "aspect_ratio": aspect_ratio
        }

@app.post("/generate-video/")
async def generate_video(request: VideoRequest, background_tasks: BackgroundTasks):
    """Start video generation from text prompt with aspect ratio"""
    if not request.prompt:
        raise HTTPException(status_code=400, detail="Prompt is required")
    
    # Validate aspect ratio
    valid_ratios = ["9:16", "16:9"]
    if request.aspect_ratio not in valid_ratios:
        raise HTTPException(
            status_code=400, 
            detail=f"Invalid aspect ratio. Choose from: {', '.join(valid_ratios)}"
        )
    
    if not gemini_client:
        raise HTTPException(status_code=500, detail="Gemini API key not configured")
    
    job_id = str(uuid.uuid4())
    video_status[job_id] = {
        "status": "queued", 
        "message": "Video generation queued",
        "aspect_ratio": request.aspect_ratio
    }
    background_tasks.add_task(generate_video_task, job_id, request.prompt, request.aspect_ratio)
    
    return {
        "job_id": job_id,
        "status": "queued",
        "message": "Video generation started. Use /video-status/{job_id} to check progress",
        "aspect_ratio": request.aspect_ratio
    }

@app.get("/video-status/{job_id}")
async def check_video_status(job_id: str):
    """Check video generation status"""
    if job_id not in video_status:
        raise HTTPException(status_code=404, detail="Job ID not found")
    return video_status[job_id]

# ============================================================
# TEXT-TO-MUSIC ENDPOINT
# ============================================================

def generate_music_task(job_id: str, prompt: str):
    """Background task for music generation"""
    try:
        music_status[job_id] = {"status": "processing", "message": "Music generation started"}
        
        start_time = time.time()
        
        # Generate music
        music = music_synthesiser(prompt, forward_params={"do_sample": True})
        sampling_rate = music["sampling_rate"]
        audio = music["audio"]

        # Normalize audio
        audio_int16 = np.int16(audio / np.max(np.abs(audio)) * 32767)

        filename = f"musicgen_{uuid.uuid4().hex[:8]}.wav"
        output_path = os.path.join(OUTPUT_DIRS["music"], filename)
        scipy.io.wavfile.write(output_path, rate=sampling_rate, data=audio_int16)

        elapsed_time = time.time() - start_time

        music_status[job_id] = {
            "status": "completed",
            "message": "Music generated successfully",
            "music_url": f"/generated_music/{filename}",
            "filename": filename,
            "time_taken": f"{elapsed_time:.2f} seconds"
        }
        
    except Exception as e:
        music_status[job_id] = {
            "status": "failed",
            "message": f"Error: {str(e)}"
        }
        print(f"Music generation error for job {job_id}: {str(e)}")

@app.post("/generate-music/")
async def generate_music(request: TextPrompt, background_tasks: BackgroundTasks):
    """Generate music from text prompt using MusicGen"""
    if not request.prompt:
        raise HTTPException(status_code=400, detail="Prompt is required")
    
    # Validate prompt
    if len(request.prompt.strip()) < 5:
        raise HTTPException(
            status_code=400, 
            detail="Prompt too short. Please provide a description (at least 5 characters)"
        )
    
    job_id = str(uuid.uuid4())
    music_status[job_id] = {"status": "queued", "message": "Music generation queued"}
    background_tasks.add_task(generate_music_task, job_id, request.prompt)
    
    return {
        "job_id": job_id,
        "status": "queued",
        "message": "Music generation started. Use /music-status/{job_id} to check progress",
        "note": "Music generation typically takes 30-60 seconds"
    }

@app.get("/music-status/{job_id}")
async def check_music_status(job_id: str):
    """Check music generation status"""
    if job_id not in music_status:
        raise HTTPException(status_code=404, detail="Job ID not found")
    return music_status[job_id]

# ============================================================
# TEXT-TO-SPEECH ENDPOINT
# ============================================================

@app.post("/generate-speech/")
async def generate_speech(request: TTSRequest):
    """Generate speech from text using OpenAI TTS"""
    if not request.prompt:
        raise HTTPException(status_code=400, detail="Prompt is required")
    
    if not openai_client:
        raise HTTPException(status_code=500, detail="OpenAI API key not configured")

    valid_voices = ["alloy", "echo", "fable", "onyx", "nova", "shimmer"]
    if request.voice not in valid_voices:
        raise HTTPException(
            status_code=400, 
            detail=f"Invalid voice. Choose from: {', '.join(valid_voices)}"
        )

    try:
        response = openai_client.audio.speech.create(
            model=request.model,
            voice=request.voice,
            input=request.prompt
        )

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"speech_{timestamp}.mp3"
        filepath = os.path.join(OUTPUT_DIRS["audio"], filename)
        
        # Stream response to file
        response.stream_to_file(filepath)

        # Verify file was created
        if not os.path.exists(filepath):
            raise HTTPException(status_code=500, detail="Failed to save audio file")
        
        return {
            "message": "Speech generated successfully",
            "audio_url": f"/generated_audio/{filename}",
            "filename": filename,
            "voice": request.voice,
            "model": request.model,
            "file_path": filepath,
            "file_size": os.path.getsize(filepath)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================
# IMAGE EDITING ENDPOINT
# ============================================================

@app.post("/edit-image/")
async def edit_image(
    prompt: str = Form(...),
    image: UploadFile = File(...)
):
    """Edit an image using text prompt and uploaded image"""
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt is required")
    
    if not GOOGLE_API_KEY:
        raise HTTPException(status_code=500, detail="Gemini API key not configured")

    try:
        image_bytes = await image.read()
        input_image = Image.open(BytesIO(image_bytes)).convert("RGB")

        model = genai_config.GenerativeModel('gemini-2.5-flash-image-preview')
        response = model.generate_content([prompt, input_image])

        generated_image_bytes = None
        if hasattr(response, 'candidates') and response.candidates:
            candidate = response.candidates[0]
            for part in candidate.content.parts:
                if hasattr(part, 'inline_data') and part.inline_data:
                    generated_image_bytes = part.inline_data.data
                    break
        
        if not generated_image_bytes:
            text_response = response.text if hasattr(response, 'text') else "No response"
            return JSONResponse(
                status_code=200,
                content={"message": "No image generated", "text_response": text_response}
            )

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"edited_{timestamp}.png"
        filepath = os.path.join(OUTPUT_DIRS["edited"], filename)
        
        generated_image = Image.open(BytesIO(generated_image_bytes))
        generated_image.save(filepath)

        return {
            "message": "Image edited successfully",
            "image_url": f"/edited_images/{filename}",
            "filename": filename,
            "prompt": prompt,
            "original_filename": image.filename
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================
# ROOT & INFO ENDPOINTS
# ============================================================

@app.get("/")
async def root():
    """API information and available endpoints"""
    return {
        "message": "🚀 Unified AI Generation API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "text_to_image": "POST /generate-image/",
            "text_to_video": "POST /generate-video/",
            "video_status": "GET /video-status/{job_id}",
            "text_to_music": "POST /generate-music/",
            "text_to_speech": "POST /generate-speech/",
            "image_editing": "POST /edit-image/"
        },
        "docs": "/docs",
        "available_voices": ["alloy", "echo", "fable", "onyx", "nova", "shimmer"],
        "video_aspect_ratios": ["9:16", "16:9"]
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "api_keys_configured": {
            "google": GOOGLE_API_KEY is not None,
            "openai": OPENAI_API_KEY is not None
        }
    }

# Run server if executed directly
if __name__ == "__main__":
    import uvicorn
    print("Starting Unified AI Generation API...")
    # Use import string for reload to work properly
    uvicorn.run("main_V4:app", host="0.0.0.0", port=8000, reload=True)