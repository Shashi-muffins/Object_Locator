import base64
import logging
import re
from io import BytesIO
from typing import Dict, List
from qwen_vl_utils import process_vision_info
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from PIL import Image

import torch
from transformers import AutoProcessor, AutoModelForVision2Seq

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI app
app = FastAPI(title="Vision2Seq Coordinate Extractor", version="1.0")

# Enable CORS (customize origins in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model/processor placeholders
model = None
processor = None
device = "cuda" if torch.cuda.is_available() else "cpu"

# Pydantic request model
class UploadRequest(BaseModel):
    Screenshot1: str
    ScreenshotFromExecution1: str
    ObjectName: str

# optional 
def process_vision_info(messages):
    from transformers.image_utils import ImageFeatureExtractionMixin

    images = []
    videos = None

    for m in messages:
        if isinstance(m["content"], list):
            for item in m["content"]:
                if item["type"] == "image":
                    images.append(item["image"])
        elif m.get("type") == "image":
            images.append(m["image"])

    return images, videos


# Decode base64 string to image
def decode_base64_image(encoded_str: str) -> Image.Image:
    try:
        image_data = base64.b64decode(encoded_str)
        return Image.open(BytesIO(image_data)).convert("RGB")
    except Exception as e:
        raise ValueError(f"Failed to decode image: {e}")

# Extract coordinates from text output
def extract_coordinates(text: str) -> List[Dict[str, int]]:
    pattern = r"In Image 2, the object is present at position \((\d+), (\d+)\) to \((\d+), (\d+)\)"
    matches = re.findall(pattern, text)
    return [{"x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)} for x1, y1, x2, y2 in matches]

# Load model and processor
@app.on_event("startup")
def load_model():
    global model, processor
    logger.info("Loading model and processor...")
    model = AutoModelForVision2Seq.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct", torch_dtype="auto", device_map="auto"
    )
    min_pixels = 4 * 28 * 28
    max_pixels = 16384 * 28 * 28
    processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct", min_pixels=min_pixels, max_pixels=max_pixels
    )
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    logger.info("Model and processor loaded successfully.")

# LLM generation
@torch.no_grad()
def generate_response(image1: Image.Image, image2: Image.Image, object_name: str) -> str:
    user_prompt = f"""
    Given an item with the text '{object_name}' on Image 1, analyze its neighboring elements and the overall page structure to understand its context and position. 
    Using this contextual and positional understanding, search for every object with the same or similar text in Image 2—even if the object's text, design, size, 
    style, or position has changed. Do not rely solely on object names or appearances.

    If the object is present in Image 2 (including any duplicates), provide the coordinates for each instance clearly in the following format:
    - 'In Image 2, the object is present at position (x3, y3) to (x4, y4).' 
    For duplicates, list each instance with its coordinates.

    Always report any changes in text (e.g., if 'Log In' became 'Sign In'), style, color, size, or position, and make it explicit which differences you observe. 
    If the object is missing in Image 2, state clearly that it is missing and provide no coordinates for Image 2.
    """

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image1},
                {"type": "image", "image": image2},
                {"type": "text", "text": user_prompt}
            ]
        }
    ]

   # chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
   # image_inputs, video_inputs = processor.preprocess_multimodal(messages)
   # inputs = processor(
   #     text=[chat_text],
   #     images=image_inputs,
   #     videos=video_inputs,
   #     padding=True,
   #     return_tensors="pt"
   # ).to(device)


    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to("cuda")
    
    ##
    #chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    #inputs = processor(
     #   text=chat_text,
     #   images=[image1, image2],
     #   return_tensors="pt",
      #  padding=True
   # ).to(device)


    generated_ids = model.generate(**inputs, max_new_tokens=1000, temperature=0.05, do_sample=True)
    trimmed_output = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
    result = processor.batch_decode(trimmed_output, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    return result

# API Endpoint
@app.post("/upload-json", tags=["Vision2Seq"])
async def upload_json(request: Request):
    try:
        json_data = await request.json()
       # print(json_data)
        prompt = json_data.get("objectName", "").strip()
        encoded_img1 = json_data.get("electronScreenshot", None)
        encoded_img2 = json_data.get("executionScreenshot", None)

        missing = []
        if not encoded_img1:
            missing.append("electronScreenshot")
        if not encoded_img2:
            missing.append("executionScreenshot")
        if not prompt:
            missing.append("ObjectName")
        if missing:
            logger.warning(f"Missing fields: {missing}")
            return JSONResponse(status_code=400, content={"error": f"Missing fields: {', '.join(missing)}"})

        image1 = decode_base64_image(encoded_img1)
        image2 = decode_base64_image(encoded_img2)

        logger.info(f"Processing object: {prompt}")
        llm_output = generate_response(image1, image2, prompt)
        coordinates = extract_coordinates(llm_output)

        return JSONResponse(
            status_code=200,
            content={
                "object_name": prompt,
                "coordinates": coordinates,
                "status": "success",
                "message": llm_output
            }
        )

    except Exception as e:
        logger.exception("Internal Server Error")
        return JSONResponse(status_code=500, content={"status": "error", "error": "Internal Server Error"})
