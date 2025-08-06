import logging
import re
import io
from typing import Dict, List

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image

import torch
from transformers import AutoProcessor, AutoModelForVision2Seq

# Setup structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("Vision2SeqApp")

# Initialize FastAPI
app = FastAPI(title="Vision2Seq Coordinate Extractor", version="1.0")

# Enable CORS (Allow all for now; restrict in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model/processor
model = None
processor = None
device = "cuda" if torch.cuda.is_available() else "cpu"


def process_vision_info(messages):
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


# check for the working of API
@app.get("/get_nearestElements")
def get_nearest_elements():
    return {"message": "API working!"}


def extract_coordinates(text: str) -> List[Dict[str, object]]:
    pattern = r'"(.*?)"\s*-\s*\((\d+), (\d+)\) to \((\d+), (\d+)\)'
    matches = re.findall(pattern, text)
    if not matches:
        logger.warning("No coordinates found in the output.")
    return [
        {"name": name, "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)}
        for name, x1, y1, x2, y2 in matches
    ]


@app.on_event("startup")
def load_model():
    global model, processor
    logger.info("Loading model and processor...")

    try:
        model = AutoModelForVision2Seq.from_pretrained(
            "Qwen/Qwen2.5-VL-7B-Instruct", torch_dtype="auto", device_map="auto"
        )
        processor = AutoProcessor.from_pretrained(
            "Qwen/Qwen2.5-VL-7B-Instruct",
            min_pixels=4 * 28 * 28,
            max_pixels=16384 * 28 * 28
        )
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        logger.info("Model and processor loaded successfully.")
    except Exception as e:
        logger.exception("Failed to load model/processor.")
        raise RuntimeError("Startup failed: model not loaded.")


@torch.no_grad()
def generate_response(image: Image.Image) -> str:
    prompt = f"""
    You are given an image where a specific target item is **highlighted** using a distinct color or bounding box. No object names or labels are provided — only visual cues and the object ID for the target.
    
    Your task is to:
    1. **Locate** and identify the target item based on its visual features and highlight.
    2. Detect and list the **top 10 closest surrounding items** based on their **spatial distance** from the target item.
    3. Among these surrounding items, prioritize those that are:
        - **Functionally related** (typically used alongside the target item),
        - **Contextually related** (part of the same UI environment or interaction),
        - **Clearly visible**, even if **unlabeled or generic** (e.g., "toggle switch", "dropdown menu", "search bar", "radio button", etc.).

    4. For each detected item (including the target), provide:
        - A specific and recognizable name based on its visual appearance (e.g., "search icon", "submit button", "profile avatar"),
        - Its coordinates in the format `(x1, y1) to (x2, y2)`.

    Return your answer in the following format:

    Target Item: "target_item_name"  
    Coordinates: (x1, y1) to (x2, y2)

    Top 10 Closest and Related Items:  
    1. item_1_name - (x1, y1) to (x2, y2)  
    2. item_2_name - (x1, y1) to (x2, y2)  
    ...  
    10. item_10_name - (x1, y1) to (x2, y2)

    Note:
    - Do **not** rely on any pre-labeled object names — all identifications must be inferred visually.
    - If fewer than 10 items are present or qualify based on relevance and proximity, list only those that meet the criteria.
    """

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    try:
        text_input = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        image_inputs, video_inputs = process_vision_info(messages)

        inputs = processor(
            text=[text_input],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(device)

        generated_ids = model.generate(
            **inputs, max_new_tokens=1000, temperature=0.05, do_sample=True
        )
        trimmed_output = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
        result = processor.batch_decode(
            trimmed_output,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        if not result.strip():
            logger.warning("LLM output is empty.")
            return "LLM failed to generate a valid response."

        return result

    except Exception as e:
        logger.exception("Failed during model generation.")
        return "LLM processing failed."


@app.post("/get_nearestElements")
async def get_nearest_elements(image: UploadFile = File(...)):
    try:
        if not image:
            raise HTTPException(status_code=400, detail="No image file provided.")

        if not image.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Uploaded file is not an image.")

        content = await image.read()

        try:
            pil_image = Image.open(io.BytesIO(content)).convert("RGB")
        except Exception:
            raise HTTPException(status_code=400, detail="Unable to open uploaded image.")

        logger.info(f"Processing image: {image.filename}")
        llm_output = generate_response(pil_image)

        # If generation failed or is incomplete
        if "failed" in llm_output.lower() or not llm_output.strip():
            logger.warning("No valid output from model.")
            return JSONResponse(
                status_code=204,
                content={
                    "status": "no_content",
                    "message": "Model failed to generate a valid response.",
                    "coordinates": [],
                    "raw_output": llm_output
                }
            )

        coordinates = extract_coordinates(llm_output)

        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "coordinates": coordinates,
                "raw_output": llm_output
            }
        )

    except Exception as e:
        logger.exception("Unexpected error during request processing.")
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": "Internal Server Error"}
        )