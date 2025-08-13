from fastapi import FastAPI, status, File, Form, UploadFile, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, StreamingResponse
from starlette.responses import RedirectResponse
from fastapi.middleware.cors import CORSMiddleware

from segment_anything import SamAutomaticMaskGenerator, sam_model_registry, SamPredictor
from segment_anything_2.sam2_image_predictor import SAM2ImagePredictor
from segment_anything_2.build_sam import build_sam2, build_sam2_video_predictor
from segment_anything_2.automatic_mask_generator import SAM2AutomaticMaskGenerator

import os
import cv2
import time
import torch
import shutil
import zipfile
import tempfile
import numpy as np
from io import BytesIO
from PIL import Image
import matplotlib.pyplot as plt
from base64 import b64encode, b64decode
import random
import atexit

# ------------------------
# Utility Functions
# ------------------------

def pil_image_to_base64(image):
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    img_str = b64encode(buffered.getvalue()).decode("utf-8")
    return img_str

def read_content(file_path: str) -> str:
    """Read the content of target file"""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    return content

# ------------------------
# Setup Device and Models
# ------------------------

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Using device: {device}')

use_sam2 = False  # Set True if you want to use SAM2 version models

if not use_sam2:
    # Base and Engineer 1 use sam_vit_x models with potential differences
    # Load base version - model_type "vit_b"
    sam_checkpoint_base = "sam_vit_b_0b3195.pth"
    sam_checkpoint_eng1 = "sam_vit_l_0b3195.pth"
    model_type_base = "vit_b"  # Base uses vit_b
    model_type_eng1 = "vit_l"  # Engineer 1 uses vit_l

    print("Loading base SAM model")
    sam_base = sam_model_registry[model_type_base](checkpoint=sam_checkpoint_base).to(device)
    predictor_base = SamPredictor(sam_base)
    mask_generator_base = SamAutomaticMaskGenerator(sam_base)

    print("Loading Engineer 1 SAM model")
    sam_eng1 = sam_model_registry[model_type_eng1](checkpoint=sam_checkpoint_eng1).to(device)
    predictor_eng1 = SamPredictor(sam_eng1)
    mask_generator_eng1 = SamAutomaticMaskGenerator(sam_eng1)

else:
    # SAM2 setup (currently unused)
    sam2_checkpoint = "sam2_hiera_tiny.pt"
    model_cfg = "sam2_hiera_t.yaml"
    sam2_model = build_sam2(model_cfg, sam2_checkpoint, device=device)
    predictor_sam2 = SAM2ImagePredictor(sam2_model)
    vid_predictor = build_sam2_video_predictor(model_cfg, sam2_checkpoint)
    inference_state = None
    mask_generator_sam2 = SAM2AutomaticMaskGenerator(sam2_model)

# ------------------------
# FastAPI App Setup
# ------------------------

app = FastAPI(debug=True)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

palette = [random.randint(0, 255) for _ in range(256*3)]

input_point = []
input_label = []
masks = []
segmented_mask = []
interactive_mask = []
mask_input = None

GLOBAL_IMAGE = None
GLOBAL_MASK = None
GLOBAL_ZIPBUFFER = None

# ------------------------
# Base Endpoints (/image_base)
# ------------------------

@app.post("/image_base")
async def process_images_base(image: UploadFile = File(...)):
    """
    Base code's /image endpoint under /image_base to keep all base features intact
    """
    global segmented_mask, interactive_mask
    global GLOBAL_IMAGE, GLOBAL_MASK, GLOBAL_ZIPBUFFER

    segmented_mask = []
    interactive_mask = []

    image_data = await image.read()
    image_data = BytesIO(image_data)
    img = np.array(Image.open(image_data))
    print("Base: get image", img.shape)
    GLOBAL_IMAGE = img[:, :, :-1]  # removing alpha channel if present
    GLOBAL_MASK = None
    GLOBAL_ZIPBUFFER = None

    predictor_base.set_image(GLOBAL_IMAGE)

    return JSONResponse(
        content={"message": "Base images received successfully"},
        status_code=200,
    )

# ------------------------
# Engineer 1 Endpoints (/image_eng1)
# ------------------------

@app.post("/image_eng1")
async def process_images_eng1(image: UploadFile = File(...)):
    """
    Engineer 1's /image endpoint renamed to /image_eng1
    """
    global segmented_mask, interactive_mask
    global GLOBAL_IMAGE, GLOBAL_MASK, GLOBAL_ZIPBUFFER

    segmented_mask = []
    interactive_mask = []

    image_data = await image.read()
    image_data = BytesIO(image_data)
    img = np.array(Image.open(image_data))
    print("Engineer 1: get image", img.shape)
    GLOBAL_IMAGE = img[:, :, :-1]  # removing alpha channel if present
    GLOBAL_MASK = None
    GLOBAL_ZIPBUFFER = None

    predictor_eng1.set_image(GLOBAL_IMAGE)

    return JSONResponse(
        content={"message": "Engineer 1 images received successfully"},
        status_code=200,
    )

# ------------------------
# Engineer 2 Endpoints (/image_eng2 and postprocess)
# ------------------------

# Postprocessing functions from engineer 2's code

def process_lane_lines(image):
    """Process lane segmentation to extract centerlines from colored lanes"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_blue = np.array([100, 50, 50])
    upper_blue = np.array([130, 255, 255])
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    bright_mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)[1]
    lane_mask = cv2.bitwise_or(blue_mask, bright_mask)

    kernel = np.ones((3, 3), np.uint8)
    lane_mask = cv2.morphologyEx(lane_mask, cv2.MORPH_CLOSE, kernel)
    lane_mask = cv2.morphologyEx(lane_mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(lane_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    centerlines = []
    for contour in contours:
        if cv2.contourArea(contour) < 100:
            continue
        temp_mask = np.zeros(lane_mask.shape, dtype=np.uint8)
        cv2.fillPoly(temp_mask, [contour], 255)
        dist_transform = cv2.distanceTransform(temp_mask, cv2.DIST_L2, 5)

        skeleton_mask = np.zeros(temp_mask.shape, dtype=np.uint8)
        kernel = np.ones((3, 3), np.uint8)
        temp = temp_mask.copy()
        while True:
            eroded = cv2.erode(temp, kernel)
            temp_opened = cv2.morphologyEx(eroded, cv2.MORPH_OPEN, kernel)
            temp_subset = cv2.subtract(eroded, temp_opened)
            skeleton_mask = cv2.bitwise_or(skeleton_mask, temp_subset)
            temp = eroded.copy()
            if cv2.countNonZero(temp) == 0:
                break
        if cv2.countNonZero(skeleton_mask) < 5:
            _, max_val, _, _ = cv2.minMaxLoc(dist_transform)
            threshold = max_val * 0.8
            skeleton_mask = (dist_transform >= threshold).astype(np.uint8) * 255
        skeleton_points = np.where(skeleton_mask > 0)
        if len(skeleton_points[0]) > 2:
            points = list(zip(skeleton_points[1], skeleton_points[0]))
            if len(points) > 1:
                points_array = np.array(points)
                sorted_indices = np.lexsort((points_array[:, 0], points_array[:, 1]))
                sorted_points = points_array[sorted_indices]
                step = max(1, len(sorted_points) // 20)
                simplified_points = sorted_points[::step]
                centerline = simplified_points.reshape(-1, 1, 2).astype(np.int32)
                centerlines.append(centerline)
    return centerlines

def process_drivable_area(image):
    """Process drivable area to extract accurate boundaries without smoothing"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_green = np.array([40, 50, 50])
    upper_green = np.array([80, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)
    lower_orange = np.array([10, 50, 50])
    upper_orange = np.array([25, 255, 255])
    orange_mask = cv2.inRange(hsv, lower_orange, upper_orange)
    drivable_mask = cv2.bitwise_or(green_mask, orange_mask)

    kernel = np.ones((2, 2), np.uint8)
    drivable_mask = cv2.morphologyEx(drivable_mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(drivable_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    boundaries = []
    for contour in contours:
        if cv2.contourArea(contour) < 1000:
            continue
        epsilon = 0.001 * cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, epsilon, True)
        boundaries.append(polygon)
    return boundaries

def process_combined_images_server(lane_image_data, drivable_image_data):
    """Process lane and drivable area images and combine them for server"""
    lane_image = np.array(Image.open(BytesIO(lane_image_data)))
    drivable_image = np.array(Image.open(BytesIO(drivable_image_data)))

    if len(lane_image.shape) == 3 and lane_image.shape[2] == 3:
        lane_image = cv2.cvtColor(lane_image, cv2.COLOR_RGB2BGR)
    if len(drivable_image.shape) == 3 and drivable_image.shape[2] == 3:
        drivable_image = cv2.cvtColor(drivable_image, cv2.COLOR_RGB2BGR)

    if lane_image.shape != drivable_image.shape:
        print("Warning: Images have different dimensions, resizing...")
        drivable_image = cv2.resize(drivable_image, (lane_image.shape[1], lane_image.shape[0]))

    height, width = lane_image.shape[:2]
    result_image = np.zeros((height, width, 3), dtype=np.uint8)

    print("Processing lane lines...")
    lane_lines = process_lane_lines(lane_image)
    print(f"Found {len(lane_lines)} lane lines")
    for line in lane_lines:
        if len(line) > 1:
            cv2.polylines(result_image, [line], isClosed=False, color=(0, 255, 0), thickness=3)

    print("Processing drivable area boundaries...")
    drivable_boundaries = process_drivable_area(drivable_image)
    print(f"Found {len(drivable_boundaries)} drivable area boundaries")
    for boundary in drivable_boundaries:
        cv2.polylines(result_image, [boundary], isClosed=True, color=(255, 0, 0), thickness=2)

    result_image = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)
    return result_image

@app.post("/image_eng2")
async def process_images_eng2(image: UploadFile = File(...)):
    """
    Engineer 2's /image endpoint renamed to /image_eng2 to keep separate
    """
    global segmented_mask, interactive_mask
    global GLOBAL_IMAGE, GLOBAL_MASK, GLOBAL_ZIPBUFFER

    segmented_mask = []
    interactive_mask = []

    image_data = await image.read()
    image_data = BytesIO(image_data)
    img = np.array(Image.open(image_data))
    print("Engineer 2: get image", img.shape)
    GLOBAL_IMAGE = img[:, :, :-1]
    GLOBAL_MASK = None
    GLOBAL_ZIPBUFFER = None

    predictor_base.set_image(GLOBAL_IMAGE)  # Uses base predictor in the original code (adapt as needed)

    return JSONResponse(
        content={"message": "Engineer 2 images received successfully"},
        status_code=200,
    )

@app.post("/postprocess")
async def postprocess_images(lane_image: UploadFile = File(...), drivable_image: UploadFile = File(...)):
    """
    Engineer 2 postprocess endpoint
    """
    try:
        lane_data = await lane_image.read()
        drivable_data = await drivable_image.read()
        print(f"Processing images: {lane_image.filename}, {drivable_image.filename}")

        result_image = process_combined_images_server(lane_data, drivable_data)
        pil_image = Image.fromarray(result_image)
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
        pil_image.save(temp_file.name, format='PNG')
        temp_file.close()
        print(f"Saved temporary result to: {temp_file.name}")

        return FileResponse(
            temp_file.name,
            media_type="image/png",
            filename="combined_result.png",
            headers={"Content-Disposition": "attachment; filename=combined_result.png"},
        )
    except Exception as e:
        print(f"Error in postprocess_images: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error processing images: {str(e)}")

# ------------------------
# Common Endpoints from Base / Engineer1 / Engineer2 - Renamed as needed
# ------------------------

@app.get("/assets/{path}/{file_name}", response_class=FileResponse)
async def read_assets(path, file_name):
    return f"assets/{path}/{file_name}"

@app.get("/", response_class=HTMLResponse)
async def read_index():
    # You may choose base or engineer1/2 html file names or unify
    return read_content('segDrawer.html')

# ------------------------
# GPU Cleanup on Exit (Engineer 2 feature)
# ------------------------

def cleanup_gpu():
    if torch.cuda.is_available():
        print("[Server Shutdown] Deallocating GPU memory...")
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        print("[Server Shutdown] GPU memory deallocated.")
    else:
        print("[Server Shutdown] No GPU to deallocate.")

atexit.register(cleanup_gpu)

# ------------------------
# Server Start
# ------------------------

import uvicorn

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
