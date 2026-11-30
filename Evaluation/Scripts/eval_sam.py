import os
import cv2
import torch
import numpy as np
import xml.etree.ElementTree as ET
from PIL import Image
from transformers import Sam2Processor, Sam2Model

# =====================================================
# CONFIG
# =====================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SAM2_MODEL_ID = "facebook/sam2.1-hiera-large"

IMAGE_DIR = "/home/student/Desktop/Marius/dataset_img_last"
XML_DIR = "/home/student/Desktop/Marius/dataset_img_last"
OUTPUT_DIR = "sam_masks"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =====================================================
# LOAD MODEL
# =====================================================

processor = Sam2Processor.from_pretrained(SAM2_MODEL_ID)
model = Sam2Model.from_pretrained(
    SAM2_MODEL_ID
).to(DEVICE).eval()

# =====================================================
# XML
# =====================================================

def read_bbox(xml_path):

    tree = ET.parse(xml_path)
    root = tree.getroot()

    obj = root.find("object")

    if obj is None:
        return None

    box = obj.find("bndbox")

    xmin = int(float(box.find("xmin").text))
    ymin = int(float(box.find("ymin").text))
    xmax = int(float(box.find("xmax").text))
    ymax = int(float(box.find("ymax").text))

    return [xmin, ymin, xmax, ymax]


def clamp_box(box, w, h):

    x1, y1, x2, y2 = box

    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))

    return [x1, y1, x2, y2]


# =====================================================
# MAIN
# =====================================================

images = sorted([
    f for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])

for image_name in images:

    image_path = os.path.join(IMAGE_DIR, image_name)

    xml_name = os.path.splitext(image_name)[0] + ".xml"
    xml_path = os.path.join(XML_DIR, xml_name)

    if not os.path.exists(xml_path):
        print(f"Missing XML : {xml_name}")
        continue

    bbox = read_bbox(xml_path)

    if bbox is None:
        print(f"No bbox in {xml_name}")
        continue

    image_bgr = cv2.imread(image_path)

    if image_bgr is None:
        continue

    h, w = image_bgr.shape[:2]

    bbox = clamp_box(bbox, w, h)

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)

    inputs = processor(
        images=pil_image,
        input_boxes=[[bbox]],
        return_tensors="pt",
    ).to(DEVICE)

    with torch.inference_mode():
        outputs = model(**inputs)

    masks = processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"],
    )[0]

    masks = masks.cpu().numpy()

    if masks.ndim == 4:
        masks = masks[0]

    scores = outputs.iou_scores[0, 0].cpu().numpy()

    best_idx = np.argmax(scores)

    best_mask = masks[best_idx] > 0

    mask_uint8 = (best_mask.astype(np.uint8)) * 255

    output_path = os.path.join(
        OUTPUT_DIR,
        os.path.splitext(image_name)[0] + ".png"
    )

    cv2.imwrite(output_path, mask_uint8)

    print(f"{image_name} -> saved")