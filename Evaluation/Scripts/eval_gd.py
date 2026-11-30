import os
import xml.etree.ElementTree as ET
import cv2
import torch
import numpy as np
import torch.nn.functional as F
from PIL import Image

from transformers import (
    AutoProcessor,
    GroundingDinoForObjectDetection,
)

TEXT_PROMPT = "a rectangular cardboard panel with rectangular holes."
BOX_THRESHOLD = 0.3
TEXT_THRESHOLD = 0.25
TARGET_SCORE = 0.3

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

GROUNDING_DINO_MODEL_ID = "IDEA-Research/grounding-dino-base"

IMAGE_PATH = "/home/student/Desktop/Marius/Pipeline_1/frame_rgb.jpg"

DATASET_DIR = "/home/student/Desktop/Marius/dataset_img_last"

# ============ Load GroundingDINO ============
gd_processor = AutoProcessor.from_pretrained(GROUNDING_DINO_MODEL_ID)
gd_model = GroundingDinoForObjectDetection.from_pretrained(
    GROUNDING_DINO_MODEL_ID
).to(DEVICE)
gd_model.eval()


def clamp_box_xyxy(box_xyxy, width, height):
    x1, y1, x2, y2 = box_xyxy

    x1 = max(0, min(int(round(x1)), width - 1))
    y1 = max(0, min(int(round(y1)), height - 1))
    x2 = max(0, min(int(round(x2)), width - 1))
    y2 = max(0, min(int(round(y2)), height - 1))

    if x2 <= x1 or y2 <= y1:
        return None

    return np.array([x1, y1, x2, y2], dtype=np.int32)


def read_gt_box(xml_path):

    tree = ET.parse(xml_path)
    root = tree.getroot()

    obj = root.find("object")

    xmin = int(obj.find("bndbox/xmin").text)
    ymin = int(obj.find("bndbox/ymin").text)
    xmax = int(obj.find("bndbox/xmax").text)
    ymax = int(obj.find("bndbox/ymax").text)

    return [xmin, ymin, xmax, ymax]

def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter = max(0, xB - xA) * max(0, yB - yA)

    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    union = areaA + areaB - inter

    return inter / union if union > 0 else 0


TP = 0
FP = 0
FN = 0

all_ious = []

for file_name in sorted(os.listdir(DATASET_DIR)):

    if not file_name.endswith(".jpg"):
        continue

    image_path = os.path.join(DATASET_DIR, file_name)

    xml_path = os.path.join(
        DATASET_DIR,
        file_name.replace(".jpg", ".xml")
    )

    print(f"\nProcessing {file_name}")

    gt_box = read_gt_box(xml_path)

    image_bgr = cv2.imread(image_path)

    if image_bgr is None:
        continue

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    h, w = image_bgr.shape[:2]

    pil_image = Image.fromarray(image_rgb)

    # ============ GroundingDINO ============

    gd_inputs = gd_processor(
        images=pil_image,
        text=TEXT_PROMPT,
        return_tensors="pt",
    ).to(DEVICE)

    with torch.inference_mode():
        gd_outputs = gd_model(**gd_inputs)

    results = gd_processor.post_process_grounded_object_detection(
        gd_outputs,
        gd_inputs.input_ids,
        threshold=BOX_THRESHOLD,
        text_threshold=TEXT_THRESHOLD,
        target_sizes=[(h, w)],
    )

    result = results[0]

    boxes = result["boxes"]
    scores = result["scores"]
    labels = result["labels"]

    if len(boxes) == 0:
        print("No detection")
        FN += 1
        continue

    best_idx = int(torch.argmax(scores).item())

    best_box = boxes[best_idx].detach().cpu().numpy()
    best_score = float(scores[best_idx].item())
    best_label = labels[best_idx]

    print(f"Best detection: {best_label} ({best_score:.3f})")

    if best_score <= TARGET_SCORE:
        print("Detection score too low")
        FN += 1
        continue

    box_xyxy = clamp_box_xyxy(best_box, w, h)

    if box_xyxy is None:
        print("Invalid bounding box")
        FN += 1
        continue

    x1, y1, x2, y2 = box_xyxy.tolist()

    pred_box = [x1, y1, x2, y2]

    iou = compute_iou(pred_box, gt_box)

    print(f"IoU = {iou:.3f}")

    all_ious.append(iou)

    if iou >= 0.5:
        TP += 1
    else:
        FP += 1
        FN += 1



precision = TP / (TP + FP) if (TP + FP) > 0 else 0

recall = TP / (TP + FN) if (TP + FN) > 0 else 0

f1 = (
    2 * precision * recall / (precision + recall)
    if (precision + recall) > 0
    else 0
)

mean_iou = np.mean(all_ious)


print("\n===== RESULTS =====")

print(f"TP        : {TP}")
print(f"FP        : {FP}")
print(f"FN        : {FN}")

print(f"Precision : {precision:.3f}")
print(f"Recall    : {recall:.3f}")
print(f"F1-score  : {f1:.3f}")

print(f"Mean IoU  : {mean_iou:.3f}")