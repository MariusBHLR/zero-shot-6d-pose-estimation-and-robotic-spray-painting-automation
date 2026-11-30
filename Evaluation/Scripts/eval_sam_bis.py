import os
import json
import cv2
import numpy as np
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

JSON_DIR = "/home/student/Desktop/Marius/dataset_img_last"
SAM_MASK_DIR = "/home/student/Desktop/Marius/sam_masks"
GT_MASK_DIR = "gt_masks"

os.makedirs(GT_MASK_DIR, exist_ok=True)

# ============================================================
# CREATE GT MASK FROM LABELME JSON
# ============================================================

def json_to_mask(json_path):

    with open(json_path, "r") as f:
        data = json.load(f)

    h = data["imageHeight"]
    w = data["imageWidth"]

    mask = np.zeros((h, w), dtype=np.uint8)

    # -------- fenêtre --------
    for shape in data["shapes"]:

        if shape["label"].lower() == "window full":

            pts = np.round(
                np.array(shape["points"])
            ).astype(np.int32)

            cv2.fillPoly(mask, [pts], 255)

    # -------- trous --------
    for shape in data["shapes"]:

        if shape["label"].lower() == "hole":

            pts = np.round(
                np.array(shape["points"])
            ).astype(np.int32)

            cv2.fillPoly(mask, [pts], 0)

    return mask


# ============================================================
# METRICS
# ============================================================

def compute_iou(gt, pred):

    gt = gt > 0
    pred = pred > 0

    intersection = np.logical_and(gt, pred).sum()
    union = np.logical_or(gt, pred).sum()

    if union == 0:
        return 1.0

    return intersection / union


def compute_dice(gt, pred):

    gt = gt > 0
    pred = pred > 0

    intersection = np.logical_and(gt, pred).sum()

    denom = gt.sum() + pred.sum()

    if denom == 0:
        return 1.0

    return 2 * intersection / denom


# ============================================================
# EVALUATION
# ============================================================

results = []

json_files = sorted([
    f for f in os.listdir(JSON_DIR)
    if f.endswith(".json")
])

for json_name in json_files:

    base = os.path.splitext(json_name)[0]

    json_path = os.path.join(JSON_DIR, json_name)

    gt_mask = json_to_mask(json_path)

    gt_path = os.path.join(GT_MASK_DIR, base + ".png")

    cv2.imwrite(gt_path, gt_mask)

    sam_path = os.path.join(SAM_MASK_DIR, base + ".png")

    if not os.path.exists(sam_path):

        print(f"Missing SAM mask : {base}")
        continue

    sam_mask = cv2.imread(
        sam_path,
        cv2.IMREAD_GRAYSCALE
    )

    if sam_mask.shape != gt_mask.shape:

        sam_mask = cv2.resize(
            sam_mask,
            (gt_mask.shape[1], gt_mask.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

    iou = compute_iou(gt_mask, sam_mask)
    dice = compute_dice(gt_mask, sam_mask)

    results.append({
        "image": base,
        "IoU": iou,
        "Dice": dice
    })

# ============================================================
# SAVE CSV
# ============================================================

df = pd.DataFrame(results)

df.to_csv(
    "results.csv",
    index=False
)

# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("=====================================")
print("Evaluation SAM")
print("=====================================")

print(f"Images evaluated : {len(df)}")

print()

print(f"Mean IoU  : {df['IoU'].mean():.4f}")
print(f"Std IoU   : {df['IoU'].std():.4f}")
print(f"Min IoU   : {df['IoU'].min():.4f}")
print(f"Max IoU   : {df['IoU'].max():.4f}")

print()

print(f"Mean Dice : {df['Dice'].mean():.4f}")
print(f"Std Dice  : {df['Dice'].std():.4f}")
print(f"Min Dice  : {df['Dice'].min():.4f}")
print(f"Max Dice  : {df['Dice'].max():.4f}")

print()

print("CSV saved -> results.csv")
print("GT masks saved -> gt_masks/")