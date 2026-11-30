import os
import cv2
import torch
import numpy as np
import pandas as pd
import torch.nn.functional as F

from PIL import Image

from transformers import (
    AutoImageProcessor,
    AutoModel,
)

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DINOV3_MODEL_ID = "facebook/dinov3-vitb16-pretrain-lvd1689m"

IMAGE_DIR = "/home/student/Desktop/Marius/dataset_img_last"
MASK_DIR = "/home/student/Desktop/Marius/gt_masks"
LABELS_CSV = "/home/student/Desktop/Marius/dataset_img_real_2/label.csv"
DATABASE_DIR = "/home/student/Desktop/Marius/Pipeline_1/renders_test"

DEBUG_DIR = "debug_square"

VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

os.makedirs(DEBUG_DIR, exist_ok=True)

# ============================================================
# LOAD MODEL
# ============================================================

processor = AutoImageProcessor.from_pretrained(DINOV3_MODEL_ID)
model = AutoModel.from_pretrained(
    DINOV3_MODEL_ID
).to(DEVICE).eval()


# ============================================================
# PREPROCESSING 
# ============================================================

def crop_from_mask(image_bgr, mask):

    result = image_bgr.copy()
    result[~mask] = (255,255,255)

    ys, xs = np.where(mask)

    if len(xs)==0 or len(ys)==0:
        return None

    x1,x2 = xs.min(), xs.max()
    y1,y2 = ys.min(), ys.max()

    return result[y1:y2+1, x1:x2+1]


def make_square_224(
    image_bgr,
    out_size=224,
    bg_color=(255,255,255),
    margin=10,
    obj_color=80,
):

    if image_bgr is None or image_bgr.size==0:
        return None

    gray = cv2.cvtColor(image_bgr,cv2.COLOR_BGR2GRAY)

    mask = gray<250

    kernel=np.ones((3,3),np.uint8)

    mask=cv2.morphologyEx(
        mask.astype(np.uint8),
        cv2.MORPH_CLOSE,
        kernel
    ).astype(bool)

    clean=np.full_like(image_bgr,bg_color)

    clean[mask]=(obj_color,obj_color,obj_color)

    h,w=clean.shape[:2]

    max_inner=out_size-2*margin

    scale=min(max_inner/w,max_inner/h)

    new_w=max(1,int(round(w*scale)))
    new_h=max(1,int(round(h*scale)))

    resized=cv2.resize(
        clean,
        (new_w,new_h),
        interpolation=cv2.INTER_AREA
    )

    canvas=np.full(
        (out_size,out_size,3),
        bg_color,
        dtype=np.uint8
    )

    x=(out_size-new_w)//2
    y=(out_size-new_h)//2

    canvas[y:y+new_h,x:x+new_w]=resized

    return canvas


# ============================================================
# DINO EMBEDDING
# ============================================================

def extract_embedding(image):

    rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)

    pil=Image.fromarray(rgb)

    inputs=processor(
        images=pil,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.no_grad():

        outputs=model(**inputs)

    if hasattr(outputs,"pooler_output") and outputs.pooler_output is not None:

        emb=outputs.pooler_output

    else:

        emb=outputs.last_hidden_state[:,0]

    emb=F.normalize(emb,dim=-1)

    return emb.squeeze()


# ============================================================
# BUILD DATABASE
# ============================================================

database=[]

print("Building database...")

for file in sorted(os.listdir(DATABASE_DIR)):

    if not file.lower().endswith(VALID_EXTS):
        continue

    path=os.path.join(DATABASE_DIR,file)

    img=cv2.imread(path)

    if img is None:
        continue

    square=make_square_224(img)

    emb=extract_embedding(img)

    database.append((file,emb))

print("Database size :",len(database))

# ============================================================
# EVALUATION
# ============================================================

labels = pd.read_csv(LABELS_CSV)

gt = []
pred = []

results = []

print("\nStarting evaluation...\n")

for _, row in labels.iterrows():

    image_name = row["image"]
    gt_label = str(row["label"])

    image = cv2.imread(os.path.join(IMAGE_DIR, image_name))

    if image is None:
        print(f"Image not found : {image_name}")
        continue

    mask_path = os.path.join(
        MASK_DIR,
        os.path.splitext(image_name)[0] + ".png"
    )

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if mask is None:
        print(f"Mask not found : {mask_path}")
        continue

    mask = mask > 127

    crop = crop_from_mask(image, mask)

    if crop is None:
        print(f"Empty crop : {image_name}")
        continue

    square = make_square_224(crop)

    if square is None:
        print(f"Empty square : {image_name}")
        continue

    cv2.imwrite(
        os.path.join(DEBUG_DIR, image_name),
        square
    )

    query_embedding = extract_embedding(square)

    best_name = None
    best_score = -1

    all_scores = []

    for render_name, db_embedding in database:

        score = torch.dot(
            query_embedding,
            db_embedding
        ).item()

        all_scores.append((render_name, score))

        if score > best_score:

            best_score = score
            best_name = render_name

    all_scores.sort(
        key=lambda x: x[1],
        reverse=True
    )

    object_id = None

    base = os.path.splitext(best_name)[0]

    for part in base.split("_"):

        if part.isdigit():

            object_id = part
            break

    gt.append(gt_label)
    pred.append(object_id)

    results.append({
        "image": image_name,
        "ground_truth": gt_label,
        "prediction": object_id,
        "similarity": best_score,
        "best_render": best_name,
        "correct": gt_label == object_id,
    })

    print(
        f"{image_name} -> "
        f"GT={gt_label} | "
        f"Pred={object_id} | "
        f"{best_score:.4f}"
    )

# ============================================================
# SAVE CSV
# ============================================================

results = pd.DataFrame(results)

results.to_csv(
    "results_dino.csv",
    index=False
)

# ============================================================
# METRICS
# ============================================================

acc = accuracy_score(gt, pred)

print("\n==============================")
print("DINOv3 Evaluation")
print("==============================")

print(f"\nAccuracy : {acc:.4f}\n")

report = classification_report(
    gt,
    pred,
    digits=4
)

print(report)

with open(
    "classification_report.txt",
    "w"
) as f:
    f.write(report)

# ============================================================
# CONFUSION MATRIX
# ============================================================

labels_sorted = sorted(list(set(gt)))

cm = confusion_matrix(
    gt,
    pred,
    labels=labels_sorted
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels_sorted
)

fig, ax = plt.subplots(figsize=(6,6))

disp.plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=300
)

plt.close()

# ============================================================
# SUMMARY
# ============================================================

correct = np.sum(np.array(gt) == np.array(pred))
total = len(gt)

print("\n==============================")
print(f"Images evaluated : {total}")
print(f"Correct          : {correct}")
print(f"Wrong            : {total-correct}")
print(f"Accuracy         : {100*acc:.2f}%")
print("==============================")

print("\nFiles saved :")
print("results_dino.csv")
print("classification_report.txt")
print("confusion_matrix.png")
print("debug_square/")