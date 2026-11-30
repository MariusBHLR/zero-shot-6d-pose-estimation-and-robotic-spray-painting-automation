import os
import time
import multiprocessing as mp
import trimesh

os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["EGL_VISIBLE_DEVICES"] = "0"
os.environ["MEGAPOSE_DATA_DIR"] = "/mnt/proj3/open-36-64/bouhhmar/Project/megapose_data"

import cv2
from cv2 import aruco
import torch
import numpy as np
import torch.nn.functional as F
from PIL import Image

from transformers import (
    AutoProcessor,
    AutoImageProcessor,
    Sam2Processor,
    Sam2Model,
    AutoModel,
    GroundingDinoForObjectDetection,
)

from megapose.datasets.object_dataset import RigidObject, RigidObjectDataset
from megapose.datasets.scene_dataset import ObjectData
from megapose.inference.types import ObservationTensor
from megapose.inference.utils import make_detections_from_object_data
from megapose.utils.load_model import load_named_model


# ================= CONFIG =================

TEXT_PROMPT = "cardboard frame. holes. window"

BOX_THRESHOLD = 0.3
TEXT_THRESHOLD = 0.25
TARGET_SCORE = 0.5

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CAD_DATABASE = {
    "1": "/mnt/proj3/open-36-64/bouhhmar/Project/Pipeline_1/cardboard_shapes/window_1.obj",
    "3": "/mnt/proj3/open-36-64/bouhhmar/Project/Pipeline_1/cardboard_shapes/window_3.obj",
    "27": "/mnt/proj3/open-36-64/bouhhmar/Project/Pipeline_1/cardboard_shapes/window_27.obj",
    "67": "/mnt/proj3/open-36-64/bouhhmar/Project/Pipeline_1/cardboard_shapes/window_67.obj",
    "87": "/mnt/proj3/open-36-64/bouhhmar/Project/Pipeline_1/cardboard_shapes/window_87.obj",
}

EMBEDDINGS_FILE = "database_embeddings.pt"


K = np.array([
    [385.39910888671875, 0.0, 324.6623229980469],
    [  0.0, 384.93377685546875, 248.3957061767578],
    [0.0, 0.0, 1.0],
], dtype=np.float32)

GROUNDING_DINO_MODEL_ID = "IDEA-Research/grounding-dino-base"
SAM2_MODEL_ID = "facebook/sam2.1-hiera-large"
DINOV3_MODEL_ID = "facebook/dinov3-vitb16-pretrain-lvd1689m"

DATABASE_DIR = "/mnt/proj3/open-36-64/bouhhmar/Project/Pipeline_1/renders_test"

IMAGE_PATH = "/mnt/proj3/open-36-64/bouhhmar/Project/Pipeline_1/frames/frame_rgb.jpg"
DEPTH_PATH = "/mnt/proj3/open-36-64/bouhhmar/Project/Pipeline_1/frames/frame_depth.png"

IMAGE_PATH2 = "/mnt/proj3/open-36-64/bouhhmar/Project/Pipeline_1/frames2/frame_rgb.jpg"
DEPTH_PATH2 = "/mnt/proj3/open-36-64/bouhhmar/Project/Pipeline_1/frames2/frame_depth.png"

IMAGE_PATH3 = "/mnt/proj3/open-36-64/bouhhmar/Project/Pipeline_1/frames3/frame_rgb.jpg"
DEPTH_PATH3 = "/mnt/proj3/open-36-64/bouhhmar/Project/Pipeline_1/frames3/frame_depth.png"

IMAGE_PATH4 = "/mnt/proj3/open-36-64/bouhhmar/Project/Pipeline_1/frames4/frame_rgb.jpg"
DEPTH_PATH4 = "/mnt/proj3/open-36-64/bouhhmar/Project/Pipeline_1/frames4/frame_depth.png"

IMAGE_PATH5 = "/mnt/proj3/open-36-64/bouhhmar/Project/Pipeline_1/frames5/frame_rgb.jpg"
DEPTH_PATH5 = "/mnt/proj3/open-36-64/bouhhmar/Project/Pipeline_1/frames5/frame_depth.png"

OUTPUT_DIR = "/mnt/proj3/open-36-64/bouhhmar/Project/output"
VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# ================= UTILS =================

# Clamp a bounding box to image boundaries.
def clamp_box_xyxy(box, w, h):
    x1, y1, x2, y2 = box

    x1 = max(0, min(int(x1), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    x2 = max(0, min(int(x2), w - 1))
    y2 = max(0, min(int(y2), h - 1))

    if x2 <= x1 or y2 <= y1:
        return None

    return np.array([x1, y1, x2, y2], dtype=np.int64)


# Compute a normalized DINOv3 embedding from a BGR image.
def extract_embedding_from_bgr(image_bgr, processor, model, device):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(image_rgb)

    inputs = processor(images=pil_img, return_tensors="pt").to(device)

    with torch.inference_mode():
        outputs = model(**inputs)

    if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
        emb = outputs.pooler_output
    else:
        emb = outputs.last_hidden_state[:, 0]

    emb = F.normalize(emb, dim=-1)
    return emb.squeeze(0)


# Build the embedding database from rendered CAD reference images.
def build_database_embeddings(database_dir, processor, model, device):
    db_embeddings = []

    if not os.path.isdir(database_dir):
        print("Error: database folder not found")
        return db_embeddings

    for name in sorted(os.listdir(database_dir)):
        if not name.lower().endswith(VALID_EXTS):
            continue

        path = os.path.join(database_dir, name)
        img = cv2.imread(path)

        if img is None:
            print("Unreadable image:", path)
            continue

        try:
            emb = extract_embedding_from_bgr(img, processor, model, device)
            db_embeddings.append((name, emb))
            print("embedding ok:", name)
        except Exception as e:
            print("Embedding error:", name, e)

    return db_embeddings


# Save all DINOv3 embeddings computed from the CAD reference images.
# The embeddings are stored on disk
def save_database_embeddings(db_embeddings, filename):
    data = []

    for name, emb in db_embeddings:
        data.append({
            "name": name,
            "embedding": emb.cpu()
        })

    torch.save(data, filename)


# Load the precomputed DINOv3 embeddings from disk.
def load_database_embeddings(filename, device):
    data = torch.load(filename, map_location=device)

    db_embeddings = []

    for item in data:
        db_embeddings.append(
            (item["name"], item["embedding"].to(device))
        )

    return db_embeddings

# Extract the object using the segmentation mask.
def crop_from_mask(image_bgr, mask):
    result = image_bgr.copy()
    result[~mask] = (255, 255, 255)

    ys, xs = np.where(mask)

    if len(xs) == 0 or len(ys) == 0:
        return None

    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()

    return result[y1:y2 + 1, x1:x2 + 1]


# Resize the object to a centered 224x224 image while preserving its aspect ratio.
# This matches the DINOv3 input size.
def make_square_224(image_bgr, out_size=224, bg_color=(255, 255, 255), margin=10, obj_color=80):
    if image_bgr is None or image_bgr.size == 0:
        return None

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    mask = gray < 250

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)

    clean = np.full_like(image_bgr, bg_color)
    clean[mask] = (obj_color, obj_color, obj_color)

    h, w = clean.shape[:2]
    max_inner = out_size - 2 * margin

    if max_inner <= 0:
        return None

    scale = min(max_inner / w, max_inner / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = cv2.resize(clean, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((out_size, out_size, 3), bg_color, dtype=np.uint8)

    x_offset = (out_size - new_w) // 2
    y_offset = (out_size - new_h) // 2

    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    return canvas


# Create the MegaPose object dataset from the available CAD models.
def build_object_dataset():
    rigid_objects = []

    for object_id, cad_path in CAD_DATABASE.items():
        if not os.path.isfile(cad_path):
            raise FileNotFoundError(f"CAD not found: {cad_path}")

        rigid_objects.append(
            RigidObject(
                label=f"window_{object_id}",
                mesh_path=cad_path,
                mesh_units="mm",
            )
        )

    return RigidObjectDataset(rigid_objects)


# Recover the object ID from the rendered image filename.
def extract_object_id_from_filename(best_name):
    base = os.path.splitext(best_name)[0]
    parts = base.split("_")

    for p in parts:
        if p in CAD_DATABASE:
            return p

    return None


# Compute translation and rotation errors between MegaPose and ArUco poses.
def compare_poses(T_megapose, T_aruco):
    R_mega = T_megapose[:3, :3]
    t_mega = T_megapose[:3, 3]

    R_aruco = T_aruco[:3, :3]
    t_aruco = T_aruco[:3, 3]

    err_t = np.linalg.norm(t_mega - t_aruco)
    err_t_cm = err_t * 100

    err_tx = abs(t_mega[0] - t_aruco[0]) * 100
    err_ty = abs(t_mega[1] - t_aruco[1]) * 100
    err_tz = abs(t_mega[2] - t_aruco[2]) * 100

    R_err = R_mega @ R_aruco.T
    cos_angle = (np.trace(R_err) - 1) / 2
    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    err_R_rad = np.arccos(cos_angle)
    err_R_deg = np.degrees(err_R_rad)

    return err_t_cm, err_R_deg, err_tx, err_ty, err_tz


# Estimate the pose of the closest detected ArUco marker.
# The marker whose pose is closest to the MegaPose estimate is selected due to the simetrical aspect of the windows
def detect_aruco_pose(image_bgr, Kint, target_T):
    MARKER_SIZE = 0.05

    dist_coeffs = np.array([
        -0.056026,
        0.06803089,
        -0.00045474,
        0.00074507,
        -0.02237645,
    ], dtype=np.float32)

    dictionary = aruco.getPredefinedDictionary(aruco.DICT_5X5_100)
    detector = aruco.ArucoDetector(dictionary)

    gray_aruco = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    corners, ids, rejected = detector.detectMarkers(gray_aruco)

    if ids is None:
        return None, image_bgr

    aruco.drawDetectedMarkers(image_bgr, corners, ids)

    rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(
        corners,
        MARKER_SIZE,
        Kint,
        dist_coeffs,
    )

    def pose_to_matrix(rvec, tvec):
        R, _ = cv2.Rodrigues(rvec)
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = R
        T[:3, 3] = tvec.reshape(3)
        return T

    def pose_distance(T1, T2):
        dt = np.linalg.norm(T1[:3, 3] - T2[:3, 3])

        return dt

    best_T = None
    best_dist = float("inf")


    for rvec, tvec in zip(rvecs, tvecs):
            T = pose_to_matrix(rvec, tvec)
            d = pose_distance(T, target_T)

            if d < best_dist:
                best_dist = d
                best_T = T

    return best_T, image_bgr

# Fallback ArUco detection using another dictionary and marker size.
def detect_aruco_pose_bis(image_bgr, Kint, target_T):
    MARKER_SIZE = 0.029

    dist_coeffs = np.array([
        -0.056026,
        0.06803089,
        -0.00045474,
        0.00074507,
        -0.02237645,
    ], dtype=np.float32)

    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_100)
    detector = aruco.ArucoDetector(dictionary)

    gray_aruco = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    corners, ids, rejected = detector.detectMarkers(gray_aruco)

    if ids is None:
        return None, image_bgr

    aruco.drawDetectedMarkers(image_bgr, corners, ids)

    rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(
        corners,
        MARKER_SIZE,
        Kint,
        dist_coeffs,
    )

    def pose_to_matrix(rvec, tvec):
        R, _ = cv2.Rodrigues(rvec)
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = R
        T[:3, 3] = tvec.reshape(3)
        return T

    def pose_distance(T1, T2):
        dt = np.linalg.norm(T1[:3, 3] - T2[:3, 3])

        return dt

    best_T = None
    best_dist = float("inf")


    for rvec, tvec in zip(rvecs, tvecs):
            T = pose_to_matrix(rvec, tvec)
            d = pose_distance(T, target_T)

            if d < best_dist:
                best_dist = d
                best_T = T

    return best_T, image_bgr



# Load and clean the depth image before MegaPose inference.
# Invalid values and background pixels are removed using the segmentation mask.
def read_and_clean_depth(depth_path, mask):
    depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)

    if depth_raw is None:
        print("Depth not yet received:", depth_path)
        return None

    depth_raw = np.squeeze(depth_raw)

    if depth_raw.ndim == 3:
        depth_raw = depth_raw[:, :, 0]  

    # Convert depth values from millimeters to meters.
    depth_m = depth_raw.astype(np.float32) / 1000

    # Remove invalid and out-of-range depth values.
    depth_m[~np.isfinite(depth_m)] = 0
    depth_m[depth_m <= 0] = 0
    depth_m[depth_m < 0.25] = 0
    depth_m[depth_m > 1.5] = 0

    mask_u8 = mask.astype(np.uint8)

    kernel_close = np.ones((3, 3), np.uint8)
    # Refine the object mask to reduce border artifacts.
    mask_closed = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel_close)

    kernel_erode = np.ones((3, 3), np.uint8)
    mask_safe = cv2.erode(mask_closed, kernel_erode, iterations=1).astype(bool)



    depth_filtered = depth_m.copy()
    # Apply spatial filtering to reduce depth noise.
    depth_filtered = cv2.medianBlur(depth_filtered, 5)

    depth_filtered[~mask_safe] = 0

    depth_filtered = cv2.bilateralFilter(
        depth_filtered,
        d=15,
        sigmaColor=200,
        sigmaSpace=200,
    )

    valid_obj_depth = depth_filtered[mask_safe]
    valid_obj_depth = valid_obj_depth[valid_obj_depth > 0]

    if len(valid_obj_depth) == 0:
        print("No valid depth in object mask")
        return None

    # Reject depth values that are too far from the object's median depth.
    median_z = np.median(valid_obj_depth)
    z_margin = 0.5

    depth_filtered[np.abs(depth_filtered - median_z) > z_margin] = 0

    # Remove local depth discontinuities.
    depth_blur = cv2.GaussianBlur(depth_filtered, (3,3), 5)

    diff = np.abs(depth_filtered - depth_blur)

    depth_filtered[diff > 0.01] = 0  # seuil local

    depth_clean = np.zeros_like(depth_filtered, dtype=np.float32)
    depth_clean[mask_safe] = depth_filtered[mask_safe]

    depth_clean[~np.isfinite(depth_clean)] = 0
    depth_clean[depth_clean < 0.15] = 0
    depth_clean[depth_clean > 2.5] = 0

    depth_vis = cv2.normalize(
        depth_filtered,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    debug_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
    # Save the cleaned depth map for debugging.
    cv2.imwrite("debug_depth_clean.png", debug_color)

    return depth_clean


# Project the CAD model onto the image using the estimated pose.
# Useful for visually validating the pose estimation.
def draw_projection(image_bgr, T_camera_object, cad_path, Kint):
    image = image_bgr.copy()

    T = np.array(T_camera_object, dtype=np.float32)
    R = T[:3, :3]
    t = T[:3, 3]

    mesh = trimesh.load(cad_path)
    vertices = mesh.vertices / 1000.0

    projected_points = []

    # Project all mesh vertices into the image plane.
    for vertex in vertices:
        p_obj = np.array(vertex)
        p_cam = R @ p_obj + t

        if p_cam[2] <= 0:
            continue

        p_img = Kint @ p_cam
        u = int(p_img[0] / p_img[2])
        v = int(p_img[1] / p_img[2])
        projected_points.append((u, v))

    for (u, v) in projected_points:
        if 0 <= u < image.shape[1] and 0 <= v < image.shape[0]:
            cv2.circle(image, (u, v), 1, (0, 255, 0), -1)

    p_obj_origin = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    p_cam_origin = R @ p_obj_origin + t

    if p_cam_origin[2] > 0:
        p_img_origin = Kint @ p_cam_origin
        u0 = int(p_img_origin[0] / p_img_origin[2])
        v0 = int(p_img_origin[1] / p_img_origin[2])

        if 0 <= u0 < image.shape[1] and 0 <= v0 < image.shape[0]:
            cv2.circle(image, (u0, v0), 6, (0, 0, 255), -1)


    # Draw the object coordinate frame.
    axis_length = 0.05  # 5 cm

    axes = np.float32([
        [0, 0, 0],                  # origin
        [axis_length, 0, 0],        # X
        [0, axis_length, 0],        # Y
        [0, 0, axis_length]         # Z
    ])

    projected = []

    for p_obj in axes:
        p_cam = R @ p_obj + t

        if p_cam[2] <= 0:
            projected.append(None)
            continue

        p_img = Kint @ p_cam
        u = int(p_img[0] / p_img[2])
        v = int(p_img[1] / p_img[2])
        projected.append((u, v))

    if projected[0] is not None:
        origin = projected[0]

        # Axe X en rouge
        if projected[1] is not None:
            cv2.line(image, origin, projected[1], (0, 0, 255), 2)

        # Axe Y en vert
        if projected[2] is not None:
            cv2.line(image, origin, projected[2], (0, 255, 0), 2)

        # Axe Z en bleu
        if projected[3] is not None:
            cv2.line(image, origin, projected[3], (255, 0, 0), 2)
            

    return image


# ==========================================================
# FONCTION 1 : DETECTION + SEGMENTATION + MATCHING OBJECT
# ==========================================================

def detect_segment_and_match(
    image_bgr,
    gd_processor,
    gd_model,
    sam2_processor,
    sam2_model,
    dino_processor,
    dino_model,
    db_embeddings,
    camera_name="cam",
):
    """
    Complete object recognition pipeline:
    1. GroundingDINO object detection
    2. SAM2 segmentation
    3. Object crop extraction
    4. DINOv3 matching against the CAD render database

    Returns all information required for pose estimation.
    """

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
        print(f"[{camera_name}] No detection")
        return None

    # Keep only the highest-confidence detection.
    best_idx = int(torch.argmax(scores).item())
    best_box = boxes[best_idx].detach().cpu().numpy()
    best_score = float(scores[best_idx].item())
    best_label = labels[best_idx]

    print(f"[{camera_name}] best detection: {best_label} ({best_score:.3f})")

    if best_score <= TARGET_SCORE:
        print(f"[{camera_name}] Detection too low")
        return None

    box_xyxy = clamp_box_xyxy(best_box, w, h)

    if box_xyxy is None:
        print(f"[{camera_name}] BBox invalid")
        return None

    x1, y1, x2, y2 = box_xyxy.tolist()

    output = image_bgr.copy()
    cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # ============ SAM2 ============

    input_box = [[[x1, y1, x2, y2]]]

    sam_inputs = sam2_processor(
        images=pil_image,
        input_boxes=input_box,
        return_tensors="pt",
    ).to(DEVICE)

    with torch.inference_mode():
        sam_outputs = sam2_model(**sam_inputs)

    masks = sam2_processor.post_process_masks(
        sam_outputs.pred_masks.cpu(),
        sam_inputs["original_sizes"],
    )[0]

    masks_np = masks.cpu().numpy()

    if masks_np.ndim == 4:
        masks_np = masks_np[0]

    scores_sam = sam_outputs.iou_scores[0, 0].detach().cpu().numpy()

    # Select the mask with the highest predicted IoU.
    best_mask_idx = int(np.argmax(scores_sam))
    best_mask = masks_np[best_mask_idx] > 0
    best_sam_score = float(scores_sam[best_mask_idx])

    print(f"[{camera_name}] best SAM score: {best_sam_score:.3f}")

    object_crop = crop_from_mask(image_bgr, best_mask)

    if object_crop is None:
        print(f"[{camera_name}] Crop mask empty")
        return None

    object_crop_224 = make_square_224(
        object_crop,
        out_size=224,
        bg_color=(255, 255, 255),
        margin=10,
    )

    if object_crop_224 is None:
        print(f"[{camera_name}] Crop 224 empty")
        return None

    sam_result = image_bgr.copy()
    sam_result[~best_mask] = (255, 255, 255)

    # ============ DINOv3 matching ============

    query_embedding = extract_embedding_from_bgr(
        object_crop_224,
        dino_processor,
        dino_model,
        DEVICE,
    )

    best_name = None
    best_score_dino = -1.0
    all_scores = []

    # Compare the query embedding with all database embeddings.
    for name, db_embedding in db_embeddings:
        score_match = torch.dot(query_embedding, db_embedding).item()
        all_scores.append((name, score_match))

        if score_match > best_score_dino:
            best_score_dino = score_match
            best_name = name

    all_scores.sort(key=lambda x: x[1], reverse=True)

    print(f"\n[{camera_name}] Top matches:")
    for name, s in all_scores[:10]:
        print(f"{name} -> {s:.6f}")

    print(f"\n[{camera_name}] Best match: {best_name} | score = {best_score_dino:.6f}")

    object_id = extract_object_id_from_filename(best_name)

    if object_id is None:
        print(f"[{camera_name}] Unable to retrieve object ID from: {best_name}")
        return None

    cad_path = CAD_DATABASE[object_id]
    label = f"window_{object_id}"

    print(f"[{camera_name}] Object ID: {object_id}")
    print(f"[{camera_name}] CAD Path: {cad_path}")
    print(f"[{camera_name}] MegaPose label: {label}")

    return {
        "image_rgb": image_rgb,
        "bbox": box_xyxy,
        "mask": best_mask,
        "output": output,
        "sam_result": sam_result,
        "object_crop_224": object_crop_224,
        "object_id": object_id,
        "cad_path": cad_path,
        "label": label,
        "dino_score": best_score_dino,
        "detection_score": best_score,
        "sam_score": best_sam_score,
    }


# ==========================================================
# FONCTION 2 :  MEGAPOSE ESTIMATION POSE
# ==========================================================

def estimate_pose_megapose(
    image_rgb,
    depth_path,
    mask,
    label,
    Kint,
    pose_estimator,
    camera_name="cam",
):
    """
    Estimate the 6D pose of the detected object using MegaPose.

    Inputs:
    - RGB image
    - cleaned depth image
    - segmentation mask
    - object label
    - camera intrinsic matrix

    Returns the object pose in the camera frame.
    """

    depth_clean = read_and_clean_depth(depth_path, mask)

    if depth_clean is None:
        print(f"[{camera_name}] Depth cleaning failed")
        return None

    ys, xs = np.where(mask)

    if len(xs) == 0 or len(ys) == 0:
        print(f"[{camera_name}] Empty mask for MegaPose")
        return None

    box_w = xs.max() - xs.min()
    box_h = ys.max() - ys.min()
    box_size = max(box_w, box_h)

    # Expand the bounding box around the segmented object.
    margin = int(0.2 * box_size)
    margin = max(8, min(margin, 40))

    print(f"[{camera_name}] margin: {margin}")

    x1 = max(0, xs.min() - margin)
    x2 = min(image_rgb.shape[1] - 1, xs.max() + margin)
    y1 = max(0, ys.min() - margin)
    y2 = min(image_rgb.shape[0] - 1, ys.max() + margin)


    # MegaPose expects detections as bounding boxes.
    object_data = [
        ObjectData(
            label=label,
            bbox_modal=np.array([x1, y1, x2, y2], dtype=np.int64),
        )
    ]

    detections = make_detections_from_object_data(object_data)

    if DEVICE == "cuda":
        detections = detections.cuda()

    # Create the RGB-D observation used by MegaPose.
    observation = ObservationTensor.from_numpy(
        rgb=image_rgb.astype(np.uint8),
        depth=depth_clean.astype(np.float32),
        #depth=None,
        K=Kint.astype(np.float32),
    )

    if DEVICE == "cuda":
        observation = observation.cuda()

    torch.cuda.synchronize() if DEVICE == "cuda" else None

    print(f"[{camera_name}] Launch MegaPose...", flush=True)

    # Run the MegaPose inference pipeline.
    mp_output, extra = pose_estimator.run_inference_pipeline(
        observation,
        detections=detections,
        run_detector=False,
        n_refiner_iterations=10,
        n_pose_hypotheses=20,
        run_depth_refiner=True,
        bsz_images=1,
        bsz_objects=1,
        cuda_timer=False,
    )

    torch.cuda.synchronize() if DEVICE == "cuda" else None

    T_camera_object = mp_output.poses[0].detach().cpu().numpy()

    print(f"[{camera_name}] 6D Pose:")
    print(T_camera_object)

    return {
        "T_camera_object": T_camera_object,
        "depth_clean": depth_clean,
        "extra": extra,
    }


# ==========================================================
# PROCESS CAMERA 
# ==========================================================

# Execute the complete pipeline for one camera:
# detection -> segmentation -> matching -> pose estimation -> evaluation.
def process_camera(
    camera_name,
    image_path,
    depth_path,
    Kint,
    gd_processor,
    gd_model,
    sam2_processor,
    sam2_model,
    dino_processor,
    dino_model,
    db_embeddings,
    pose_estimator,
):
    image_bgr = cv2.imread(image_path)

    if image_bgr is None:
        print(f"[{camera_name}] Image not yet received: {image_path}")
        return None

    det = detect_segment_and_match(
        image_bgr=image_bgr,
        gd_processor=gd_processor,
        gd_model=gd_model,
        sam2_processor=sam2_processor,
        sam2_model=sam2_model,
        dino_processor=dino_processor,
        dino_model=dino_model,
        db_embeddings=db_embeddings,
        camera_name=camera_name,
    )

    if det is None:
        return None

    pose = estimate_pose_megapose(
        image_rgb=det["image_rgb"],
        depth_path=depth_path,
        mask=det["mask"],
        label=det["label"],
        Kint=Kint,
        pose_estimator=pose_estimator,
        camera_name=camera_name,
    )

    if pose is None:
        return None

    T_camera_aruco, aruco_img = detect_aruco_pose(image_bgr.copy(), Kint, target_T=pose["T_camera_object"])

    # Compare the estimated pose against the ArUco reference when available.
    if T_camera_aruco is None:
        T_camera_aruco, aruco_img = detect_aruco_pose_bis(image_bgr.copy(), Kint, target_T=pose["T_camera_object"])

    if T_camera_aruco is not None:
        err_t, err_R, err_tx, err_ty, err_tz = compare_poses(
            pose["T_camera_object"],
            T_camera_aruco,
        )

        print(f"[{camera_name}] Translation error: {err_t:.2f} cm")
        print(f"[{camera_name}] Translation error x: {err_tx:.2f} cm")
        print(f"[{camera_name}] Translation error y: {err_ty:.2f} cm")
        print(f"[{camera_name}] Translation error z: {err_tz:.2f} cm")
        print(f"[{camera_name}] Rotation error: {err_R:.2f} deg")

    # Overlay the CAD model onto the RGB image for visual validation.
    projection = draw_projection(
        image_bgr=det["output"],
        T_camera_object=pose["T_camera_object"],
        cad_path=det["cad_path"],
        Kint=Kint
    )

    return {
        "camera_name": camera_name,
        "image_bgr": image_bgr,
        "detection": det,
        "pose": pose,
        "T_camera_object": pose["T_camera_object"],
        "T_camera_aruco": T_camera_aruco,
        "projection": projection,
        "aruco_img": aruco_img,
    }

# Save all intermediate results for debugging and evaluation.
def save_camera_results(result, output_dir):
    if result is None:
        return

    camera_name = result["camera_name"]
    det = result["detection"]
    pose = result["pose"]

    prefix = camera_name

    cv2.imwrite(os.path.join(output_dir, f"{prefix}_output.jpg"), det["output"])
    cv2.imwrite(os.path.join(output_dir, f"{prefix}_sam_result.jpg"), det["sam_result"])
    cv2.imwrite(os.path.join(output_dir, f"{prefix}_object_crop.jpg"), det["object_crop_224"])
    cv2.imwrite(os.path.join(output_dir, f"{prefix}_depth_clean.png"), (pose["depth_clean"] * 1000).astype(np.uint16))
    cv2.imwrite(os.path.join(output_dir, f"{prefix}_projection_check.jpg"), result["projection"])
    cv2.imwrite(os.path.join(output_dir, f"{prefix}_aruco.jpg"), result["aruco_img"])

    np.save(os.path.join(output_dir, f"{prefix}_T_camera_object.npy"), result["T_camera_object"])

# Load all AI models and initialize the pipeline.
def main():
    print("Device used:", DEVICE)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("Creation object_dataset MegaPose...")
    # Load the MegaPose object dataset.
    object_dataset = build_object_dataset()

    print("Loading models...")
    # Load all deep learning models.
    gd_processor = AutoProcessor.from_pretrained(GROUNDING_DINO_MODEL_ID)
    gd_model = GroundingDinoForObjectDetection.from_pretrained(
        GROUNDING_DINO_MODEL_ID
    ).to(DEVICE).eval()

    sam2_processor = Sam2Processor.from_pretrained(SAM2_MODEL_ID)
    sam2_model = Sam2Model.from_pretrained(
        SAM2_MODEL_ID
    ).to(DEVICE).eval()

    dino_processor = AutoImageProcessor.from_pretrained(DINOV3_MODEL_ID)
    dino_model = AutoModel.from_pretrained(
        DINOV3_MODEL_ID
    ).to(DEVICE).eval()

    print("Loading MegaPose...")
    # Load the MegaPose pose estimator.
    pose_estimator = load_named_model(
        "megapose-1.0-RGB-multi-hypothesis-icp",
        object_dataset,
    )

    if DEVICE == "cuda":
        pose_estimator.cuda()

    # Load the embedding database if it already exists.
    # Otherwise, compute the embeddings once and save them for future executions.
    if os.path.exists(EMBEDDINGS_FILE):
        print("Loading database embeddings...")
        db_embeddings = load_database_embeddings(
            EMBEDDINGS_FILE,
            DEVICE,
        )
    else:
        print("Building database embeddings...")

        db_embeddings = build_database_embeddings(
            DATABASE_DIR,
            dino_processor,
            dino_model,
            DEVICE,
        )

        save_database_embeddings(
            db_embeddings,
            EMBEDDINGS_FILE,
        )

        print("Embeddings saved.")


    if len(db_embeddings) == 0:
        print("Error: No reference images found.")
        return

    print("Start of main loop...")
    # Main processing loop.
    while True:
        # Process each set of images independently.
        result_cam1 = process_camera(
            camera_name="cam1",
            image_path=IMAGE_PATH,
            depth_path=DEPTH_PATH,
            Kint=K,
            gd_processor=gd_processor,
            gd_model=gd_model,
            sam2_processor=sam2_processor,
            sam2_model=sam2_model,
            dino_processor=dino_processor,
            dino_model=dino_model,
            db_embeddings=db_embeddings,
            pose_estimator=pose_estimator,
        )

        result_cam2 = process_camera(
            camera_name="cam2",
            image_path=IMAGE_PATH2,
            depth_path=DEPTH_PATH2,
            Kint=K,
            gd_processor=gd_processor,
            gd_model=gd_model,
            sam2_processor=sam2_processor,
            sam2_model=sam2_model,
            dino_processor=dino_processor,
            dino_model=dino_model,
            db_embeddings=db_embeddings,
            pose_estimator=pose_estimator,
        )

        result_cam3 = process_camera(
            camera_name="cam3",
            image_path=IMAGE_PATH3,
            depth_path=DEPTH_PATH3,
            Kint=K,
            gd_processor=gd_processor,
            gd_model=gd_model,
            sam2_processor=sam2_processor,
            sam2_model=sam2_model,
            dino_processor=dino_processor,
            dino_model=dino_model,
            db_embeddings=db_embeddings,
            pose_estimator=pose_estimator,
        )

        result_cam4 = process_camera(
            camera_name="cam4",
            image_path=IMAGE_PATH4,
            depth_path=DEPTH_PATH4,
            Kint=K,
            gd_processor=gd_processor,
            gd_model=gd_model,
            sam2_processor=sam2_processor,
            sam2_model=sam2_model,
            dino_processor=dino_processor,
            dino_model=dino_model,
            db_embeddings=db_embeddings,
            pose_estimator=pose_estimator,
        )

        result_cam5 = process_camera(
            camera_name="cam5",
            image_path=IMAGE_PATH5,
            depth_path=DEPTH_PATH5,
            Kint=K,
            gd_processor=gd_processor,
            gd_model=gd_model,
            sam2_processor=sam2_processor,
            sam2_model=sam2_model,
            dino_processor=dino_processor,
            dino_model=dino_model,
            db_embeddings=db_embeddings,
            pose_estimator=pose_estimator,
        )

        # Save all generated outputs.
        save_camera_results(result_cam1, OUTPUT_DIR)
        save_camera_results(result_cam2, OUTPUT_DIR)
        save_camera_results(result_cam3, OUTPUT_DIR)
        save_camera_results(result_cam4, OUTPUT_DIR)
        save_camera_results(result_cam5, OUTPUT_DIR)

        
        


        if result_cam1 is not None:
            print("\ncam1 T_camera_object:")
            print(result_cam1["T_camera_object"])

        if result_cam2 is not None:
            print("\ncam2 T_camera_object:")
            print(result_cam2["T_camera_object"])

        print("Results saved.\n")

        cmd = input("Press Enter to restart, q to quit: ")

        if cmd.lower() == "q":
            break


if __name__ == "__main__":
    mp.set_start_method("forkserver", force=True)

    try:
        main()
    except KeyboardInterrupt:
        print("End of the program")
