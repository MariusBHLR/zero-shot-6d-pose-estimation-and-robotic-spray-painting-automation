import os
import csv
import cv2
import trimesh
import torch
import numpy as np
import pandas as pd

import xml.etree.ElementTree as ET

from cv2 import aruco

os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["EGL_VISIBLE_DEVICES"] = "0"
os.environ["MEGAPOSE_DATA_DIR"] = "/mnt/proj3/open-36-64/bouhhmar/Project/megapose_data"

from megapose.datasets.object_dataset import (
    RigidObject,
    RigidObjectDataset,
)

from megapose.datasets.scene_dataset import ObjectData

from megapose.inference.types import ObservationTensor

from megapose.inference.utils import (
    make_detections_from_object_data,
)

from megapose.utils.load_model import load_named_model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATASET_DIR = "/mnt/proj3/open-36-64/bouhhmar/Dataset_MegaPose"

RGB_DIR = os.path.join(DATASET_DIR, "rgb")
DEPTH_DIR = os.path.join(DATASET_DIR, "depth")

LABEL_FILE = os.path.join(DATASET_DIR, "label.csv")
XML_DIR  = os.path.join(DATASET_DIR, "annotations")

MASK_DIR = os.path.join(DATASET_DIR, "masks")

OUTPUT_DIR = "results"
PROJ_DIR = os.path.join(OUTPUT_DIR, "projections")



os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PROJ_DIR, exist_ok=True)

CAD_DATABASE = {

    "1": "/mnt/proj3/open-36-64/bouhhmar/Project/Pipeline_1/cardboard_shapes/window_1.obj",

    "3": "/mnt/proj3/open-36-64/bouhhmar/Project/Pipeline_1/cardboard_shapes/window_3.obj",

    "27": "/mnt/proj3/open-36-64/bouhhmar/Project/Pipeline_1/cardboard_shapes/window_27.obj",

    "67": "/mnt/proj3/open-36-64/bouhhmar/Project/Pipeline_1/cardboard_shapes/window_67.obj",

    "87": "/mnt/proj3/open-36-64/bouhhmar/Project/Pipeline_1/cardboard_shapes/window_87.obj",
}

K = np.array([
    [385.29425048828125, 0, 324.6623229980469],
    [0, 384.8290710449219, 248.3957061767578],
    [0, 0, 1],
], dtype=np.float32)

labels_df = pd.read_csv(LABEL_FILE)

labels_dict = dict(zip(
    labels_df["image"],
    labels_df["label"]
))





def build_object_dataset():

    rigid_objects = []

    for object_id,cad_path in CAD_DATABASE.items():

        rigid_objects.append(

            RigidObject(

                label=f"window_{object_id}",

                mesh_path=cad_path,

                mesh_units="mm",

            )

        )

    return RigidObjectDataset(rigid_objects)


def load_megapose():

    object_dataset = build_object_dataset()

    pose_estimator = load_named_model(

        "megapose-1.0-RGB-multi-hypothesis-icp",

        object_dataset,

    )

    if DEVICE=="cuda":
        pose_estimator.cuda()

    return pose_estimator



def load_sample(image_name):

    rgb = cv2.imread(

        os.path.join(

            RGB_DIR,

            image_name

        )

    )

    depth = os.path.join(

        DEPTH_DIR,

        os.path.splitext(image_name)[0] + ".png"

    )

    return rgb,depth

def read_bbox(xml_path):

    tree = ET.parse(xml_path)
    root = tree.getroot()

    obj = root.find("object")

    if obj is None:
        return None

    box = obj.find("bndbox")

    xmin = int(box.find("xmin").text)
    ymin = int(box.find("ymin").text)
    xmax = int(box.find("xmax").text)
    ymax = int(box.find("ymax").text)

    return np.array([xmin, ymin, xmax, ymax], dtype=np.int64)


def get_sample_infos(image_name):

    object_id = str(

        labels_dict[image_name]

    )

    if object_id == "None":
        return None

    xml_path = os.path.join(
        XML_DIR,
        os.path.splitext(image_name)[0] + ".xml"
    )

    bbox = read_bbox(xml_path)


    if bbox is None:
        return None

    label = f"window_{object_id}"

    cad_path = CAD_DATABASE[object_id]

    return {

        "object_id":object_id,

        "label":label,

        "bbox":bbox,

        "cad_path":cad_path,

    }



def read_and_clean_depth(depth_path, mask):

    depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)

    if depth_raw is None:
        print("Depth not yet received:", depth_path)
        return None

    depth_raw = np.squeeze(depth_raw)

    if depth_raw.ndim == 3:
        depth_raw = depth_raw[:, :, 0]


    depth_m = depth_raw.astype(np.float32) / 1000
    depth_m[~np.isfinite(depth_m)] = 0
    depth_m[depth_m <= 0] = 0
    depth_m[depth_m < 0.25] = 0
    depth_m[depth_m > 1.5] = 0


    mask_u8 = mask.astype(np.uint8)

    kernel_close = np.ones((3, 3), np.uint8)
    mask_closed = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel_close)
    kernel_erode = np.ones((3, 3), np.uint8)
    mask_safe = cv2.erode(mask_closed, kernel_erode, iterations=1).astype(bool)



    depth_filtered = depth_m.copy()
    depth_filtered = cv2.medianBlur(depth_filtered, 5)

    depth_filtered[~mask_safe] = 0


    depth_filtered = cv2.bilateralFilter(
        depth_filtered,
        d=5,
        sigmaColor=50,
        sigmaSpace=50,
    )

    

    valid_obj_depth = depth_filtered[mask_safe]
    valid_obj_depth = valid_obj_depth[valid_obj_depth > 0]

    if len(valid_obj_depth) == 0:
        print("No valid depth in object mask")
        return None

    
    median_z = np.median(valid_obj_depth)
    z_margin = 0.5

    depth_filtered[np.abs(depth_filtered - median_z) > z_margin] = 0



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
    cv2.imwrite("debug_depth_clean.png", debug_color)

    return depth_clean

def draw_projection(image_bgr, T_camera_object, cad_path, Kint):
    image = image_bgr.copy()

    T = np.array(T_camera_object, dtype=np.float32)
    R = T[:3, :3]
    t = T[:3, 3]
    z_object = R[:, 2]

    mesh = trimesh.load(cad_path)
    vertices = mesh.vertices / 1000.0

    projected_points = []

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

    #Verif ou pinte Z
    camera_position = np.array([0,0,0])

    object_position = t

    object_to_camera = camera_position - object_position
    object_to_camera /= np.linalg.norm(object_to_camera)

    dot = np.dot(z_object, object_to_camera)

    print("DOT: ", dot)

    # Draw axes 
    axis_length = 0.05  # 5 cm

    axes = np.float32([
        [0, 0, 0],                  # origine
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

        # X (red)
        if projected[1] is not None:
            cv2.line(image, origin, projected[1], (0, 0, 255), 2)

        # Y (green)
        if projected[2] is not None:
            cv2.line(image, origin, projected[2], (0, 255, 0), 2)

        # Z (blue)
        if projected[3] is not None:
            cv2.line(image, origin, projected[3], (255, 0, 0), 2)

    return image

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

def compare_poses(T_megapose,T_aruco):

    R_mega = T_megapose[:3,:3]
    t_mega = T_megapose[:3,3]

    R_aruco = T_aruco[:3,:3]
    t_aruco = T_aruco[:3,3]

    err_t = np.linalg.norm(t_mega-t_aruco)*1000

    err_tx = abs(t_mega[0]-t_aruco[0])*1000
    err_ty = abs(t_mega[1]-t_aruco[1])*1000
    err_tz = abs(t_mega[2]-t_aruco[2])*1000

    R_err = R_mega@R_aruco.T

    angle = np.arccos(

        np.clip(

            (np.trace(R_err)-1)/2,

            -1,

            1

        )

    )

    err_R = np.degrees(angle)

    return (

        err_t,

        err_R,

        err_tx,

        err_ty,

        err_tz

    )

def estimate_pose_megapose(
    image_rgb,
    depth_path,
    bbox,
    label,
    Kint,
    pose_estimator,
    mask_path,
):

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if mask is None:
        print("Mask not found :", mask_path)
        return None

    mask = mask > 127

    depth_clean = read_and_clean_depth(
        depth_path,
        mask,
    )

    if depth_clean is None:
        return None

    x1,y1,x2,y2 = bbox

    object_data = [

        ObjectData(

            label=label,

            bbox_modal=np.array(
                [x1,y1,x2,y2],
                dtype=np.int64
            ),

        )

    ]

    detections = make_detections_from_object_data(
        object_data
    )

    if DEVICE=="cuda":
        detections=detections.cuda()

    observation = ObservationTensor.from_numpy(

        rgb=image_rgb.astype(np.uint8),

        depth=depth_clean.astype(np.float32),

        K=Kint.astype(np.float32),

    )

    if DEVICE=="cuda":
        observation=observation.cuda()

    mp_output,extra = pose_estimator.run_inference_pipeline(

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

    T_camera_object = (

        mp_output.poses[0]

        .detach()

        .cpu()

        .numpy()

    )

    return {

        "pose":T_camera_object,

        "depth":depth_clean,

        "extra":extra,

    }

def process_image(

        image_name,

        pose_estimator,

):

    rgb,depth_path = load_sample(image_name)

    if rgb is None:

        print(image_name," unreadable")

        return None

    infos = get_sample_infos(image_name)

    if infos is None:
        return None

    mask_path = os.path.join(
        MASK_DIR,
        os.path.splitext(image_name)[0] + ".png"
    )

    pose = estimate_pose_megapose(

        image_rgb=rgb,

        depth_path=depth_path,

        bbox=infos["bbox"],

        label=infos["label"],

        Kint=K,

        pose_estimator=pose_estimator,

        mask_path = mask_path

    )

    if pose is None:

        return None

    T_camera_object = pose["pose"]

    T_camera_aruco,aruco_img = detect_aruco_pose(

        rgb.copy(),

        K,

        target_T=T_camera_object,

    )

    if T_camera_aruco is None:

        T_camera_aruco,aruco_img = detect_aruco_pose_bis(

            rgb.copy(),

            K,

            target_T=T_camera_object,

        )

    if T_camera_aruco is None:

        print(image_name," : no ArUco")

        return None

    err_t,err_R,err_tx,err_ty,err_tz = compare_poses(

        T_camera_object,

        T_camera_aruco,

    )

    projection = draw_projection(

        image_bgr=rgb,

        T_camera_object=T_camera_object,

        cad_path=infos["cad_path"],

        Kint=K,

    )

    cv2.imwrite(

        os.path.join(

            PROJ_DIR,

            image_name

        ),

        projection,

    )

    return {

        "image":image_name,

        "object_id":infos["object_id"],

        "translation_mm":err_t,

        "rotation_deg":err_R,

        "tx":err_tx,

        "ty":err_ty,

        "tz":err_tz,

    }


def evaluate_dataset(

        pose_estimator,

):

    results=[]

    images = sorted(

        os.listdir(

            RGB_DIR

        )

    )

    for image_name in images:

        if not image_name.lower().endswith(

            (".jpg",".png",".jpeg")

        ):

            continue

        print("--------------------------------")

        print(image_name)

        result = process_image(

            image_name,

            pose_estimator,

        )

        if result is None:

            continue

        results.append(result)

        print(

            "Translation :",

            result["translation_mm"],

            "mm"

        )

        print(

            "Rotation :",

            result["rotation_deg"],

            "deg"

        )

    return pd.DataFrame(results)

def save_results(df):

    csv_path = os.path.join(
        OUTPUT_DIR,
        "results.csv",
    )

    df.to_csv(
        csv_path,
        index=False,
    )

    print("\nResults saved in :", csv_path)


def print_statistics(df):

    if len(df) == 0:

        print("No valid images.")

        return

    trans = df["translation_mm"].values
    rot = df["rotation_deg"].values

    print()
    print("====================================")
    print("MegaPose Evaluation")
    print("====================================")
    print()

    print("Images evaluated :", len(df))
    print()

    print("Translation Error (mm)")
    print("----------------------")
    print(f"Mean   : {np.mean(trans):.2f}")
    print(f"Median : {np.median(trans):.2f}")
    print(f"Std    : {np.std(trans):.2f}")
    print(f"Min    : {np.min(trans):.2f}")
    print(f"Max    : {np.max(trans):.2f}")

    print()

    print("Rotation Error (deg)")
    print("--------------------")
    print(f"Mean   : {np.mean(rot):.2f}")
    print(f"Median : {np.median(rot):.2f}")
    print(f"Std    : {np.std(rot):.2f}")
    print(f"Min    : {np.min(rot):.2f}")
    print(f"Max    : {np.max(rot):.2f}")


def main():

    print()

    print("===============================")
    print("MegaPose Evaluation")
    print("===============================")

    print()

    print("Loading MegaPose...")

    pose_estimator = load_megapose()

    print("Done.")

    print()

    print("Starting evaluation...")

    df = evaluate_dataset(
        pose_estimator
    )

    save_results(df)

    print_statistics(df)

    print()

    print("Evaluation finished.")

if __name__ == "__main__":

    main()