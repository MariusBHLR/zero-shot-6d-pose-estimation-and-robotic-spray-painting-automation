# Zero-Shot 6D Pose Estimation and Robotic Spray Painting

## Overview

This project implements a vision-based pipeline for zero-shot object recognition and 6D pose estimation for robotic spray painting applications.

The objective is to recognize an unknown object from a database of CAD models, estimate its 6D pose, and provide the information required for robotic trajectory execution without retraining the system for every new object.

The pipeline was developed during an internship at the Czech Institute of Informatics, Robotics and Cybernetics (CIIRC).

---

## Pipeline

The complete pipeline consists of the following stages:

1. **Object Detection**
   - Detect the object in the RGB image using GroundingDINO.
   - Output: bounding box.

2. **Segmentation**
   - Segment the detected object using SAM.
   - Output: binary object mask.

3. **Object Identification**
   - Extract visual features using DINOv3.
   - Compare the features against a database of rendered CAD views.
   - Select the CAD model with the highest similarity score.

4. **6D Pose Estimation**
   - Estimate the object's translation and rotation using MegaPose.
   - Inputs:
     - RGB image
     - Depth image
     - Camera intrinsics
     - CAD model
     - Bounding box

5. **Robot Integration**
   - Transform the estimated pose into the robot coordinate system using Hand-Eye calibration.
   - Execute a spray-painting trajectory.

---

### Hardware

- Intel RealSense D455
- Panda Franka Emika
- NVIDIA GPU (recommended)

## Spray Trajectories

Each object has a predefined spray-painting trajectory stored as a **CSV file**.

The trajectory is expressed in the **local coordinate frame of the object (window)** rather than in the robot coordinate system. Each CSV file contains a sequence of waypoints defining the desired spray path relative to the object's reference frame.

During execution, once the object's 6D pose has been estimated, the trajectory is transformed from the object frame to the robot base frame using the estimated pose and the Hand-Eye calibration. The transformed trajectory is then executed by the robot.

Each waypoint contains:

- Position: `x`, `y`, `z` (meters)
- Orientation: quaternion (`qx`, `qy`, `qz`, `qw`)
- Linear speed
- Spray state (`on/off`)

Trajectory files are located in: /csv_files


## Installation

Download the required pretrained models:

- GroundingDINO
- SAM
- DINOv3
- MegaPose

And all dependencies


---

# Running the Pipeline

The project can be executed in two different modes:

1. Vision pipeline only (without the robot)
2. Complete pipeline (vision + robot execution)

---

## Vision Pipeline (Without Robot)

This mode runs the complete computer vision pipeline without controlling the robot. It is intended for testing and validating object detection, segmentation, object matching, and 6D pose estimation using a pair of RGB and depth images.

### Steps

1. Prepare an RGB image and its corresponding depth image.
2. Ensure that the camera intrinsic parameters are correctly configured.
3. Run the vision pipeline:


The pipeline performs the following operations:

1. Load the RGB image and its corresponding depth image.
2. Detect the object using GroundingDINO.
3. Segment the detected object using SAM.
4. Identify the corresponding CAD model using DINOv3.
5. Estimate the object's 6D pose using MegaPose.
6. Display and save the estimated pose.

The generated outputs include:

- RGB image with the detected bounding box
- Segmentation mask
- Identified CAD model
- Estimated 6D pose (translation and rotation)
- Optional pose visualization

```bash
python Scripts/vision_pipeline.py
```

---

## Complete Pipeline (Robot + Vision)

This mode executes the complete robotic spray-painting pipeline using two computers:

- **Robot PC:** connected to the Intel RealSense camera and the robotic arm. It acquires RGB and depth images, sends them to the Vision PC, receives the estimated 6D pose, and executes the robot trajectory.
- **Vision PC:** receives the RGB and depth images, performs the computer vision pipeline, estimates the object's 6D pose, and sends the results back to the Robot PC.

### Prerequisites

Before running the complete pipeline, ensure that:

- The Intel RealSense camera is connected to the Robot PC.
- The robot controller is running.
- Hand-Eye calibration has been completed.
- Communication between the Robot PC and the Vision PC is established.
- Communication between the Robot PC and the robot controller is established.
- A valid spray-painting trajectory is available for each CAD model.

### Steps

1. Start the robot controller.
2. Launch the Robot PC application.
3. Launch the Vision PC application.



The complete pipeline performs the following operations:

1. The Robot PC captures an RGB image and its corresponding depth image from the Intel RealSense camera.
2. The Robot PC sends both images to the Vision PC.
3. The Vision PC detects the object using GroundingDINO.
4. The Vision PC segments the detected object using SAM.
5. The Vision PC identifies the corresponding CAD model using DINOv3.
6. The Vision PC estimates the object's 6D pose using MegaPose.
7. The Vision PC sends the estimated pose and identified CAD model back to the Robot PC.
8. The Robot PC transforms the estimated pose into the robot base frame using the Hand-Eye calibration.
9. The Robot PC loads the corresponding spray-painting trajectory.
10. The Robot PC executes the trajectory with the robotic arm.

During execution, the system displays:

- Detection results
- Segmentation mask
- Identified CAD model
- Estimated 6D pose
- Robot trajectory execution status

```bash
python Scripts/robot_server.py
python Scripts/vision_client.py
```

# Evaluation

The evaluation is performed independently for each module to ensure reproducibility.

A fixed test dataset is used for every experiment.

---

## Object Detection

Detection performance is evaluated using:

- Precision
- Recall
- F1-score

Evaluation script:

```bash
python Evaluation/Scripts/eval_gd.py
```

---

## Object Segmentation

Segmentation quality is evaluated using:

- IoU (Intersection over Union)
- Dice coefficient

### Ground-Truth Mask Generation

Before evaluation, ground-truth masks must be generated using:

```bash
python Evaluation/Scripts/eval_sam.py
```

> **Note:** The ground-truth masks for the dataset included in this repository have already been generated. This script is only required when creating a new evaluation dataset.

### Evaluation

The segmentation performance is evaluated by comparing the predicted masks with the ground-truth masks:

```bash
python Evaluation/Scripts/eval_sam_bis.py
```

The script reports:

- Mean IoU
- Mean Dice coefficient
- Standard deviation
- Minimum and maximum scores

---

## Object Identification

The DINOv3 matching stage is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Evaluation script:

```bash
python Evaluation/Scripts/eval_dino.py
```

---

## 6D Pose Estimation

The estimated pose is compared with ground truth obtained from ArUco markers.

Reported metrics include:

- Mean translation error (mm)
- Median translation error (mm)
- Mean rotation error (degrees)
- Median rotation error (degrees)


Evaluation script:

```bash
python Evaluation/Scripts/eval_megapose.py
```

---

## Dataset

The evaluation dataset contains:

- RGB images
- Depth images
- Ground-truth annotations
- Ground-truth masks
- Labels 

Dataset location: Evaluation/Dataset



---




## Evaluation Results

The evaluation was performed on a fixed dataset containing **75 images** (except for MegaPose, which was evaluated on **57 valid pose estimations**).

---

## GroundingDINO

| Metric | Value |
|--------|------:|
| Images evaluated | 75 |
| True Positives (TP) | 75 |
| False Positives (FP) | 0 |
| False Negatives (FN) | 0 |
| Precision | **1.000** |
| Recall | **1.000** |
| F1-score | **1.000** |
| Mean IoU | **0.971** |

---

## SAM

| Metric | Value |
|--------|------:|
| Images evaluated | 75 |
| Mean IoU | 0.9040 |
| Std IoU | 0.0384 |
| Min IoU | 0.8005 |
| Max IoU | 0.9609 |
| Mean Dice | 0.9491 |
| Std Dice | 0.0217 |
| Min Dice | 0.8892 |
| Max Dice | 0.9800 |

---

## DINOv3

### Overall Performance

| Metric | Value |
|--------|------:|
| Images evaluated | 75 |
| Correct predictions | 71 |
| Incorrect predictions | 4 |
| Accuracy | **94.67%** |

### Classification Report

| Class | Precision | Recall | F1-score | Support |
|------:|----------:|-------:|---------:|--------:|
| 1 | 1.0000 | 0.9474 | 0.9730 | 19 |
| 27 | 0.7692 | 0.9091 | 0.8333 | 11 |
| 3 | 1.0000 | 1.0000 | 1.0000 | 9 |
| 67 | 0.9444 | 1.0000 | 0.9714 | 17 |
| 87 | 1.0000 | 0.8947 | 0.9444 | 19 |

| Average | Precision | Recall | F1-score |
|---------|----------:|-------:|---------:|
| Macro Avg | 0.9427 | 0.9502 | 0.9444 |
| Weighted Avg | 0.9536 | 0.9467 | 0.9482 |

---

## MegaPose

### Translation Error

| Metric | Value (mm) |
|--------|-----------:|
| Images evaluated | 57 |
| Mean | 82.34 |
| Q1 | 42.03 |
| Median | 58.13 |
| Q3 | 81.39 |
| Standard Deviation | 82.70 |
| Minimum | 8.71 |
| Maximum | 412.94 |

### Rotation Error

| Metric | Value (°) |
|--------|----------:|
| Mean | 23.41 |
| Q1 | 3.88 |
| Median | 5.81 |
| Q3 | 41.67 |
| Standard Deviation | 29.57 |
| Minimum | 1.12 |
| Maximum | 88.55 |

---

## Known Limitations

Current limitations include:

- Performance depends on the quality of object detection.
- Symmetric and flat objects may produce ambiguous orientations.
- Pose accuracy is sensitive to depth quality.
- Occlusions may reduce matching accuracy.
- The system has been validated only on the available test objects.
- Real-time performance depends on GPU capabilities.

---

## Future Work

Possible improvements include:

- More robust pose refinement.
- Improved robustness to occlusions.
- Support for multiple objects in the same scene.
- Faster feature extraction.
- Integration of additional zero-shot foundation models.
- End-to-end real-time optimization.

---

## References

- GroundingDINO
- Segment Anything (SAM2.1)
- DINOv3
- MegaPose
---

## Authors

**Author**

Marius BOUHELIER

**Institution**

Czech Institute of Informatics, Robotics and Cybernetics (CIIRC)

**Internship**

Zero-Shot 6D Pose Estimation and Robotic Spray Painting Automation

---

## License

<License>