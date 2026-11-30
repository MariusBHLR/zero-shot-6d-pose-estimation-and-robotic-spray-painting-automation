from flask import Flask, Response, request, jsonify
import cv2
import numpy as np
import pyrealsense2 as rs
import pandas as pd
from queue import Queue
import threading
from scipy.spatial.transform import Rotation as R
import time
import matplotlib.pyplot as plt

import panda_py
from panda_py import Panda
from panda_py.libfranka import Gripper
from panda_py import controllers

HOSTNAME = "192.168.88.140"
username = 'admin'
password = '123456789'

import logging 
logging.basicConfig(level=logging.INFO)

MOVE_OFF = False # the robot will not move, it's for test. = False, robot will move 

CSV_FILES = {
    "1" : "/home/imitlearn/marius/csv_files/window_1_bis.csv",
    "3" : "/home/imitlearn/marius/csv_files/window_3_bis.csv",
    "27": "/home/imitlearn/marius/csv_files/window_27.csv",
    "67": "/home/imitlearn/marius/csv_files/window_67.csv",
    "87": "/home/imitlearn/marius/csv_files/window_87.csv"
}


JOINT_LIMITS = [
    (-2.89, 2.89),
    (-1.76, 1.76),
    (-2.89, 2.89),
    (-3.07, -0.07),
    (-2.89, 2.89),
    (-0.017, 3.75),
    (-2.89, 2.89),
]

app = Flask(__name__)

pose_queue = Queue()

SERIAL = "105322250885"

pipeline = rs.pipeline()
config = rs.config()
config.enable_device(SERIAL)

config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

align = rs.align(rs.stream.color)
pipeline.start(config)




        

# Acquire synchronized RGB and depth frames from the RealSense camera.
def get_frames():
    frames = pipeline.wait_for_frames()
    frames = align.process(frames)

    color_frame = frames.get_color_frame()
    depth_frame = frames.get_depth_frame()

    if not color_frame or not depth_frame:
        return None, None

    rgb = np.asanyarray(color_frame.get_data())
    depth = np.asanyarray(depth_frame.get_data())

    return rgb, depth



# Convert a quaternion into a 3×3 rotation matrix.
def quat2rot(qx, qy, qz, qw):
    return R.from_quat([qx, qy, qz, qw]).as_matrix()

# Convert one CSV trajectory point into a homogeneous transformation
# expressed in the object coordinate frame.
def csv_row_2_T_obj_point(row):

    t_obj = np.array([
        float(row.x),
        float(row.y),
        float(row.z)
    ])

    R_obj = quat2rot(
        float(row.qx),
        float(row.qy),
        float(row.qz),
        float(row.qw)
    )

    T_obj_point = np.eye(4)

    
    T_obj_point[:3, :3] = R_obj
    T_obj_point[:3, 3] = t_obj

    return T_obj_point 

# Return the calibrated transformation from the camera frame
# to the robot base frame (Hand-Eye calibration).
def get_T_base_cam():
     
    T_base_cam = np.eye(4)


    R_base_cam = quat2rot(-0.38465, 0.70482, -0.51269, 0.30402)
    t_base_cam = np.array([0.07794, 0.34652, 0.32757])


    T_base_cam[:3, :3] = R_base_cam
    T_base_cam[:3, 3] = t_base_cam

    return T_base_cam


# Wait for a new pose estimation, transform the trajectory into the
# robot frame, adjust the TCP orientation, visualize the result,
# and execute the trajectory.
def wait_pose_and_process(robot):

    T_base_cam = get_T_base_cam()

    print("T_base_cam =")
    print(T_base_cam)

    while True:

        data = pose_queue.get()

        try: 

            T_cam_obj = np.array(data["pose_cam_obj"]["T"], dtype=float)

            print("T_cam_obj =")
            print(T_cam_obj)

            T = np.array(T_cam_obj, dtype=np.float32)
            R = T[:3, :3]
            t = T[:3, 3]
            z_object = R[:, 2]

            # Check the direction of the object Z-axis.
            camera_position = np.array([0,0,0])

            object_position = t

            object_to_camera /= np.linalg.norm(object_to_camera)


            # Compute the object pose in the robot base frame.
            T_base_obj = T_base_cam @ T_cam_obj

            print("T_base_obj =")
            print(T_base_obj)

            window_id = str(data["window_id"])

            csv_path = CSV_FILES[window_id]

            print("CSV Path: ", csv_path)

            df = pd.read_csv(csv_path)

            all_tcp_poses = []

            # Convert every trajectory point from the object frame
            # into the robot base frame.
            for i, row in enumerate(df.itertuples(), start=1):
                T_obj_point = csv_row_2_T_obj_point(row)

                T_base_point = T_base_obj @ T_obj_point

                R_old = robot.panda.get_pose()[:3, :3]

                # Desired TCP Z-axis.
                z = T_base_point[:3, 2]
                z /= np.linalg.norm(z)

                tcp_pos = T_base_point[:3, 3]

                robot_pos = robot.panda.get_pose()[:3, 3]

                obj_to_robot = robot_pos - tcp_pos
                obj_to_robot /= np.linalg.norm(obj_to_robot)

                # Convert every trajectory point from the object frame
                # into the robot base frame.
                if np.dot(z, obj_to_robot) > 0:
                    z = -z

                # Apply a fixed 10 cm offset along the local TCP Z-axis.
                T_base_point[:3,3] -= 0.10 * z
                
                # Preserve the current TCP X-axis as much as possible to avoid
                # unnecessary rotations during the trajectory.
                x = R_old[:, 0]

                # If X is almost parallel to Z, use the previous Y-axis instead.
                if abs(np.dot(x, z)) > 0.95:
                    x = R_old[:, 1]

                # Project X onto the plane orthogonal to Z.
                x = x - np.dot(x, z) * z
                x /= np.linalg.norm(x)

                # Rebuild an orthonormal rotation matrix from the corrected axes.
                y = np.cross(z, x)
                y /= np.linalg.norm(y)
                x = np.cross(y, z)
    

                T_base_point[:3, :3] = np.column_stack((x, y, z))


                print(f"\nT_obj_point({i}) =")
                print(T_obj_point)

                print(f"T_base_point({i}) =")
                print(T_base_point)

                all_tcp_poses.append(T_base_point.copy())

            # Visualize the generated TCP trajectory and orientation before execution.
            fig = plt.figure(figsize=(10,8))
            ax = fig.add_subplot(111, projection='3d')

            # Execute the complete trajectory point by point.
            for T in all_tcp_poses:

                p = T[:3,3]
                z = T[:3,2]

                ax.scatter(p[0], p[1], p[2])

                ax.quiver(
                    p[0], p[1], p[2],
                    z[0], z[1], z[2],
                    length=1
                )

            points = np.array([T[:3,3] for T in all_tcp_poses])

            ax.plot(
                points[:,0],
                points[:,1],
                points[:,2]
            )

            plt.show()

            


            input("Press Enter to start the robot...")

            

            for i, T in enumerate(all_tcp_poses):

                ok = robot.move_to_T(T)
                

                if not ok:
                    print(f"Stopped at waypoint {i}")
                    break

            time.sleep(3)

            plot_q_history(robot.q_history)

            plot_joint_margins(robot.q_history)

            q_array = np.array(robot.q_history)

            for j in range(7):

                qmin, qmax = JOINT_LIMITS[j]

                min_margin = np.inf

                for q in q_array:

                    margin = min(
                        q[j] - qmin,
                        qmax - q[j]
                    )

                    min_margin = min(
                        min_margin,
                        margin
                    )

                print(
                    f"q{j+1}: marge min = "
                    f"{np.rad2deg(min_margin):.1f} deg"
                )

            # Return the robot to its initial position.
            robot.panda.move_to_start()
            

                

        finally:
            pose_queue.task_done()


# Verify that a homogeneous transformation matrix is valid.
def check_T_matrix(T, name="T"):
    T = np.array(T, dtype=float)

    print(f"\n===== Verification {name} =====")

    if T.shape != (4, 4):
        print("Error: matrix is not 4x4")
        return False

    R = T[:3, :3]
    t = T[:3, 3]

    ortho_error = np.linalg.norm(R.T @ R - np.eye(3))
    det_R = np.linalg.det(R)

    print("Translation :", t)
    print("Orthogonality error (R.T @ R - I):")
    print("det(R) :", det_R)

    if abs(det_R - 1.0) > 0.05:
        print("Warning: det(R) is not close to 1")

    if ortho_error > 0.05:
        print("Warning: R is not orthogonal")

    if T[3, 0] != 0 or T[3, 1] != 0 or T[3, 2] != 0 or T[3, 3] != 1:
        print("Warning: invalid last row")

    if t[2] <= 0:
        print("Warning: camera z <= 0, object is behind the camera")

    return True

# Check whether the target Cartesian pose lies inside the allowed workspace.
def is_pose_safe(T):
    x, y, z = T[:3, 3]

    if not (0.05 <= x <= 1): #0.85
        return False
    
    if not (-1 <= y <=1):  #+- 0.85
        return False
    
    if not (0.05 <= z <= 1):
        return False
    
    return True


# Verify that every robot joint remains inside its limits.
def is_q_safe(q):

    if not (np.deg2rad(-166) <= q[0] <= np.deg2rad(166)):
        return False
    
    if not (np.deg2rad(-101) <= q[1] <= np.deg2rad(101)):
        return False
    
    if not (np.deg2rad(-166) <= q[2] <= np.deg2rad(166)):
        return False
    
    if not (np.deg2rad(-176) <= q[3] <= np.deg2rad(-4)):
        return False
    
    if not (np.deg2rad(-166) <= q[4] <= np.deg2rad(166)):
        return False
    
    if not (np.deg2rad(-1) <= q[5] <= np.deg2rad(215)):
        return False
    
    if not (np.deg2rad(-166) <= q[6] <= np.deg2rad(166)):
        return False
    
    return True

# Plot the evolution of each robot joint during trajectory execution.
def plot_q_history(q_history):

    q_history = np.array(q_history)

    if len(q_history) == 0:
        print("No q data")
        return

    plt.figure(figsize=(12, 8))

    for i in range(7):

        plt.figure(figsize=(10,4))

        plt.plot(q_history[:, i], label=f"q{i+1}")

        qmin, qmax = JOINT_LIMITS[i]

        plt.axhline(qmin, linestyle="--")
        plt.axhline(qmax, linestyle="--")

        plt.title(f"Joint q{i+1}")
        plt.grid(True)
        plt.legend()

        plt.show()

# Plot the distance between each joint position and its limits.
def plot_joint_margins(q_history):

    q_history = np.array(q_history)

    fig, axs = plt.subplots(
        7,
        1,
        figsize=(12,14),
        sharex=True
    )

    for j in range(7):

        qmin, qmax = JOINT_LIMITS[j]

        margins = []

        for q in q_history:

            margin = min(
                q[j] - qmin,
                qmax - q[j]
            )

            margins.append(
                np.rad2deg(margin)
            )

        axs[j].plot(
            margins,
            label=f"q{j+1}"
        )

        axs[j].axhline(
            10,
            linestyle="--",
            color="r"
        )

        axs[j].set_ylabel("deg")

        axs[j].grid(True)

        axs[j].legend()

    axs[-1].set_xlabel("Point CSV")

    plt.tight_layout()

    plt.show()

# Wrapper around panda-py providing robot initialization,
# safety checks, trajectory execution, and logging utilities.
class PandaPy:
    def __init__(self):

        self.lock = threading.Lock() # Used to avoid more than one command sent to the robot 

        self.desk = panda_py.Desk(HOSTNAME, username, password)
        self.desk.unlock()
        self.desk.activate_fci()

        self.panda = Panda(HOSTNAME)
        self.panda.move_to_start()


        self.gripper = Gripper(HOSTNAME)
        self.position = (0.4, 0.0, 0.4)
        self.orientation = (1.0, 0.0, 0.0, 0.0)
        self.q_history = []
        self.pose_error_history = []

    # Move the robot to a target Cartesian pose while checking
    # workspace validity and recording execution errors.
    def move_to_T(self, T):
        
        T_base_tcp = np.array(T, dtype=float)

        

        if not is_pose_safe(T):
            print("Pose is outside the safe workspace")
            print("Pose: ", T_base_tcp)
            return False
        
        print("Target end-effector pose:", T_base_tcp)

        if MOVE_OFF:
            print("Test mode enabled: robot motion is disabled")
            return True
        
        with self.lock:

            check_T_matrix(T_base_tcp, "T_base_tcp")


            self.panda.move_to_pose(
                T_base_tcp,
                speed_factor=0.05
            )

            time.sleep(0.2)

            q_real = np.array(self.panda.q, dtype=float)

            pose_real = self.panda.get_pose()

            pos_cmd = T_base_tcp[:3,3]
            pos_real = pose_real[:3,3]

            err_pos = np.linalg.norm(pos_cmd - pos_real)

            R_cmd = T_base_tcp[:3,:3]
            R_real = pose_real[:3,:3]

            R_err = R_cmd.T @ R_real

            angle = np.arccos(
                np.clip(
                    (np.trace(R_err)-1)/2,
                    -1,
                    1
                )
            )

            print(f"Position error = {err_pos*1000:.2f} mm")

            print(f"Orientation error = {np.degrees(angle):.2f} deg")

            self.pose_error_history.append(
                [
                    err_pos*1000,
                    np.degrees(angle)
                ]
            )

            self.q_history.append(q_real.copy())
            
   

            #self.panda.move_to_pose(T_base_tcp, speed_factor=0.05)

        return True


# Receive pose estimation results from the vision pipeline
# and add them to the processing queue.
@app.route("/")
def index():
    return "RealSense server running. Use /rgb and /depth"


@app.route("/rgb")
def rgb():
    rgb, _ = get_frames()

    if rgb is None:
        return "No RGB frame", 500

    ok, jpg = cv2.imencode(".jpg", rgb)

    if not ok:
        return "RGB encoding failed", 500

    return Response(jpg.tobytes(), mimetype="image/jpeg")


@app.route("/depth")
def depth():
    _, depth = get_frames()

    if depth is None:
        return "No depth frame", 500

    ok, png = cv2.imencode(".png", depth)

    if not ok:
        return "Depth encoding failed", 500

    return Response(png.tobytes(), mimetype="image/png")

@app.route("/pose_result", methods=["POST"])
def pose_result():
    data = request.get_json()

    print("\nPose received:")
    print(data)

    if not data.get("success", False):
        print("Pose estimation failed:", data.get("error"))
        return jsonify({"received": True})

    print("Detected window:", data["window_id"])
    print("Label :", data["label"])
    print("Score :", data["score"])
    print("Translation :", data["pose_cam_obj"]["t"])
    print("T_cam_obj matrix:")
    print(np.array(data["pose_cam_obj"]["T"]))

    pose_queue.put(data)

    

    return jsonify({"received": True, "queued": True})


if __name__ == "__main__":

    robot = PandaPy()

    processing_thread = threading.Thread(
        target=wait_pose_and_process,
        args=(robot,),
        daemon=True
    )

    processing_thread.start()

    try:
        app.run(
            host="127.0.0.1",
            port=5000,
            threaded=True,
            use_reloader=False
        )
    finally:
        pipeline.stop()

