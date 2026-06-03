from collections import defaultdict

import numpy as np
from ultralytics import YOLO
import cv2
import winsound

from utilities import calculate_angle, distance, point_inside_bbox

# Configuration
PHONE_CLASS = 67 # COCO class index for "cell phone"

PERSON_CONFIDENCE_THRESHOLD = 0.30
PHONE_CONFIDENCE_THRESHOLD = 0.40

model_pose = YOLO('yolo26n-pose.pt')  # load a pretrained model (recommended for training and inference)
model_detect = YOLO('yolo26n.pt')  # load a pretrained model (recommended for training and inference)

VIOLATION_SECONDS_THRESHOLD = 5  # Number of seconds a person must be holding a phone to be considered a violation
FPS=30  # Frames per second of the video feed

VIOLATION_FRAMES = VIOLATION_SECONDS_THRESHOLD * FPS  # Number of frames corresponding to the violation threshold

# Tracking State
person_states = defaultdict(
    lambda: {
        "violation_frames": 0,
        "alerted": False
    }
)

# MAIN LOOP

cap = cv2.VideoCapture(0)  # open the default camera

while True:
    ret, frame = cap.read()  # read a frame from the camera
    if not ret:
        break  # exit the loop if the frame was not read successfully

    # Person + Phone detection
    obj_results = model_detect.track(frame, tracker="bytetrack.yaml", persist=True,conf=PERSON_CONFIDENCE_THRESHOLD,verbose=False)  # perform object detection on the frame

    #Pose detection
    pose_results = model_pose(frame, conf=0.4,verbose=False)  # perform pose estimation on the frame

    phones = []

    #Collect phone detections
    for result in obj_results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            cls = int(box.cls[0])

            if cls != PHONE_CLASS:
                continue
            conf = float(box.conf[0])
            if conf < PHONE_CONFIDENCE_THRESHOLD:
                continue

            x1,y1,x2,y2 = map(int, box.xyxy[0])

            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(frame, f"Phone {conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

            phones.append({
                "bbox": (x1,y1,x2,y2),
                "confidence": conf
            })
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

    #Process persons
    if len(obj_results) > 0:
        result = obj_results[0]
        if(
            result.boxes is not None and
            result.boxes.id is not None
        ):
            person_boxes = result.boxes
            for idx,box in enumerate(person_boxes):
                cls = int(box.cls[0])
                if cls != 0:  # COCO class index for "person"
                    continue
                track_id = int(person_boxes.id[idx])
                x1,y1,x2,y2 = map(int, box.xyxy[0])

                cv2.rectangle(frame, (x1,y1), (x2,y2), (255,0,0), 2)
                cv2.putText(frame, f"ID:{track_id}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2)

                #Find matching pose
                if len(pose_results) == 0:
                    continue
                pose = pose_results[0]
                best_pose = None
                best_overlap = 0

                for kp_idx in range(len(pose.keypoints.xy)):
                    keypoints = pose.keypoints.xy[kp_idx].cpu().numpy()

                    nose = keypoints[0]

                    if not point_inside_bbox(nose, (x1,y1,x2,y2)):
                        continue

                    best_pose = keypoints
                    break

                if best_pose is None:
                    continue


                # COCO KEYPOINT INDEXES

                nose = best_pose[0]

                left_shoulder = best_pose[5]
                right_shoulder = best_pose[6]

                left_elbow = best_pose[7]
                right_elbow = best_pose[8]

                left_wrist = best_pose[9]
                right_wrist = best_pose[10]

                left_hip = best_pose[11]
                right_hip = best_pose[12]

                left_eye = best_pose[1]
                right_eye = best_pose[2]

                left_ear = best_pose[3]
                right_ear = best_pose[4]

                # BODY HEIGHT ESTIMATION
                shoulder_center = (
                (left_shoulder + right_shoulder)
                / 2
                )

                hip_center = (
                    (left_hip + right_hip)
                    / 2
                )

                body_size = max(
                    distance(
                        shoulder_center,
                        hip_center
                    ),
                    1
                )

                # print(f"Track ID: {track_id}, Body Size: {body_size:.2f}")

                # LEFT ARM
                left_angle = calculate_angle(
                    left_shoulder,
                    left_elbow,
                    left_wrist
                )

                left_ratio = (
                    distance(
                        left_wrist,
                        nose
                    )
                    / body_size
                )

                # RIGHT ARM
                right_angle = calculate_angle(
                    right_shoulder,
                    right_elbow,
                    right_wrist
                )
                right_ratio = (
                    distance(
                        right_wrist,
                        nose
                    )
                    / body_size
                )

                # print(f"Track ID: {track_id}, Left Angle: {left_angle:.2f}, Left Ratio: {left_ratio:.2f}, Right Angle: {right_angle:.2f}, Right Ratio: {right_ratio:.2f}")

                pose_phone = (
                    (
                        left_angle < 90 and
                        left_ratio < 0.8
                    )
                    or
                    (
                        right_angle < 90 and
                        right_ratio < 0.8
                    )
                )

                # PHONE INSIDE PERSON
                phone_detected = False
                phone_conf = 0


                face_x, face_y = nose

                # Find face width
                face_width = distance(left_ear, right_ear)

                for phone in phones:

                    px1, py1, px2, py2 = phone["bbox"]

                    cx = (px1 + px2) / 2
                    cy = (py1 + py2) / 2


                    #distance between phone center and face center
                    dist = np.sqrt((cx - face_x) ** 2 + (cy - face_y) ** 2)

                    normalized_distance = dist / face_width
                    print(normalized_distance)

                    if (
                        # x1 <= cx <= x2 and
                        # y1 <= cy <= y2
                        normalized_distance > 0.50
                    ):
                        phone_detected = True
                        phone_conf = phone["confidence"]
                        break
                # FUSION LOGIC
                violation = (
                    # pose_phone and
                    phone_detected
                )

                state = person_states[track_id]

                if violation:

                    state["violation_frames"] += 1

                else:

                    state["violation_frames"] = max(
                        0,
                        state["violation_frames"] - 5
                    )
                # ALERT
                if (
                    state["violation_frames"]
                    > VIOLATION_FRAMES
                ):
                    state["alerted"] = True

                    #Play siren wav file
                    winsound.PlaySound("siren.wav")

                    cv2.putText(
                        frame,
                        f"PHONE VIOLATION ID:{track_id}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2
                    )

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 0, 255),
                        3
                    )
    cv2.imshow('Phone Usage Detection', frame)  # display the frame
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break  # exit the loop if 'q' is pressed

cap.release()  # release the camera
cv2.destroyAllWindows()  # close all OpenCV windows