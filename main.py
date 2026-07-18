import os
import sys
import tempfile
import time
import ctypes
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

sys.dont_write_bytecode = True

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "posememe-mplconfig"),
)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"

CONFIG = {
    "window_title": "PoseMeme",
    "camera_index": 0,
    "camera_width": 640,
    "camera_height": 480,
    "camera_fps": 30,
    "inference_width": 320,
    "inference_height": 240,
    "result_ttl_ms": 120,
    "ema_alpha": 0.42,
    "gesture_window_ms": 180,
    "gesture_activation_delay_ms": 70,
    "nose_hand_activate_distance_ratio": 0.68,
    "nose_hand_keep_distance_ratio": 0.80,
    "motion_hand_activate_distance_ratio": 1.80,
    "motion_hand_keep_distance_ratio": 2.00,
    "motion_hand_activate_path_ratio": 0.11,
    "motion_hand_keep_path_ratio": 0.06,
    "motion_hand_activate_speed_ratio": 0.72,
    "motion_hand_keep_speed_ratio": 0.38,
    "motion_hand_activate_step_ratio": 0.006,
    "motion_hand_keep_step_ratio": 0.002,
    "right_hand_preference_bonus_ratio": 0.15,
    "meme_two_activation_delay_ms": 70,
    "meme_two_history_window_ms": 220,
    "meme_two_shoulder_x_ratio": 0.90,
    "meme_two_shoulder_y_ratio": 1.58,
    "meme_two_shoulder_activate_distance_ratio": 0.72,
    "meme_two_shoulder_keep_distance_ratio": 0.88,
    "meme_two_motion_activate_path_ratio": 0.028,
    "meme_two_motion_keep_path_ratio": 0.012,
    "meme_switch_lock_ms": 500,
    "face_detection_confidence": 0.35,
    "face_suppression_threshold": 0.25,
    "hand_detection_confidence": 0.35,
    "hand_presence_confidence": 0.35,
    "hand_tracking_confidence": 0.35,
    "meme_height_ratio": 0.42,
    "overlay_margin": 24,
    "fullscreen": True,
    "fullscreen_fill_mode": "cover",
    "status_padding": 6,
    "status_font_scale": 0.46,
    "status_thickness": 1,
    "debug_font_scale": 0.34,
    "debug_line_height": 13,
    "chroma_lower_hsv": (35, 60, 35),
    "chroma_upper_hsv": (90, 255, 255),
    "chroma_blur_kernel": 5,
    "chroma_alpha_blur": 1.2,
    "chroma_mask_erode": 1,
    "chroma_mask_dilate": 2,
    "min_subject_pixels": 400,
    "show_object_labels": True,
    "object_result_ttl_ms": 180,
    "object_detection_confidence": 0.35,
    "object_max_results": 6,
    "object_labels": {
        "cell phone": "phone",
        "mobile phone": "phone",
        "phone": "phone",
        "mouse": "mouse",
        "keyboard": "keyboard",
        "headphones": "headphones",
        "headset": "headphones",
    },
    "invisibility_enabled": True,
    "two_finger_activation_delay_ms": 180,
    "two_finger_keep_delay_ms": 100,
    "two_finger_raise_margin": 0.025,
    "two_finger_fold_margin": 0.012,
    "two_finger_fold_compactness_ratio": 1.65,
    "background_auto_capture": True,
    "background_update_alpha": 0.08,
    "background_diff_threshold": 24,
    "invisibility_mask_blur": 31,
    "invisibility_user_padding": 70,
    "invisibility_mode": "solid_body",
    "invisibility_body_width_ratio": 3.2,
    "invisibility_body_top_ratio": 0.25,
    "invisibility_body_bottom_ratio": 6.0,
    "face_nose_keypoint_index": 2,
    "face_detector_model_path": BASE_DIR / "face_detector.tflite",
    "hand_model_path": BASE_DIR / "hand_landmarker.task",
    "object_detector_model_path": BASE_DIR / "efficientdet_lite0.tflite",
    "meme_one_path": BASE_DIR / "1.mp4",
    "meme_two_path": BASE_DIR / "2.mp4",
}


def load_user_config():
    if not CONFIG_PATH.exists():
        return

    with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
        user_config = json.load(config_file)

    allowed_keys = set(CONFIG)
    for key, value in user_config.items():
        if key not in allowed_keys:
            continue

        if key.endswith("_path"):
            CONFIG[key] = BASE_DIR / value
        elif key in {"chroma_lower_hsv", "chroma_upper_hsv"}:
            CONFIG[key] = tuple(value)
        else:
            CONFIG[key] = value


load_user_config()

STATUS_LOOKING = "Looking for gesture"
STATUS_DETECTED = "Gesture detected"
STATUS_PLAYING = "Playing meme"
STATUS_COOLDOWN = "Switch cooldown"
STATUS_INVISIBLE = "Invisible"
STATUS_NEED_BACKGROUND = "Press B without user"

HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
]


@dataclass
class FaceSnapshot:
    timestamp_ms: int
    bbox: tuple[float, float, float, float]
    nose: tuple[float, float]


@dataclass
class HandSnapshot:
    timestamp_ms: int
    label: str
    landmarks: list[tuple[float, float]]


@dataclass
class ObjectSnapshot:
    timestamp_ms: int
    label: str
    score: float
    bbox: tuple[float, float, float, float]


class AsyncTrackingStore:
    def __init__(self):
        self.lock = Lock()
        self.face_snapshot = None
        self.hand_snapshots = {}
        self.object_snapshots = []

    def update_face(self, result, output_image, timestamp_ms):
        if not result.detections:
            return

        detection = result.detections[0]
        if not detection.keypoints or len(detection.keypoints) <= CONFIG["face_nose_keypoint_index"]:
            return

        image_width = max(output_image.width, 1)
        image_height = max(output_image.height, 1)
        bbox = detection.bounding_box
        bbox_normalized = (
            bbox.origin_x / image_width,
            bbox.origin_y / image_height,
            bbox.width / image_width,
            bbox.height / image_height,
        )
        nose_keypoint = detection.keypoints[CONFIG["face_nose_keypoint_index"]]
        nose_normalized = (nose_keypoint.x, nose_keypoint.y)

        with self.lock:
            if (
                self.face_snapshot is None
                or timestamp_ms - self.face_snapshot.timestamp_ms > CONFIG["result_ttl_ms"]
            ):
                smoothed_bbox = bbox_normalized
                smoothed_nose = nose_normalized
            else:
                smoothed_bbox = ema_tuple(
                    self.face_snapshot.bbox, bbox_normalized, CONFIG["ema_alpha"]
                )
                smoothed_nose = ema_tuple(
                    self.face_snapshot.nose, nose_normalized, CONFIG["ema_alpha"]
                )

            self.face_snapshot = FaceSnapshot(
                timestamp_ms=timestamp_ms,
                bbox=smoothed_bbox,
                nose=smoothed_nose,
            )

    def update_hand(self, result, _output_image, timestamp_ms):
        if not result.hand_landmarks:
            return

        with self.lock:
            updated_snapshots = dict(self.hand_snapshots)

            for index, landmarks_result in enumerate(result.hand_landmarks):
                handedness = result.handedness[index] if index < len(result.handedness) else None
                label = (
                    handedness[0].category_name
                    if handedness and len(handedness) > 0
                    else f"hand_{index}"
                )
                landmarks = [(landmark.x, landmark.y) for landmark in landmarks_result]
                previous_snapshot = updated_snapshots.get(label)

                if (
                    previous_snapshot is None
                    or timestamp_ms - previous_snapshot.timestamp_ms > CONFIG["result_ttl_ms"]
                    or len(previous_snapshot.landmarks) != len(landmarks)
                ):
                    smoothed_landmarks = landmarks
                else:
                    smoothed_landmarks = [
                        ema_tuple(previous, current, CONFIG["ema_alpha"])
                        for previous, current in zip(previous_snapshot.landmarks, landmarks)
                    ]

                updated_snapshots[label] = HandSnapshot(
                    timestamp_ms=timestamp_ms,
                    label=label,
                    landmarks=smoothed_landmarks,
                )

            self.hand_snapshots = updated_snapshots

    def update_objects(self, result, output_image, timestamp_ms):
        image_width = max(output_image.width, 1)
        image_height = max(output_image.height, 1)
        allowed_labels = CONFIG["object_labels"]
        snapshots = []

        for detection in result.detections:
            if not detection.categories:
                continue

            category = detection.categories[0]
            category_name = category.category_name or ""
            display_label = allowed_labels.get(category_name.lower())
            if display_label is None:
                continue

            bbox = detection.bounding_box
            normalized_bbox = (
                bbox.origin_x / image_width,
                bbox.origin_y / image_height,
                bbox.width / image_width,
                bbox.height / image_height,
            )
            snapshots.append(
                ObjectSnapshot(
                    timestamp_ms=timestamp_ms,
                    label=display_label,
                    score=float(category.score),
                    bbox=normalized_bbox,
                )
            )

        with self.lock:
            self.object_snapshots = snapshots

    def get_recent_results(self, now_ms):
        with self.lock:
            face = self.face_snapshot
            hands = dict(self.hand_snapshots)
            objects = list(self.object_snapshots)

        face_age_ms = None
        hand_ages_ms = {}
        object_age_ms = None

        if face is not None:
            face_age_ms = max(0, now_ms - face.timestamp_ms)
            if face_age_ms > CONFIG["result_ttl_ms"]:
                face = None

        recent_hands = {}

        for label, hand_snapshot in hands.items():
            hand_age_ms = max(0, now_ms - hand_snapshot.timestamp_ms)
            hand_ages_ms[label] = hand_age_ms

            if hand_age_ms <= CONFIG["result_ttl_ms"]:
                recent_hands[label] = hand_snapshot

        recent_objects = []
        if objects:
            object_age_ms = max(0, now_ms - max(item.timestamp_ms for item in objects))
            recent_objects = [
                item
                for item in objects
                if now_ms - item.timestamp_ms <= CONFIG["object_result_ttl_ms"]
            ]

        return face, recent_hands, recent_objects, face_age_ms, hand_ages_ms, object_age_ms


class SmartNoseMotionGesture:
    def __init__(self):
        self.motion_history = deque()
        self.activation_started_ms = None
        self.active = False
        self.pose_ready = False
        self.nose_hand_label = None
        self.motion_hand_label = None
        self.nose_hand_distance_ratio = None
        self.motion_hand_distance_ratio = None
        self.motion_path_ratio = 0.0
        self.motion_speed_ratio = 0.0
        self.motion_step_ratio = 0.0

    def reset(self):
        self.activation_started_ms = None
        self.active = False
        self.pose_ready = False
        self.motion_history.clear()
        self.motion_path_ratio = 0.0
        self.motion_speed_ratio = 0.0
        self.motion_step_ratio = 0.0

    def select_hands(self, face_snapshot, hand_snapshots):
        if face_snapshot is None or len(hand_snapshots) < 2:
            return None, None

        nose = face_snapshot.nose
        face_width = max(face_snapshot.bbox[2], 1e-5)
        candidates = []

        for label, hand_snapshot in hand_snapshots.items():
            fingertip = hand_snapshot.landmarks[8]
            distance_ratio = landmark_distance(nose, fingertip) / face_width
            priority_score = distance_ratio

            if label == "Right":
                priority_score -= CONFIG["right_hand_preference_bonus_ratio"]

            candidates.append((priority_score, distance_ratio, label, hand_snapshot))

        candidates.sort(key=lambda item: item[0])
        _, nose_distance_ratio, nose_label, nose_hand = candidates[0]
        motion_candidates = [
            (distance_ratio, label, hand_snapshot)
            for _, distance_ratio, label, hand_snapshot in candidates[1:]
        ]

        if not motion_candidates:
            return None, None

        _, motion_label, motion_hand = motion_candidates[0]
        return (
            (nose_label, nose_hand, nose_distance_ratio),
            (motion_label, motion_hand),
        )

    def update(self, now_ms, face_snapshot, hand_snapshots):
        if face_snapshot is None:
            self.nose_hand_label = None
            self.motion_hand_label = None
            self.nose_hand_distance_ratio = None
            self.motion_hand_distance_ratio = None
            self.reset()
            return False, STATUS_LOOKING

        selected_nose_hand, selected_motion_hand = self.select_hands(
            face_snapshot, hand_snapshots
        )

        if selected_nose_hand is None or selected_motion_hand is None:
            self.nose_hand_label = None
            self.motion_hand_label = None
            self.nose_hand_distance_ratio = None
            self.motion_hand_distance_ratio = None
            self.reset()
            return False, STATUS_LOOKING

        face_width = max(face_snapshot.bbox[2], 1e-5)
        nose = face_snapshot.nose
        nose_label, nose_hand, nose_distance_ratio = selected_nose_hand
        motion_label, motion_hand = selected_motion_hand
        motion_fingertip = motion_hand.landmarks[8]

        self.nose_hand_label = nose_label
        self.motion_hand_label = motion_label
        self.nose_hand_distance_ratio = nose_distance_ratio
        self.motion_hand_distance_ratio = landmark_distance(nose, motion_fingertip) / face_width

        self.motion_history.append((now_ms, motion_fingertip[0], motion_fingertip[1]))
        while (
            self.motion_history
            and now_ms - self.motion_history[0][0] > CONFIG["gesture_window_ms"]
        ):
            self.motion_history.popleft()

        self.motion_path_ratio = 0.0
        self.motion_speed_ratio = 0.0
        self.motion_step_ratio = 0.0

        if len(self.motion_history) >= 2:
            first_time, first_x, first_y = self.motion_history[0]
            last_time, last_x, last_y = self.motion_history[-1]
            elapsed_ms = max(last_time - first_time, 1)
            path_length = 0.0

            for index in range(1, len(self.motion_history)):
                _, prev_x, prev_y = self.motion_history[index - 1]
                _, curr_x, curr_y = self.motion_history[index]
                path_length += np.hypot(curr_x - prev_x, curr_y - prev_y)

            self.motion_path_ratio = path_length / face_width
            self.motion_speed_ratio = self.motion_path_ratio / (elapsed_ms / 1000.0)
            previous_x = self.motion_history[-2][1]
            previous_y = self.motion_history[-2][2]
            self.motion_step_ratio = (
                np.hypot(last_x - previous_x, last_y - previous_y) / face_width
            )

        if self.active:
            nose_distance_threshold = CONFIG["nose_hand_keep_distance_ratio"]
            motion_distance_threshold = CONFIG["motion_hand_keep_distance_ratio"]
            path_threshold = CONFIG["motion_hand_keep_path_ratio"]
            speed_threshold = CONFIG["motion_hand_keep_speed_ratio"]
            step_threshold = CONFIG["motion_hand_keep_step_ratio"]
        else:
            nose_distance_threshold = CONFIG["nose_hand_activate_distance_ratio"]
            motion_distance_threshold = CONFIG["motion_hand_activate_distance_ratio"]
            path_threshold = CONFIG["motion_hand_activate_path_ratio"]
            speed_threshold = CONFIG["motion_hand_activate_speed_ratio"]
            step_threshold = CONFIG["motion_hand_activate_step_ratio"]

        nose_hand_ready = self.nose_hand_distance_ratio <= nose_distance_threshold
        motion_hand_ready = self.motion_hand_distance_ratio <= motion_distance_threshold
        self.pose_ready = nose_hand_ready and motion_hand_ready
        motion_detected = (
            self.motion_path_ratio >= path_threshold
            and self.motion_speed_ratio >= speed_threshold
            and self.motion_step_ratio >= step_threshold
        )
        raw_active = self.pose_ready and motion_detected

        if raw_active:
            if self.active:
                return True, STATUS_PLAYING

            if self.activation_started_ms is None:
                self.activation_started_ms = now_ms

            if now_ms - self.activation_started_ms >= CONFIG["gesture_activation_delay_ms"]:
                self.active = True
                return True, STATUS_PLAYING

            return False, STATUS_DETECTED

        self.active = False
        self.activation_started_ms = None

        if not self.pose_ready:
            self.motion_history.clear()
            self.motion_history.append((now_ms, motion_fingertip[0], motion_fingertip[1]))

        return False, STATUS_DETECTED if self.pose_ready else STATUS_LOOKING


class ShoulderDanceGesture:
    def __init__(self):
        self.left_history = deque()
        self.right_history = deque()
        self.activation_started_ms = None
        self.active = False
        self.pose_ready = False
        self.left_shoulder_distance_ratio = None
        self.right_shoulder_distance_ratio = None
        self.motion_path_ratio = 0.0

    def reset(self):
        self.left_history.clear()
        self.right_history.clear()
        self.activation_started_ms = None
        self.active = False
        self.pose_ready = False

    def seed_histories(self, now_ms, left_center, right_center):
        self.left_history.clear()
        self.right_history.clear()
        self.left_history.append((now_ms, left_center[0], left_center[1]))
        self.right_history.append((now_ms, right_center[0], right_center[1]))

    def update(self, now_ms, face_snapshot, hand_snapshots):
        if face_snapshot is None or len(hand_snapshots) < 2:
            self.left_shoulder_distance_ratio = None
            self.right_shoulder_distance_ratio = None
            self.motion_path_ratio = 0.0
            self.reset()
            return False

        hand_values = sorted(
            hand_snapshots.values(),
            key=lambda hand_snapshot: hand_center(hand_snapshot.landmarks)[0],
        )[:2]
        left_hand = hand_values[0]
        right_hand = hand_values[-1]
        left_center = hand_center(left_hand.landmarks)
        right_center = hand_center(right_hand.landmarks)
        face_width = max(face_snapshot.bbox[2], 1e-5)
        left_shoulder_target, right_shoulder_target = shoulder_targets_from_face(face_snapshot)

        self.left_history.append((now_ms, left_center[0], left_center[1]))
        self.right_history.append((now_ms, right_center[0], right_center[1]))

        while (
            self.left_history
            and now_ms - self.left_history[0][0] > CONFIG["meme_two_history_window_ms"]
        ):
            self.left_history.popleft()
        while (
            self.right_history
            and now_ms - self.right_history[0][0] > CONFIG["meme_two_history_window_ms"]
        ):
            self.right_history.popleft()

        left_path_ratio = history_path_ratio(self.left_history, face_width)
        right_path_ratio = history_path_ratio(self.right_history, face_width)
        self.motion_path_ratio = max(left_path_ratio, right_path_ratio)
        self.left_shoulder_distance_ratio = (
            landmark_distance(left_center, left_shoulder_target) / face_width
        )
        self.right_shoulder_distance_ratio = (
            landmark_distance(right_center, right_shoulder_target) / face_width
        )

        if self.active:
            shoulder_threshold = CONFIG["meme_two_shoulder_keep_distance_ratio"]
            movement_threshold = CONFIG["meme_two_motion_keep_path_ratio"]
        else:
            shoulder_threshold = CONFIG["meme_two_shoulder_activate_distance_ratio"]
            movement_threshold = CONFIG["meme_two_motion_activate_path_ratio"]

        left_ready = self.left_shoulder_distance_ratio <= shoulder_threshold
        right_ready = self.right_shoulder_distance_ratio <= shoulder_threshold
        self.pose_ready = left_ready and right_ready
        movement_ready = self.motion_path_ratio >= movement_threshold
        raw_active = self.pose_ready and movement_ready

        if raw_active:
            if self.active:
                return True

            if self.activation_started_ms is None:
                self.activation_started_ms = now_ms

            if now_ms - self.activation_started_ms >= CONFIG["meme_two_activation_delay_ms"]:
                self.active = True
                return True

            return False

        self.active = False
        self.activation_started_ms = None
        if not self.pose_ready:
            self.seed_histories(now_ms, left_center, right_center)
        return False


class TwoFingerInvisibilityGesture:
    def __init__(self):
        self.activation_started_ms = None
        self.inactive_started_ms = None
        self.active = False
        self.two_finger_detected = False

    def reset(self):
        self.activation_started_ms = None
        self.inactive_started_ms = None
        self.active = False
        self.two_finger_detected = False

    def update(self, now_ms, hand_snapshots):
        self.two_finger_detected = any(
            is_two_finger_sign(hand_snapshot.landmarks)
            for hand_snapshot in hand_snapshots.values()
        )

        if self.two_finger_detected:
            self.inactive_started_ms = None
            if self.active:
                return True

            if self.activation_started_ms is None:
                self.activation_started_ms = now_ms

            if now_ms - self.activation_started_ms >= CONFIG["two_finger_activation_delay_ms"]:
                self.active = True
                return True

            return False

        self.activation_started_ms = None
        if not self.active:
            return False

        if self.inactive_started_ms is None:
            self.inactive_started_ms = now_ms

        if now_ms - self.inactive_started_ms >= CONFIG["two_finger_keep_delay_ms"]:
            self.active = False
            self.inactive_started_ms = None
            return False

        return True


class BackgroundStore:
    def __init__(self):
        self.background = None
        self.ready = False

    def capture(self, frame):
        self.background = frame.astype(np.float32)
        self.ready = True

    def frame(self):
        if self.background is None:
            return None
        return self.background.astype(np.uint8)

    def auto_update(self, frame, face_snapshot, hand_snapshots):
        if not CONFIG["background_auto_capture"]:
            return

        if face_snapshot is not None or hand_snapshots:
            return

        if self.background is None:
            self.capture(frame)
            return

        alpha = float(CONFIG["background_update_alpha"])
        cv2.accumulateWeighted(frame, self.background, alpha)
        self.ready = True


class MemePlayer:
    def __init__(self, video_path):
        self.video_path = Path(video_path)
        self.capture = cv2.VideoCapture(str(self.video_path))
        self.playing = False

    def is_ready(self):
        return self.capture.isOpened()

    def start(self):
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.playing = True

    def stop(self):
        self.playing = False
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def next_subject_frame(self):
        if not self.playing:
            return None

        ok, frame = self.capture.read()
        if not ok:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.capture.read()
            if not ok:
                self.stop()
                return None

        return chroma_key_subject(frame)

    def release(self):
        self.capture.release()

def require_runtime_files():
    required_paths = [
        CONFIG["face_detector_model_path"],
        CONFIG["hand_model_path"],
        CONFIG["object_detector_model_path"],
        CONFIG["meme_one_path"],
        CONFIG["meme_two_path"],
    ]
    missing = [path.name for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required file(s): {', '.join(missing)}."
        )


def create_trackers():
    store = AsyncTrackingStore()

    def on_face_result(result, output_image, timestamp_ms):
        store.update_face(result, output_image, timestamp_ms)

    def on_hand_result(result, output_image, timestamp_ms):
        store.update_hand(result, output_image, timestamp_ms)

    def on_object_result(result, output_image, timestamp_ms):
        store.update_objects(result, output_image, timestamp_ms)

    face_options = vision.FaceDetectorOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(CONFIG["face_detector_model_path"])
        ),
        running_mode=vision.RunningMode.LIVE_STREAM,
        min_detection_confidence=CONFIG["face_detection_confidence"],
        min_suppression_threshold=CONFIG["face_suppression_threshold"],
        result_callback=on_face_result,
    )
    hand_options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(CONFIG["hand_model_path"])
        ),
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_hands=2,
        min_hand_detection_confidence=CONFIG["hand_detection_confidence"],
        min_hand_presence_confidence=CONFIG["hand_presence_confidence"],
        min_tracking_confidence=CONFIG["hand_tracking_confidence"],
        result_callback=on_hand_result,
    )
    object_options = vision.ObjectDetectorOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(CONFIG["object_detector_model_path"])
        ),
        running_mode=vision.RunningMode.LIVE_STREAM,
        max_results=CONFIG["object_max_results"],
        score_threshold=CONFIG["object_detection_confidence"],
        result_callback=on_object_result,
    )

    return (
        vision.FaceDetector.create_from_options(face_options),
        vision.HandLandmarker.create_from_options(hand_options),
        vision.ObjectDetector.create_from_options(object_options),
        store,
    )


def configure_camera(capture):
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG["camera_width"])
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG["camera_height"])
    capture.set(cv2.CAP_PROP_FPS, CONFIG["camera_fps"])
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def open_camera():
    capture = cv2.VideoCapture(CONFIG["camera_index"], cv2.CAP_DSHOW)
    if capture.isOpened():
        configure_camera(capture)
        return capture

    capture.release()
    capture = cv2.VideoCapture(CONFIG["camera_index"])
    configure_camera(capture)
    return capture


def chroma_key_subject(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green_mask = cv2.inRange(
        hsv,
        np.array(CONFIG["chroma_lower_hsv"], dtype=np.uint8),
        np.array(CONFIG["chroma_upper_hsv"], dtype=np.uint8),
    )
    blur_kernel = max(1, int(CONFIG["chroma_blur_kernel"]))
    if blur_kernel % 2 == 0:
        blur_kernel += 1

    green_mask = cv2.medianBlur(green_mask, blur_kernel)
    subject_mask = cv2.bitwise_not(green_mask)

    erode_count = max(0, int(CONFIG["chroma_mask_erode"]))
    dilate_count = max(0, int(CONFIG["chroma_mask_dilate"]))
    if erode_count or dilate_count:
        kernel = np.ones((3, 3), np.uint8)
        if erode_count:
            subject_mask = cv2.erode(subject_mask, kernel, iterations=erode_count)
        if dilate_count:
            subject_mask = cv2.dilate(subject_mask, kernel, iterations=dilate_count)

    if cv2.countNonZero(subject_mask) < CONFIG["min_subject_pixels"]:
        return None

    points = cv2.findNonZero(subject_mask)
    x, y, w, h = cv2.boundingRect(points)
    sprite = frame[y : y + h, x : x + w]
    alpha = subject_mask[y : y + h, x : x + w].astype(np.float32) / 255.0
    alpha_blur = max(0.0, float(CONFIG["chroma_alpha_blur"]))
    if alpha_blur > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), alpha_blur)
    alpha = np.clip(alpha, 0.0, 1.0)
    return sprite, alpha


def resize_subject(subject, alpha, frame_shape, user_bounds):
    frame_height, frame_width = frame_shape[:2]
    source_height, source_width = subject.shape[:2]
    base_height = int(frame_height * CONFIG["meme_height_ratio"])

    if user_bounds is None:
        max_side_width = int(frame_width * 0.35)
    else:
        left_space = max(0, user_bounds[0] - CONFIG["overlay_margin"])
        right_space = max(0, frame_width - user_bounds[2] - CONFIG["overlay_margin"])
        max_side_width = max(left_space, right_space, int(frame_width * 0.2))

    scale = min(base_height / source_height, max_side_width / source_width)
    scale = max(scale, 0.1)

    resized_width = max(1, int(source_width * scale))
    resized_height = max(1, int(source_height * scale))

    subject_resized = cv2.resize(
        subject, (resized_width, resized_height), interpolation=cv2.INTER_AREA
    )
    alpha_resized = cv2.resize(
        alpha, (resized_width, resized_height), interpolation=cv2.INTER_AREA
    )
    return subject_resized, alpha_resized


def choose_overlay_position(frame_shape, sprite_shape, user_bounds):
    frame_height, frame_width = frame_shape[:2]
    sprite_height, sprite_width = sprite_shape[:2]
    margin = CONFIG["overlay_margin"]

    if user_bounds is None:
        return (
            frame_width - sprite_width - margin,
            frame_height - sprite_height - margin,
        )

    left_space = max(0, user_bounds[0] - margin)
    right_space = max(0, frame_width - user_bounds[2] - margin)

    if right_space >= left_space:
        x = min(frame_width - sprite_width - margin, user_bounds[2] + margin)
    else:
        x = max(margin, user_bounds[0] - sprite_width - margin)

    y = min(
        frame_height - sprite_height - margin,
        max(margin, user_bounds[3] - sprite_height),
    )
    return x, y


def overlay_subject(frame, subject, alpha, top_left):
    x, y = top_left
    sprite_height, sprite_width = subject.shape[:2]
    frame_height, frame_width = frame.shape[:2]

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(frame_width, x + sprite_width)
    y2 = min(frame_height, y + sprite_height)

    if x1 >= x2 or y1 >= y2:
        return

    source_x1 = x1 - x
    source_y1 = y1 - y
    source_x2 = source_x1 + (x2 - x1)
    source_y2 = source_y1 + (y2 - y1)

    roi = frame[y1:y2, x1:x2].astype(np.float32)
    subject_crop = subject[source_y1:source_y2, source_x1:source_x2].astype(
        np.float32
    )
    alpha_crop = alpha[source_y1:source_y2, source_x1:source_x2][..., None]

    frame[y1:y2, x1:x2] = (
        subject_crop * alpha_crop + roi * (1.0 - alpha_crop)
    ).astype(np.uint8)


def landmark_distance(point_a, point_b):
    return float(np.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1]))


def hand_center(landmarks):
    anchor_indexes = (0, 5, 9, 13, 17)
    x_value = sum(landmarks[index][0] for index in anchor_indexes) / len(anchor_indexes)
    y_value = sum(landmarks[index][1] for index in anchor_indexes) / len(anchor_indexes)
    return (x_value, y_value)


def is_two_finger_sign(landmarks):
    raise_margin = CONFIG["two_finger_raise_margin"]
    fold_margin = CONFIG["two_finger_fold_margin"]
    palm_center = hand_center(landmarks)
    palm_width = max(landmark_distance(landmarks[5], landmarks[17]), 1e-5)
    compactness_limit = CONFIG["two_finger_fold_compactness_ratio"]

    def finger_raised(tip_index, pip_index, mcp_index):
        tip = landmarks[tip_index]
        pip = landmarks[pip_index]
        mcp = landmarks[mcp_index]
        return tip[1] < pip[1] - raise_margin and tip[1] < mcp[1] - raise_margin

    def finger_folded(tip_index, pip_index, mcp_index):
        tip = landmarks[tip_index]
        pip = landmarks[pip_index]
        mcp = landmarks[mcp_index]
        tip_near_palm = landmark_distance(tip, palm_center) / palm_width <= compactness_limit
        folded_down = tip[1] > pip[1] + fold_margin or tip[1] > mcp[1] + fold_margin
        return folded_down and tip_near_palm

    index_up = finger_raised(8, 6, 5)
    middle_up = finger_raised(12, 10, 9)
    ring_folded = finger_folded(16, 14, 13)
    pinky_folded = finger_folded(20, 18, 17)
    return index_up and middle_up and ring_folded and pinky_folded


def expanded_user_rect(frame_shape, face_snapshot, hand_snapshots):
    frame_height, frame_width = frame_shape[:2]
    padding = CONFIG["invisibility_user_padding"]

    if face_snapshot is not None:
        face_x, face_y, face_width, face_height = face_snapshot.bbox
        face_center_x = (face_x + face_width * 0.5) * frame_width
        face_top = face_y * frame_height
        body_width = face_width * frame_width * CONFIG["invisibility_body_width_ratio"]
        body_top = face_top - face_height * frame_height * CONFIG["invisibility_body_top_ratio"]
        body_bottom = face_top + face_height * frame_height * CONFIG["invisibility_body_bottom_ratio"]

        x1 = int(face_center_x - body_width * 0.5)
        x2 = int(face_center_x + body_width * 0.5)
        y1 = int(body_top)
        y2 = int(body_bottom)

        user_bounds = compute_user_bounds(frame_shape, face_snapshot, hand_snapshots)
        if user_bounds is not None:
            x1 = min(x1, user_bounds[0] - padding)
            y1 = min(y1, user_bounds[1] - padding)
            x2 = max(x2, user_bounds[2] + padding)
            y2 = max(y2, user_bounds[3] + padding)

        return (
            max(0, x1),
            max(0, y1),
            min(frame_width, x2),
            min(frame_height, y2),
        )

    user_bounds = compute_user_bounds(frame_shape, face_snapshot, hand_snapshots)
    if user_bounds is None:
        return None

    x1, y1, x2, y2 = user_bounds
    return (
        max(0, x1 - padding),
        max(0, y1 - padding),
        min(frame_width, x2 + padding),
        min(frame_height, y2 + padding),
    )


def apply_invisibility(frame, background_frame, face_snapshot, hand_snapshots):
    if background_frame is None or background_frame.shape != frame.shape:
        return False

    user_rect = expanded_user_rect(frame.shape, face_snapshot, hand_snapshots)
    if user_rect is None:
        return False

    x1, y1, x2, y2 = user_rect
    if x1 >= x2 or y1 >= y2:
        return False

    frame_roi = frame[y1:y2, x1:x2]
    background_roi = background_frame[y1:y2, x1:x2]
    blur_kernel = max(1, int(CONFIG["invisibility_mask_blur"]))
    if blur_kernel % 2 == 0:
        blur_kernel += 1

    if CONFIG["invisibility_mode"] == "solid_body":
        roi_height, roi_width = y2 - y1, x2 - x1
        y_distance = np.minimum(
            np.arange(roi_height, dtype=np.float32),
            np.arange(roi_height - 1, -1, -1, dtype=np.float32),
        )[:, None]
        x_distance = np.minimum(
            np.arange(roi_width, dtype=np.float32),
            np.arange(roi_width - 1, -1, -1, dtype=np.float32),
        )[None, :]
        feather = max(1.0, float(blur_kernel))
        alpha = np.minimum(x_distance, y_distance)
        alpha = np.clip(alpha / feather, 0.0, 1.0)[..., None]
        blended = background_roi.astype(np.float32) * alpha + frame_roi.astype(np.float32) * (1.0 - alpha)
        frame[y1:y2, x1:x2] = blended.astype(np.uint8)
        return True

    diff = cv2.absdiff(frame_roi, background_roi)
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(
        gray_diff,
        CONFIG["background_diff_threshold"],
        255,
        cv2.THRESH_BINARY,
    )

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=2)
    mask = cv2.GaussianBlur(mask, (blur_kernel, blur_kernel), 0)
    alpha = (mask.astype(np.float32) / 255.0)[..., None]

    blended = background_roi.astype(np.float32) * alpha + frame_roi.astype(np.float32) * (1.0 - alpha)
    frame[y1:y2, x1:x2] = blended.astype(np.uint8)
    return True


def history_path_ratio(history, scale):
    if len(history) < 2:
        return 0.0

    path_length = 0.0
    for index in range(1, len(history)):
        _, prev_x, prev_y = history[index - 1]
        _, curr_x, curr_y = history[index]
        path_length += np.hypot(curr_x - prev_x, curr_y - prev_y)

    return path_length / max(scale, 1e-5)


def shoulder_targets_from_face(face_snapshot):
    face_x, face_y, face_width, face_height = face_snapshot.bbox
    face_center_x = face_x + face_width * 0.5
    shoulder_y = face_y + face_height * CONFIG["meme_two_shoulder_y_ratio"]
    left_target = (
        face_center_x - face_width * CONFIG["meme_two_shoulder_x_ratio"],
        shoulder_y,
    )
    right_target = (
        face_center_x + face_width * CONFIG["meme_two_shoulder_x_ratio"],
        shoulder_y,
    )
    return left_target, right_target


def ema_tuple(previous, current, alpha):
    if previous is None:
        return current
    return tuple(
        (1.0 - alpha) * previous_value + alpha * current_value
        for previous_value, current_value in zip(previous, current)
    )


def mp_image_from_bgr(frame):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return rgb_frame, mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)


def ensure_display_size(frame):
    target_size = (CONFIG["camera_width"], CONFIG["camera_height"])
    if frame.shape[1] == target_size[0] and frame.shape[0] == target_size[1]:
        return frame
    return cv2.resize(frame, target_size, interpolation=cv2.INTER_LINEAR)


def get_screen_size():
    try:
        user32 = ctypes.windll.user32
        user32.SetProcessDPIAware()
        return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    except Exception:
        return CONFIG["camera_width"], CONFIG["camera_height"]


def setup_window():
    cv2.namedWindow(CONFIG["window_title"], cv2.WINDOW_NORMAL)

    if CONFIG["fullscreen"]:
        cv2.setWindowProperty(
            CONFIG["window_title"],
            cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN,
        )
    else:
        cv2.resizeWindow(
            CONFIG["window_title"],
            CONFIG["camera_width"],
            CONFIG["camera_height"],
        )


def make_window_frame(frame, target_size):
    target_width, target_height = target_size
    frame_height, frame_width = frame.shape[:2]

    if not CONFIG["fullscreen"] or target_width <= 0 or target_height <= 0:
        return frame

    if CONFIG["fullscreen_fill_mode"] == "contain":
        scale = min(target_width / frame_width, target_height / frame_height)
        resized_width = max(1, int(frame_width * scale))
        resized_height = max(1, int(frame_height * scale))
        resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
        x = (target_width - resized_width) // 2
        y = (target_height - resized_height) // 2
        canvas[y : y + resized_height, x : x + resized_width] = resized
        return canvas

    scale = max(target_width / frame_width, target_height / frame_height)
    resized_width = max(1, int(frame_width * scale))
    resized_height = max(1, int(frame_height * scale))
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    x = max(0, (resized_width - target_width) // 2)
    y = max(0, (resized_height - target_height) // 2)
    return resized[y : y + target_height, x : x + target_width]


def create_inference_frame(frame):
    return cv2.resize(
        frame,
        (CONFIG["inference_width"], CONFIG["inference_height"]),
        interpolation=cv2.INTER_AREA,
    )


def clamp_point(point, frame_shape):
    frame_height, frame_width = frame_shape[:2]
    x = int(np.clip(point[0] * frame_width, 0, frame_width - 1))
    y = int(np.clip(point[1] * frame_height, 0, frame_height - 1))
    return x, y


def bbox_to_pixels(bbox, frame_shape):
    frame_height, frame_width = frame_shape[:2]
    x = int(np.clip(bbox[0] * frame_width, 0, frame_width - 1))
    y = int(np.clip(bbox[1] * frame_height, 0, frame_height - 1))
    w = int(np.clip(bbox[2] * frame_width, 1, frame_width))
    h = int(np.clip(bbox[3] * frame_height, 1, frame_height))
    if x + w > frame_width:
        w = frame_width - x
    if y + h > frame_height:
        h = frame_height - y
    return x, y, w, h


def compute_user_bounds(frame_shape, face_snapshot, hand_snapshots):
    points = []

    if face_snapshot is not None:
        x, y, w, h = bbox_to_pixels(face_snapshot.bbox, frame_shape)
        points.extend([(x, y), (x + w, y + h)])

    for hand_snapshot in hand_snapshots.values():
        points.extend(clamp_point(landmark, frame_shape) for landmark in hand_snapshot.landmarks)

    if not points:
        return None

    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    pad = 24
    frame_height, frame_width = frame_shape[:2]

    return (
        max(0, min(xs) - pad),
        max(0, min(ys) - pad),
        min(frame_width, max(xs) + pad),
        min(frame_height, max(ys) + pad),
    )


def draw_status(frame, status_text, current_meme=None, gesture_detected=False):
    padding = CONFIG["status_padding"]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = CONFIG["status_font_scale"]
    thickness = CONFIG["status_thickness"]
    text_size, baseline = cv2.getTextSize(status_text, font, scale, thickness)

    box_width = text_size[0] + padding * 2
    box_height = text_size[1] + padding * 2 + baseline

    if current_meme == "meme_one":
        accent_color = (255, 180, 70)
    elif current_meme == "meme_two":
        accent_color = (110, 255, 140)
    elif gesture_detected:
        accent_color = (120, 200, 255)
    else:
        accent_color = (90, 90, 90)

    cv2.rectangle(frame, (12, 12), (12 + box_width, 12 + box_height), (18, 18, 18), -1)
    cv2.rectangle(frame, (12, 12), (18, 12 + box_height), accent_color, -1)
    cv2.putText(
        frame,
        status_text,
        (18 + padding, 12 + box_height - padding - baseline),
        font,
        scale,
        (240, 240, 240),
        thickness,
        cv2.LINE_AA,
    )


def draw_debug_text(frame, lines):
    font = cv2.FONT_HERSHEY_SIMPLEX
    start_x = 14
    start_y = 58
    longest_line = max((len(line) for line in lines), default=0)
    box_width = max(170, int(longest_line * 7.2))
    box_height = len(lines) * CONFIG["debug_line_height"] + 12
    cv2.rectangle(
        frame,
        (start_x - 6, start_y - 14),
        (start_x + box_width, start_y - 14 + box_height),
        (18, 18, 18),
        -1,
    )
    for index, line in enumerate(lines):
        y = start_y + index * CONFIG["debug_line_height"]
        cv2.putText(
            frame,
            line,
            (start_x, y),
            font,
            CONFIG["debug_font_scale"],
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )


def draw_label(frame, text, top_left, color):
    x, y = top_left
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1
    text_size, baseline = cv2.getTextSize(text, font, scale, thickness)
    box_x1 = max(0, x)
    box_y1 = max(0, y - text_size[1] - baseline - 6)
    box_x2 = min(frame.shape[1] - 1, box_x1 + text_size[0] + 10)
    box_y2 = min(frame.shape[0] - 1, box_y1 + text_size[1] + baseline + 6)
    cv2.rectangle(frame, (box_x1, box_y1), (box_x2, box_y2), color, -1)
    cv2.putText(
        frame,
        text,
        (box_x1 + 5, box_y2 - baseline - 3),
        font,
        scale,
        (20, 20, 20),
        thickness,
        cv2.LINE_AA,
    )


def draw_object_visuals(frame, object_snapshots):
    if not CONFIG["show_object_labels"]:
        return

    for object_snapshot in object_snapshots:
        x, y, w, h = bbox_to_pixels(object_snapshot.bbox, frame.shape)
        color = (120, 220, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 1)
        label = f"{object_snapshot.label} {object_snapshot.score:.2f}"
        draw_label(frame, label, (x, y), color)


def draw_tracking_visuals(
    frame,
    face_snapshot,
    hand_snapshots,
    object_snapshots,
    meme_two_gesture=None,
):
    if face_snapshot is not None:
        x, y, w, h = bbox_to_pixels(face_snapshot.bbox, frame.shape)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (84, 214, 255), 1)
        draw_label(frame, "abud", (x, y), (84, 214, 255))
        nose_point = clamp_point(face_snapshot.nose, frame.shape)
        cv2.circle(frame, nose_point, 4, (84, 214, 255), -1)
        left_target, right_target = shoulder_targets_from_face(face_snapshot)
        target_color = (
            (110, 255, 140)
            if meme_two_gesture is not None and meme_two_gesture.pose_ready
            else (100, 100, 100)
        )
        cv2.circle(frame, clamp_point(left_target, frame.shape), 8, target_color, 1)
        cv2.circle(frame, clamp_point(right_target, frame.shape), 8, target_color, 1)

    fingertip_points = []

    for hand_snapshot in hand_snapshots.values():
        points = [clamp_point(landmark, frame.shape) for landmark in hand_snapshot.landmarks]

        for start_index, end_index in HAND_CONNECTIONS:
            cv2.line(frame, points[start_index], points[end_index], (110, 255, 140), 1)

        for index, point in enumerate(points):
            radius = 5 if index == 8 else 3
            color = (80, 180, 255) if index == 8 else (110, 255, 140)
            cv2.circle(frame, point, radius, color, -1)

        fingertip_points.append(points[8])

    if face_snapshot is not None:
        nose_point = clamp_point(face_snapshot.nose, frame.shape)
        for fingertip_point in fingertip_points:
            cv2.line(frame, nose_point, fingertip_point, (255, 225, 90), 1)

    draw_object_visuals(frame, object_snapshots)


def run(max_frames=None, show_window=True):
    require_runtime_files()

    camera = open_camera()
    if not camera.isOpened():
        raise RuntimeError("Could not open webcam.")

    meme_one = MemePlayer(CONFIG["meme_one_path"])
    if not meme_one.is_ready():
        camera.release()
        raise RuntimeError(f"Could not open {CONFIG['meme_one_path'].name}.")
    meme_two = MemePlayer(CONFIG["meme_two_path"])
    if not meme_two.is_ready():
        camera.release()
        meme_one.release()
        raise RuntimeError(f"Could not open {CONFIG['meme_two_path'].name}.")

    face_detector, hand_landmarker, object_detector, tracking_store = create_trackers()
    meme_one_gesture = SmartNoseMotionGesture()
    meme_two_gesture = ShoulderDanceGesture()
    two_finger_gesture = TwoFingerInvisibilityGesture()
    background_store = BackgroundStore()
    frame_times = deque(maxlen=60)
    pending_inference_frames = deque()
    processed_frames = 0
    last_timestamp_ms = 0
    last_fps = 0.0
    last_face_age_ms = None
    last_hand_age_ms = None
    measured_face_age_ms = None
    measured_hand_age_ms = None
    measured_object_age_ms = None
    current_meme = None
    last_meme_change_ms = 0
    window_size = (CONFIG["camera_width"], CONFIG["camera_height"])

    if show_window:
        setup_window()
        window_size = get_screen_size() if CONFIG["fullscreen"] else window_size

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Webcam frame read failed.")

            frame = ensure_display_size(frame)
            frame = cv2.flip(frame, 1)
            clean_frame = frame.copy()

            now_seconds = time.monotonic()
            now_ms = int(now_seconds * 1000)
            frame_times.append(now_seconds)
            timestamp_ms = max(last_timestamp_ms + 1, now_ms)
            last_timestamp_ms = timestamp_ms

            inference_frame = create_inference_frame(frame)
            inference_rgb, inference_image = mp_image_from_bgr(inference_frame)
            pending_inference_frames.append((timestamp_ms, inference_rgb, inference_image))

            while pending_inference_frames and timestamp_ms - pending_inference_frames[0][0] > 1000:
                pending_inference_frames.popleft()

            face_detector.detect_async(inference_image, timestamp_ms)
            hand_landmarker.detect_async(inference_image, timestamp_ms)
            object_detector.detect_async(inference_image, timestamp_ms)

            (
                face_snapshot,
                hand_snapshots,
                object_snapshots,
                face_age_ms,
                hand_age_map,
                object_age_ms,
            ) = tracking_store.get_recent_results(timestamp_ms)
            last_face_age_ms = face_age_ms
            last_hand_age_ms = min(hand_age_map.values()) if hand_age_map else None
            if face_snapshot is not None and face_age_ms is not None:
                measured_face_age_ms = face_age_ms
            if hand_snapshots and last_hand_age_ms is not None:
                measured_hand_age_ms = last_hand_age_ms
            if object_snapshots and object_age_ms is not None:
                measured_object_age_ms = object_age_ms

            background_store.auto_update(clean_frame, face_snapshot, hand_snapshots)

            meme_one_active, meme_one_status = meme_one_gesture.update(
                timestamp_ms, face_snapshot, hand_snapshots
            )
            meme_two_active = meme_two_gesture.update(
                timestamp_ms, face_snapshot, hand_snapshots
            )
            invisibility_active = (
                CONFIG["invisibility_enabled"]
                and two_finger_gesture.update(timestamp_ms, hand_snapshots)
            )

            if meme_two_active:
                target_meme = "meme_two"
                status_text = "Playing meme 2"
            elif meme_one_active and not meme_two_gesture.pose_ready:
                target_meme = "meme_one"
                status_text = "Playing meme 1"
            else:
                target_meme = None
                status_text = (
                    STATUS_DETECTED
                    if meme_two_gesture.pose_ready or meme_two_gesture.activation_started_ms is not None
                    else meme_one_status
                )

            switching_between_memes = (
                target_meme is not None
                and current_meme is not None
                and target_meme != current_meme
            )
            if (
                switching_between_memes
                and timestamp_ms - last_meme_change_ms < CONFIG["meme_switch_lock_ms"]
            ):
                target_meme = None
                status_text = STATUS_COOLDOWN

            if invisibility_active:
                status_text = (
                    STATUS_INVISIBLE if background_store.ready else STATUS_NEED_BACKGROUND
                )

            if current_meme != target_meme:
                if current_meme == "meme_one":
                    meme_one.stop()
                elif current_meme == "meme_two":
                    meme_two.stop()

                if target_meme == "meme_one":
                    meme_one.start()
                elif target_meme == "meme_two":
                    meme_two.start()

                current_meme = target_meme
                last_meme_change_ms = timestamp_ms

            background_frame = background_store.frame()
            user_hidden = False
            if invisibility_active:
                user_hidden = apply_invisibility(
                    frame,
                    background_frame,
                    face_snapshot,
                    hand_snapshots,
                )

            active_player = None
            if current_meme == "meme_one":
                active_player = meme_one
            elif current_meme == "meme_two":
                active_player = meme_two

            if active_player is not None:
                subject_frame = active_player.next_subject_frame()
                if subject_frame is not None:
                    subject, alpha = subject_frame
                    user_bounds = compute_user_bounds(frame.shape, face_snapshot, hand_snapshots)
                    subject, alpha = resize_subject(subject, alpha, frame.shape, user_bounds)
                    overlay_position = choose_overlay_position(
                        frame.shape, subject.shape, user_bounds
                    )
                    overlay_subject(frame, subject, alpha, overlay_position)

            if user_hidden:
                draw_object_visuals(frame, object_snapshots)
            else:
                draw_tracking_visuals(
                    frame,
                    face_snapshot,
                    hand_snapshots,
                    object_snapshots,
                    meme_two_gesture,
                )

            if len(frame_times) >= 2:
                elapsed = frame_times[-1] - frame_times[0]
                if elapsed > 0:
                    last_fps = (len(frame_times) - 1) / elapsed

            right_distance_text = (
                f"{meme_one_gesture.nose_hand_distance_ratio:.2f}"
                if meme_one_gesture.nose_hand_distance_ratio is not None
                else "n/a"
            )
            left_travel_text = f"{meme_one_gesture.motion_path_ratio:.2f}"
            meme_two_left_text = (
                f"{meme_two_gesture.left_shoulder_distance_ratio:.2f}"
                if meme_two_gesture.left_shoulder_distance_ratio is not None
                else "n/a"
            )
            meme_two_right_text = (
                f"{meme_two_gesture.right_shoulder_distance_ratio:.2f}"
                if meme_two_gesture.right_shoulder_distance_ratio is not None
                else "n/a"
            )
            face_age_text = f"{face_age_ms} ms" if face_age_ms is not None else "lost"
            hand_age_text = f"{last_hand_age_ms} ms" if last_hand_age_ms is not None else "lost"
            object_age_text = f"{object_age_ms} ms" if object_age_ms is not None else "lost"
            objects_text = ",".join(
                sorted({object_snapshot.label for object_snapshot in object_snapshots})
            ) or "none"
            debug_lines = [
                f"fps: {last_fps:.1f}",
                f"meme: {current_meme or 'none'}",
                f"invisible: {'on' if user_hidden else 'off'} bg: {'yes' if background_store.ready else 'no'}",
                f"face age: {face_age_text}",
                f"hand age: {hand_age_text}",
                f"obj age: {object_age_text}",
                f"objects: {objects_text}",
                f"g1 nose: {right_distance_text} move: {left_travel_text}",
                f"g2 shoulders: {meme_two_left_text}/{meme_two_right_text}",
            ]

            if show_window:
                window_frame = make_window_frame(frame, window_size)
                draw_status(
                    window_frame,
                    status_text,
                    current_meme=current_meme,
                    gesture_detected=(
                        meme_one_gesture.pose_ready
                        or meme_two_gesture.pose_ready
                        or current_meme is not None
                    ),
                )
                draw_debug_text(window_frame, debug_lines)
                cv2.imshow(CONFIG["window_title"], window_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if key in (ord("b"), ord("B")):
                    background_store.capture(clean_frame)

            processed_frames += 1
            if max_frames is not None and processed_frames >= max_frames:
                break
    finally:
        face_detector.close()
        hand_landmarker.close()
        object_detector.close()
        camera.release()
        meme_one.release()
        meme_two.release()
        if show_window:
            cv2.destroyAllWindows()

    return {
        "frames": processed_frames,
        "fps": last_fps,
        "face_age_ms": last_face_age_ms,
        "hand_age_ms": last_hand_age_ms,
        "measured_face_age_ms": measured_face_age_ms,
        "measured_hand_age_ms": measured_hand_age_ms,
        "measured_object_age_ms": measured_object_age_ms,
        "display_size": (CONFIG["camera_width"], CONFIG["camera_height"]),
        "inference_size": (CONFIG["inference_width"], CONFIG["inference_height"]),
    }


if __name__ == "__main__":
    run()
