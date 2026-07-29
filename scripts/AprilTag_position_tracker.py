#!/usr/bin/env python3
"""
AprilTag 위치 추정 기초 코드.

RealSense 컬러 스트림을 받아 실시간으로 AprilTag를 검출하고,
카메라 좌표계에서 태그 위치(x, y, z [m])를 추정하여 화면에 표시.

- 카메라: Intel RealSense (640x480, 30fps)
- 태그 패밀리: tag36h11
- 'q' 키: 종료
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
import pyrealsense2 as rs
from pupil_apriltags import Detector


# ═══════════════ CONFIG ═══════════════
TAG_FAMILY = "tag36h11"
TAG_SIZE_M = 0.04  # [m] 태그 한 변 길이 (실제 측정값으로 수정 권장)
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FRAME_FPS = 30

# 위치 스무딩 (0~1, 1=스무딩 없음)
POSITION_SMOOTH_ALPHA = 0.6

INFO_PANEL_H = 100


# ═══════════════ math utils ═══════════════

def rotation_matrix_to_euler_xyz(R: np.ndarray) -> tuple[float, float, float]:
    """3x3 회전 행렬 → (roll, pitch, yaw) [rad]"""
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = 0.0
    return roll, pitch, yaw


# ═══════════════ 태그별 위치 상태 ═══════════════

@dataclass
class TagPositionState:
    """한 개 AprilTag의 위치/자세 상태 (카메라 좌표계)."""
    tag_id: int
    # 카메라 좌표계: x=오른쪽, y=아래, z=전방(카메라가 보는 방향)
    x: float = 0.0  # [m]
    y: float = 0.0
    z: float = 0.0
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    tracking: bool = False
    _smoothed: Optional[np.ndarray] = None  # (3,) x,y,z 스무딩용

    def update(self, pose_t: np.ndarray, pose_R: np.ndarray) -> None:
        """검출 결과로 위치·자세 업데이트 (스무딩 적용)."""
        self.tracking = True
        t = np.array(pose_t, dtype=float).reshape(3)
        R = np.array(pose_R, dtype=float).reshape(3, 3)

        if self._smoothed is None:
            self._smoothed = t.copy()
        else:
            self._smoothed = (1.0 - POSITION_SMOOTH_ALPHA) * self._smoothed + POSITION_SMOOTH_ALPHA * t

        self.x = float(self._smoothed[0])
        self.y = float(self._smoothed[1])
        self.z = float(self._smoothed[2])

        roll, pitch, yaw = rotation_matrix_to_euler_xyz(R)
        self.roll_deg = math.degrees(roll)
        self.pitch_deg = math.degrees(pitch)
        self.yaw_deg = math.degrees(yaw)

    def lost(self) -> None:
        self.tracking = False


# ═══════════════ 그리기 ═══════════════

# 태그 ID별 색 (BGR)
TAG_COLORS = [
    (0, 255, 0),    # 0: 초록
    (255, 165, 0),  # 1: 주황
    (255, 0, 255),  # 2: 마젠타
    (0, 255, 255),  # 3: 노랑
    (255, 0, 0),    # 4: 파랑
    (128, 0, 255),  # 5: 보라
]


def get_tag_color(tag_id: int) -> tuple:
    return TAG_COLORS[tag_id % len(TAG_COLORS)]


def draw_tag_and_position(img, det, state: TagPositionState) -> None:
    """태그 테두리 + 중심점 + 위치 텍스트 그리기."""
    corners = np.array(det.corners, dtype=int).reshape(4, 2)
    color = get_tag_color(state.tag_id)
    for i in range(4):
        cv2.line(img, tuple(corners[i]), tuple(corners[(i + 1) % 4]), color, 2)
    center = corners.mean(axis=0).astype(int)
    cv2.circle(img, tuple(center), 5, (0, 255, 255), -1)

    # 위치 텍스트 (픽셀 좌표는 태그 위쪽에)
    txt = f"ID{state.tag_id}  x:{state.x:.3f} y:{state.y:.3f} z:{state.z:.3f} m"
    cv2.putText(img, txt, (corners[0][0], corners[0][1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    txt2 = f"yaw:{state.yaw_deg:.1f} pitch:{state.pitch_deg:.1f} roll:{state.roll_deg:.1f} deg"
    cv2.putText(img, txt2, (corners[0][0], corners[0][1] - 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)


def draw_info_panel(img, states: dict, fps: float) -> None:
    """하단 정보 패널: 검출된 태그 요약 + FPS."""
    h, w = img.shape[:2]
    panel_y = h - INFO_PANEL_H
    cv2.rectangle(img, (0, panel_y), (w, h), (30, 30, 30), -1)
    cv2.line(img, (0, panel_y), (w, panel_y), (100, 100, 100), 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    y0 = panel_y + 22
    cv2.putText(img, f"FPS: {fps:.1f}", (10, y0), font, 0.5, (200, 200, 200), 1)
    cv2.putText(img, "AprilTag position (camera frame: x right, y down, z forward [m])",
                (10, y0 + 25), font, 0.4, (150, 150, 150), 1)

    row = 0
    for tag_id in sorted(states.keys()):
        st = states[tag_id]
        if not st.tracking:
            continue
        y_off = y0 + 50 + row * 22
        color = get_tag_color(tag_id)
        cv2.putText(img, f"Tag {tag_id}: x={st.x:.3f} y={st.y:.3f} z={st.z:.3f} m",
                    (10, y_off), font, 0.45, color, 1)
        row += 1


# ═══════════════ main ═══════════════

def main() -> None:
    global POSITION_SMOOTH_ALPHA
    parser = argparse.ArgumentParser(description="RealSense + AprilTag 실시간 위치 추정")
    parser.add_argument("--tag-size", type=float, default=TAG_SIZE_M,
                        help=f"태그 한 변 길이 [m] (기본: {TAG_SIZE_M})")
    parser.add_argument("--no-smooth", action="store_true", help="위치 스무딩 비활성화")
    args = parser.parse_args()

    tag_size = args.tag_size
    if args.no_smooth:
        POSITION_SMOOTH_ALPHA = 1.0
    # else: 모듈 기본값 유지

    # AprilTag detector
    detector = Detector(
        families=TAG_FAMILY, nthreads=2, quad_decimate=1.0,
        quad_sigma=0.0, refine_edges=True, decode_sharpening=0.25, debug=0,
    )

    # RealSense
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, FRAME_WIDTH, FRAME_HEIGHT, rs.format.bgr8, FRAME_FPS)
    profile = pipeline.start(config)
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    camera_params = (intr.fx, intr.fy, intr.ppx, intr.ppy)

    print(f"[INFO] RealSense: {FRAME_WIDTH}x{FRAME_HEIGHT}@{FRAME_FPS}fps")
    print(f"[INFO] Tag size = {tag_size} m, family = {TAG_FAMILY}")
    print("[INFO] 카메라 좌표계: x=오른쪽, y=아래, z=전방(깊이) [m]. 'q'=종료")

    # 태그 ID별 상태 (검출될 때마다 동적 생성)
    tag_states: dict[int, TagPositionState] = {}
    prev_time = time.time()
    fps_alpha = 0.2
    fps_smoothed = 30.0

    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            img = np.asanyarray(color_frame.get_data())
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            now = time.time()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps_smoothed = (1.0 - fps_alpha) * fps_smoothed + fps_alpha * (1.0 / dt)

            detections = detector.detect(
                gray, estimate_tag_pose=True,
                camera_params=camera_params, tag_size=tag_size,
            )

            detected_ids = set()
            for det in detections:
                tid = int(det.tag_id)
                if tid not in tag_states:
                    tag_states[tid] = TagPositionState(tag_id=tid)
                tag_states[tid].update(det.pose_t, det.pose_R)
                draw_tag_and_position(img, det, tag_states[tid])
                detected_ids.add(tid)

            for tid in list(tag_states.keys()):
                if tid not in detected_ids:
                    tag_states[tid].lost()

            # 하단 패널 (영상 + 패널 합쳐서 표시)
            panel = np.full((INFO_PANEL_H, FRAME_WIDTH, 3), (30, 30, 30), dtype=np.uint8)
            canvas = np.vstack([img, panel])
            draw_info_panel(canvas, tag_states, fps_smoothed)

            cv2.imshow("AprilTag Position Tracker", canvas)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        print("\n[INFO] 종료. 검출된 태그 수:", len([s for s in tag_states.values() if s.tracking or s.z != 0]))


if __name__ == "__main__":
    main()
