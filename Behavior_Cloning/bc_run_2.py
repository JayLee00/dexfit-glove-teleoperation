#!/usr/bin/env python3
"""
BC(Behavior Cloning) 실행 + Force Augmentation — KISTAR Hand 전구 돌리기 태스크

═══════════════════════════════════════════════════════════════════════
  구조:
    1. BC 추론  : state(88) → MLP(BatchNorm) → angle(16)
    2. Bulb 속도 기반 gain 계산:
         Bulb_vel_error = 10 deg/s  -  bulb_velocity (deg/s)
         dip_gain = ip_gain = (Bulb_vel_error / 10.0) * 1000
    3. 손가락별 접촉 시 DIP / IP 추가 각도:
         thumb  → thumb_ip  (joint 3):  force_generator = ip_gain  * thumb_tac_on
         index  → index_dip (joint 7):  force_generator = dip_gain * index_tac_on
         middle → middle_dip(joint 11): force_generator = dip_gain * middle_tac_on
         ring   → ring_dip  (joint 15): force_generator = dip_gain * ring_tac_on
    4. Force_augmented_angle = angle + force_generator

  tac_on: 손가락별 tactile 15개 중 max > TACTILE_THRESH (1000) 이면 1
  Force generator on/off: 상단 FORCE_GENERATOR_ENABLED = True/False 로 켜기/끄기

═══════════════════════════════════════════════════════════════════════

필요 파일 (bc_model/):
  bc_best.pt  /  state_norm.npz  /  action_norm.npz

의존성: torch, numpy   (pip install torch numpy)
ROS2 : source install/setup.bash 후 실행

실행 예:
  python3 bc_run_2.py --model_dir ./bc_model
  python3 bc_run_2.py --model_dir ./bc_model --device cuda --dip_max 500.0
  python3 bc_run_2.py --model_dir ./bc_model --test       # ROS2 없이 추론 테스트

구독 토픽:
  hand/state/right    (HandState)         → joint_pos(16), kinesthetic(12), tactile(60)
  /bulb/angle         (Float64)           → 로봇 전구 누적 회전각 (deg)

발행 토픽:
  hand/target/right   (HandTarget)        → Force_augmented_angle
  /bc/dip_debug       (Float64MultiArray) → [dip_gain, vel_err, vel, bulb_angle,
                                             tac_thumb, tac_index, tac_middle, tac_ring]
"""

from __future__ import annotations

import argparse
import os
import sys
import threading

import numpy as np
import torch
import torch.nn as nn


# ═══════════════════════════════════════════════════════════════════════════════
# 상수
# ═══════════════════════════════════════════════════════════════════════════════
ACTION_DIM         = 16
TACTILE_THRESH     = 1000      # 접촉 판정 임계값 (raw int16)
FINGERS            = 4
TACTILE_PER_FINGER = 15        # 60 tactile / 4 fingers

# 로봇 핸드 16 joint 인덱스 (TUMI_Glove_Publisher.py 기준)
# 0-3: Thumb, 4-7: Index, 8-11: Middle, 12-15: Ring
joint_thumb_ip   = 3
joint_index_dip  = 7
joint_middle_dip = 11
joint_ring_dip   = 15

# force_generator 를 더할 관절 [thumb_ip, index_dip, middle_dip, ring_dip]
DIP_JOINT_INDICES = [joint_thumb_ip, joint_index_dip, joint_middle_dip, joint_ring_dip]

# Force generator on/off (실행 전 코드로 켜기/끄기, 아키텍처 무영향)
FORCE_GENERATOR_ENABLED = False   # False 로 두면 힘 보정 미적용 (BC 출력만 사용)

# dip_gain / ip_gain 스케일 (Bulb_vel_error 기반 추가 힘 gain)
extra_force_gain = 500

# 조인트별 클램프 (TUMI_Glove_Publisher.py 동일)
JOINT_LIMITS: list[tuple[int, int]] = []
for _i in range(16):
    if _i in (4, 8, 12):
        JOINT_LIMITS.append((-1000, 1000))
    elif _i == 1:
        JOINT_LIMITS.append((-4096, 4096))
    else:
        JOINT_LIMITS.append((0, 4096))


def clamp_joint(idx: int, value: float) -> int:
    lo, hi = JOINT_LIMITS[idx]
    return int(max(lo, min(hi, round(value))))


# ═══════════════════════════════════════════════════════════════════════════════
# 모델 / 정규화 (학습 스크립트와 동일한 구조)
# ═══════════════════════════════════════════════════════════════════════════════
class Scaler:
    def __init__(self, mean, std):
        self.mean = np.float32(mean)
        self.std  = np.float32(std)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return x * self.std + self.mean

    @classmethod
    def load(cls, path: str) -> "Scaler":
        d = np.load(path)
        return cls(d["mean"], d["std"])


class BCMLP(nn.Module):
    """bc_train.py 와 동일한 구조 (Linear-BN-ReLU-Dropout 반복, 마지막 Linear)."""

    def __init__(self,
                 input_dim:  int,
                 output_dim: int = 16,
                 hidden: tuple = (256, 512, 256),
                 dropout: float = 0.0):
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_bc_predictor(model_dir: str, device: str | None = None):
    """
    BC 예측기 로드. 한 번만 로드한 뒤 반복 호출.

    Args:
        model_dir : bc_best.pt, state_norm.npz, action_norm.npz 가 있는 폴더
        device    : 'cuda' or 'cpu' (None 이면 자동)

    Returns:
        predict(state: np.ndarray[88]) -> np.ndarray[16]  (목표 관절 각도)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)

    paths = {
        "model"       : os.path.join(model_dir, "bc_best.pt"),
        "state_norm"  : os.path.join(model_dir, "state_norm.npz"),
        "action_norm" : os.path.join(model_dir, "action_norm.npz"),
    }
    for name, p in paths.items():
        if not os.path.exists(p):
            raise FileNotFoundError(f"[BC] 필수 파일 없음 ({name}): {p}")

    state_scaler  = Scaler.load(paths["state_norm"])
    action_scaler = Scaler.load(paths["action_norm"])

    ckpt = torch.load(paths["model"], map_location=dev, weights_only=False)
    input_dim = ckpt["input_dim"]
    model = BCMLP(input_dim=input_dim, output_dim=ACTION_DIM, dropout=0.1)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(dev).eval()

    print(f"[BC] 모델 로드 완료  input_dim={input_dim}  device={dev}")

    def predict(state: np.ndarray) -> np.ndarray:
        x = state_scaler.transform(np.asarray(state, dtype=np.float32).reshape(1, -1))
        x_t = torch.from_numpy(x).to(dev)
        with torch.no_grad():
            pred = model(x_t).cpu().numpy()
        return action_scaler.inverse_transform(pred).squeeze(0).astype(np.float32)

    return predict


# ═══════════════════════════════════════════════════════════════════════════════
# ROS2 제어 노드
# ═══════════════════════════════════════════════════════════════════════════════
def run_ros2(predictor, args) -> None:
    import rclpy
    from rclpy.node import Node
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.callback_groups import ReentrantCallbackGroup
    from std_msgs.msg import Float64MultiArray, Float64

    try:
        from kistar_hand_ros2.msg import HandState, HandTarget
    except ImportError:
        print("[ERROR] kistar_hand_ros2 메시지를 import 할 수 없습니다.")
        print("        source install/setup.bash 후 다시 실행하세요.")
        sys.exit(1)

    class BCForceNode(Node):
        """BC 추론 + Bulb-속도 기반 Force Augmentation ROS2 노드."""

        def __init__(self):
            super().__init__('bc_runner_force')
            self._lock = threading.Lock()

            # ── 상태 버퍼 ──────────────────────────────────────────────────
            self._joint_pos   = np.zeros(16, dtype=np.float32)
            self._kinesthetic = np.zeros(12, dtype=np.float32)
            self._tactile     = np.zeros(60, dtype=np.int16)
            self._bulb_angle  = 0.0   # /bulb/angle → 로봇 전구 누적 각도 (deg)
            self._hand_ready  = False

            # bulb 속도 추정용 (control_tick 에서만 접근 → lock 불필요)
            self._prev_bulb_angle: float | None = None
            self._prev_bulb_time:  float | None = None
            self._tick_cnt = 0

            # ── ROS2 설정 ──────────────────────────────────────────────────
            cb   = ReentrantCallbackGroup()
            side = args.hand_side

            self.create_subscription(
                HandState, f'hand/state/{side}',
                self._cb_hand_state, 10, callback_group=cb,
            )
            self.create_subscription(
                Float64, '/bulb/angle',
                self._cb_bulb_angle, 10, callback_group=cb,
            )
            self._target_pub = self.create_publisher(HandTarget, f'hand/target/{side}', 10)
            self._debug_pub  = self.create_publisher(Float64MultiArray, '/bc/dip_debug', 10)

            self.create_timer(1.0 / args.control_hz, self._control_tick)
            self._start_time = self.get_clock().now()

            self.get_logger().info("=" * 58)
            self.get_logger().info("  BC Runner + Force Augmentation 시작")
            self.get_logger().info(f"  hand_side        : {side}")
            self.get_logger().info(f"  control_hz       : {args.control_hz} Hz")
            self.get_logger().info(f"  movement_duration: {args.movement_duration} s")
            self.get_logger().info(f"  force_generator  : {'ON' if FORCE_GENERATOR_ENABLED else 'OFF'} (상단 FORCE_GENERATOR_ENABLED)")
            self.get_logger().info(f"  dip_max          : {args.dip_max}")
            self.get_logger().info(f"  DIP joints  : thumb_ip={joint_thumb_ip}  "
                                   f"index_dip={joint_index_dip}  "
                                   f"middle_dip={joint_middle_dip}  "
                                   f"ring_dip={joint_ring_dip}")
            self.get_logger().info(f"  tac_thresh  : {TACTILE_THRESH}")
            self.get_logger().info(f"  gains       : thumb_ip={args.thumb_ip_gain}  "
                                   f"index_dip={args.index_dip_gain}  "
                                   f"middle_dip={args.middle_dip_gain}  "
                                   f"ring_dip={args.ring_dip_gain}  (ring uses middle tac_on)")
            self.get_logger().info("=" * 58)

        # ── 구독 콜백 ──────────────────────────────────────────────────────
        def _cb_hand_state(self, msg: HandState) -> None:
            with self._lock:
                self._joint_pos[:]   = np.array(msg.joint_positions,    dtype=np.float32)
                self._kinesthetic[:] = np.array(msg.kinesthetic_sensors, dtype=np.float32)
                self._tactile[:]     = np.array(msg.tactile_sensors,     dtype=np.int16)
                self._hand_ready     = True

        def _cb_bulb_angle(self, msg: Float64) -> None:
            with self._lock:
                self._bulb_angle = msg.data   # 로봇 전구 누적 회전각 (deg)

        # ── 제어 틱 ────────────────────────────────────────────────────────
        def _control_tick(self) -> None:
            self._tick_cnt += 1

            # 데이터 읽기 (lock 내)
            with self._lock:
                if not self._hand_ready:
                    elapsed = (self.get_clock().now() - self._start_time).nanoseconds / 1e9
                    if self._tick_cnt % (args.control_hz * 3) == 0:
                        self.get_logger().warn(
                            f"⚠ hand/state/{args.hand_side} 미수신 ({elapsed:.0f}s 경과) — "
                            "shm_ros2_bridge 및 R_Franka_KISTAR_Hand 가 실행 중인지 확인하세요."
                        )
                    return
                joint_pos   = self._joint_pos.copy()
                kinesthetic = self._kinesthetic.copy()
                tactile     = self._tactile.copy()
                bulb_angle  = self._bulb_angle

            # ── 1. BC 추론 ─────────────────────────────────────────────────
            # state = joint_pos(16) + kinesthetic(12) + tactile(60) = 88-dim
            state  = np.concatenate([joint_pos, kinesthetic, tactile.astype(np.float32)])
            target = predictor(state)   # (16,) float32 — BC policy angle

            # ── 2. Bulb 각도 변화량(속도) 추정 ────────────────────────────
            now_sec = self.get_clock().now().nanoseconds / 1e9
            bulb_velocity = 0.0   # deg/s
            if self._prev_bulb_angle is not None and self._prev_bulb_time is not None:
                dt = now_sec - self._prev_bulb_time
                if dt > 1e-6:
                    bulb_velocity = (bulb_angle - self._prev_bulb_angle) / dt
            self._prev_bulb_angle = bulb_angle
            self._prev_bulb_time  = now_sec

            # Bulb_vel_error = 10 deg/s - 각도변화량(deg/s)
            bulb_vel_error = float(np.clip(10.0 - bulb_velocity, -10.0, 10.0))

            # dip_gain = ip_gain (엄지 포함 동일 수식), 0 미만으로 내려가지 않음
            dip_gain = max(0.0, (bulb_vel_error / 10.0) * extra_force_gain)

            # ── 3. 손가락별 접촉 판단 ──────────────────────────────────────
            # tactile (60,) → (4 fingers × 15 sensors)
            # max > TACTILE_THRESH → tac_on (0 or 1)
            tac_max = tactile.reshape(FINGERS, TACTILE_PER_FINGER).max(axis=1)  # (4,)
            tac_on  = (tac_max > TACTILE_THRESH).astype(np.float32)             # (4,)
            # [0]=thumb, [1]=index, [2]=middle, [3]=ring

            # ── 4. force_generator + Force_augmented_angle ─────────────────
            # force_generator = dip_gain * per_finger_gain * tac_on
            # ring 은 촉각 없음 → middle tac_on 사용
            fg_thumb  = float(np.clip(dip_gain * args.thumb_ip_gain   * tac_on[0], -args.dip_max, args.dip_max))
            fg_index  = float(np.clip(dip_gain * args.index_dip_gain  * tac_on[1], -args.dip_max, args.dip_max))
            fg_middle = float(np.clip(dip_gain * args.middle_dip_gain * tac_on[2], -args.dip_max, args.dip_max))
            fg_ring   = float(np.clip(dip_gain * args.ring_dip_gain   * tac_on[3], -args.dip_max, args.dip_max))
            if not FORCE_GENERATOR_ENABLED:
                fg_thumb = fg_index = fg_middle = fg_ring = 0.0

            target[joint_thumb_ip]   += fg_thumb    # Force_augmented_angle = angle + force_generator
            target[joint_index_dip]  += fg_index
            target[joint_middle_dip] += fg_middle
            target[joint_ring_dip]   += fg_ring

            # ── 5. 클램프 + HandTarget 발행 ────────────────────────────────
            clamped = [clamp_joint(i, target[i]) for i in range(ACTION_DIM)]

            msg_out = HandTarget()
            msg_out.joint_targets     = clamped
            msg_out.movement_duration = args.movement_duration
            msg_out.hand_id           = 0      # Hand_R = 0
            self._target_pub.publish(msg_out)

            # ── 6. 디버그 발행 ─────────────────────────────────────────────
            dbg = Float64MultiArray()
            dbg.data = [
                float(dip_gain),
                float(bulb_vel_error),
                float(bulb_velocity),
                float(bulb_angle),
                float(tac_on[0]),   # thumb tac_on
                float(tac_on[1]),   # index tac_on
                float(tac_on[2]),   # middle tac_on
                float(tac_on[3]),   # ring tac_on
                fg_thumb,           # thumb force_generator
                fg_index,           # index force_generator
                fg_middle,          # middle force_generator
                fg_ring,            # ring force_generator
            ]
            self._debug_pub.publish(dbg)

            # ── 7. 콘솔 로그 (1초마다) ─────────────────────────────────────
            if self._tick_cnt % args.control_hz == 0:
                tac_str = (f"tac=[th={int(tac_on[0])}"
                           f" ix={int(tac_on[1])}"
                           f" md={int(tac_on[2])}"
                           f" rg(mid)={int(tac_on[2])}]")
                fg_str  = (f"fg=[th={fg_thumb:+.0f}"
                           f" ix={fg_index:+.0f}"
                           f" md={fg_middle:+.0f}"
                           f" rg={fg_ring:+.0f}]")
                self.get_logger().info(
                    f"[TICK {self._tick_cnt:6d}] "
                    f"bulb={bulb_angle:+6.1f}deg  "
                    f"vel={bulb_velocity:+6.2f}deg/s  "
                    f"vel_err={bulb_vel_error:+5.2f}  "
                    f"dip_gain={dip_gain:+6.0f}  "
                    f"{tac_str}  {fg_str}  "
                    f"target=[{','.join(str(v) for v in clamped[:6])}...]"
                )

    # ROS2 실행
    rclpy.init()
    node = BCForceNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        node.get_logger().info("Ctrl+C → 종료")
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


# ═══════════════════════════════════════════════════════════════════════════════
# main
# ═══════════════════════════════════════════════════════════════════════════════
def main() -> None:
    parser = argparse.ArgumentParser(description="BC + Force Augmentation 실행기")
    parser.add_argument("--model_dir",  default="./bc_model",
                        help="bc_best.pt 등이 있는 폴더 (기본: ./bc_model)")
    parser.add_argument("--device",     default=None,
                        help="cuda 또는 cpu (생략 시 자동)")
    parser.add_argument("--hand_side",  default="right",
                        help="핸드 측 (right / left, 기본: right)")
    parser.add_argument("--control_hz", type=int,   default=50,
                        help="제어 주파수 Hz (기본: 50). 멈춤 시 30 또는 100 등으로 실험")
    parser.add_argument("--movement_duration", type=float, default=0.1,
                        help="HandTarget 이동 시간(초). control_hz와 맞춰 조절 (기본: 0.1)")
    parser.add_argument("--dip_max",        type=float, default=500.0,
                        help="force_generator 클램프 절댓값 (기본: 500.0)")
    # 손가락별 게인 — force_generator = dip_gain * per_finger_gain * tac_on
    parser.add_argument("--thumb_ip_gain",  type=float, default=1.0,
                        help="엄지 IP joint 게인 (기본: 1.0)")
    parser.add_argument("--index_dip_gain", type=float, default=1.0,
                        help="검지 DIP joint 게인 (기본: 1.0)")
    parser.add_argument("--middle_dip_gain",type=float, default=1.0,
                        help="중지 DIP joint 게인 (기본: 1.0)")
    parser.add_argument("--ring_dip_gain",  type=float, default=0.5,
                        help="약지 DIP joint 게인 (기본: 1.0)")
    parser.add_argument("--test",       action="store_true",
                        help="ROS2 없이 88-dim 제로 입력 추론 테스트 후 종료")
    args, _ = parser.parse_known_args()

    predictor = load_bc_predictor(args.model_dir, args.device)

    if args.test:
        # ROS2 없이 추론만 확인
        state  = np.zeros(88, dtype=np.float32)
        angles = predictor(state)
        print(f"[BC] state shape: (88,) -> angles shape: {angles.shape}")
        print(f"[BC] angles: {angles}")
        return

    run_ros2(predictor, args)


if __name__ == "__main__":
    main()
