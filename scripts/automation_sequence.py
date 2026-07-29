#!/usr/bin/env python3
"""
Franka + KISTAR Hand 자동화 시퀀스

FINAL_SYSTEM_GUIDE.md 기준: ros2_shm 연결 환경에서 실행.
- 터미널 1: R_Franka_KISTAR_Hand 실행
- 터미널 2: ros2 run kistar_hand_ros2 shm_ros2_bridge 실행
- 터미널 3 (본 스크립트):
  cd /home/prime/KISTAR_Hand_RTOS-master/Franka_Dual_Arm_PtoP/R_Franka_KISTAR_Hand
  source /opt/ros/humble/setup.bash && source install/setup.bash
  export RMW_IMPLEMENTATION=rmw_fastrtps_cpp && export ROS_DOMAIN_ID=9
  python3 automation_sequence.py

순서:
  1. 프랑카 암을 안전 위치로 이동
  2. Z축만 아래로 내림 (관절 목표값으로 설정)
  3. 핸드 초기 위치 → 목표 위치로 인터폴레이션
  4. 안전 위치까지 들어 올리기
  5. Z축 다시 내린 뒤, 핸드를 초기 위치로 천천히 이동
"""

import time
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from kistar_hand_ros2.msg import FrankaArmTarget, HandTarget


# =============================================================================
# 설정 (변수로 수정 가능)
# =============================================================================

# ----- 프랑카 암: 관절 목표 [rad], 7개 -----
# 안전 위치 (1단계, 4단계에서 사용)
FRANKA_SAFE_JOINT_TARGETS = [
    0.5578250288963318,
    -0.5940333604812622,
    0.741665780544281,
    -2.4347126483917236,
    -0.026700271293520927,
    1.1982516050338745,
    0.22571292519569397,
]

# 2단계: Z축만 아래로 내린 위치 (얼마나 내릴지 = 이 관절값으로 조정)
FRANKA_Z_DOWN_JOINT_TARGETS = [
    0.5578250288963318,
    -0.5940333604812622,
    0.741665780544281,
    -2.4347126483917236,
    -1.05104624107480049,  # 등가족으로 Z 하강에 해당하는 관절 변경
    1.230082392692566,
    0.24696135520935059,
]

# 5단계: 다시 Z축 내린 위치 (변수로 변경 가능)
FRANKA_Z_DOWN_JOINT_TARGETS_STEP5 = [
    0.5578250288963318,
    -0.5940333604812622,
    0.741665780544281,
    -2.4347126483917236,
    -1.05104624107480049,
    1.230082392692566,
    0.24696135520935059,
]

# ----- 핸드: 16개 조인트 (초기/목표) -----
HAND_INITIAL_JOINTS = [
    1000, -1000, 1000, 1000, 0, 1000, 1000, 1000,
    0, 1000, 1000, 1000, 0, 1000, 1000, 1000,
]
HAND_TARGET_JOINTS = [
    3000, 0, 3000, 3000, -1000, 3000, 3000, 3000,
    0, 3000, 3000, 3000, 1000, 3000, 3000, 3000,
]

# 3단계: 핸드 초기 → 목표로 갈 때 인터폴레이션 시간 [초]
HAND_INTERPOLATION_DURATION = 2.0
# 3단계: 핸드 초기 위치로 보낼 때 duration [초]
HAND_INITIAL_DURATION = 1.0
# 5단계: 핸드 초기 위치로 천천히 이동할 때 duration [초]
HAND_STEP5_DURATION = 1.5

# 암 이동 후 대기 시간 [초] (도달할 때까지 여유 있게)
WAIT_ARM_AFTER_MOVE = 4.0
# 핸드 이동 후 대기 시간 [초]
WAIT_HAND_AFTER_MOVE = 0.5


class AutomationSequenceNode(Node):
    def __init__(self):
        super().__init__("automation_sequence")
        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.pub_arm = self.create_publisher(
            FrankaArmTarget, "/franka/arm_target/right", qos
        )
        self.pub_hand = self.create_publisher(
            HandTarget, "/hand/target/right", qos
        )
        # 퍼블리시 직후 메시지가 전달되도록 짧게 대기
        time.sleep(0.3)

    def send_arm_target(self, joint_targets):
        msg = FrankaArmTarget()
        msg.joint_targets = [float(x) for x in joint_targets]
        msg.arm_id = 0
        self.pub_arm.publish(msg)
        self.get_logger().info(
            f"📤 Arm target 전송 (joints[0:3]: {list(msg.joint_targets[:3])}...)"
        )

    def send_hand_target(self, joint_targets, duration):
        msg = HandTarget()
        msg.joint_targets = [int(x) for x in joint_targets]
        msg.movement_duration = float(duration)
        msg.hand_id = 0
        self.pub_hand.publish(msg)
        self.get_logger().info(
            f"📤 Hand target 전송 (duration={duration}s, joints[0:4]: {list(msg.joint_targets[:4])}...)"
        )

    def run_sequence(self):
        self.get_logger().info("========== 자동화 시퀀스 시작 ==========")

        # 1. 안전 위치로 이동
        self.get_logger().info("[1/5] 프랑카 암 → 안전 위치")
        self.send_arm_target(FRANKA_SAFE_JOINT_TARGETS)
        time.sleep(WAIT_ARM_AFTER_MOVE)

        # 2. Z축만 아래로 내림
        self.get_logger().info("[2/5] 프랑카 Z축 아래로 내림")
        self.send_arm_target(FRANKA_Z_DOWN_JOINT_TARGETS)
        time.sleep(WAIT_ARM_AFTER_MOVE)

        # 3. 핸드: 초기 위치 → 목표 위치 (인터폴레이션)
        self.get_logger().info("[3/5] 핸드 초기 위치로 이동")
        self.send_hand_target(HAND_INITIAL_JOINTS, HAND_INITIAL_DURATION)
        time.sleep(HAND_INITIAL_DURATION + WAIT_HAND_AFTER_MOVE)

        self.get_logger().info("[3/5] 핸드 목표 위치로 인터폴레이션")
        self.send_hand_target(HAND_TARGET_JOINTS, HAND_INTERPOLATION_DURATION)
        time.sleep(HAND_INTERPOLATION_DURATION + WAIT_HAND_AFTER_MOVE)

        # 4. 안전 위치까지 들어 올리기
        self.get_logger().info("[4/5] 프랑카 암 → 안전 위치 (들어 올리기)")
        self.send_arm_target(FRANKA_SAFE_JOINT_TARGETS)
        time.sleep(WAIT_ARM_AFTER_MOVE)

        # 5. Z축 다시 내린 뒤, 핸드 초기 위치로 천천히
        self.get_logger().info("[5/5] 프랑카 Z축 다시 내림")
        self.send_arm_target(FRANKA_Z_DOWN_JOINT_TARGETS_STEP5)
        time.sleep(WAIT_ARM_AFTER_MOVE)

        self.get_logger().info("[5/5] 핸드 초기 위치로 천천히 이동")
        self.send_hand_target(HAND_INITIAL_JOINTS, HAND_STEP5_DURATION)
        time.sleep(HAND_STEP5_DURATION + WAIT_HAND_AFTER_MOVE)

        self.get_logger().info("========== 자동화 시퀀스 완료 ==========")


def main():
    rclpy.init()
    node = AutomationSequenceNode()
    try:
        node.run_sequence()
    except KeyboardInterrupt:
        node.get_logger().info("사용자에 의해 중단됨")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
