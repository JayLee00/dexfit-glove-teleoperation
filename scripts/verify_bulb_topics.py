#!/usr/bin/env python3
"""
Bulb 토픽 연결 진단: /bulb/angle, /bulb/human_angle 수신 가능 여부 확인.

사용법: rs 친 터미널에서
  python3 verify_bulb_topics.py

또는 rs 없이 실행해도 스크립트가 ROS_DOMAIN_ID=9를 자동 설정.
"""

import os
import sys
import time

# rs와 동일 도메인 (스크립트 단독 실행 시)
if 'ROS_DOMAIN_ID' not in os.environ:
    os.environ['ROS_DOMAIN_ID'] = '9'

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64


def main():
    rclpy.init()
    node = Node('verify_bulb_topics')
    domain_id = os.environ.get('ROS_DOMAIN_ID', '미설정')
    print(f"\n[진단] ROS_DOMAIN_ID={domain_id}\n")

    # 1) 토픽 존재 여부
    time.sleep(0.5)  # discovery 대기
    names_types = node.get_topic_names_and_types()
    bulb_topics = [n for n, _ in names_types if 'bulb' in n]
    print(f"  발행 중인 bulb 토픽: {bulb_topics if bulb_topics else '(없음)'}")

    topic_names = [n for n, _ in names_types]
    if '/bulb/angle' not in topic_names:
        print("\n  ❌ /bulb/angle 발행자 없음.")
        print("     → Bulb_rotation_tracker.py --ros2 를 먼저 실행하세요.")
        print("     → 같은 터미널에서 rs 실행 후 트래커를 띄우세요.")
        node.destroy_node()
        rclpy.shutdown()
        sys.exit(1)
    if '/bulb/human_angle' not in topic_names:
        print("\n  ❌ /bulb/human_angle 발행자 없음.")
        node.destroy_node()
        rclpy.shutdown()
        sys.exit(1)

    # 2) 실제 수신 테스트
    received = {'angle': False, 'human_angle': False}

    def cb_angle(msg):
        received['angle'] = True

    def cb_human(msg):
        received['human_angle'] = True

    node.create_subscription(Float64, '/bulb/angle', cb_angle, 10)
    node.create_subscription(Float64, '/bulb/human_angle', cb_human, 10)

    print("  /bulb/angle, /bulb/human_angle 수신 대기 (최대 5초)...")
    start = time.time()
    while (time.time() - start) < 5.0:
        rclpy.spin_once(node, timeout_sec=0.1)
        if received['angle'] and received['human_angle']:
            break

    node.destroy_node()
    rclpy.shutdown()

    if received['angle'] and received['human_angle']:
        print("\n  ✅ 둘 다 수신 성공. HDF5_data_recorder와 정상 연동됩니다.\n")
        sys.exit(0)
    else:
        msgs = []
        if not received['angle']:
            msgs.append("/bulb/angle")
        if not received['human_angle']:
            msgs.append("/bulb/human_angle")
        print(f"\n  ❌ {', '.join(msgs)} 수신 실패 (5초 타임아웃)")
        print("     → 트래커가 카메라 프레임을 처리 중인지 확인 (RealSense 창 떠 있어야 함)")
        sys.exit(1)


if __name__ == '__main__':
    main()
