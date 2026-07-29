#!/bin/bash
# 글러브 → 로봇 핸드 텔레오퍼레이션 실행 스크립트
# (shm 컨트롤러 + shm_ros2_bridge 가 이미 떠 있어야 함, ROS_DOMAIN_ID=9)
set -e
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 글러브 시리얼 포트 (재인식되면 ttyUSB0/1 바뀔 수 있음)
PORT="${1:-/dev/ttyUSB1}"

source /opt/ros/humble/setup.bash
source "$REPO_DIR/ws/install/setup.bash"
export ROS_DOMAIN_ID=9
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp

echo "▶ 글러브 퍼블리셔 시작  port=$PORT  domain=$ROS_DOMAIN_ID  (mode 5, scale 1.1)"
cd "$REPO_DIR"
exec python3 TUMI_Glove_Publisher.py --ros-args -p port:="$PORT"
