# DexFit Glove Teleoperation

KISTAR 16-DOF 텍타일 엔코더 글러브로 16-DOF 로봇 핸드(+ Franka 듀얼암)를 **텔레오퍼레이션**하고, 그 데이터를 **robomimic 호환 HDF5**로 녹화하는 ROS 2 노드 모음입니다.

```
글러브(시리얼) ──▶ TUMI_Glove_Publisher.py ──▶ /hand/target/right ──▶ 로봇 핸드
                                              │
   로봇/글러브/전구 토픽 ──▶ HDF5_data_recorder.py ──▶ YYYY_MM_DD_HH_MM.hdf5
```

---

## 구성 파일

| 파일 | 설명 |
|------|------|
| `TUMI_Glove_Publisher.py` | 글러브 시리얼(16 joint + 21 tactile) → 16-DOF 핸드 target 발행 노드. 5가지 매핑 모드 지원. |
| `HDF5_data_recorder.py` | 로봇 핸드 / 글러브 / Franka / 전구 회전각 토픽을 구독해 에피소드 단위 HDF5로 녹화. |
| `firmware/Glove_firmware.cpp` | 글러브 펌웨어(Arduino). MCP3208 16채널 엔코더 + BMP384 21채널 촉각을 한 줄로 시리얼 출력. |
| `kistar_hand_ros2/` | 두 스크립트가 의존하는 ROS 2 메시지 패키지(`HandState`, `HandTarget`, `FrankaArmState`, `FrankaArmTarget`). |

---

## 필요 조건 (Dependencies)

레포를 받아서 실제로 돌리려면 아래가 필요합니다.

### 1. ROS 2 (필수)
- ROS 2 배포판 (Humble / Jazzy 등). `rclpy`, `std_msgs` 포함.
- `colcon`, `ament_cmake`, `rosidl_default_generators` (메시지 빌드용).

```bash
# 예: Humble
sudo apt install ros-humble-desktop python3-colcon-common-extensions
```

### 2. Python 패키지
```bash
pip3 install -r requirements.txt
# pyserial, h5py, numpy  (rclpy/std_msgs 는 ROS 2 에서 제공)
```

### 3. 커스텀 메시지 패키지 빌드 (필수)
두 스크립트 모두 `from kistar_hand_ros2.msg import HandTarget, HandState, FrankaArmState` 를 import 합니다. 따라서 `kistar_hand_ros2` 패키지를 **반드시 빌드 후 source** 해야 합니다.

```bash
# 워크스페이스 만들기
mkdir -p ~/dexfit_ws/src
cp -r kistar_hand_ros2 ~/dexfit_ws/src/

cd ~/dexfit_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select kistar_hand_ros2
source install/setup.bash
```

> 이미 KISTAR 워크스페이스(`Franka_Dual_Arm_PtoP`)가 빌드되어 있다면 그 `install/setup.bash` 만 source 하면 됩니다.

### 4. 하드웨어
- 글러브: 펌웨어(`firmware/Glove_firmware.cpp`) 업로드 후 USB 연결.
- 시리얼 권한:
  ```bash
  sudo usermod -a -G dialout $USER   # 재로그인 후 적용 (영구)
  # 또는 임시: sudo chmod 666 /dev/ttyUSB0
  ```
- 로봇 핸드에 target 을 전달하려면 `/hand/target/right` 를 구독하는 브릿지(shm bridge 등)가 별도로 떠 있어야 합니다. (이 레포 범위 밖)

---

## 1. 글러브 퍼블리셔 — `TUMI_Glove_Publisher.py`

글러브 시리얼 한 줄(`j0,...,j15,p0.00,...,p20.00`, 총 37개 값)을 파싱해 16-DOF 핸드 target 을 발행합니다.

**발행 토픽**
- `/hand/target/right` (`kistar_hand_ros2/HandTarget`) — 핸드 목표 관절값
- `/glove/encoder` (`std_msgs/Int16MultiArray`) — 글러브 생 엔코더 16개
- `/glove/tactile` (`std_msgs/Float32MultiArray`) — 글러브 촉각 21개

**매핑 모드** (코드 상단 `MODE` 또는 ROS 파라미터로 변경)

| 모드 | 설명 |
|------|------|
| 1 | 1:1 각도 매칭 |
| 2 | 스케일 적용 (`scale`, 기본 1.1 → 더 꽉 잡기) |
| 3 | 엔코더 + 촉각 gain (`target = encoder + 1000*gain*(tactile/1e6)`) |
| 4 | 모드 2 + 3 (스케일 + 촉각 gain) |
| 5 | **(기본값)** 조인트별 기준 스케일. 0기준 관절은 `value*scale`, 2024기준 관절은 `value+(value-2024)*scale` |

**실행**
```bash
source ~/dexfit_ws/install/setup.bash
python3 TUMI_Glove_Publisher.py

# 파라미터 지정 실행
python3 TUMI_Glove_Publisher.py --ros-args \
    -p port:=/dev/ttyUSB0 -p baudrate:=115200 -p mode:=5 -p scale:=1.1
```
- 기본: `port=/dev/ttyUSB0`, `baudrate=115200`, `mode=5`, `scale=1.1`.
- `publish_tactile:=false` 로 촉각 토픽 발행을 끌 수 있습니다.

---

## 2. HDF5 데이터 레코더 — `HDF5_data_recorder.py`

ROS 2 토픽을 구독해 에피소드(데모) 단위로 HDF5(robomimic 호환)에 저장합니다.

**구독 토픽**
- `hand/state/right` (`HandState`), `hand/target/right` (`HandTarget`)
- `/glove/encoder` (`Int16MultiArray`), `/glove/tactile` (`Float32MultiArray`)
- `franka/arm_state/right` (`FrankaArmState`)
- `/bulb/angle`, `/bulb/human_angle` (`Float64`) — 전구 돌리기 태스크용

**저장 데이터셋** (`demo_*` 그룹별)

| 키 | shape | dtype | 내용 |
|----|-------|-------|------|
| `Real_hand_joint_pos` | (N,16) | int16 | 핸드 관절 현재 위치 |
| `Real_hand_current` | (N,16) | int16 | 모터 전류 |
| `Real_hand_kinesthetic` | (N,12) | int16 | 역감 센서 (4×3) |
| `Real_hand_tactile` | (N,60) | int16 | 촉각 센서 (4×15) |
| `Real_hand_target` | (N,16) | int16 | 핸드 target 명령 |
| `Real_glove_encoder` | (N,16) | int16 | 글러브 생 엔코더 |
| `Real_glove_tactile` | (N,21) | float32 | 글러브 촉각 |
| `Real_franka_joint_pos` | (N,7) | float64 | Franka 관절 위치 |
| `Real_bulb_angle` | (N,) | float64 | 로봇 전구 누적 회전각 (deg) |
| `Real_human_bulb_angle` | (N,) | float64 | 사람 전구 누적 회전각 (deg) |
| `Real_timestamps` | (N,) | float64 | 상대 시간(초) |
| `Real_absolute_timestamps` | (N,) | float64 | 절대 시간(Unix 초) |

**실행 & 키보드 조작**
```bash
source ~/dexfit_ws/install/setup.bash
python3 HDF5_data_recorder.py --ros-args -p record_hz:=100 -p output_dir:=./logs/hdf5_recordings
```
| 키 | 동작 |
|----|------|
| `Enter` | 녹화 시작 ↔ 저장 (토글) |
| `d` | 현재 에피소드 버림 |
| `q` | 저장 후 종료 |

- 파라미터: `record_hz`(기본 100), `max_demos`(기본 10, 차면 파일 자동 분할), `output_dir`, `hand_side`.
- 파일명: `YYYY_MM_DD_HH_MM.hdf5`.
- `ROS_DOMAIN_ID` 미설정 시 자동으로 `9` 로 설정합니다 (전구 트래커와 도메인 일치 필요).

---

## 빠른 시작 요약

```bash
# 1) 메시지 패키지 빌드
mkdir -p ~/dexfit_ws/src && cp -r kistar_hand_ros2 ~/dexfit_ws/src/
cd ~/dexfit_ws && source /opt/ros/humble/setup.bash
colcon build --packages-select kistar_hand_ros2 && source install/setup.bash

# 2) Python 의존성
pip3 install -r /path/to/repo/requirements.txt

# 3) 글러브 퍼블리셔 (터미널 A)
python3 TUMI_Glove_Publisher.py

# 4) 데이터 녹화 (터미널 B) — Enter 로 시작/저장
python3 HDF5_data_recorder.py
```

---

## 라이선스
Apache-2.0
