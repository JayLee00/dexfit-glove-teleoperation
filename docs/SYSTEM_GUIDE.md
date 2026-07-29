# 시스템 실행 가이드 (Franka Robot + KISTAR Hand + ROS2)

## 1. 시스템 구조

```
┌──────────────────────────────────────────────────────────────────────┐
│                           Robot PC                                   │
│                                                                      │
│  [Franka Robot] ◄──► [R_Franka_KISTAR_Hand] ◄──► [SHM]               │
│           [KISTAR Hand] ◄──► EtherCAT ─────┘     │                   │
│                                                  │                   │
│                                       [shm_ros2_bridge]              │
│                                                  │                   │
└──────────────────────────────────────────────────┼───────────────────┘
                                                   │
                                             ROS2 Topics
                                                   │
┌──────────────────────────────────────────────────┼───────────────────┐
│                          Isaac PC                │                   │
│                                                  │                   │
│                                       [isaac_ros2_node]              │
│                                                  │                   │
│                                       [Isaac Sim 등]                 │
└──────────────────────────────────────────────────────────────────────┘
```

### 네트워크 인터페이스

- `enp1s0f0` → KISTAR Hand (EtherCAT)
- `enp1s0f3` → Isaac PC (ROS2)
- 별도 NIC → Franka Robot (172.16.0.0/24)

---

## 2. 빠른 실행 (alias 등록되어 있을 경우)

> alias 확인: `type shm`, `type rs`, `type nd`

### 터미널 1: SHM(로봇 제어) 실행

```bash
sudo su
shm
```

### 터미널 2: ROS2 브리지 실행

```bash
rs   # ROS2 환경 로드
nd   # shm_ros2_bridge 노드 실행
```

### 터미널 3: 상태 확인

```bash
rs
ros2 topic echo /franka/arm_state/right
ros2 topic echo /hand/state/right
```

### 터미널 4: 타겟 전송

```bash
rs
ros2 topic pub --once /franka/arm_target/right \
  kistar_hand_ros2/msg/FrankaArmTarget \
  "{joint_targets: [0.5, -0.6, 0.7, -2.4, -0.02, 1.2, 0.2], arm_id: 0}"
```

---

## 3. 수동 실행 (alias 없을 때)

### 터미널 1: 로봇 제어 프로그램

```bash
sudo su
cd /home/prime/KISTAR_Hand_RTOS-master/Franka_Dual_Arm_PtoP/R_Franka_KISTAR_Hand/build/test
./R_Franka_KISTAR_Hand
```

예상 출력:
```
Shared Memory Connection Success
Connecting to Franka...
Connected to Franka at 172.16.0.1
SHM Target 모드 시작
ec_init on enp1s0f0 succeeded.
```

### 터미널 2: ROS2 브리지

```bash
cd /home/prime/KISTAR_Hand_RTOS-master/Franka_Dual_Arm_PtoP/R_Franka_KISTAR_Hand
source /opt/ros/humble/setup.bash
source install/setup.bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID=9
export ROS_LOCALHOST_ONLY=0
ros2 run kistar_hand_ros2 shm_ros2_bridge
```

예상 출력:
```
Shared Memory Connection Success
ROS2-SHM Bridge 노드 시작됨
```

### 터미널 3: 타겟 전송 / 모니터링

```bash
cd /home/prime/KISTAR_Hand_RTOS-master/Franka_Dual_Arm_PtoP/R_Franka_KISTAR_Hand
source /opt/ros/humble/setup.bash
source install/setup.bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID=9
export ROS_LOCALHOST_ONLY=0

# 사전 정의된 포즈 전송 (대화형)
python3 send_arm_target.py

# 또는 ROS2 그래프 시각화
ros2 run rqt_graph rqt_graph
```

---

## 4. 토픽 사용 예시

### Arm 타겟 전송

```bash
ros2 topic pub --once /franka/arm_target/right \
  kistar_hand_ros2/msg/FrankaArmTarget \
  "{joint_targets: [0.5, -0.6, 0.7, -2.4, -0.02, 1.2, 0.2], arm_id: 0}"
```

### Hand 타겟 전송

```bash
# 손 열기 (모두 0)
ros2 topic pub --once /hand/target/right \
  kistar_hand_ros2/msg/HandTarget \
  "{joint_targets: [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0], movement_duration: 1.0, hand_id: 0}"

# 손 쥐기 (모두 1000)
ros2 topic pub --once /hand/target/right \
  kistar_hand_ros2/msg/HandTarget \
  "{joint_targets: [1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000], movement_duration: 1.0, hand_id: 0}"

# 전구 잡는 자세 (예시)
ros2 topic pub --once /hand/target/right \
  kistar_hand_ros2/msg/HandTarget \
  "{joint_targets: [3000,-3000,1000,1000,0,1000,1000,1000,0,1000,1000,1000,0,1000,1000,1000], movement_duration: 1.0, hand_id: 0}"
```

---

## 5. ROS2 토픽 목록

| 토픽 | 방향 | 메시지 타입 | 설명 |
|------|------|------------|------|
| `/franka/arm_state/right` | Robot → Isaac | `FrankaArmState` | 로봇 현재 상태 (100Hz) |
| `/franka/arm_target/right` | Isaac → Robot | `FrankaArmTarget` | 로봇 관절 목표 |
| `/hand/state/right` | Robot → Isaac | `HandState` | 핸드 현재 상태 + 촉각 |
| `/hand/target/right` | Isaac → Robot | `HandTarget` | 핸드 관절 목표 |

### 메시지 구조

```
# FrankaArmState
float64[7] joint_positions  # 관절 위치 [rad]
float64[7] joint_torques    # 관절 토크 [Nm]
uint8     arm_id            # 0=Right, 1=Left

# FrankaArmTarget
float64[7] joint_targets    # 목표 관절 위치 [rad]
uint8     arm_id

# HandTarget
int16[16] joint_targets       # 16 DOF 목표
float64   movement_duration   # 이동 시간 [s]
uint8     hand_id             # 0=Right, 1=Left
```

---

## 6. 데이터 흐름

### Arm

```
Franka 로봇
   ↓ robot.readOnce() / control 콜백
SHM 쓰기 (Arm_j_pos, R_robot_state, R_gravity 등)
   ↓
shm_ros2_bridge 가 읽어서 /franka/arm_state/right publish

Isaac PC → /franka/arm_target/right
   ↓ shm_ros2_bridge subscribe
SHM 쓰기 (Arm_j_tar, R_qdes)
   ↓
Franka 제어 루프가 읽어서 robot.control() 적용
```

### Hand

```
Isaac PC / Glove → /hand/target/right
   ↓ shm_ros2_bridge.handTargetCallback_R
SHM 쓰기 (Hand_j_tar[Hand_R], Hand_CMD_Status[Hand_R])
   ↓
ecatthread (1kHz)
   ↓ EtherCAT JOINT_TARGET[16]
KISTAR Hand 모터
```

---

## 7. 통신 주파수

### 내부

| 구간 | 주파수 |
|------|--------|
| Franka 제어 루프 (libfranka) | 1 kHz |
| EtherCAT (Hand) 루프 | 1 kHz |
| SHM target 확인 | 1 kHz |
| SHM → ROS2 (state publish) | 100 Hz (10ms) |

### Isaac ↔ Robot 권장 주파수

| 환경 | 권장 주파수 |
|------|------------|
| 같은 LAN (1Gbps, RT 커널) | 100–200 Hz |
| 일반 네트워크 | 50–100 Hz |
| WiFi | 30–50 Hz |

### 주파수 확인

```bash
ros2 topic hz /franka/arm_state/right
ros2 topic hz /franka/arm_target/right
```

### 주파수 변경

`src/shm_ros2_bridge.cpp`:
```cpp
timer_ = this->create_wall_timer(10ms, ...);   // 100Hz → 5ms 로 바꾸면 200Hz
```
변경 후 재빌드: `colcon build`

> ⚠️ 현재 동작 방식: Point-to-Point. Target이 0.01 rad 이상 변할 때만 새 이동 시작. 실시간 trajectory 추종 아님.

---

## 8. 환경 변수

| 변수 | 값 |
|------|---|
| `ROS_DISTRO` | humble |
| `ROS_DOMAIN_ID` | 9 |
| `ROS_LOCALHOST_ONLY` | 0 |
| `RMW_IMPLEMENTATION` | `rmw_fastrtps_cpp` |

**모든 PC(Robot/Isaac)에서 동일하게 설정되어 있어야 자동 연결됩니다.**

---

## 9. 빠른 점검 체크리스트

- [ ] 터미널 1: SHM/Franka/EtherCAT 연결 성공 로그
- [ ] 터미널 2: `shm_ros2_bridge` 실행 중
- [ ] `ros2 topic list` 에서 `/franka/arm_state/right`, `/hand/target/right` 보임
- [ ] 터미널 3: `arm_state` 값이 계속 갱신됨
- [ ] 타겟 전송 후 로봇이 실제 이동

문제 시: 모든 터미널에서 `ROS_DOMAIN_ID` 동일한지 먼저 확인. 추가 문제는 `TROUBLESHOOTING.md` 참고.
