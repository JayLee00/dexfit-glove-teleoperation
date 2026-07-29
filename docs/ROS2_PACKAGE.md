# ROS2 패키지 구조 및 설치

## 1. ROS2 Humble 설치 (Ubuntu 22.04)

ROS2 Humble 표준 설치 위치:
```
/opt/ros/humble/
```

### 임시 활성화

```bash
source /opt/ros/humble/setup.bash
```

### 영구 활성화

```bash
echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
source ~/.bashrc
```

### 설치 확인

```bash
echo $ROS_DISTRO          # → humble
ros2 doctor --report
ros2 pkg list
```

설치 자동화: 루트의 `install_ros2.sh` 참고.

---

## 2. 패키지 메타데이터 — `package.xml`

```xml
<package format="3">
  <name>kistar_hand_ros2</name>
  <version>0.1.0</version>
  ...
  <export>
    <build_type>ament_cmake</build_type>
  </export>
</package>
```

- 패키지 이름: **`kistar_hand_ros2`**
- 빌드 시스템: **ament_cmake**
- `ros2 pkg list` 에서 이 이름이 보임

---

## 3. 실행 파일 — `shm_ros2_bridge`

### CMakeLists.txt 핵심

```cmake
add_executable(shm_ros2_bridge src/shm_ros2_bridge.cpp)

ament_target_dependencies(shm_ros2_bridge
    rclcpp
    std_msgs
    builtin_interfaces
)

target_link_libraries(shm_ros2_bridge
    soem
    franka
)

install(TARGETS shm_ros2_bridge
    DESTINATION lib/${PROJECT_NAME})
```

### 빌드 결과 경로

```
build/kistar_hand_ros2/shm_ros2_bridge                    # 빌드 임시
install/kistar_hand_ros2/lib/kistar_hand_ros2/shm_ros2_bridge   # 설치 최종
```

`ros2 run` 은 `install/.../lib/<패키지명>/<실행파일명>` 경로의 파일을 찾아 실행함:

```bash
ros2 run kistar_hand_ros2 shm_ros2_bridge
#       └─ 패키지명      └─ 실행파일명
```

---

## 4. 디렉토리 구조

```
R_Franka_KISTAR_Hand/
├── package.xml                # 패키지 메타데이터
├── CMakeLists.txt             # 빌드 설정
│
├── src/
│   └── shm_ros2_bridge.cpp    # ROS2 노드 (SHM 브리지)
│
├── msg/                       # 사용자 정의 메시지
│   ├── FrankaArmState.msg
│   ├── FrankaArmTarget.msg
│   ├── HandState.msg
│   └── HandTarget.msg
│
├── include/kistar_hand/       # 헤더
│   ├── Hand_Arm_Setting.h
│   ├── Predefined_Motion.h
│   ├── Tillted_Test_Motion.h
│   └── shm.h
│
├── test/                      # 메인 실행 프로그램
│   ├── CMakeLists.txt
│   └── R_Franka_KISTAR_Hand.cpp
│
├── soem/, osal/, oshw/        # EtherCAT 라이브러리 (SOEM)
└── libfranka/                 # libfranka 0.18.1
```

---

## 5. 빌드 명령어

```bash
cd /home/prime/KISTAR_Hand_RTOS-master/Franka_Dual_Arm_PtoP/R_Franka_KISTAR_Hand
source /opt/ros/humble/setup.bash
colcon build
source install/setup.bash
```

빌드 후 확인:
```bash
ros2 pkg list | grep kistar       # kistar_hand_ros2
find install -name "shm_ros2_bridge" -type f
```

---

## 6. 메시지 정의

```
msg/FrankaArmState.msg
msg/FrankaArmTarget.msg
msg/HandState.msg
msg/HandTarget.msg
```

자세한 필드는 `SHM_DATA_STRUCTURE.md` 또는 직접 `.msg` 파일 참고.
