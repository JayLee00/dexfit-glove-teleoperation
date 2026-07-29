# 트러블슈팅 가이드

EtherCAT, libfranka, Pinocchio 관련 문제 해결 모음.

---

## 1. EtherCAT 관련

### 1-1. `No socket connection on enp4s0` / `Execute as root`

**원인**: EtherCAT은 raw socket을 사용하므로 root 권한 필요.

**해결**:
```bash
cd build/test
sudo ./R_Franka_KISTAR_Hand
```

### 1-2. 네트워크 인터페이스 이름이 다른 경우

```bash
# 실제 인터페이스 이름 확인
ip link show
ls /sys/class/net/
```

코드에서 인터페이스 이름 수정:
```cpp
// include/kistar_hand/Hand_Arm_Setting.h
if (ec_init("enp4s0"))   // ← 실제 인터페이스 이름으로 변경
```

> 본 환경에서는 보통 `enp1s0f0` (KISTAR Hand 전용 NIC) 사용.

### 1-3. 인터페이스가 DOWN 상태

```bash
sudo ip link set enp1s0f0 up
sudo ip addr flush dev enp1s0f0    # EtherCAT은 IP 불필요
```

### 1-4. EtherCAT 정상 작동 시 출력 예시

```
ec_init on enp1s0f0 succeeded.
1 slaves found and configured.
Operational state reached for all slaves.
Operation Start
```

---

## 2. libfranka 버전 호환성

### 2-1. `Incompatible library version (server: 10, library: 8)`

**원인**: Franka 로봇 서버 버전과 libfranka 라이브러리 버전 불일치.

**해결**: libfranka를 **0.18.1** 로 업데이트하여 재빌드.

수정한 파일들:

| 파일 | 변경 내용 |
|---|---|
| `libfranka/CMakeLists.txt` | `set(libfranka_VERSION 0.18.1)` (0.15.3에서 변경) |
| `libfranka/CMakeLists.txt` | `find_package(TinyXML2 REQUIRED)` 추가 |
| `libfranka/CMakeLists.txt` | `target_link_libraries`에 `TinyXML2::TinyXML2` 추가 |
| `libfranka/CMakeLists.txt` | 존재하지 않는 `library_downloader.cpp`, `library_loader.cpp`, `model_library.cpp` 제거 |
| `libfranka/CMakeLists.txt` | `joint_velocity_limits.cpp`, `async_control/async_position_control_handler.cpp` 추가 |
| `libfranka/common/CMakeLists.txt` | `cmake_minimum_required(VERSION 3.6)` |
| `libfranka/include/franka/robot.h` | `#include <optional>` 추가 |
| `libfranka/src/robot_impl.cpp` | `accelerometer_top/bottom` 할당 주석 처리 (0.18.1 에 없음) |

### 2-2. libfranka 재빌드 명령어

```bash
cd /home/prime/KISTAR_Hand_RTOS-master/Franka_Dual_Arm_PtoP/R_Franka_KISTAR_Hand/libfranka

sudo rm -rf build
mkdir build && cd build

sudo cmake -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH=/opt/openrobots \
      -DBUILD_TESTS=OFF \
      -DBUILD_EXAMPLES=OFF \
      ..

sudo make -j$(nproc)
sudo make install
```

### 2-3. 빌드 성공 확인

```bash
ls -lh /usr/local/lib/libfranka.so*
nm -D /usr/local/lib/libfranka.so.0.18.1 | grep -E "JointVelocityLimitsConfig|AsyncPositionControlHandler"
```

---

## 3. Pinocchio 공유 라이브러리

### 3-1. `libpinocchio_parsers.so.3.4.0: cannot open shared object file`

**원인**: 실행 파일이 Pinocchio 3.4.0에 링크되어 있는데, 시스템에는 다른 버전(예: 3.9.0)만 있음.

**해결 1 (권장): 재빌드**

```bash
cd /home/prime/KISTAR_Hand_RTOS-master/Franka_Dual_Arm_PtoP/R_Franka_KISTAR_Hand/libfranka/build
rm -rf *
cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF -DCMAKE_PREFIX_PATH=/opt/openrobots ..
make -j$(nproc)
```

**해결 2 (임시): 심볼릭 링크**

ABI가 호환되지 않을 수 있어 불안정할 수 있음:
```bash
sudo ln -sf /opt/openrobots/lib/libpinocchio_parsers.so.3.9.0 /opt/openrobots/lib/libpinocchio_parsers.so.3.4.0
sudo ln -sf /opt/openrobots/lib/libpinocchio_default.so.3.9.0  /opt/openrobots/lib/libpinocchio_default.so.3.4.0
```

### 3-2. `libcoal.so.3.0.2: not found`

Pinocchio 3.9.0이 libcoal 3.0.2를 요구하지만 시스템에는 3.0.1만 있는 경우:

```bash
sudo ln -sf /opt/openrobots/lib/libcoal.so.3.0.1 /opt/openrobots/lib/libcoal.so.3.0.2
```

### 3-3. 실행 시 라이브러리 경로 지정

매번 환경변수 지정이 번거롭다면:

```bash
# 옵션 A: 시스템 ldconfig 등록
echo "/opt/openrobots/lib" | sudo tee /etc/ld.so.conf.d/openrobots.conf
sudo ldconfig

# 옵션 B: ~/.bashrc 에 export
export LD_LIBRARY_PATH=/opt/openrobots/lib:$LD_LIBRARY_PATH
```

---

## 4. 권한 / 빌드 관련

- 빌드 디렉토리가 root 소유인 경우: `sudo` 사용 필요
- libfranka 디렉토리 변경 후: `git stash`로 로컬 변경 임시 보관 후 작업

---

## 5. Hand가 움직이지 않을 때 (체크 순서)

1. `ros2 topic echo /hand/target/right` → 메시지가 실제로 발행되는지 확인
2. `python3 monitor_shm.py` → SHM의 `Hand_j_tar` 값이 갱신되는지 확인
3. 터미널 1(R_Franka_KISTAR_Hand)의 EtherCAT 로그 확인 (`Operational state reached`)
4. 인터페이스 이름 (`Hand_Arm_Setting.h`의 `ec_init` 인자) 일치 확인

---

## 6. 경고 메시지 (무시 가능)

- `#pragma message: Please update your includes from 'hpp/fcl' to 'coal'`  
  → pinocchio 의 deprecation 알림. 빌드/동작에 영향 없음.
