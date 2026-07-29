# DexFIT — Dexterous Force-Interactive Teleoperation & Learning

KISTAR 16-DOF 로봇 핸드 + Franka 듀얼암 시스템에서 **글러브 텔레오퍼레이션 → 데모 데이터 수집(HDF5) → 모방학습(BC / Diffusion Policy) → 정책 실행**까지의 전체 파이프라인 코드와 논문 실험 데이터를 정리한 저장소입니다.

```
[TUMI 글러브] ──serial──▶ TUMI_Glove_Publisher ──ROS2──▶ [RT 컨트롤러(SHM/EtherCAT)] ──▶ KISTAR Hand / Franka
                                                   │
                              HDF5_data_recorder ──▶ data/hdf5_recordings/*.hdf5 (80 files)
                                                   │
                        BC / Diffusion Policy 학습 ──▶ bc_model/, Behavior_Cloning/, Diffusion_Policy/
                                                   │
                              bc_run / RUN_diffusion ──▶ 로봇 실행
```

## 폴더 구조

| 폴더 | 내용 |
|------|------|
| `controller/` | Franka + KISTAR Hand 실시간 컨트롤러 C++ 패키지 (SHM, EtherCAT/SOEM, `shm_ros2_bridge`). `soem/`·`oshw/`·`osal/` 은 vendored SOEM. **libfranka 는 별도 설치 필요** |
| `kistar_hand_ros2/` | ROS 2 커스텀 메시지 패키지 (`HandState`, `HandTarget`, `FrankaArmState`, `FrankaArmTarget`) |
| `firmware/` | TUMI 글러브 펌웨어 (Arduino, 16ch 엔코더 + 21ch 촉각) |
| `scripts/` | 텔레옵 퍼블리셔, HDF5 레코더, AprilTag/전구 회전 트래커, SHM 모니터, 촉각 히트맵, 환경 설치 스크립트 등 낱개 도구 |
| `Behavior_Cloning/` | BC 학습·실행 스크립트 + 학습된 모델 5종 (`BC_RUN.md` 참고) |
| `Diffusion_Policy/` | Diffusion Policy 학습·실행 스크립트 + 학습된 모델 10종 |
| `bc_model/` | 대표 BC 체크포인트 (`bc_best.pt` + 정규화 npz) |
| `data/hdf5_recordings/` | **논문 실험 데모 데이터** 80개 HDF5 (robomimic 호환, ~165 MB) |
| `data/HDF5_sample/` | 초기 데이터 수집 샘플 + 수집 스크립트 |
| `docs/` | 실행 가이드 문서 (아래 표) |

## 빠른 시작

### 1) 메시지 패키지 빌드
```bash
mkdir -p ~/dexfit_ws/src && cp -r kistar_hand_ros2 ~/dexfit_ws/src/
cd ~/dexfit_ws && source /opt/ros/humble/setup.bash
colcon build --packages-select kistar_hand_ros2 && source install/setup.bash
pip3 install -r requirements.txt        # pyserial, h5py, numpy
```

### 2) 글러브 텔레옵 + 데이터 수집
```bash
python3 scripts/TUMI_Glove_Publisher.py     # 터미널 A — 글러브 → /hand/target/right
python3 scripts/HDF5_data_recorder.py       # 터미널 B — Enter 시작/저장, d 버림, q 종료
```
상세 사용법·매핑 모드·HDF5 스키마: **[docs/GLOVE_TELEOP.md](docs/GLOVE_TELEOP.md)**

### 3) 학습
```bash
pip3 install -r requirements_bc.txt
python3 Behavior_Cloning/bc_train.py            # BC
python3 Diffusion_Policy/TRAIN_diffusion_bulb_angle.py   # Diffusion Policy
```
학습 데이터 지정과 절차: **[docs/TRAIN_INSTRUCTIONS.md](docs/TRAIN_INSTRUCTIONS.md)**

### 4) 정책 실행 (로봇 PC)
```bash
python3 Behavior_Cloning/bc_run_2.py            # BC 실행 — Behavior_Cloning/BC_RUN_2.md 참고
python3 Diffusion_Policy/RUN_diffusion_bulb_angle.py
```

### RT 컨트롤러 (로봇 PC, 실기 구동 시)
`controller/` 를 libfranka 설치 후 CMake 빌드. 시스템 구성·네트워크 인터페이스·실행 순서는 **[docs/SYSTEM_GUIDE.md](docs/SYSTEM_GUIDE.md)** 참조.

## 문서

| 문서 | 내용 |
|------|------|
| [docs/SYSTEM_GUIDE.md](docs/SYSTEM_GUIDE.md) | 전체 시스템 구조, 네트워크, 실행 순서 |
| [docs/GLOVE_TELEOP.md](docs/GLOVE_TELEOP.md) | 글러브 텔레옵 + HDF5 레코더 상세 (구 루트 README) |
| [docs/TRAIN_INSTRUCTIONS.md](docs/TRAIN_INSTRUCTIONS.md) | Diffusion Policy 학습 지시서 |
| [docs/SHM_DATA_STRUCTURE.md](docs/SHM_DATA_STRUCTURE.md) | 공유메모리 데이터 구조 |
| [docs/ROS2_PACKAGE.md](docs/ROS2_PACKAGE.md) | ROS 2 패키지 구성 |
| [docs/ISAAC_PC_USAGE.md](docs/ISAAC_PC_USAGE.md) | Isaac PC 연동 |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | 문제 해결 |
| [docs/TUMI_Glove_README.md](docs/TUMI_Glove_README.md) | 글러브 하드웨어 |
| [Behavior_Cloning/BC_RUN.md](Behavior_Cloning/BC_RUN.md) | BC 실행 PC 세팅 |

## 참고

- 이 저장소는 원본 작업 트리(`KISTAR_Hand_RTOS-master/Franka_Dual_Arm_PtoP/R_Franka_KISTAR_Hand`)에서 공유에 필요한 파일을 발췌·정리한 스냅샷입니다. `build/`, `install/`, `libfranka/`(외부 의존성), colcon 로그는 제외했습니다.
- 스크립트 내 상대 경로(`bc_model/`, `logs/hdf5_recordings` 등)는 원본 평면 배치를 기준으로 하므로, 실행 위치에 따라 경로 인자를 조정해야 할 수 있습니다.

## 라이선스
Apache-2.0
