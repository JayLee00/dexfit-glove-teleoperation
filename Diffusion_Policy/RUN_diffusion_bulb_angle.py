#!/usr/bin/env python3
"""
RUN_diffusion_bulb_angle.py
───────────────────────────────────────────────────────────────────────
학습된 Diffusion Policy 모델을 로드하여 실시간 ROS2 추론 및 HDF5 평가.

▶ 역할
    1. dp_bulb_best.pt + obs_norm.npz + act_norm.npz 로드
    2. 관찰 시퀀스 (obs_seq) 입력
    3. DDIM 10스텝 역방향 디노이징
    4. 출력 분리
         pred_action[..., :16]  → target_joint   (절대값, 역정규화 후 int 단위)
         pred_action[..., 16:]  → delta_bulb_angle (도, 역정규화 후)
    5. delta_bulb 누적 합산으로 target_bulb_angle 산출
         target_bulb_angle[k] = current_bulb_angle + Σ delta_bulb[0:k+1]
    6. Force Generator (delta_bulb 오차 기반, 1초 윈도우)
         delta_real_bulb_angle  = real_bulb(t) - real_bulb(t-1)
         delta_bulb_error       = Σ_1sec [pred_delta_bulb - delta_real_bulb]
         force_generator        = delta_bulb_error / 15 * DIP_GAIN * tac_on
         → clip [FORCE_MIN, FORCE_MAX] 후 DIP 관절에 가산
    7. 선형 인터폴레이션으로 부드러운 관절 이동

▶ ROS2 실행 (기본 모드)
  source install/setup.bash
  python3 RUN_diffusion_bulb_angle.py \\
      --model    dp_bulb_model/dp_bulb_best.pt \\
      --obs_norm dp_bulb_model/obs_norm.npz \\
      --act_norm dp_bulb_model/act_norm.npz

▶ HDF5 배치 평가
  python3 RUN_diffusion_bulb_angle.py \\
      --model   dp_bulb_model/dp_bulb_best.pt \\
      --obs_norm dp_bulb_model/obs_norm.npz \\
      --act_norm dp_bulb_model/act_norm.npz \\
      --hdf5    /path/to/test.hdf5 --demo 0

▶ 더미 단발 추론 테스트 (ROS2 없이 동작 확인)
  python3 RUN_diffusion_bulb_angle.py \\
      --model   dp_bulb_model/dp_bulb_best.pt \\
      --obs_norm dp_bulb_model/obs_norm.npz \\
      --act_norm dp_bulb_model/act_norm.npz \\
      --dummy

구독: hand/state/right (HandState), /bulb/angle (Float64)
발행: hand/target/right (HandTarget), /dp/debug (Float64MultiArray)
"""

import argparse
import math
import os
import sys
import threading
from collections import deque

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── ROS2 선택적 import ───────────────────────────────────────────────
try:
    import rclpy
    from rclpy.node import Node
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.callback_groups import ReentrantCallbackGroup
    from std_msgs.msg import Float64, Float64MultiArray
    HAS_ROS2 = True
except ImportError:
    HAS_ROS2 = False

try:
    from kistar_hand_ros2.msg import HandState, HandTarget
    HAS_HAND_MSG = True
except ImportError:
    HAS_HAND_MSG = False


# ══════════════════════════════════════════════════════════════════════
# 학습과 동일한 상수
# ══════════════════════════════════════════════════════════════════════
TACTILE_THRESH     = 1000
FINGERS            = 4
TACTILE_PER_FINGER = 15
OBS_DIM            = 32   # joint_pos(16) + kin(12) + tac_bin(4)  — bulb_angle 미포함
ACTION_DIM         = 17   # target_joint(16) + delta_bulb(1)
OBS_HORIZON        = 2
PRED_HORIZON       = 16
ACTION_STEPS       = 8
DIFF_STEPS         = 100
INFER_STEPS        = 10

# ── 로봇 핸드 16 joint 인덱스 (TUMI_Glove_Publisher.py 29-53 기준) ──
# 0-3: Thumb, 4-7: Index, 8-11: Middle, 12-15: Ring
joint_thumb_cmc_opposition, joint_thumb_cmc_abduction, joint_thumb_mcp, joint_thumb_ip = 0, 1, 2, 3
joint_index_mcp_abduction,  joint_index_mcp_flexion,   joint_index_pip, joint_index_dip  = 4, 5, 6, 7
joint_middle_mcp_abduction, joint_middle_mcp_flexion,  joint_middle_pip, joint_middle_dip = 8, 9, 10, 11
joint_ring_mcp_abduction,   joint_ring_mcp_flexion,    joint_ring_pip,   joint_ring_dip   = 12, 13, 14, 15

# DIP 관절: thumb_ip, index_dip, middle_dip, ring_dip
DIP_JOINT_INDICES = [joint_thumb_ip, joint_index_dip, joint_middle_dip, joint_ring_dip]  # [3, 7, 11, 15]

# ── Force Generator 파라미터 ────────────────────────────────────────
# force_generator = delta_bulb_angle_error / 15 * DIP_GAIN * tac_on
DIP_GAIN  = 500    # gain
FORCE_MIN = 0      # clip 하한 (양수만 허용 → 굴곡 증가 방향만)
FORCE_MAX = 500    # clip 상한

# Force generator on/off (False → 힘 보정 미적용, 정책 출력만 사용)
FORCE_GENERATOR_ENABLED = True

# ── 관절 한계 (TUMI_Glove_Publisher.py 동일) ───────────────────────
JOINT_LIMITS = []
for _i in range(16):
    if _i in (4, 8, 12):
        JOINT_LIMITS.append((-1000, 1000))
    elif _i == 1:
        JOINT_LIMITS.append((-4096, 4096))
    else:
        JOINT_LIMITS.append((0, 4096))


# ══════════════════════════════════════════════════════════════════════
# 네트워크 정의  (TRAIN 파일과 완전 동일 — 체크포인트 로딩에 필요)
# ══════════════════════════════════════════════════════════════════════
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freq = torch.exp(
            -math.log(10000)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / (half - 1)
        )
        emb = t.float()[:, None] * freq[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)  # (B, dim)


class ConvResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, cond_dim, kernel_size=3):
        super().__init__()
        pad = kernel_size // 2
        ng  = 8 if out_ch % 8 == 0 else (4 if out_ch % 4 == 0 else 1)
        self.conv1    = nn.Conv1d(in_ch,  out_ch, kernel_size, padding=pad)
        self.conv2    = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad)
        self.norm1    = nn.GroupNorm(ng, out_ch)
        self.norm2    = nn.GroupNorm(ng, out_ch)
        self.act      = nn.Mish()
        self.film     = nn.Linear(cond_dim, 2 * out_ch)
        self.shortcut = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, cond):
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = self.act(self.norm1(self.conv1(x)))
        h = h * (1 + scale[:, :, None]) + shift[:, :, None]
        h = self.act(self.norm2(self.conv2(h)))
        return h + self.shortcut(x)


class MLPObsEncoder(nn.Module):
    """관찰 인코더.

    [Shape]  (B, T_obs=2, OBS_DIM=32) → flatten → (B, 64) → (B, 256)
    """

    def __init__(self, obs_dim=OBS_DIM, obs_horizon=OBS_HORIZON, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim * obs_horizon, 256),
            nn.LayerNorm(256),
            nn.Mish(),
            nn.Linear(256, out_dim),
            nn.LayerNorm(out_dim),
            nn.Mish(),
        )

    def forward(self, obs):
        # obs: (B, T_obs, OBS_DIM) → (B, out_dim)
        return self.net(obs.flatten(1))


class ConditionalUnet1D(nn.Module):
    """1D U-Net 디노이저.

    [Shape 흐름]
      noisy_actions : (B, T_pred=16, action_dim=17)
      → permute     : (B, 17, 16)
      → stem        : (B, C0=64, 16)
      → Encoder(×2) + DS
      → Bottleneck
      → Decoder(×2) + US + skip
      → head        : (B, 17, 16)
      → permute     : (B, 16, 17)
    """

    def __init__(self, action_dim=ACTION_DIM, global_cond_dim=256,
                 time_emb_dim=128, channels=(64, 128, 256), kernel_size=3):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.Mish(),
            nn.Linear(time_emb_dim * 4, time_emb_dim),
        )
        cond_dim = time_emb_dim + global_cond_dim   # 384

        self.stem = nn.Conv1d(action_dim, channels[0], kernel_size,
                              padding=kernel_size // 2)

        n_down  = len(channels) - 1
        enc_in  = [channels[0]] + list(channels[:-2])
        enc_out = list(channels[:-1])
        self.enc_blocks = nn.ModuleList([
            ConvResBlock(enc_in[i], enc_out[i], cond_dim, kernel_size)
            for i in range(n_down)
        ])
        self.enc_ds = nn.ModuleList([
            nn.Conv1d(enc_out[i], enc_out[i], 4, stride=2, padding=1)
            for i in range(n_down)
        ])
        self.mid_blocks = nn.ModuleList([
            ConvResBlock(channels[-2], channels[-1], cond_dim, kernel_size),
            ConvResBlock(channels[-1], channels[-1], cond_dim, kernel_size),
        ])
        dec_us_in = list(reversed(channels[1:]))
        dec_skip  = list(reversed(channels[:-1]))
        dec_out   = list(reversed(channels[:-1]))
        self.dec_us = nn.ModuleList([
            nn.ConvTranspose1d(dec_us_in[i], dec_us_in[i], 4, stride=2, padding=1)
            for i in range(n_down)
        ])
        self.dec_blocks = nn.ModuleList([
            ConvResBlock(dec_us_in[i] + dec_skip[i], dec_out[i], cond_dim, kernel_size)
            for i in range(n_down)
        ])
        self.head = nn.Conv1d(channels[0], action_dim, kernel_size,
                              padding=kernel_size // 2)

    def forward(self, noisy_actions, timestep, global_cond):
        x     = noisy_actions.permute(0, 2, 1)           # (B, action_dim, T)
        t_emb = self.time_mlp(timestep)                   # (B, 128)
        cond  = torch.cat([t_emb, global_cond], dim=-1)   # (B, 384)

        x = self.stem(x)
        skips = []
        for block, ds in zip(self.enc_blocks, self.enc_ds):
            x = block(x, cond)
            skips.append(x)
            x = ds(x)
        for block in self.mid_blocks:
            x = block(x, cond)
        for us, block in zip(self.dec_us, self.dec_blocks):
            x    = us(x)
            skip = skips.pop()
            if x.shape[-1] != skip.shape[-1]:
                x = F.interpolate(x, size=skip.shape[-1], mode='nearest')
            x = torch.cat([x, skip], dim=1)
            x = block(x, cond)
        return self.head(x).permute(0, 2, 1)  # (B, T, action_dim)


# ══════════════════════════════════════════════════════════════════════
# DDPM 스케줄러 (DDIM 추론용)  ← 학습과 동일
# ══════════════════════════════════════════════════════════════════════
class DDPMScheduler:
    def __init__(self, num_steps=DIFF_STEPS):
        T = num_steps
        s = 0.008
        t = torch.arange(T + 1, dtype=torch.float64)
        f = torch.cos(((t / T + s) / (1.0 + s)) * math.pi / 2.0) ** 2
        alpha_bar      = (f / f[0]).float()
        betas          = (1 - alpha_bar[1:] / alpha_bar[:-1]).clamp(max=0.999)
        alphas         = 1.0 - betas
        alpha_bar      = torch.cumprod(alphas, dim=0)
        alpha_bar_prev = F.pad(alpha_bar[:-1], (1, 0), value=1.0)
        self.T              = T
        self.alpha_bar      = alpha_bar
        self.alpha_bar_prev = alpha_bar_prev
        self.sqrt_ab        = alpha_bar.sqrt()
        self.sqrt_1m_ab     = (1 - alpha_bar).sqrt()

    @torch.no_grad()
    def ddim_step(self, pred_noise, t_curr, t_prev, x_t):
        """DDIM 역방향 한 스텝 (eta=0, 결정적)."""
        dev     = x_t.device
        ab      = self.alpha_bar[t_curr].to(dev)
        ab_prev = (self.alpha_bar[t_prev].to(dev)
                   if t_prev >= 0 else torch.tensor(1.0, device=dev))
        x0_pred = (x_t - (1 - ab).sqrt() * pred_noise) / ab.sqrt()
        x0_pred = x0_pred.clamp(-3.0, 3.0)
        return ab_prev.sqrt() * x0_pred + (1 - ab_prev).sqrt() * pred_noise

    def get_infer_timesteps(self, n_steps=INFER_STEPS):
        step = max(1, self.T // n_steps)
        return list(range(self.T - 1, -1, -step))[:n_steps]


# ══════════════════════════════════════════════════════════════════════
# 정규화 로더
# ══════════════════════════════════════════════════════════════════════
class Normalizer:
    """Z-score 정규화/역정규화."""

    @classmethod
    def load(cls, path: str):
        obj = object.__new__(cls)
        d = np.load(path)
        obj.mean = d['mean'].astype(np.float32)  # (F,)
        obj.std  = d['std'].astype(np.float32)   # (F,)
        return obj

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def denormalize(self, x: np.ndarray) -> np.ndarray:
        return x * self.std + self.mean

    def to_torch(self, device='cpu'):
        return (
            torch.from_numpy(self.mean).to(device),
            torch.from_numpy(self.std).to(device),
        )


# ══════════════════════════════════════════════════════════════════════
# 추론 엔진
# ══════════════════════════════════════════════════════════════════════
class BulbDiffusionRunner:
    """학습된 Diffusion Policy를 로드하여 추론.

    사용 예시:
        runner = BulbDiffusionRunner(
            model_path    = 'dp_bulb_model/dp_bulb_best.pt',
            obs_norm_path = 'dp_bulb_model/obs_norm.npz',
            act_norm_path = 'dp_bulb_model/act_norm.npz',
        )
        result = runner.infer(obs_seq_np, current_bulb_angle=120.0)
        # result['target_joint']       (T_exec=8, 16)
        # result['delta_bulb']         (T_exec=8,)
        # result['target_bulb_angle']  (T_exec=8,)
    """

    def __init__(
        self,
        model_path:    str,
        obs_norm_path: str,
        act_norm_path: str,
        device:        str = 'auto',
        infer_steps:   int = INFER_STEPS,
        action_steps:  int = ACTION_STEPS,
    ):
        self.device = torch.device(
            ('cuda' if torch.cuda.is_available() else 'cpu')
            if device == 'auto' else device
        )
        self.infer_steps  = infer_steps
        self.action_steps = action_steps

        # ── 체크포인트 로드 ──────────────────────────────────────────
        ckpt = torch.load(model_path, map_location=self.device)

        obs_dim     = ckpt.get('obs_dim',      OBS_DIM)      # 32
        action_dim  = ckpt.get('action_dim',   ACTION_DIM)   # 17
        obs_horizon = ckpt.get('obs_horizon',  OBS_HORIZON)
        pred_horizon= ckpt.get('pred_horizon', PRED_HORIZON)
        diff_steps  = ckpt.get('diff_steps',   DIFF_STEPS)

        self.obs_horizon  = obs_horizon
        self.pred_horizon = pred_horizon
        self.action_dim   = action_dim

        print(f"[RUNNER] checkpoint: epoch={ckpt.get('epoch','-')}  "
              f"val_loss={ckpt.get('val_loss', 0):.5f}")
        print(f"[RUNNER] obs_dim={obs_dim}  action_dim={action_dim}  "
              f"T_obs={obs_horizon}  T_pred={pred_horizon}")

        # ── 모델 복원 ────────────────────────────────────────────────
        self.obs_encoder = MLPObsEncoder(
            obs_dim=obs_dim, obs_horizon=obs_horizon, out_dim=256
        ).to(self.device)
        self.noise_pred_net = ConditionalUnet1D(
            action_dim=action_dim, global_cond_dim=256,
            time_emb_dim=128, channels=(64, 128, 256), kernel_size=3,
        ).to(self.device)

        self.obs_encoder.load_state_dict(ckpt['obs_encoder'])
        self.noise_pred_net.load_state_dict(ckpt['noise_pred_net'])
        self.obs_encoder.eval()
        self.noise_pred_net.eval()

        # ── 정규화 파라미터 ──────────────────────────────────────────
        self.obs_norm = Normalizer.load(obs_norm_path)
        self.act_norm = Normalizer.load(act_norm_path)

        # ── 스케줄러 ─────────────────────────────────────────────────
        self.scheduler = DDPMScheduler(diff_steps)

        # act_norm 상세 출력 (joint vs delta_bulb 통계 확인)
        print(f"[RUNNER] act_norm  joint_std~{self.act_norm.std[:16].mean():.2f}  "
              f"delta_bulb_std={self.act_norm.std[16]:.4f}")

    @torch.no_grad()
    def infer(
        self,
        obs_seq: np.ndarray,
        current_bulb_angle: float = 0.0,
    ) -> dict:
        """단발 추론.

        Args:
            obs_seq (np.ndarray):
                shape = (T_obs=2, OBS_DIM=32)  — 비정규화 원시 값
                구성 : [joint_pos(16) | kinesthetic(12) | tac_binary(4)]
                       (bulb_angle 미포함 — 액션 delta 로만 사용)
            current_bulb_angle (float):
                현재 전구 절대 각도 (도).
                delta 누적 합산의 기준점으로 사용.

        Returns:
            dict:
                'target_joint'      : (T_exec=8, 16) float32  — 목표 관절각 (역정규화)
                'delta_bulb'        : (T_exec=8,)   float32  — 스텝별 delta (역정규화, 도)
                'target_bulb_angle' : (T_exec=8,)   float32  — 누적 target 각도 (도)
                'full_target_joint' : (T_pred=16, 16) — 전체 예측 (참조용)
                'full_delta_bulb'   : (T_pred=16,)   — 전체 예측 (참조용)
        """
        obs_dim_ckpt = self.obs_norm.mean.shape[0]   # 체크포인트의 실제 obs_dim (32)
        assert obs_seq.shape == (self.obs_horizon, obs_dim_ckpt), \
            (f"obs_seq shape 불일치: 기대 ({self.obs_horizon}, {obs_dim_ckpt}), "
             f"실제 {obs_seq.shape}")

        # ── 관찰 전처리 ─────────────────────────────────────────────
        obs_norm  = self.obs_norm.normalize(obs_seq.astype(np.float32))
        obs_t     = torch.from_numpy(obs_norm).unsqueeze(0).to(self.device)
        # Shape: (1, T_obs=2, OBS_DIM=32)

        # ── 조건 벡터 생성 ──────────────────────────────────────────
        global_cond = self.obs_encoder(obs_t)   # (1, 256)

        # ── DDIM 역방향 디노이징 ─────────────────────────────────────
        x_t = torch.randn(
            1, self.pred_horizon, self.action_dim,
            device=self.device,
        )

        timesteps = self.scheduler.get_infer_timesteps(self.infer_steps)

        for i, t_curr in enumerate(timesteps):
            t_prev = timesteps[i + 1] if i + 1 < len(timesteps) else -1
            t_tensor = torch.tensor([t_curr], dtype=torch.long, device=self.device)
            pred_noise = self.noise_pred_net(x_t, t_tensor, global_cond)
            x_t = self.scheduler.ddim_step(pred_noise, t_curr, t_prev, x_t)

        # ── 정규화 역변환 ────────────────────────────────────────────
        pred_norm = x_t.squeeze(0).cpu().numpy()         # (16, 17)
        pred_raw  = self.act_norm.denormalize(pred_norm)  # (16, 17) 원래 단위

        # ── 출력 분리 ────────────────────────────────────────────────
        full_target_joint = pred_raw[:, :16]              # (16, 16)
        full_delta_bulb   = pred_raw[:, 16].flatten()     # (16,)

        # ── T_exec 만큼 잘라 실행 분 추출 ───────────────────────────
        T_exec        = min(self.action_steps, self.pred_horizon)
        target_joint  = full_target_joint[:T_exec]        # (8, 16)
        delta_bulb    = full_delta_bulb[:T_exec]          # (8,)

        # ── target_bulb_angle 산출 ───────────────────────────────────
        cumsum_delta       = np.cumsum(delta_bulb)
        target_bulb_angle  = current_bulb_angle + cumsum_delta  # (8,)

        return {
            'target_joint':       target_joint.astype(np.float32),
            'delta_bulb':         delta_bulb.astype(np.float32),
            'target_bulb_angle':  target_bulb_angle.astype(np.float32),
            'full_target_joint':  full_target_joint.astype(np.float32),
            'full_delta_bulb':    full_delta_bulb.astype(np.float32),
        }


# ══════════════════════════════════════════════════════════════════════
# 유틸
# ══════════════════════════════════════════════════════════════════════
def clamp_joint(idx: int, value: float) -> int:
    lo, hi = JOINT_LIMITS[idx]
    return int(max(lo, min(hi, round(value))))


# ══════════════════════════════════════════════════════════════════════
# ROS2 노드
# ══════════════════════════════════════════════════════════════════════
class BulbDiffusionRunnerNode(Node):
    """Bulb Diffusion Policy 추론 + Force Generator (delta_bulb 오차 기반) + 인터폴레이션.

    Force Generator 알고리즘
    ─────────────────────────
    매 틱:
        delta_real_bulb    = real_bulb_angle(t) - real_bulb_angle(t-1)
        delta_pred_per_tick = 현재 실행 중인 액션의 predicted delta_bulb / interp_steps
        error              = delta_pred_per_tick - delta_real_bulb

    1초 슬라이딩 윈도우:
        delta_bulb_angle_error = Σ error  (최근 1초 이내 틱)

    손가락별 force_generator (4개):
        fg[i] = clip( delta_bulb_angle_error / 15 * DIP_GAIN * tac_on[i],
                      FORCE_MIN, FORCE_MAX )

    DIP 관절에 가산:
        target[joint_thumb_ip]   += fg[0]
        target[joint_index_dip]  += fg[1]
        target[joint_middle_dip] += fg[2]
        target[joint_ring_dip]   += fg[3]
    """

    def __init__(self, runner: 'BulbDiffusionRunner', args):
        super().__init__('bulb_diffusion_runner')

        self.runner = runner
        self.args   = args
        self.device = runner.device

        self._lock        = threading.Lock()
        self._joint_pos   = np.zeros(16, dtype=np.float32)
        self._kinesthetic = np.zeros(12, dtype=np.float32)
        self._tactile     = np.zeros(60, dtype=np.int16)
        self._bulb_angle  = 0.0
        self._prev_bulb_angle = None
        self._hand_ready  = False

        # 관찰 버퍼 (최근 T_obs 스텝 유지)
        self._obs_buf = deque(maxlen=runner.obs_horizon)

        # 액션 버퍼 — 각 엔트리: (joint_target: np.ndarray(16,), delta_bulb_pred: float)
        self._act_buf = deque()

        # 인터폴레이션
        self._interp_target     = None   # (16,) float32
        self._interp_delta_pred = 0.0    # 현재 interp 대상 액션의 예측 delta_bulb
        self._interp_index      = 0

        # Force generator — 1초 슬라이딩 윈도우 (timestamp_sec, error) 쌍 저장
        self._error_window = deque()

        self._tick_cnt   = 0
        self._start_time = self.get_clock().now()

        cb   = ReentrantCallbackGroup()
        side = args.hand_side

        self.create_subscription(
            HandState, f'hand/state/{side}',
            self._cb_hand_state, 10, callback_group=cb)
        self.create_subscription(
            Float64, '/bulb/angle',
            self._cb_bulb_angle, 10, callback_group=cb)

        self._target_pub = self.create_publisher(HandTarget, f'hand/target/{side}', 10)
        self._debug_pub  = self.create_publisher(Float64MultiArray, '/dp/debug', 10)

        self.create_timer(1.0 / args.control_hz, self._control_tick)

        self.get_logger().info("=" * 60)
        self.get_logger().info("  Bulb Diffusion Runner 시작 (force: delta_bulb error)")
        self.get_logger().info(f"  hand_side     : {args.hand_side}")
        self.get_logger().info(f"  control_hz    : {args.control_hz} Hz  "
                               f"movement_duration: {args.movement_duration} s")
        self.get_logger().info(f"  DIP_GAIN      : {DIP_GAIN}  "
                               f"force clip [{FORCE_MIN}, {FORCE_MAX}]")
        self.get_logger().info(f"  force_gen     : {'ON' if FORCE_GENERATOR_ENABLED else 'OFF'} "
                               f"(상단 FORCE_GENERATOR_ENABLED)")
        self.get_logger().info(f"  interp_steps  : {args.interp_steps}")
        self.get_logger().info(f"  action_steps  : {args.action_steps}")
        self.get_logger().info(f"  infer_steps   : {args.infer_steps} (DDIM)")
        self.get_logger().info("=" * 60)

    # ── 콜백 ──────────────────────────────────────────────────────────
    def _cb_hand_state(self, msg: HandState):
        with self._lock:
            self._joint_pos[:]   = np.array(msg.joint_positions,    dtype=np.float32)
            self._kinesthetic[:] = np.array(msg.kinesthetic_sensors, dtype=np.float32)
            self._tactile[:]     = np.array(msg.tactile_sensors,     dtype=np.int16)
            self._hand_ready     = True

    def _cb_bulb_angle(self, msg: Float64):
        with self._lock:
            self._bulb_angle = msg.data

    # ── 관찰 벡터 구성 ────────────────────────────────────────────────
    def _make_obs(self, joint_pos, kinesthetic, tactile) -> np.ndarray:
        """현재 센서값 → obs (OBS_DIM=32,) float32."""
        tac_bin = (
            tactile.reshape(FINGERS, TACTILE_PER_FINGER)
                   .max(axis=1) > TACTILE_THRESH
        ).astype(np.float32)
        return np.concatenate([joint_pos, kinesthetic, tac_bin])

    def _get_obs_seq(self) -> np.ndarray:
        """버퍼에서 (T_obs, OBS_DIM) 시퀀스 반환. 부족하면 첫 값으로 패딩."""
        obs_dim = self.runner.obs_norm.mean.shape[0]
        buf = list(self._obs_buf)
        while len(buf) < self.runner.obs_horizon:
            buf.insert(0, buf[0] if buf else np.zeros(obs_dim, dtype=np.float32))
        return np.stack(buf, axis=0)   # (T_obs, OBS_DIM)

    # ── 제어 틱 ───────────────────────────────────────────────────────
    def _control_tick(self):
        self._tick_cnt += 1

        with self._lock:
            if not self._hand_ready:
                elapsed = (self.get_clock().now() - self._start_time).nanoseconds / 1e9
                if self._tick_cnt % (self.args.control_hz * 3) == 0:
                    self.get_logger().warn(
                        f"⚠ hand/state/{self.args.hand_side} 미수신 ({elapsed:.0f}s 경과)"
                    )
                return

            joint_pos   = self._joint_pos.copy()
            kinesthetic = self._kinesthetic.copy()
            tactile     = self._tactile.copy()
            bulb_angle  = self._bulb_angle

        now_sec = self.get_clock().now().nanoseconds / 1e9

        # ── 관찰 업데이트 ────────────────────────────────────────────
        obs = self._make_obs(joint_pos, kinesthetic, tactile)
        self._obs_buf.append(obs)

        # ── 재추론: 액션 버퍼가 비었을 때만 ─────────────────────────
        if not self._act_buf:
            obs_seq = self._get_obs_seq()
            try:
                result = self.runner.infer(obs_seq, current_bulb_angle=bulb_angle)
            except Exception as e:
                self.get_logger().error(f"추론 오류: {e}")
                return

            target_joints = result['target_joint']   # (T_exec, 16)
            delta_bulbs   = result['delta_bulb']     # (T_exec,)

            for j_tgt, d_bulb in zip(target_joints, delta_bulbs):
                self._act_buf.append((j_tgt.copy(), float(d_bulb)))

        # ── 인터폴레이션: 다음 정책 타겟 필요 시 pop ────────────────
        interp_steps = max(1, self.args.interp_steps)
        if self._interp_target is None or self._interp_index >= interp_steps:
            if not self._act_buf:
                return
            j_tgt, d_pred           = self._act_buf.popleft()
            self._interp_target     = j_tgt.astype(np.float32)
            self._interp_delta_pred = d_pred
            self._interp_index      = 0

        # ── 현재 위치 → 정책 타겟 선형 보간 ────────────────────────
        t_frac = min(1.0, (self._interp_index + 1) / interp_steps)
        target = joint_pos + (self._interp_target - joint_pos) * t_frac  # (16,) float32
        self._interp_index += 1

        # ── Real delta_bulb 계산 (이전 틱 대비) ─────────────────────
        delta_real = 0.0
        if self._prev_bulb_angle is not None:
            delta_real = bulb_angle - self._prev_bulb_angle
        self._prev_bulb_angle = bulb_angle

        # ── 1초 슬라이딩 윈도우 error 누적 ──────────────────────────
        # delta_pred_per_tick: 현재 액션 단계의 예측 delta를 interp_steps 로 분배
        delta_pred_per_tick = self._interp_delta_pred / interp_steps
        error_this_tick     = delta_pred_per_tick - delta_real

        self._error_window.append((now_sec, error_this_tick))
        # 1초 이상 된 항목 제거
        while self._error_window and (now_sec - self._error_window[0][0]) > 1.0:
            self._error_window.popleft()

        delta_bulb_angle_error = sum(e for _, e in self._error_window)

        # ── 손가락별 접촉 (tac_on) ──────────────────────────────────
        tac_max = tactile.reshape(FINGERS, TACTILE_PER_FINGER).max(axis=1)
        tac_on  = (tac_max > TACTILE_THRESH).astype(np.float32)   # (4,)

        # ── Force Generator ──────────────────────────────────────────
        # force_generator = delta_bulb_angle_error / 15 * DIP_GAIN * tac_on
        # clip: [FORCE_MIN, FORCE_MAX]  (양수만 허용 → 굴곡 증가 방향)
        fg_list = []
        for fi in range(FINGERS):
            fg_raw = delta_bulb_angle_error / 15.0 * DIP_GAIN * tac_on[fi]
            if FORCE_GENERATOR_ENABLED:
                fg = float(np.clip(fg_raw, FORCE_MIN, FORCE_MAX))
            else:
                fg = 0.0
            fg_list.append(fg)

        # DIP 관절에 force 가산
        for fi, joint_idx in enumerate(DIP_JOINT_INDICES):
            target[joint_idx] += fg_list[fi]

        # ── 관절 한계 클램프 & 발행 ─────────────────────────────────
        clamped = [clamp_joint(i, target[i]) for i in range(16)]

        msg_out = HandTarget()
        msg_out.joint_targets     = clamped
        msg_out.movement_duration = self.args.movement_duration
        msg_out.hand_id           = 0   # Hand_R
        self._target_pub.publish(msg_out)

        # ── 디버그 발행 ──────────────────────────────────────────────
        dbg = Float64MultiArray()
        dbg.data = [
            float(delta_bulb_angle_error),           # 1초 윈도우 오차 합
            float(delta_pred_per_tick),              # 이번 틱 예측 delta
            float(delta_real),                       # 이번 틱 실제 delta
            float(bulb_angle),                       # 현재 전구 각도
            float(tac_on[0]), float(tac_on[1]),
            float(tac_on[2]), float(tac_on[3]),
            float(fg_list[0]), float(fg_list[1]),    # 손가락별 force
            float(fg_list[2]), float(fg_list[3]),
            float(len(self._act_buf)),               # 남은 액션 수
            float(len(self._error_window)),          # 윈도우 크기
        ]
        self._debug_pub.publish(dbg)

        # ── 콘솔 로그 (1초마다) ─────────────────────────────────────
        if self._tick_cnt % self.args.control_hz == 0:
            delta_pos = [clamped[i] - int(joint_pos[i]) for i in range(16)]
            max_delta = max(abs(d) for d in delta_pos)
            self.get_logger().info(
                f"[TICK {self._tick_cnt:6d}] "
                f"bulb={bulb_angle:+6.1f}°  "
                f"err_sum={delta_bulb_angle_error:+7.3f}  "
                f"tac=[{int(tac_on[0])},{int(tac_on[1])},{int(tac_on[2])},{int(tac_on[3])}]  "
                f"fg=[{fg_list[0]:.0f},{fg_list[1]:.0f},{fg_list[2]:.0f},{fg_list[3]:.0f}]  "
                f"max_Δjoint={max_delta:.0f}  act_buf={len(self._act_buf)}  "
                f"tgt=[{','.join(str(v) for v in clamped[:4])}...]"
            )
            if max_delta < 5:
                self.get_logger().warn(
                    "  ↑ target ≈ current (Δ < 5). "
                    "모델 품질 또는 학습 데이터 확인 필요."
                )


# ══════════════════════════════════════════════════════════════════════
# HDF5 테스트 데이터로 배치 평가
# ══════════════════════════════════════════════════════════════════════
def _build_obs_from_hdf5(demo, t: int, obs_horizon: int) -> np.ndarray:
    """HDF5 demo 그룹에서 시각 t 의 관찰 시퀀스를 구성.

    Args:
        demo       : h5py 그룹 (demo_N)
        t          : 중심 타임스텝 (obs_seq = state[t-T_obs+1 : t+1])
        obs_horizon: T_obs

    Returns:
        obs_seq : (T_obs, OBS_DIM=32)  비정규화  — bulb_angle 미포함
    """
    jp  = demo['Real_hand_joint_pos'][:].astype(np.float32)   # (N,16)
    kin = demo['Real_hand_kinesthetic'][:].astype(np.float32) # (N,12)
    tac = demo['Real_hand_tactile'][:]                        # (N,60)
    N   = jp.shape[0]

    tac_bin = (
        tac.reshape(N, FINGERS, TACTILE_PER_FINGER).max(axis=2) > TACTILE_THRESH
    ).astype(np.float32)                                       # (N,4)

    state = np.concatenate([jp, kin, tac_bin], axis=1)        # (N, 32)

    t0 = max(0, t - obs_horizon + 1)
    window = state[t0: t + 1]

    if len(window) < obs_horizon:
        pad = np.repeat(window[:1], obs_horizon - len(window), axis=0)
        window = np.concatenate([pad, window], axis=0)

    return window   # (T_obs=2, 32)


def evaluate_on_hdf5(runner: BulbDiffusionRunner, hdf5_path: str,
                     demo_idx: int = 0, stride: int = 8,
                     verbose: bool = True) -> dict:
    """HDF5 파일의 특정 demo 에 대해 슬라이딩 추론 및 오차 계산."""
    with h5py.File(hdf5_path, 'r') as f:
        root = f.get('data', f)
        demo_key = f'demo_{demo_idx}'
        if demo_key not in root:
            raise KeyError(f"{demo_key} not found in {hdf5_path}")

        demo = root[demo_key]
        N    = demo['Real_hand_joint_pos'].shape[0]
        tgt  = demo['Real_hand_target'][:].astype(np.float32)
        bulb = demo['Real_bulb_angle'][:].astype(np.float32)

    delta_gt = np.empty(N, dtype=np.float32)
    delta_gt[:-1] = bulb[1:] - bulb[:-1]
    delta_gt[-1]  = delta_gt[-2] if N >= 2 else 0.0

    T_obs  = runner.obs_horizon
    T_exec = runner.action_steps

    joint_errors, bulb_errors, bulb_angle_errors = [], [], []

    with h5py.File(hdf5_path, 'r') as f:
        root = f.get('data', f)
        demo = root[f'demo_{demo_idx}']

        for t in range(T_obs - 1, N - T_exec, stride):
            obs_seq      = _build_obs_from_hdf5(demo, t, T_obs)
            current_bulb = float(bulb[t])

            result = runner.infer(obs_seq, current_bulb_angle=current_bulb)

            t_end = min(t + T_exec, N)
            T_k   = t_end - t

            gt_joint       = tgt[t: t_end]
            gt_delta_bulb  = delta_gt[t: t_end]
            gt_bulb_target = bulb[t: t_end]

            pred_joint = result['target_joint'][:T_k]
            pred_delta = result['delta_bulb'][:T_k]
            pred_bulb  = result['target_bulb_angle'][:T_k]

            joint_errors.append(np.abs(pred_joint - gt_joint).mean())
            bulb_errors.append(np.abs(pred_delta - gt_delta_bulb).mean())
            bulb_angle_errors.append(np.abs(pred_bulb - gt_bulb_target).mean())

            if verbose and len(joint_errors) % 50 == 1:
                print(
                    f"  t={t:4d}  "
                    f"joint_mae={joint_errors[-1]:7.2f}  "
                    f"delta_bulb_mae={bulb_errors[-1]:6.3f}°  "
                    f"bulb_angle_mae={bulb_angle_errors[-1]:6.3f}°"
                )

    results = {
        'joint_mae':       float(np.mean(joint_errors)),
        'bulb_mae':        float(np.mean(bulb_errors)),
        'bulb_angle_mae':  float(np.mean(bulb_angle_errors)),
        'n_windows':       len(joint_errors),
    }
    print("\n[EVAL RESULT]")
    print(f"  windows        : {results['n_windows']}")
    print(f"  joint MAE      : {results['joint_mae']:.3f} (raw units)")
    print(f"  delta_bulb MAE : {results['bulb_mae']:.4f} °/step")
    print(f"  bulb_angle MAE : {results['bulb_angle_mae']:.3f} °")
    return results


# ══════════════════════════════════════════════════════════════════════
# CLI 진입점
# ══════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description='RUN — Bulb Diffusion 추론 (ROS2 실행 / HDF5 평가 / 더미 테스트)',
        formatter_class=argparse.RawTextHelpFormatter,
    )
    # ── 공통 ──────────────────────────────────────────────────────────
    parser.add_argument('--model',    required=True,  help='dp_bulb_best.pt 경로')
    parser.add_argument('--obs_norm', required=True,  help='obs_norm.npz 경로')
    parser.add_argument('--act_norm', required=True,  help='act_norm.npz 경로')
    parser.add_argument('--device',   default='auto', help='cpu / cuda / auto')

    # ── 모드 선택 (기본: ROS2) ────────────────────────────────────────
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument('--hdf5',  default=None,
                          help='HDF5 파일 경로 → 배치 평가 모드')
    mode_grp.add_argument('--dummy', action='store_true',
                          help='더미 데이터로 단발 추론 테스트 (ROS2 없이)')

    # ── HDF5 평가 옵션 ────────────────────────────────────────────────
    parser.add_argument('--demo',       type=int, default=0,
                        help='평가할 demo 번호 (기본 0)')
    parser.add_argument('--stride',     type=int, default=ACTION_STEPS,
                        help=f'HDF5 추론 stride (기본 {ACTION_STEPS})')
    parser.add_argument('--no_verbose', action='store_true')

    # ── ROS2 실행 옵션 ────────────────────────────────────────────────
    parser.add_argument('--hand_side',         default='right')
    parser.add_argument('--control_hz',        type=int,   default=50,
                        help='초당 타겟 전송 횟수 (기본 50)')
    parser.add_argument('--movement_duration', type=float, default=0.1,
                        help='한 타겟당 이동 시간(초) (기본 0.1)')
    parser.add_argument('--interp_steps',      type=int,   default=5,
                        help='한 정책 타겟을 몇 틱에 걸쳐 선형 보간 (기본 5)')
    parser.add_argument('--action_steps',      type=int,   default=ACTION_STEPS,
                        help=f'추론마다 실행할 액션 스텝 수 (기본 {ACTION_STEPS})')
    parser.add_argument('--infer_steps',       type=int,   default=INFER_STEPS,
                        help=f'DDIM 추론 스텝 수 (기본 {INFER_STEPS})')

    args, ros_args = parser.parse_known_args()

    # ── Runner 생성 ──────────────────────────────────────────────────
    runner = BulbDiffusionRunner(
        model_path    = args.model,
        obs_norm_path = args.obs_norm,
        act_norm_path = args.act_norm,
        device        = args.device,
        infer_steps   = args.infer_steps,
        action_steps  = args.action_steps,
    )

    # ════════════════════════════════════════════════════════════════
    # 모드 1: HDF5 배치 평가
    # ════════════════════════════════════════════════════════════════
    if args.hdf5:
        print(f"\n[EVAL] {args.hdf5}  demo_{args.demo}")
        evaluate_on_hdf5(
            runner, args.hdf5,
            demo_idx=args.demo,
            stride=args.stride,
            verbose=not args.no_verbose,
        )
        return

    # ════════════════════════════════════════════════════════════════
    # 모드 2: 더미 단발 추론 테스트
    # ════════════════════════════════════════════════════════════════
    if args.dummy:
        print("\n[TEST] 더미 관찰로 단발 추론 실행...")
        obs_dim_ckpt = runner.obs_norm.mean.shape[0]
        dummy_obs = np.zeros((OBS_HORIZON, obs_dim_ckpt), dtype=np.float32)

        result = runner.infer(dummy_obs, current_bulb_angle=120.0)

        print(f"\n[RESULT] target_joint  shape={result['target_joint'].shape}")
        print(f"         target_joint[0] = {result['target_joint'][0]}")
        print(f"\n[RESULT] delta_bulb   shape={result['delta_bulb'].shape}")
        print(f"         delta_bulb = {result['delta_bulb']}")
        print(f"\n[RESULT] target_bulb_angle shape={result['target_bulb_angle'].shape}")
        print(f"         target_bulb_angle = {result['target_bulb_angle']}")
        print(
            f"\n전구 각도 누적 예측:\n"
            f"  현재: 120.00°\n"
            + "\n".join(
                f"  step {k+1}: {result['target_bulb_angle'][k]:.3f}°  "
                f"(Δ={result['delta_bulb'][k]:+.3f}°)"
                for k in range(len(result['delta_bulb']))
            )
        )
        return

    # ════════════════════════════════════════════════════════════════
    # 모드 3: ROS2 실행 (기본 모드)
    # ════════════════════════════════════════════════════════════════
    if not HAS_ROS2:
        print("[ERROR] rclpy를 찾을 수 없습니다.")
        print("        source install/setup.bash 후 재실행하거나")
        print("        --dummy 또는 --hdf5 옵션으로 대신 실행하세요.")
        sys.exit(1)

    if not HAS_HAND_MSG:
        print("[ERROR] kistar_hand_ros2 메시지 import 실패.")
        print("        source install/setup.bash 후 재실행하세요.")
        sys.exit(1)

    rclpy.init(args=ros_args if ros_args else None)

    node = BulbDiffusionRunnerNode(runner, args)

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


if __name__ == '__main__':
    main()
