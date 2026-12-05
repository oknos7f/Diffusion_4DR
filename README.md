# Diffusion_4DR: 4D Imaging Radar-to-Camera Generation4

4D Imaging Radar Point Cloud(**RPC**)만을 조건 입력으로 사용하여 기하학적으로 정합된 1인칭 단안 카메라 이미지(**CAM**)를 생성하는 이미지 데이터 증강 연구입니다.

> **핵심 원칙**
> - **No LiDAR**: 본 연구에서는 LiDAR 점군(`velodyne`) 및 LiDAR 외부 보정(`calib`)을 일절 사용하지 않습니다.
> - **No Text Prompt**: Stable Diffusion 1.5의 텍스트 조건은 빈 문자열(`""`) 임베딩으로 고정하고, 4D Radar 투영 조건만 ControlNet으로 주입합니다.
> - **Frozen Base SD 1.5**: VAE(Encoder/Decoder)와 Base U-Net을 완전히 Freeze하고, `ControlNet`과 `RadarPhysicsConditioningAdapter`만 학습합니다.

---

## 1. TJ4DRadSet 데이터셋 분석 요약

`dataset/DATASET.md` 및 실제 파일 전수 확인 결과, TJ4DRadSet은 다음과 같은 구조와 물리적 특성을 가집니다.

| 항목 | 세부 사양 |
|---|---|
| 총 프레임 / 시퀀스 | 7,757 프레임 / 44 시퀀스 (`00` ~ `43`), 프레임 ID 6자리 (`{시퀀스 2자리}{프레임 4자리}`) |
| 4D Radar Point Cloud (RPC) | `dataset/TJ4DRadSet_Public1/TJ4DRadSet_4DRadar/training/velodyne/*.bin` (7,757개)<br>`float32`, 형상 `(N, 8)`: `[X, Y, Z, V_r, Range, Power, Alpha, Beta]`<br>프레임당 점 수: 93 ~ 7,871점 (중앙값 2,220점) |
| 4D Radar → Camera Calib | `dataset/TJ4DRadSet_Public1/TJ4DRadSet_4DRadar/training/calib/*.txt` (7,757개)<br>KITTI 7줄 형식 (`P2`, `R0_rect = I`, `Tr_velo_to_cam` = **4D Radar → Camera**)<br>**주의:** 외부 행렬이 시퀀스 묶음별로 2벌 존재 (`00~26` vs `27~43`) |
| Monocular Camera (CAM) | `1280 × 960` RGB PNG (7,757장, `fx=1110.42, fy=1110.32, cx=625.197, cy=462.072`)<br>수평 FOV ≈ 59.9°, 수직 FOV ≈ 46.7°<br>*(`TJ4DRadSet_Non_Public/NOTE.md`에 따라 중복 제거된 동일 카메라 PNG 경로 참조 — LiDAR 점군/보정은 코드 단에서 차단)* |
| 공식 Split (`ImageSets/`) | 시퀀스 단위 분할: `train.txt` 5,706프레임(33개 시퀀스), `val.txt`(=`test.txt`) 2,040프레임(11개 시퀀스), 미분류(객체 없음) 11프레임 |
| 카메라 시야 내 투영 점 분포 (200프레임 표본) | - `Z_cam (m)`: p5=12.9, p25=30.7, p50=63.8, p95=256.5<br>- `Power (dB)`: p5=5.26, p50=10.09, p99=21.48<br>- `V_r (m/s)` (상대 시선 속도, ego 미보상): p0.5=-17.53, p50=-7.35, p99.5=+1.36 |

---

## 2. 평가 샘플 격리 및 Data Leakage 방지

동일 장면(Scene) 내 인접 프레임이 Train/Val에 섞이는 Data Leakage를 원천 차단하기 위해, **시퀀스 단위로 2개 시퀀스(`seq 05`, `seq 37`)를 통째로 격리**했습니다.

| 구분 | 시퀀스 수 | 프레임 수 | 비고 |
|---|---|---|---|
| **Train** | 33개 | 5,706 | 공식 `ImageSets/train.txt` (Holdout 시퀀스 0% 포함) |
| **Validation** | 9개 | 1,669 | 공식 `ImageSets/val.txt`에서 `seq 05`, `seq 37` 완전 제외 (`00, 01, 10, 20, 23, 30, 31, 34, 41`) |
| **Evaluation Holdout** | 2개 (`05`, `37`) | 371 (대표 8개 추출) | **Train/Val 데이터 로더에서 완전 제외** |

- **선정 근거**:
  - `seq 05` (보정 그룹 `00~26`): 주간 도심 가로수길, 다수의 주정차/주행 차량, 명확한 차선 및 수목
  - `seq 37` (보정 그룹 `27~43`): 도심 다차로 교차로, 대형 트럭/밴/승용차/보행자/자전거, 횡단보도 및 건물
  - 두 보정 그룹(`00~26`, `27~43`)을 모두 검증하며, 강한 렌즈 플레어(`30, 31, 34`)나 정지·중복 프레임(`41`)을 피해 객체 위치 정합성 평가에 최적화된 장면을 선정했습니다.
- **격리 위치 (`dataset/samples/`)**: 원본을 유지한 채 8개 프레임(`050020`, `050070`, `050120`, `050170`, `370020`, `370065`, `370110`, `370155`)의 `.bin`(RPC)과 `.txt`(4D Radar Calib) 및 `manifest.json`을 복사했습니다.
- **Split 기록**: `outputs/splits/{train_ids.txt, val_ids.txt, split_summary.json}`에 자동 저장되며, 코드 내에서 Train/Val/Holdout 시퀀스 교집합이 공집합인지 매 실행마다 단언(assert)합니다.

---

## 3. 파이프라인 재설계 및 핵심 개선 사항

### 3.1. 4D Radar → 2D RGB 정밀 투영 (`src/dataset.py`)
기존 K-Radar의 4D 텐서 `(2, 256, 107, 37)` bin 단순 선형 매핑 및 스테레오 좌측 크롭(`2560×720 → 1280×720`) 로직을 전면 교체했습니다.

1. **좌표계 정렬 및 무손실(Zero-Drop) 원근 투영**:
   $$\mathbf{P}_{\text{cam}} = \mathbf{R}_{0,\text{rect}} \cdot \mathbf{Tr}_{\text{radar}\to\text{cam}} \cdot [X, Y, Z, 1]^T, \quad \mathbf{p}_{\text{img}} = \mathbf{P}_2 \cdot \mathbf{P}_{\text{cam}}$$
   - 각 시퀀스의 프레임별 `calib/*.txt`를 적용하여 `00~26` / `27~43` 외부 보정 차이를 정확히 반영합니다.
   - **일절 점 필터링 없음 (Zero-Drop Policy)**: 희소한 4D Radar 점군 정보를 최대한 보존하기 위해 거리 상·하한(`min_depth`, `max_depth`), SNR/Power 문턱치, CFAR, 멀티패스 노이즈 제거, 점 개수 제한(`num_points`)을 모두 적용하지 않습니다. 수학적 핀홀 투영이 가능한 카메라 전방(`Z_cam > 1e-6`)의 **모든 점(원거리 >350 m 및 내재적 멀티패스 반사 포함)**을 사용합니다.
   - 단안 CAM(`1280×960 → 512×512`)과 1:1 픽셀 중심 정합되도록 `(u + 0.5) * (512 / 1280) - 0.5`, `(v + 0.5) * (512 / 960) - 0.5`로 스케일링하며, 영상 경계 바로 바깥에 중심이 있더라도 가우시안 스플랫 반경이 캔버스(`[0, 511]`)와 겹치는 경계 점들까지 인바운드 마스킹(edge-piling 방지)으로 모두 반영합니다.
2. **물리 채널 매핑 (전 구간 비절단, 배경 0 분리)**:
   - **R (Power / SNR)**: 구간 선형 + 소프트 컴팬딩 `[0, 22] dB`에 85% 할당, 최대 `38 dB`까지 비절단 매핑 (`[0.15, 1.0] × 255`).
   - **G (Log-Nearness)**: `Z_cam` 전 구간(`0 m ~ 405 m`) 로그 근접도 (`[1.0, 0.10] × 255`). 근거리 차량·보행자는 밝게, 원거리(>350 m) 및 멀티패스 구조까지 포화 없이 표현합니다.
   - **B (Relative Radial Velocity `V_r`)**: `0 m/s = 0.5 (127.5)` 중심의 대칭 Piecewise-Linear + Soft-Companded 매핑(`v_knee=12 m/s`, `v_max=35 m/s → [0.05, 0.95] × 255`).
3. **원근 인지 깊이 정렬 스플래팅 (Perspective-Aware Painter's Gaussian Splatting)**:
   - 희소한 4D Radar 점군(~1,500–3,500점)이 ControlNet의 Strided Conv에서 소실되지 않도록 거리 구간별 반경(`Z < 25m: r=4`, `25~65m: r=3`, `Z ≥ 65m: r=2`)으로 가우시안 원형 스플래팅을 수행합니다.
   - 원거리→근거리 순(`-Z_cam`, 동거리 시 `Power` 오름차순)으로 렌더링하여 전경 차량이 후경 구조물을 정확히 가리도록 보장합니다.
   - 8개 평가 샘플의 실제 카메라 이미지 오버레이 대조 결과, 주정차 차량·대형 트럭·가로수·중앙 차로 영역이 픽셀 수준으로 정합됨을 확인했습니다.

### 3.2. Pinhole 기반 물리 조건 어댑터 (`src/models_arch/sd15_model.py`)
- 기존 `RadarPhysicsConditioningAdapter`에 하드코딩되어 있던 K-Radar 구면 격자(`Az [-53°, 53°]`, `El [-18°, 18°]`)를 제거하고, **TJ4DRadSet 카메라 내부 행렬 `P2` 기반 Pinhole Ray 기하학**으로 전면 교체했습니다.
- 3채널 투영 맵에서 12채널 물리 특징(원본 3ch + Pinhole 3D 좌표 단서 `X_c, Y_c, Z_norm` + 시선 방향 속도 성분 `vx_ray, vz_ray` + Nearness/Power Sobel 경계 기울기 + Radar 점유 마스크)을 추출하고, Zero-Initialized `1×1 Conv` 잔차로 ControlNet에 주입합니다.
- 추론 시 `DDIMScheduler` 및 결정론적 `seed` 배치 생성을 지원하여 동일 RPC에 대한 다중 시드 일관성(Consistency) 검증이 가능합니다.

### 3.3. 기존 코드 버그 수정 및 하드웨어 프로파일 최적화 (`src/trainer.py`, `hpo_runner.py`, `config.yaml`)
| 수정 항목 | 기존 문제 | 해결 내용 |
|---|---|---|
| LR 스케줄러 이름 오류 | `config.yaml`의 `"cosine_with_warmup"`이 `diffusers.optimization.SchedulerType`에서 `ValueError` 유발 | `"cosine"`으로 교정 + 방어적 정규화 추가 |
| LR Warmup 4배 지연 버그 | `Accelerate` 환경에서 `warmup_steps * grad_accum` 전달 + `sync_gradients` 단위 스텝으로 Warmup이 4배 지연 | `lr_scheduler`를 `sync_gradients`마다 정확히 1회 호출되도록 분리 |
| EMA / 체크포인트 누락 | `physics_adapter` 가중치가 EMA 및 `checkpoint-best` 로드에서 누락 | `FlexibleEMAModel`로 `controlnet` + `physics_adapter` 통합 추적 및 저장/복원 |
| 검증 Loss 분산 과다 | 매 Validation마다 임의 `(noise, timestep)` 샘플링으로 Loss 변동이 큼 | `torch.random.fork_rng` 기반 결정론적 검증 스코프로 apples-to-apples 비교 확보 |
| 매 스텝 CPU-GPU 동기화 | 매 micro-step `loss.detach().item()` 호출로 CUDA 파이프라인 버블 발생 | GPU 텐서 누적 후 `log_freq`/Epoch 종료 시점에만 `.item()` 전송 |
| `outputs/samples` 경로 미출력 | 기존에는 `outputs/sd15_controlnet/trial_x/`에만 저장 | 매 검증 및 종료 시 `outputs/samples/`에 8샘플 그리드·개별 이미지·다중 시드 일관성 그리드 저장 |
| 전처리 단일 스레드 병목 | 7,375프레임 2D 조건 맵 사전 캐싱이 단일 스레드로 순차 실행 | `ThreadPoolExecutor` 병렬화 (`precache_num_workers=8`, ~2배 이상 가속) |
| 원본 데이터셋 읽기 전용 보호 | 기존 코드는 `dataset/conditions_2d`에 직접 캐시 생성 | 워크스페이스 내부 `cache/conditions_2d` 및 `outputs/splits`에 저장하여 `dataset/` 원본 보존 |

### 3.4. 듀얼 하드웨어 프로파일: RTX 4080 SUPER (기본) vs RTX 4050 (`--local`)
기본 실행은 **RTX 4080 SUPER (16 GB VRAM)** 최대 처리량·정밀도 설정으로 동작하며, 로컬 **RTX 4050 (6 GB VRAM)** 에서 E2E 및 Smoke Test를 수행할 때만 `--local` 플래그를 사용합니다.

| 항목 | 기본 모드: RTX 4080 SUPER (16 GB) | `--local` 모드: RTX 4050 (6 GB) |
|---|---|---|
| 용도 | **전체 HPO 및 Full Training** | **로컬 E2E 검증 및 Smoke Test 전용** |
| `micro_batch_size` | `[2, 4]` | `1` (grad_accum=4) |
| 가중치 정밀도 (`bf16_weights`) | `false` (Frozen VAE/U-Net `bf16`, 학습 ControlNet/Adapter **`fp32` 마스터 가중치**) | `true` (전체 `bf16`, WDDM 스필링 방지) |
| `gradient_checkpointing` | `false` (재계산 없음, 최대 throughput) | `true` (6 GB VRAM 제약 대응) |
| Optimizer | PyTorch 네이티브 **`AdamW(fused=True)`** | `bitsandbytes` `AdamW8bit` |
| `vae_slicing` | `false` (배치 병렬 VAE 인코딩/디코딩) | `true` (피크 메모리 절감) |
| `eval_chunk_size` / `is_batch_size` | `8` / `8` (8샘플 1회 배치 생성) | `2` / `2` |
| `dataloader_num_workers` / `prefetch_factor` | `4` / `4` (`precache_num_workers: 8`) | `0` / `2` (`precache_num_workers: 4`) |
| `empty_cache_on_val` | `false` | `true` |

---

## 4. 검증 결과 (로컬 RTX 4050 `--local` E2E & Smoke Test)

### 4.1. E2E 파이프라인 검증 (`test_e2e.py --local`)
- 실행: `.venv\Scripts\python.exe test_e2e.py --local`
- 결과: **PASS** (24s)
  - Split 무결성: Train 5,706 (33 seqs) / Val 1,669 (9 seqs) / Holdout `['05', '37']` 교집합 0건
  - 파라미터 동결 확인: Frozen U-Net `0`, Frozen VAE `0`, Trainable ControlNet `361,279,120`, PhysicsAdapter `12,835`, Zero-Conv `max|w| = 0.0`
  - 1-Step Forward/Backward Loss `0.0432`, GradNormSum `0.0798`, Peak VRAM `3,482 MB`

### 4.2. CUDA Smoke Test (`hpo_runner.py --local`)
- 실행 환경: Windows / Python 3.14 / PyTorch `2.14.1+cu130` / **NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)**
- 설정: 1 Trial, 2 Epochs (Train 24 frames / Val 12 frames, `micro_bs=1`, `batch_size=4`, `grad_accum=4`, 총 12 optimizer steps, `bf16` + `AdamW8bit` + `DDIM 10 steps`)
- 실행 시간: `2m 32s` (정상 종료, Exit Code `0`)

| 단계 | Optimizer Step | Deterministic Val Loss (MSE) | Peak VRAM | 비고 |
|---|---:|---:|---:|---|
| Baseline (초기화) | 0 | `0.10202` | 4,636 MB | Zero-Conv 초기 상태 |
| Epoch 1 완료 | 6 | `0.10123` (-0.77%) | 4,636 MB | `checkpoint-best` 갱신, `step_000006_grid.png` 생성 |
| Epoch 2 완료 | 12 | **`0.10072`** (-1.27%) | 4,636 MB | `checkpoint-best` 갱신, `step_000012_grid.png` 및 다중 시드 일관성 그리드 생성 |

### 4.3. `outputs/samples` 생성 산출물
Smoke Test 완료 후 `outputs/samples/`에 다음 파일이 자동 생성됨을 확인했습니다:
- `conditions_grid.png`: 격리된 8개 평가 RPC의 512×512 2D 투영 조건 맵 (4×2 그리드, 무손실 Zero-Drop 투영)
- `step_000006_grid.png`, `step_000012_grid.png`, `latest_grid.png`: 학습 스텝별 8개 평가 RPC 생성 CAM (4×2 그리드)
- `{frame_id}.png` (`050020.png` ~ `370155.png`): 각 평가 RPC별 개별 생성 CAM 이미지
- `{frame_id}_consistency.png` 및 `consistency_grid.png`: 동일 RPC에 대해 독립 시드(`42, 123` / 기본 4080 SUPER는 `42, 123, 777`)로 생성한 `[2D Condition | Seed ...]` 비교 그리드

> **시각적 수렴 참고 사항 (ControlNet Sudden Convergence)**  
> `--local` Smoke Test는 파이프라인·CUDA 가속·Loss 감소·샘플 저장 검증 목적의 초단기 실행입니다. ControlNet은 Zero-Convolution 특성상 초기 수십 스텝에서는 Base SD 1.5의 비조건부 사전 분포가 우세하며, 실제 차량·도로·가로수 위치 정합성이 뚜렷하게 형성되는 수렴 구간(Sudden Convergence)에 도달하려면 **RTX 4080 SUPER에서 기본 모드(`--local` 없이)**로 Full Training(권장 3,000 ~ 7,000 steps)을 실행해야 합니다.

---

## 5. 실행 방법

### A. RTX 4080 SUPER (16 GB) — 기본 모드 (전체 학습 및 HPO)
```powershell
# 전체 HPO 및 Full Training (기본 4080 SUPER 프로파일)
.venv\Scripts\python.exe hpo_runner.py

# 단일 Trial 전체 학습만 실행
.venv\Scripts\python.exe hpo_runner.py --n-trials 1 --max-steps 7000 --val-freq 250

# 4080 SUPER E2E 파이프라인 점검
.venv\Scripts\python.exe test_e2e.py
```

### B. RTX 4050 (6 GB) — `--local` 모드 (E2E 및 Smoke Test 전용)
```powershell
# 로컬 E2E 파이프라인 검증 (6GB 메모리 절약 프로파일)
.venv\Scripts\python.exe test_e2e.py --local

# 로컬 CUDA Smoke Test (1 Trial, 2 Epochs, 약 2.5분)
.venv\Scripts\python.exe hpo_runner.py --local
```

### 학습 모니터링
```powershell
.venv\Scripts\tensorboard.exe --logdir outputs/sd15_controlnet
```
