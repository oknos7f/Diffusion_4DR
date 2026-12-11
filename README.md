# Diffusion_4DR: 4D Imaging Radar-to-Camera Generation

4D Imaging Radar Point Cloud(**RPC**)만을 입력으로 받아 기하학적으로 정합된 1인칭 단안 카메라 이미지(**CAM**)를 생성하는 Diffusion 기반 이미지 합성 프로젝트입니다.

> **핵심 연구 원칙**
> - **No LiDAR**: 학습·추론·평가 전 과정에서 LiDAR 점군 및 LiDAR 캘리브레이션 행렬을 일절 사용하지 않습니다.
> - **RPC-Only Inference**: 추론 시 텍스트 프롬프트 없이 오직 4D Radar 점군(`*.bin`)과 4D Radar→Camera 보정 행렬(`*.txt`)만 입력으로 사용합니다.
> - **Strict Frozen Base Model**: Base Stable Diffusion 1.5의 **VAE**와 **U-Net**은 100% 동결(`0 trainable params`) 상태를 유지하며, 외부 조건화 모듈과 ControlNet만 학습합니다.
> - **4:3 Native Aspect Ratio (`512×384`)**: 원본 카메라(`1280×960`, 4:3)의 종횡비를 왜곡 없이 보존합니다.
> - **Leak-Free Evaluation**: 시퀀스 단위 격리 원칙에 따라 Holdout(`seq 05`, `seq 37`)과 Validation(`9개 시퀀스`)을 Train과 완전히 분리합니다.

---

## 목차
1. [용어 설명 (Glossary)](#1-용어-설명-glossary)
2. [데이터셋 및 DataLoader 파일 명세](#2-데이터셋-및-dataloader-파일-명세)
3. [Baseline 아키텍처 및 레이어·차원 구조](#3-baseline-아키텍처-및-레이어차원-구조)
4. [RPC 전처리 및 Dual-Path 조건 주입 방식](#4-rpc-전처리-및-dual-path-조건-주입-방식)
5. [학습 대상 레이어 및 학습 특징](#5-학습-대상-레이어-및-학습-특징)
6. [학습 손실 함수 구성 및 수식 (Loss Functions)](#6-학습-손실-함수-구성-및-수식-loss-functions)
7. [모델 고도화 기법 (적용 근거 및 구현 방식)](#7-모델-고도화-기법-적용-근거-및-구현-방식)
8. [평가 지표 체계 및 수식 (Evaluation Metrics)](#8-평가-지표-체계-및-수식-evaluation-metrics)
9. [하이퍼파라미터 최적화(HPO) 및 Linux 실행 방법](#9-하이퍼파라미터-최적화hpo-및-linux-실행-방법)
10. [학습 결과(`outputs/`) 핵심 파일 위치 및 해석 방법](#10-학습-결과outputs-핵심-파일-위치-및-해석-방법)

---

## 1. 용어 설명 (Glossary)

| 용어 | 전체 명칭 / 의미 | 본 프로젝트에서의 역할 |
|---|---|---|
| **RPC** | 4D Imaging Radar Point Cloud | 각 점이 8차원 `[X, Y, Z, V_r, Range, Power, Alpha, Beta]`로 구성된 4D 레이더 점군 입력 |
| **CAM** | Monocular Camera Image | 차량 전방 `1280×960` RGB 카메라 영상(학습 정답 및 오프라인 평가 기준) |
| **VAE** | Variational Autoencoder (`AutoencoderKL`) | RGB 이미지(`3×384×512`)를 8배 압축된 잠재 공간(`4×48×64`)으로 인코딩·디코딩하는 동결 모듈 |
| **U-Net** | `UNet2DConditionModel` (SD 1.5) | 잠재 공간에서 노이즈 $\epsilon$을 예측하는 100% 동결 Base Diffusion 백본 |
| **ControlNet** | `ControlNetModel` | U-Net 인코더 가중치를 복사하고 Zero-Convolution으로 다중 해상도 공간 잔차를 U-Net에 주입하는 학습 모듈 |
| **Zero-Init / Zero-Conv** | 0-초기화 합성곱/선형 층 | 학습 시작 시점(Step 0) 출력을 정확히 `0.0`으로 만들어 사전학습 SD 1.5의 분포를 깨지 않고 점진적으로 조건을 학습하게 함 |
| **Cross-Attention** | 교차 어텐션 (`77×768`) | U-Net과 ControlNet 내부에서 전역 조건 토큰 시퀀스(`77`개, 각 `768`차원)를 참조하는 메커니즘 |
| **$V_r$ / $V_{\text{abs}}$** | 상대 시선 속도 / 절대 시선 속도 | $V_r$은 자차 이동이 섞인 원시 도플러 속도이며, $V_{\text{abs}} = V_r + \mathbf{u}^T \hat{\mathbf{v}}_{\text{ego}}$는 자차 속도를 보정한 실제 객체 시선 속도 |
| **RANSAC** | Random Sample Consensus | 정적 배경 점군의 도플러 방정식으로부터 LiDAR·IMU 없이 자차 속도 $\hat{\mathbf{v}}_{\text{ego}}$를 강건하게 추정하는 알고리즘 |
| **Porter-Duff Splatting** | 정규화 알파 합성 스플래팅 | 레이더 점을 2D 픽셀에 가우시안 커널로 투영할 때 외곽 Halo가 배경 `(0,0,0)`과 섞여 깊이·속도가 왜곡되는 현상을 차단하는 가중 정규화 합성 |
| **BEV PointPillars** | Bird's-Eye View 기둥 격자 인코더 | 3D 레이더 점군을 조감도 `32×32` 기둥(Pillar) 격자에 투영·집계해 광시야(`113°`) 장면 특징을 추출하는 인코더 |
| **Control-CFG & Rescale** | 조건부 Classifier-Free Guidance | 레이더 조건부 예측과 비조건부(Zero-Radar) 예측의 차분을 증폭(`s=2.5`)하고 표준편차 재조정(`0.7`)으로 과포화를 방지하는 추론 가이던스 |
| **Min-SNR-$\gamma$** | Minimum Signal-to-Noise Ratio Weighting | 타임스텝별 신호대잡음비(SNR)에 상한 $\gamma=5.0$을 둔 손실 가중치로, 타임스텝 간 그래디언트 충돌을 완화 |
| **Cycle-Consistency Loss** | 순환 일관성 보조 손실 | 저노이즈 스텝(`t≤250`) 1-step 복원 영상 $\hat{I}_0$을 동결 깊이·지각 교사 모델로 평가해 기하·객체 형태를 직접 감독하는 손실 |
| **EMA** | Exponential Moving Average | 학습 중 학습 파라미터의 지수 이동 평균을 유지해 추론 품질과 안정성을 높이는 가중치 추적 기법 |
| **Holdout** | 완전 격리 평가 시퀀스 | 학습과 검증에 단 한 번도 노출되지 않는 평가 전용 주행 시퀀스(`seq 05`, `seq 37`, 371프레임) |
| **E-Core** | 다축 오프라인 평가 체계 | 분포 사실성(`CMMD`, `FD-DINOv2`, `FID`), 기하 정합성(`RDC`, `ODA`), 제어력(`Multi-Seed`, `DR`, `Counterfactual`)을 종합 측정하는 평가 모듈 |
| **RDC / ODA / DR** | Radar Depth Consistency / Object Detection Alignment / Disentanglement Ratio | 각각 ① 레이더 깊이 vs 생성 영상 깊이 일치도, ② 생성 영상 내 객체 검출 정렬도, ③ 레이더 점유 기하 안정성 대비 비점유 외관 다양성 비율 |
| **HPO** | Hyperparameter Optimization | Optuna 기반 학습률·배치 크기·스케줄러 등 하이퍼파라미터 자동 탐색 절차 |

---

## 2. 데이터셋 및 DataLoader 파일 명세

### 2.1. TJ4DRadSet 개요 및 Leak-Free 분할
- **데이터셋**: TJ4DRadSet (도심 주행 4D Imaging Radar + 단안 카메라 페어, 총 **7,757프레임 / 44시퀀스** `00`~`43`)
- **프레임 ID 규칙**: 6자리 문자열 `{시퀀스 2자리}{프레임 4자리}` (예: `050020` = 시퀀스 `05`의 `20`번 프레임)
- **센서 제원**:
  - **4D Radar**: 방위각 시야 **113°**, 고도 시야 **45°**, 최대 탐지 거리 `400 m`, 프레임당 `93 ~ 7,871`점(중앙값 `2,220`점)
  - **Monocular Camera**: `1280 × 960` RGB PNG (4:3 비율, 수평 시야 `59.9°`, `fx=1110.42, fy=1110.32, cx=625.197, cy=462.072`)
  - **4D Radar → Camera 보정**: 시퀀스 그룹 A(`00~26`)와 그룹 B(`27~43`)의 2벌 외부 행렬(`Tr_velo_to_cam`)을 프레임별 캘리브레이션 파일에서 직접 로드

| Split | 시퀀스 수 | 프레임 수 | 포함 시퀀스 및 용도 |
|---|---:|---:|---|
| **Train** | 33 | **5,717** | `ImageSets/train.txt`(5,706) + 객체 라벨이 없는 유효 학습 프레임 11장(`seq 06, 38`) 포함 |
| **Validation** | 9 | **1,669** | `00, 01, 10, 20, 23, 30, 31, 34, 41` (검증 손실, HPO 목적 함수, E-Core Val 평가) |
| **Holdout** | 2 | **371** | `05, 37` (학습/검증 교집합 **0건** 단언 검증; E-Core 최종 평가 및 대표 8샘플 격리) |

### 2.2. DataLoader 및 평가 모듈이 불러오는 파일 형식과 상대 경로
프로젝트 루트(`/workspace2/dongmin/Diffusion_4DR`) 기준 상대 경로입니다.

| 자산 | 상대 경로 | 파일 형식 및 구조 | 로드 모듈 / 용도 |
|---|---|---|---|
| **4D Radar 점군 (RPC)** | `dataset/TJ4DRadSet_Public1/TJ4DRadSet_4DRadar/training/velodyne/{fid}.bin` | `float32` binary, reshape `(-1, 8)`: `[X, Y, Z, V_r, Range, Power, Alpha, Beta]` | `src/dataset.py` (`load_radar_point_cloud`) — 학습·검증·추론 입력 |
| **4D Radar → CAM 보정** | `dataset/TJ4DRadSet_Public1/TJ4DRadSet_4DRadar/training/calib/{fid}.txt` | KITTI 7줄 텍스트 (`P2` 3×4, `R0_rect` 3×3, `Tr_velo_to_cam` 3×4) | `src/dataset.py` (`load_kitti_calib`) — 3D→2D 핀홀 투영 |
| **카메라 이미지 (CAM)** | `dataset/TJ4DRadSet_Public1/TJ4DRadSet_Non_Public/training/image_2/{fid}.png`<br>*(미존재 시 `dataset/TJ4DRadSet_LiDAR/training/image_2/{fid}.png`에서 영상만 로드)* | `1280×960` RGB PNG → `384×512` Bicubic 리사이즈, `[-1, 1]` 정규화 텐서 `(3, 384, 512)` | `src/dataset.py` (`RadarCameraDataset`) — 학습 정답 및 평가 기준 *(LiDAR `.bin`/캘리브레이션 접근 코드 레벨 차단)* |
| **원본 Split 목록** | `dataset/TJ4DRadSet_Public1/TJ4DRadSet_4DRadar/ImageSets/{train.txt, val.txt}` | 줄당 6자리 프레임 ID 텍스트 | `src/dataset.py` (`build_tj4d_splits`) — Leak-Free 분할 생성 |
| **격리 대표 8샘플** | `dataset/samples/{fid}.bin`, `dataset/samples/{fid}.txt`, `dataset/samples/manifest.json` | Holdout `seq 05`(`050020, 050070, 050120, 050170`) & `seq 37`(`370020, 370065, 370110, 370155`) | `src/dataset.py` (`load_sample_conditions`) — 학습 중 시각화·Multi-Seed·4-Panel 진단 |
| **2D 조건 텐서 캐시** | `cache/conditions_s2_512x384/{fid}.npz` *(단일 프레임 기본)*<br>`cache/conditions_m2_k3_512x384/{fid}.npz` *(선택적 M2 다중 프레임)* | Compressed `.npz`: 키 `cond` (`float16`, `(8, 384, 512)`), `multiframe_k` (`int32`) | `hpo_runner.py` (`pre_process_conditions_2d`), `src/dataset.py` — 결정론적 고속 로딩 |
| **평가 전용 GT 라벨** | `dataset/TJ4DRadSet_Public2/label_2/{fid}.txt`<br>*(fallback: `.../TJ4DRadSet_4DRadar/training/label_2/{fid}.txt`)* | KITTI 15-컬럼 객체 라벨 (`Car, Truck, Cyclist, Pedestrian`, 2D/3D bbox) | `src/evaluator.py` (`load_cleaned_gt_boxes`) — **오직 오프라인 ODA 평가에만 사용(생성기 미전달)** |

---

## 3. Baseline 아키텍처 및 레이어·차원 구조

본 모델(`StableDiffusionControlNetRadarConditioned`, [src/models_arch/sd15_model.py](file:///workspace2/dongmin/Diffusion_4DR/src/models_arch/sd15_model.py))은 **Stable Diffusion 1.5 (`runwayml/stable-diffusion-v1-5`)**를 100% 동결 백본으로 삼고, 그 위에 **Local 2D ControlNet 경로**와 **Global 3D Cross-Attention 경로**를 결합한 Dual-Path 구조입니다.

### 3.1. 구성 모듈별 레이어 및 텐서 차원 명세

| 모듈 | 상태 | 파라미터 수 | 주요 레이어 구조 및 입출력 텐서 차원 |
|---|---|---:|---|
| **SD 1.5 VAE** (`AutoencoderKL`) | **Frozen** (`bf16`) | `83,653,863` (`0` trainable) | • Encoder: `(B, 3, 384, 512)` → 8× 다운샘플 → 잠재 텐서 `(B, 4, 48, 64)` (`× 0.18215`)<br>• Decoder: `(B, 4, 48, 64)` (`÷ 0.18215`) → `(B, 3, 384, 512)` |
| **SD 1.5 U-Net** (`UNet2DConditionModel`) | **Frozen** (`bf16`) | `859,520,964` (`0` trainable) | • 입력: `noisy_latents (B, 4, 48, 64)`, `timestep (B,)`, `encoder_hidden_states (B, 77, 768)`<br>• 채널 피라미드: `[320, 640, 1280, 1280]` (해상도 `48×64 → 24×32 → 12×16 → 6×8`)<br>• Cross-Attention 차원: `768`, 출력: 예측 노이즈 $\hat{\epsilon}$ `(B, 4, 48, 64)` |
| **RadarPhysicsConditioningAdapter** | **Trainable** (`fp32`) | `28,136` | • 입력 `(B, 8, 384, 512)` + 동적 유도 물리 채널 `8ch` = `(B, 16, 384, 512)`<br>• `Conv2d(16→48, k=3) → SiLU → Conv2d(48→48, k=3) → SiLU → ZeroConv 1×1(48→8)`<br>• 입력과의 잔차 합산 출력: `(B, 8, 384, 512)` |
| **ControlNet** (`ControlNetModel`) | **Trainable** (`fp32`) | `361,279,840` | • `controlnet_cond_embedding`: `Conv2d(8→16) → (16→16) → (16→32, s=2) → (32→32) → (32→96, s=2) → (96→96) → (96→256, s=2) → ZeroConv(256→320)` → `(B, 320, 48, 64)`<br>• U-Net 인코더 복사본 + 12개 Down-Block Zero-Conv 잔차 + 1개 Mid-Block Zero-Conv 잔차(`(B, 1280, 6, 8)`) |
| **Global3DRadarEncoder** | **Trainable** (`fp32`) | `5,838,784` | • 입력: `radar_points (B, 2048, 9)`, `radar_mask (B, 2048)`, `radar_stats (B, 16)`<br>• Masked PFN: `Linear(9→64) → LN → SiLU → Linear(64→64) → LN → SiLU`<br>• BEV Scatter(`32×32`): `[Max 64, Mean 64, Log-Density 1]` = `(B, 129, 32, 32)`<br>• BEV CNN: `Conv(129→128, s=2) → (128→256, s=2) → (256→384, s=2)` → `(B, 16, 384)`<br>• Global MLP: `[g_max 64, g_mean 64, stats 16]` (`144d`) → `Linear(144→384→8×384)` → `(B, 8, 384)`<br>• 2-Layer Pre-Norm Transformer(`24×384`, 6 heads, FFN `1152`) → `Zero-Init Linear(384→768)` → `(B, 24, 768)` |
| **Domain Prompt Tokens** (`domain_prompt_delta`) | **Trainable** (`fp32`) | `12,288` | • Zero-Init 학습 파라미터 `(1, 16, 768)` — 빈 CLIP 임베딩 `[1:17]` 위치에 잔차 합산 |
| **CycleConsistencyLossModule** *(학습 전용)* | **Frozen** (`bf16`) | `32,420,353` (`0` trainable) | • Frozen `Depth-Anything-V2-Small` + Frozen `VGG16 (relu1_2..relu4_3)` (`252×336` 평가; 추론 시 미로드) |

- **총 파라미터**: `1,310,333,875` (학습 시 교사 제외 `1,277,913,522`) 중 **학습 가능 파라미터는 `367,159,048`개**이며, Base SD 1.5(VAE + U-Net)는 **`0`개**로 완전 동결됩니다.

---

## 4. RPC 전처리 및 Dual-Path 조건 주입 방식

```mermaid
flowchart LR
    RPC["Raw 4D Radar RPC (N, 8)\nX, Y, Z, V_r, Range, Power, Alpha, Beta"] --> EGO["RANSAC Ego-Velocity\nv_ego, V_abs, Dynamic_Prob"]
    EGO -->|"Optional M2 (k>0)"| MF["Causal Doppler-ICP\nStatic Accumulation"]
    EGO --> P2D["Path A: Pinhole Projection\nNormalized Porter-Duff Splatting\n8ch Float (B, 8, 384, 512)"]
    MF -.-> P2D
    EGO --> P3D["Path B: Wide-FOV 113 deg\n3D Points (B,2048,9) + Stats (B,16)"]
    MF -.-> P3D

    P2D --> PA["RadarPhysicsConditioningAdapter\n16ch -> 48ch -> ZeroConv -> 8ch"]
    PA --> CN["Trainable ControlNet\n12 Down + 1 Mid Residuals"]

    EMPTY["Empty CLIP Embed (1, 77, 768)"] --> TOK["Cross-Attn Slot Assembly (B, 77, 768)\n[0]: BOS | [1:17]: Domain Tokens\n[17:41]: Global 3D Tokens | [41:77]: Base"]
    DOM["Domain Prompt Delta\nZero-Init (1, 16, 768)"] --> TOK
    P3D --> G3D["Global3DRadarEncoder\nBEV 32x32 + Transformer\nZero-Init (B, 24, 768)"]
    G3D --> TOK

    TOK -->|"Cross-Attention"| CN
    TOK -->|"Cross-Attention"| UNET["Frozen SD 1.5 U-Net (bf16)\nLatents (B, 4, 48, 64)"]
    CN -->|"Multi-scale Spatial Residuals"| UNET
    UNET -->|"DPM-Solver++ 15 steps\nControl-CFG s=2.5, Rescale=0.7"| VAED["Frozen VAE Decoder\nGen CAM (B, 3, 384, 512)"]
```

### 4.1. 단계별 RPC 물리 전처리 (`src/dataset.py`)
1. **RANSAC 자차 속도 추정 (`estimate_radar_ego_velocity`)**:
   - 정적 배경 점은 도플러 방정식 $V_{r,i} + \mathbf{u}_i^T \mathbf{v}_{\text{ego}} = 0$ ($\mathbf{u}_i = [X_i, Y_i, Z_i]^T / \text{Range}_i$)을 만족합니다.
   - 2-Point 평면 RANSAC(Power 가중 인라이어 점수, `inlier_thresh=0.45 m/s`, `80 iters`) + 3D Power-Weighted IRLS 정제(수직 $v_z$ 리지 감쇠)로 자차 속도 $\hat{\mathbf{v}}_{\text{ego}}$를 추정합니다.
   - 보상된 절대 시선 속도 $V_{\text{abs}, i} = V_{r, i} + \mathbf{u}_i^T \hat{\mathbf{v}}_{\text{ego}}$와 동적 객체 확률 $p_{\text{dyn}, i} = 1 - \exp(-V_{\text{abs}, i}^2 / 2\sigma_v^2)$ ($\sigma_v = 0.5\text{ m/s}$)을 산출합니다.
2. **비선형 물리 정규화 (전 구간 무클리핑)**:
   - `Power` (`0~38 dB`, knee `22 dB`) → `[0.15, 1.0]` 구간 선형+제곱근 매핑
   - `Log-Nearness` (`0~405 m`) → $0.10 + 0.90 \cdot (1 - \frac{\log(1+Z_{\text{cam}})}{\log(1+405)})$
   - `V_abs`, `V_r` (`-35~+35 m/s`, knee `12 m/s`) → `0 m/s = 0.5` 대칭 매핑(`[0.05, 0.95]`)
3. **Path A — 8채널 정규화 Porter-Duff 2D 투영 (`project_radar_to_multichannel`)**:
   - `P2 @ R0_rect @ Tr_velo_to_cam`으로 카메라 전방($Z_{\text{cam}} > 0$) 점을 `512×384` 격자에 투영합니다.
   - 거리 구간별 3단계 반경(근거리 `<25m`: `r=4`, 중거리 `25~65m`: `r=3`, 원거리 `≥65m`: `r=2`)으로 원거리→근거리 순 `np.bincount` 정규화 가중 누적 + Porter-Duff OVER 합성을 수행해 **8채널 무손실 Float 텐서 `(8, 384, 512)`**를 생성합니다:
     - `Ch 0`: `Power` · `Ch 1`: `Log-Nearness` · `Ch 2`: `V_abs` · `Ch 3`: `Dynamic_Prob` · `Ch 4`: `Splat_Confidence` · `Ch 5`: `Point_Density` · `Ch 6`: `Z_zero_flag` · `Ch 7`: `V_r`
4. **Path B — 광시야(`113°`) 3D 점군 및 장면 통계 추출 (`extract_global_3d_radar_features`)**:
   - 카메라 시야(`59.9°`) 밖 좌/우 영역까지 포함한 전체 점군에서 최대 `2,048`점의 **9채널 특징** `[x_norm, y_norm, z_norm, log_range, power_norm, v_abs_signed, dyn_prob, sin_az, dt_norm]`과 **16차원 전역 통계** `[v_ego(3), ego_speed, log_n_pts, frac_cam_fov, frac_dynamic, frac_z_zero, mean/p90_power, med/p90_log_range, left/center/right_wing_frac, near_frac]`를 추출합니다.
   - 평가 시에는 동적·고반사 점 우선 50% + 균등 스트라이드 50%로 결정론적 샘플링하며, 학습 시에는 랜덤 서브샘플링으로 정규화 효과를 얻습니다.

### 4.2. 모델 내부 조건 주입 및 Control-CFG
1. **Local 2D 공간 주입**: `RadarPhysicsConditioningAdapter`가 8채널 입력에 TJ4DRadSet 핀홀 광선 좌표(`x_cam, y_cam, z_norm`), 광선 분해 속도(`vx_ray, vz_ray`), Sobel 경계 기울기(`dn_du, dn_dv, dp_mag`) 8채널을 동적으로 결합(`16ch`)해 8채널 잔차를 계산한 뒤 ControlNet에 전달합니다. ControlNet은 이를 잠재 격자(`48×64`~`6×8`)의 13개 다중 스케일 잔차로 변환해 동결 U-Net의 skip-connection에 더합니다.
2. **Global 3D + Domain Cross-Attention 주입**: 빈 문자열 CLIP 임베딩(`(B, 77, 768)`)의 슬롯을 다음과 같이 조합해 ControlNet과 동결 U-Net의 모든 Cross-Attention 층에 주입합니다:
   - `[0]`: BOS 토큰(고정) · `[1:17]`: `domain_prompt_delta` (16 토큰) · `[17:41]`: `Global3DRadarEncoder` 출력 (24 토큰) · `[41:77]`: 기본 패딩 토큰
3. **Joint Condition Dropout & Control-CFG**:
   - 학습 시 `12%` 확률(`cond_drop_prob=0.12`)로 2D `radar_condition`과 3D `radar_mask`/`radar_stats`를 **동시에 0으로 마스킹**합니다(도메인 토큰은 유지).
   - 추론 시 동일 도메인 토큰 하에서 `(2D+3D Radar)`와 `(Zero-Radar)` 예측을 대조하는 **Control-CFG (`s=2.5`) + CFG Rescale (`0.7`)**을 수행하여 순수 4D Radar 기하 구조만 증폭합니다.

---

## 5. 학습 대상 레이어 및 학습 특징

모든 학습 파라미터는 `fp32` 마스터 가중치로 유지되며(동결 백본은 `bf16`), **PyTorch Fused `AdamW`**와 **`FlexibleEMAModel` (`decay=0.999`)**으로 최적화·추적됩니다.

| 학습 모듈 | 파라미터 수 | LR 배율 / WD | 학습하는 특징과 역할 |
|---|---:|---|---|
| **ControlNet** | `361,279,840` | `1.0×` / `wd` | 8채널 투영 레이더 맵의 픽셀 정렬 기하(차량 위치·크기·차선·건물 경계·깊이 계층)를 U-Net 다중 해상도 잠재 특징으로 변환 |
| **Global3DRadarEncoder** | `5,838,784` | `2.5×` / `wd` | 카메라 FOV 외부(`113°`) 좌·우 건물/교차로 구조, 자차 주행 속도, 전역 교통 밀도 및 객체 배치를 24개 Cross-Attention 장면 토큰으로 추상화 |
| **RadarPhysicsConditioningAdapter** | `28,136` | `1.0×` / `wd` | 핀홀 3D 광선 기하, 도플러 방향 성분, 깊이/반사강도 경계(Sobel)를 결합해 ControlNet 입력 직전의 국소 물리 표현을 보정 |
| **Domain Prompt Tokens** | `12,288` | `5.0×` / `0.0` | LAION-5B 일반 도메인 사전 분포를 가진 동결 SD 1.5 U-Net의 가중치를 건드리지 않고 TJ4DRadSet 도심 블랙박스 카메라 도메인 분포(색감·도로 텍스처·조명)를 활성화 |

- **동결 모듈 (`0 trainable`)**: `VAE`, `U-Net`, 그리고 학습 전용 `CycleConsistencyLossModule`(`Depth-Anything-V2-Small`, `VGG16`)은 역전파 시 그래디언트 통로로만 기능하며 가중치는 단 하나도 갱신되지 않습니다.

---

## 6. 학습 손실 함수 구성 및 수식 (Loss Functions)

본 모델의 학습 목적 함수(`src/models_arch/sd15_model.py`, `src/losses.py`)는 **가중 잠재 확산 손실($\mathcal{L}_{\text{diff}}$)**과 저노이즈 구간에서 복원 영상의 기하·지각 일관성을 직접 감독하는 **ControlNet++ 스타일 Cycle-Consistency 보조 손실($\mathcal{L}_{\text{cycle}}$)**의 합으로 구성됩니다.

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{diff}} + \alpha_{\text{warm}}(s) \cdot \mathcal{L}_{\text{cycle}}$$

여기서 $s$는 현재 옵티마이저 스텝이며, 초기 Zero-Conv 안정화를 위한 선형 워밍업 계수는 다음과 같습니다($S_{\text{warm}} = 1000$):

$$\alpha_{\text{warm}}(s) = \min\!\left(1,\; \frac{s + 1}{S_{\text{warm}}}\right)$$

### 6.1. 잠재 확산 손실 ($\mathcal{L}_{\text{diff}}$)
1. **잠재 인코딩 및 Offset Noise 주입**:
   원본 카메라 영상 $I \in [-1, 1]^{3\times 384\times 512}$를 동결 VAE로 인코딩한 잠재 텐서 $z_0 = c_{\text{scale}}\,\text{Enc}_{\text{VAE}}(I)$ ($c_{\text{scale}} = 0.18215$)에 채널별 전역 오프셋 노이즈($\eta = 0.05$)를 더한 노이즈 $\tilde{\epsilon}$를 주입합니다($t \sim \mathcal{U}\{0, \dots, 999\}$):
   $$\tilde{\epsilon} = \epsilon + \eta \cdot \xi, \qquad \epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{4\times 48\times 64}),\;\; \xi \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{4\times 1\times 1})$$
   $$z_t = \sqrt{\bar{\alpha}_t}\, z_0 + \sqrt{1 - \bar{\alpha}_t}\, \tilde{\epsilon}$$
   모델 예측 노이즈 $\hat{\epsilon}_\theta = \hat{\epsilon}_\theta(z_t, t, \mathbf{c}_{\text{2D}}, \mathbf{c}_{\text{3D}}, \mathbf{p}_{\text{dom}})$에 대해 픽셀별 제곱 오차 $E_{b,c,h,w} = (\hat{\epsilon}_{\theta, b,c,h,w} - \tilde{\epsilon}_{b,c,h,w})^2$를 계산합니다.

2. **Radar- & Dynamic-Aware 공간 가중치 ($W_{b,h,w}$, $\lambda = 1.0$)**:
   8채널 입력의 점유 신뢰도 $C_{\text{conf}}$, 근접도 $N_{\text{near}}$, 동적 확률 $P_{\text{dyn}}$으로부터 전경 중요도 맵 $S$를 산출하고 잠재 격자(`48×64`)로 평균 풀링합니다:
   $$S = C_{\text{conf}} \cdot \left(0.30 + 0.50\, N_{\text{near}} + 0.20\, P_{\text{dyn}}\right), \qquad M_{\text{lat}} = \text{clip}\!\left(2.5 \cdot \text{AvgPool}_{48\times 64}(S),\; 0,\; 1\right)$$
   조건 드롭아웃 여부 $d_b \in \{0, 1\}$에 따라 비드롭 샘플에만 전경 가중치를 부여하고 샘플별 평균이 `1.0`이 되도록 정규화합니다:
   $$\tilde{W}_{b,h,w} = \begin{cases} 1 & (d_b = 1) \\ 1 + \lambda\, M_{\text{lat}, b, h, w} & (d_b = 0) \end{cases}, \qquad W_{b,h,w} = \frac{\tilde{W}_{b,h,w}}{\frac{1}{HW}\sum_{h',w'} \tilde{W}_{b,h',w'}}$$

3. **Min-SNR-$\gamma$ 타임스텝 가중치 ($w_{\text{SNR}}(t)$, $\gamma = 5.0$)**:
   $$\text{SNR}(t) = \frac{\bar{\alpha}_t}{1 - \bar{\alpha}_t}, \qquad w_{\text{SNR}}(t) = \frac{\min(\text{SNR}(t),\, \gamma)}{\max(\text{SNR}(t),\, 10^{-6})}$$

4. **최종 확산 손실**:
   $$\mathcal{L}_{\text{diff}} = \frac{1}{B} \sum_{b=1}^{B} w_{\text{SNR}}(t_b) \left( \frac{1}{C H W} \sum_{c=1}^{C}\sum_{h=1}^{H}\sum_{w=1}^{W} W_{b,h,w}\, E_{b,c,h,w} \right)$$

### 6.2. ControlNet++ Cycle-Consistency 보조 손실 ($\mathcal{L}_{\text{cycle}}$)
마이크로배치 내 **조건이 드롭되지 않고 저노이즈 구간($t_k \le t_{\text{thresh}} = 250$)에 속하는 샘플**(최대 $K \le 1$장)에 한해 1-step 깨끗한 잠재 추정 $\hat{z}_0$를 구하고 Checkpointed Frozen VAE Decoder로 복원한 뒤 `252×336` 해상도에서 두 동결 교사 손실을 합산합니다($w_{\text{depth}} = 0.04$, $w_{\text{percep}} = 0.04$):

$$\hat{z}_0 = \text{clip}\!\left(\frac{z_t - \sqrt{1 - \bar{\alpha}_t}\,\hat{\epsilon}_\theta}{\max(\sqrt{\bar{\alpha}_t},\, 0.1)},\; -6,\; 6\right), \qquad \hat{I}_0 = \text{clip}\!\left(\frac{\text{Dec}_{\text{VAE}}(\hat{z}_0 / c_{\text{scale}}) + 1}{2},\; 0,\; 1\right)$$

$$\tau(t_k) = \text{clip}\!\left(1 - \frac{t_k}{t_{\text{thresh}}},\; 0.25,\; 1.0\right), \qquad \mathcal{L}_{\text{cycle}} = w_{\text{depth}}\,\mathcal{L}_{\text{depth}} + w_{\text{percep}}\,\mathcal{L}_{\text{percep}}$$

1. **Depth Consistency 손실 ($\mathcal{L}_{\text{depth}}$, Frozen `Depth-Anything-V2-Small`, $\rho_{\text{anchor}} = 0.35$)**:
   예측 시차 맵 $D^{\text{pred}}$와 실제 CAM 시차 맵 $D^{\text{real}}$을 각각 평균·표준편차 표준화 $\tilde{D} = \frac{D - \mu(D)}{\max(\sigma(D), 10^{-4})}$한 뒤, **레이더 가중 조밀 깊이 증류($\mathcal{L}_{\text{depth-dense}}$)**와 **직접 레이더 역깊이 정렬($\mathcal{L}_{\text{depth-radar}}$)**을 결합합니다:
   $$\mathcal{L}_{\text{depth}} = (1 - \rho_{\text{anchor}})\,\mathcal{L}_{\text{depth-dense}} + \rho_{\text{anchor}}\,\mathcal{L}_{\text{depth-radar}}$$
   $$\mathcal{L}_{\text{depth-dense}} = \frac{1}{K}\sum_{k=1}^{K} \tau(t_k)\left(\frac{1}{H_e W_e}\sum_{u,v} \bar{w}_{k,u,v}\,\text{SmoothL1}\!\left(\tilde{D}^{\text{pred}}_{k,u,v},\, \tilde{D}^{\text{real}}_{k,u,v}\right)\right), \quad \bar{w}_k = \frac{1 + 2\,C_{\text{conf},k}}{\text{mean}(1 + 2\,C_{\text{conf},k})}$$
   활성 레이더 픽셀 집합 $\Omega_k = \{(u,v) \mid C_{\text{conf},k}(u,v) > 0.25\}$ ($|\Omega_k| \ge 16$)에 대해 `Log-Nearness`에서 복원한 레이더 깊이 $Z_{\text{rad}} = \text{clip}\!\left(\exp((1 - N_{\text{unit}})\ln(1 + 405)) - 1,\, 1.5,\, 120\right)$의 역깊이 $d_{\text{rad}} = 1 / Z_{\text{rad}}$와 직접 정렬합니다:
   $$\mathcal{L}_{\text{depth-radar}} = \frac{1}{|\mathcal{V}|}\sum_{k \in \mathcal{V}} \tau(t_k)\,\text{SmoothL1}\!\left(\tilde{D}^{\text{pred}}_{k,\Omega_k},\, \tilde{d}_{\text{rad}, k, \Omega_k}\right)$$

2. **Multi-Scale VGG16 Perceptual Structure 손실 ($\mathcal{L}_{\text{percep}}$)**:
   동결 `VGG16`의 4개 중간 계층 $L = \{\text{relu1\_2}, \text{relu2\_2}, \text{relu3\_3}, \text{relu4\_3}\}$ 특징 맵을 채널 방향 $L_2$-정규화 $\hat{\phi}_\ell(I) = \phi_\ell(I) / (\|\phi_\ell(I)\|_2 + 10^{-6})$한 뒤 제곱 오차를 계산합니다:
   $$\mathcal{L}_{\text{percep}} = \frac{1}{K}\sum_{k=1}^{K} \tau(t_k)\left(\frac{1}{|L|}\sum_{\ell \in L}\frac{1}{H_\ell W_\ell}\sum_{h,w}\left\|\hat{\phi}_\ell(\hat{I}_{0,k})_{h,w} - \hat{\phi}_\ell(I_k)_{h,w}\right\|_2^2\right)$$

### 6.3. 검증 손실 (`val_loss`)
학습 중 HPO Pruner 및 `checkpoint-best` 선정에 사용되는 검증 손실은 Offset Noise·가중치·Cycle 손실을 배제한 순수 비가중 잠재 MSE를 EMA 가중치 및 결정론적 RNG(`seed=2026`) 환경에서 계산합니다:

$$\mathcal{L}_{\text{val}} = \frac{1}{B C H W}\sum_{b,c,h,w} \left(\hat{\epsilon}_{\theta_{\text{EMA}}}(z_t, t, \mathbf{c}_{\text{2D}}, \mathbf{c}_{\text{3D}}, \mathbf{p}_{\text{dom}})_{b,c,h,w} - \epsilon_{b,c,h,w}\right)^2$$

---

## 7. 모델 고도화 기법 (적용 근거 및 구현 방식)

### 고도화 기법 목차
- [7.1. S1: 정규화 Porter-Duff 스플래팅 및 무손실 Float 다채널 입력](#71-s1-정규화-porter-duff-스플래팅-및-무손실-float-다채널-입력)
- [7.2. S2: 4D Radar 단독 RANSAC Ego-Motion 및 절대 도플러(`V_abs`)·동적 분리](#72-s2-4d-radar-단독-ransac-ego-motion-및-절대-도플러v_abs동적-분리)
- [7.3. S3: 4:3 네이티브 종횡비 (`512×384`)](#73-s3-43-네이티브-종횡비-512384)
- [7.4. S4: Strict Frozen Base 기반 Learnable Domain Prompt Tokens](#74-s4-strict-frozen-base-기반-learnable-domain-prompt-tokens)
- [7.5. S5: 학습 목적 함수 고도화 및 Control-CFG + Rescale](#75-s5-학습-목적-함수-고도화-및-control-cfg--rescale)
- [7.6. S6: 데이터 불균형 보정, 물리 섭동 증강 및 HPO 정책 고도화](#76-s6-데이터-불균형-보정-물리-섭동-증강-및-hpo-정책-고도화)
- [7.7. M1: Dual-Path 3D+2D 하이브리드 조건화 (`Global3DRadarEncoder`)](#77-m1-dual-path-3d2d-하이브리드-조건화-global3dradarencoder)
- [7.8. M2: 4D Radar 단독 인과적 다중 프레임 정적 누적 (Doppler-ICP, 선택 옵션)](#78-m2-4d-radar-단독-인과적-다중-프레임-정적-누적-doppler-icp-선택-옵션)
- [7.9. M3: ControlNet++ 스타일 Depth + Perceptual Cycle-Consistency 보조 손실](#79-m3-controlnet-스타일-depth--perceptual-cycle-consistency-보조-손실)
- [7.10. M4: 고속 ODE 샘플러 (`DPM-Solver++ 2M Karras`, 15 steps)](#710-m4-고속-ode-샘플러-dpm-solver-2m-karras-15-steps)
- [7.11. E-Core: 다축 정량·정성 평가 프레임워크](#711-e-core-다축-정량정성-평가-프레임워크)

---

### 7.1. S1: 정규화 Porter-Duff 스플래팅 및 무손실 Float 다채널 입력
- **적용 근거**: 검은 배경 `(0,0,0)` 위 단순 알파 블렌딩은 스플랫 외곽(Halo)의 깊이·도플러 값을 0으로 감쇠시켜 허위 원거리·고속 접근 아티팩트를 유발하며, 8-bit PNG 저장은 정밀도를 256단계로 손실시킵니다.
- **구현 방식** (`src/dataset.py`, `src/models_arch/sd15_model.py`): 각 깊이 구간에서 가중치 합 $\sum w$로 특징을 정규화한 뒤 Porter-Duff OVER 합성을 수행하고, 점유 신뢰도(`Splat_Confidence`), 점 밀도(`Point_Density`), 수평면 플래그(`Z_zero_flag`)를 독립 채널로 분리해 `.npz (float16)` 캐시 및 `8ch` 직접 ControlNet 입력으로 전달합니다.

### 7.2. S2: 4D Radar 단독 RANSAC Ego-Motion 및 절대 도플러(`V_abs`)·동적 분리
- **적용 근거**: TJ4DRadSet의 원시 $V_r$은 자차 속도가 미보상된 상대 속도이므로 정지 시퀀스(`V_r≈0`)와 주행 시퀀스(`V_r<0`) 간 동일 정적 배경의 도플러 분포가 프레임마다 달라집니다.
- **구현 방식** (`estimate_radar_ego_velocity`, `src/dataset.py`): LiDAR·GNSS·IMU 없이 4D Radar 점군만으로 2-Point 평면 RANSAC + 3D Power-Weighted IRLS를 수행해 $\hat{\mathbf{v}}_{\text{ego}}$, 절대 시선 속도 $V_{\text{abs}}$, 동적 확률 $p_{\text{dyn}}$을 산출하여 8채널 조건과 공간 손실 가중치에 통합합니다.

### 7.3. S3: 4:3 네이티브 종횡비 (`512×384`)
- **적용 근거**: 원본 CAM(`1280×960`, 4:3)을 정사각형으로 비균등 리사이즈하면 수평 축이 압축되어 차량 비율이 SD 1.5 자연 이미지 사전 지식과 어긋나고 원형 스플랫이 타원으로 왜곡됩니다.
- **구현 방식** (`config.yaml`, `src/dataset.py`): 정확히 `0.4×` 등방 축소되는 `512×384`(잠재 `64×48`)를 표준 해상도로 적용해 기하 왜곡을 제거하고 VRAM 및 연산량을 절감합니다.

### 7.4. S4: Strict Frozen Base 기반 Learnable Domain Prompt Tokens
- **적용 근거**: 완전 동결된 SD 1.5 U-Net은 빈 프롬프트 `""` 입력 시 LAION-5B 일반 도메인 사전 분포로 회귀하려는 경향이 강합니다.
- **구현 방식** (`src/models_arch/sd15_model.py`): Base U-Net을 100% 동결 유지하면서 빈 CLIP 임베딩의 `[1:17]` 위치에 Zero-Init 도메인 잔차 토큰 16개(`12,288 params`, `5× LR`)를 추가해 도심 블랙박스 카메라 도메인을 안정적으로 유도합니다.

### 7.5. S5: 학습 목적 함수 고도화 및 Control-CFG + Rescale
- **적용 근거**: 균일 잠재 MSE와 단일 패스 추론(`CFG=1.0`)은 타임스텝 간 그래디언트 충돌, 강한 역광/암부 동적 범위 저하, 빈 하늘/노면 대비 객체 영역 학습 부족, 조건 선명도 저하를 초래합니다.
- **구현 방식** (`src/models_arch/sd15_model.py`, `config.yaml`): 섹션 6.1의 `Min-SNR-γ (γ=5.0)`, `Offset Noise (0.05)`, `Radar/Dynamic Spatial Loss Weighting (λ=1.0)`과 `Condition Dropout (p=0.12)` + 추론 시 `Control-CFG (s=2.5, Rescale=0.7)`를 적용합니다.

### 7.6. S6: 데이터 불균형 보정, 물리 섭동 증강 및 HPO 정책 고도화
- **적용 근거**: 6개 정지 시퀀스(`02, 04, 08, 41, 42, 43`)의 높은 프레임 중복도와 소규모 학습 시퀀스(33개)는 과적합 및 특정 장면 편향을 유발합니다.
- **구현 방식** (`src/dataset.py`, `src/trainer.py`, `config.yaml`):
  - **유효 프레임 복구**: `include_unlabeled_train_frames: true`로 11장 추가 확보(`5,717`프레임)
  - **가중 리샘플링**: `WeightedRandomSampler`로 시퀀스 길이 제곱근 역비례 + 정지 시퀀스(`0.45×`)·중복 PNG(`0.50×`) 가중치 조절
  - **레이더 물리 섭동 증강**: `P2` 핀홀 기하 정합을 100% 보존하면서 학습 시 랜덤 포인트 드롭아웃(`≤10%`), Power 지터(`±0.8 dB`), $V_r$ 지터(`±0.15 m/s`) 적용
  - **HPO Pruner 보정**: `n_warmup_steps=2500`, `learning_rate ∈ [1e-5, 2e-4]`, `max_train_steps=12000`으로 ControlNet 초기 수렴 이전 조기 탈락 방지

### 7.7. M1: Dual-Path 3D+2D 하이브리드 조건화 (`Global3DRadarEncoder`)
- **적용 근거**: 2D 투영은 카메라 FOV(`59.9°`) 밖의 4D Radar 정보(`113°` 광시야의 교차로·도로 폭·양측 건물·자차 속도)를 모두 버리며, SD 1.5 Cross-Attention의 대부분 토큰 슬롯이 비어 있습니다.
- **구현 방식** (`src/encoders/global_3d_radar.py`, `src/models_arch/sd15_model.py`): 전체 `113°` 점군을 벡터화 `32×32` BEV Pillar(Max+Mean+Density) + 3-stage BEV CNN + Global Stats MLP + 2-layer Transformer로 처리해 Zero-Init 24개 토큰(`LR 2.5×`)을 Cross-Attention `[17:41]`에 주입합니다.

### 7.8. M2: 4D Radar 단독 인과적 다중 프레임 정적 누적 (Doppler-ICP, 선택 옵션)
- **적용 근거**: 단일 스캔 4D Radar는 교차로 등 원거리 장면에서 픽셀 점유율이 4~7% 수준으로 극도로 희소합니다.
- **구현 방식** (`accumulate_multiframe_radar`, `src/dataset.py`): `data.multiframe_k` 설정(`0`: 단일 프레임 기본 / `3`: 스트리밍 누적)으로 활성화됩니다. 동일 시퀀스 과거 프레임 `[t-1..t-k]`에 대해 15 FPS 레이더 도착시간 배수(`dt ∈ {0, 1/15, 2/15, 3/15}s`)를 RANSAC 자차 속도로 자동 추정하고 2D Trimmed Rigid ICP(3회)로 정합한 뒤, **정적 점군만** 현재 좌표계로 누적(동적 점군은 `t=0`만 유지해 잔상 차단)합니다.

### 7.9. M3: ControlNet++ 스타일 Depth + Perceptual Cycle-Consistency 보조 손실
- **적용 근거**: 잠재 공간 노이즈 MSE만으로는 최종 복원 이미지의 3D 깊이 정합성과 차량/도로의 의미론적 경계 선명도를 직접 감독하기 어렵습니다.
- **구현 방식** (`src/losses.py`, `src/models_arch/sd15_model.py`): 섹션 6.2의 `Depth-Anything-V2-Small` + `VGG16` 보조 손실을 `unet_gradient_checkpointing: true`와 결합해 RTX 4080 SUPER 16 GB 내 `Peak VRAM 13,989 MB`로 안정 학습합니다.

### 7.10. M4: 고속 ODE 샘플러 (`DPM-Solver++ 2M Karras`, 15 steps)
- **적용 근거**: 기존 DDIM 25 steps 대비 추론 지연 시간을 줄이면서도 분포 사실성과 구조 선명도를 동시에 개선합니다.
- **구현 방식** (`src/models_arch/sd15_model.py`, `config.yaml`): `DPMSolverMultistepScheduler(algorithm_type="dpmsolver++", use_karras_sigmas=True)`를 기본 추론 스케줄러(`15 steps`)로 적용해 약 `1.7×` 빠른 생성 속도를 확보했습니다.

### 7.11. E-Core: 다축 정량·정성 평가 프레임워크
- **적용 근거**: 잠재 `val_loss`와 ImageNet 기반 Inception Score(IS)는 주행 도메인 사실성 및 4D Radar 기하 일치도를 측정하지 못합니다.
- **구현 방식** (`src/evaluator.py`, `evaluate.py`): Real CAM Oracle 캐시(`outputs/eval/_real_cache/`)를 자동 구축하고 섹션 8에 정의된 Pillar 1·2·3·5 전체 지표를 일괄 산출합니다.

---

## 8. 평가 지표 체계 및 수식 (Evaluation Metrics)

`src/evaluator.py`와 `evaluate.py`에 실제 구현되어 모든 실험 평가에 사용되는 정량 지표의 정의와 수식입니다.

### 8.1. Pillar 1: 분포 및 지각 사실성 (Distributional & Perceptual Realism)

1. **CMMD (CLIP Maximum Mean Discrepancy, ↓)** — `openai/clip-vit-large-patch14-336` 풀링 임베딩, RBF 커널($\sigma = 10.0$), 비편향 추정량:
   $$k(\mathbf{x}, \mathbf{y}) = \exp\!\left(-\frac{\|\mathbf{x} - \mathbf{y}\|_2^2}{2\sigma^2}\right)$$
   $$\text{CMMD} = 1000 \cdot \max\!\left(0,\; \frac{1}{m(m-1)}\sum_{i \neq j} k(\mathbf{x}_i, \mathbf{x}_j) + \frac{1}{n(n-1)}\sum_{i \neq j} k(\mathbf{y}_i, \mathbf{y}_j) - \frac{2}{mn}\sum_{i=1}^{m}\sum_{j=1}^{n} k(\mathbf{x}_i, \mathbf{y}_j)\right)$$

2. **FD-DINOv2 & FID (Fréchet Distance, ↓)** — `facebook/dinov2-large` (`1024-d` CLS 토큰) 및 `Inception-v3` (`2048-d` avgpool 특징):
   $$\text{FD}(\mathcal{R}, \mathcal{G}) = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \text{Tr}\!\left(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g - 2(\boldsymbol{\Sigma}_r \boldsymbol{\Sigma}_g)^{1/2}\right)$$

3. **Inception Score (`IS`, 참고 지표)** — `Inception-v3` 소프트맥스 클래스 확률($S=10$ 분할 평균):
   $$\text{IS} = \exp\!\left(\mathbb{E}_{\mathbf{x} \sim p_g}\!\left[D_{\text{KL}}\!\left(p(y \mid \mathbf{x}) \,\|\, p(y)\right)\right]\right)$$

4. **Paired DINOv2 Cosine Similarity (↑)** — 동일 RPC에 대응하는 실제 CAM($\mathbf{f}_r$)과 생성 CAM($\mathbf{f}_g$) 간 DINOv2 CLS 코사인 유사도:
   $$\text{DINO-Cos} = \frac{1}{N}\sum_{i=1}^{N} \frac{\mathbf{f}_r^{(i)} \cdot \mathbf{f}_g^{(i)}}{\|\mathbf{f}_r^{(i)}\|_2 \, \|\mathbf{f}_g^{(i)}\|_2}$$

5. **Paired VGG16 Perceptual Distance (↓)** — `256×256` 해상도 `VGG16` 5개 계층(`relu1_2..relu5_3`) $L_2$-정규화 특징 거리:
   $$d_{\text{VGG}}(I_r, I_g) = \frac{1}{5}\sum_{\ell=1}^{5}\frac{1}{C_\ell H_\ell W_\ell}\left\|\hat{\phi}_\ell(I_r) - \hat{\phi}_\ell(I_g)\right\|_2^2$$

### 8.2. Pillar 2: 4D Radar ↔ 생성 CAM 기하 및 객체 정합성

1. **RDC (Radar-Anchored Depth Consistency)** — Frozen `Depth-Anything-V2-Small`로 추출한 시차 맵 $\hat{d}(u,v)$를 유효 4D Radar 투영 좌표 $(u_i, v_i)$ ($Z_i \in [1.5, 120]\text{ m}$)에서 샘플링한 뒤, 최소제곱 아핀 정합 $(s, t) = \arg\min_{s \ge 0, t} \sum_i (s\hat{d}_i + t - Z_i^{-1})^2$을 통해 복원 깊이 $\hat{Z}_i = 1 / \text{clip}(s\hat{d}_i + t,\, 1/405,\, 1/0.5)$를 산출:
   $$\rho = \text{Spearman}\!\left(\hat{d}(u_i, v_i),\, Z_i^{-1}\right), \qquad \text{AbsRel} = \frac{1}{M}\sum_{i=1}^{M}\frac{|\hat{Z}_i - Z_i|}{Z_i}$$
   $$\text{RMSE} = \sqrt{\frac{1}{M}\sum_{i=1}^{M}(\hat{Z}_i - Z_i)^2}, \qquad \delta_1 = \frac{1}{M}\sum_{i=1}^{M}\mathbb{I}\!\left[\max\!\left(\frac{\hat{Z}_i}{Z_i},\, \frac{Z_i}{\hat{Z}_i}\right) < 1.25\right]$$
   - **Oracle 달성률**: 실제 CAM에서 동일하게 계산한 상한선 대비 비율 $\rho_{\text{gen}} / \rho_{\text{real}}$, $\delta_{1,\text{gen}} / \delta_{1,\text{real}}$ 및 4개 거리 구간(`Near <25m`, `Mid 25~50m`, `Far 50~70m`, `VeryFar >70m`)별 분해를 함께 산출합니다.

2. **ODA (Object-Level Detection Alignment)** — 사전학습 `Faster R-CNN ResNet50-FPN-v2` 검출 결과를 원본 `1280×960` 좌표계로 매핑해 정제된 `label_2`(`z>0`, `[0,1280]×[0,960]` 클리핑) 및 Real CAM Pseudo-Oracle(`score ≥ 0.5`)과 비교($\text{IoU} \ge 0.5$, 운영점 `score ≥ 0.35`, 클래스 $\mathcal{C} = \{\text{Car, Truck, Cyclist, Pedestrian}\}$):
   $$\text{IoU}(B_p, B_g) = \frac{|B_p \cap B_g|}{|B_p \cup B_g|}, \qquad \text{mAP@0.5} = \frac{1}{|\mathcal{C}|}\sum_{c \in \mathcal{C}}\text{AP}_{0.5}^{(c)}$$
   $$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
   $$\text{Center Error (px)} = \frac{1}{N_{\text{TP}}}\sum_{i=1}^{N_{\text{TP}}}\sqrt{(c_{x,i}^{\text{pred}} - c_{x,i}^{\text{gt}})^2 + (c_{y,i}^{\text{pred}} - c_{y,i}^{\text{gt}})^2}$$
   - 각 GT 3D 박스 내부의 4D Radar 점 수(`pts ≥ 3`, `pts 1~2`, `pts = 0`)별 Recall 층화 집계도 함께 계산합니다.

### 8.3. Pillar 3: 다중 시드 일관성 및 인과적 제어 민감도

동일 RPC에 대해 독립 시드 집합 $\mathcal{S} = \{42, 123, 777\}$로 생성한 영상 $\{\hat{I}^{(s)}\}_{s \in \mathcal{S}}$와 프레임별 min-max 정규화 시차 맵 $\bar{D}^{(s)} \in [0, 1]^{H \times W}$에 대해 계산합니다:

1. **Cross-Seed Depth L1 (↓) 및 Depth Std (↓)**:
   $$\text{Depth L1} = \frac{1}{\binom{|\mathcal{S}|}{2}}\sum_{a < b}\frac{1}{HW}\sum_{u,v}\left|\bar{D}^{(a)}_{u,v} - \bar{D}^{(b)}_{u,v}\right|, \qquad \text{Depth Std} = \frac{1}{HW}\sum_{u,v}\sqrt{\text{Var}_{s \in \mathcal{S}}\!\left(\bar{D}^{(s)}_{u,v}\right)}$$

2. **Cross-Seed BBox IoU (↑)** — 시드 쌍 $(a, b)$의 검출 박스 집합 $\mathcal{B}^{(a)}, \mathcal{B}^{(b)}$ 간 대칭 최대 매칭 IoU:
   $$\text{BBox IoU}(a, b) = \frac{1}{2}\left(\frac{1}{|\mathcal{B}^{(a)}|}\sum_{p \in \mathcal{B}^{(a)}}\max_{q \in \mathcal{B}^{(b)}}\text{IoU}(p, q) + \frac{1}{|\mathcal{B}^{(b)}|}\sum_{q \in \mathcal{B}^{(b)}}\max_{p \in \mathcal{B}^{(a)}}\text{IoU}(p, q)\right)$$

3. **Conditional VGG Diversity** — 시드 쌍 간 평균 $d_{\text{VGG}}(\hat{I}^{(a)}, \hat{I}^{(b)})$ (외관 다양성 측정).

4. **Disentanglement Ratio (`DR`, ↑)** — 레이더 점유 영역 $\Omega_{\text{occ}} = \{(u,v) \mid C_{\text{conf}}(u,v) > 0.004\}$의 기하 깊이 분산 대비 비점유 영역의 외관 RGB 분산 비율:
   $$\text{DR} = \frac{\frac{1}{|\Omega_{\text{occ}}^c|}\sum_{(u,v) \notin \Omega_{\text{occ}}}\text{Var}_{s \in \mathcal{S}}\!\left(\hat{I}^{(s)}_{u,v}\right)}{\frac{1}{|\Omega_{\text{occ}}|}\sum_{(u,v) \in \Omega_{\text{occ}}}\text{Var}_{s \in \mathcal{S}}\!\left(\bar{D}^{(s)}_{u,v}\right) + 10^{-4}}$$

5. **Counterfactual 인과 민감도 지표** (동일 초기 노이즈 시드 `2026` 고정):
   - **Object Deletion Confidence Drop Rate (↑)** — 차량 3D 박스 내부 레이더 점만 삭제한 RPC로 재생성 시 검출 신뢰도 하락률:
     $$\text{Deletion Drop Rate} = \frac{s_{\text{orig}} - s_{\text{del}}}{s_{\text{orig}}}$$
   - **Object Shift Tracking Error (↓)** — 차량 레이더 클러스터를 수평 $\Delta u = +60\text{ px}$ 평행 이동한 RPC로 재생성 시 검출 중심 이동 오차:
     $$\text{Shift Error (px)} = \left|\left(c_x^{\text{shift}} - c_x^{\text{orig}}\right) - \Delta u\right|$$

---

## 9. 하이퍼파라미터 최적화(HPO) 및 Linux 실행 방법

### 9.1. Optuna HPO 파이프라인 (`hpo_runner.py`, `config.yaml`)
1. **사전 캐싱 (`pre_process_conditions_2d`)**: HPO 시작 전 Train + Val 전 프레임(`7,386`장)의 8채널 Float `.npz` 조건 맵을 멀티스레드(`precache_num_workers=8`)로 `cache/conditions_s2_512x384/`에 사전 생성합니다.
2. **탐색 공간 (`config.yaml` → `hpo.search_space`)**:
   - `learning_rate`: `[1e-5, 2e-4]` (log-uniform)
   - `micro_batch_size`: `{2, 4}` · `batch_size`: `{4, 8, 16}` (`gradient_accumulation_steps = batch_size // micro_batch_size` 자동 계산)
   - `weight_decay`: `[1e-4, 5e-2]` (log-uniform)
   - `warmup_steps`: `[150, 500]` (step `50`)
   - `lr_scheduler`: `{"cosine", "constant_with_warmup"}`
3. **Pruner 및 리소스 관리**:
   - **Study DB**: SQLite (`sqlite:///hpo_experiment.db`, `study_name: "tj4d_ldm_controlnet_hpo"`, 방향: `val_loss` 최소화)
   - **Pruner**: `MedianPruner(n_startup_trials=3, n_warmup_steps=2500, interval_steps=500)` — 결정론적 RNG(`seed=2026`) 기반 `val_loss`(최대 `120` 배치)를 `500` 스텝마다 보고
   - **체크포인트 자동 정리**: 디스크 절약을 위해 현재 Trial과 역대 최고 Trial 상위 2개 디렉토리만 자동 보존하며, OOM 또는 Prune된 Trial은 즉시 정리 후 GPU 캐시를 회수합니다.
   - **체크포인트 저장 정책**: `src/trainer.py`는 최저 `val_loss` 시점의 `checkpoint-best/`와 최종 EMA 가중치 `checkpoint-final/`을 모두 저장합니다.

### 9.2. 듀얼 하드웨어 프로파일

| 항목 | 기본 모드: RTX 4080 SUPER (16 GB) | `--local` 모드: RTX 4050 (6 GB) |
|---|---|---|
| 용도 | 전체 HPO · 본 학습(`12,000 steps`) · E-Core 평가 | 로컬 파이프라인 검증 및 2-Epoch Smoke Test |
| `micro_batch_size` / `grad_accum` | `4` / `2` (유효 `batch_size=8`) | `1` / `4` (유효 `batch_size=4`) |
| 가중치 정밀도 (`bf16_weights`) | `false` (동결 `bf16`, 학습 `fp32`) | `true` (전체 `bf16`) |
| Gradient Checkpointing / VAE Slicing | `unet_gradient_checkpointing: true` / `false` (`Peak 13.99 GB`) | `true` / `true` |
| Optimizer | PyTorch Fused `AdamW` (`Domain 5×`, `Global3D 2.5×`) | `bitsandbytes` `AdamW8bit` |
| 추론 샘플러 | `DPM-Solver++ 2M Karras` `15 steps`, `CFG=2.5, Rescale=0.7` | `10 steps` |

### 9.3. Linux 실행 명령어 (Ubuntu / `.venv`)

```bash
# 1. E2E 파이프라인 전체 검증 (기본 RTX 4080 SUPER / --local RTX 4050)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python test_e2e.py
.venv/bin/python test_e2e.py --local

# 2. Optuna HPO 실행 (전체 10 Trials / 백그라운드 실행 / 2-Epoch Smoke Test)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python hpo_runner.py
nohup env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python hpo_runner.py > train.txt 2>&1 &
.venv/bin/python hpo_runner.py --smoke-test
.venv/bin/python hpo_runner.py --local

# 3. 단일 재현 Full-Training 실행 (config.yaml 기본 설정: M1+M3, 12,000 steps)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
.venv/bin/python run_experiment.py --exp-name phase3_full_training

# 3-1. 선택적 M2 스트리밍 다중 프레임(k=3) 모드로 실행 시
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
.venv/bin/python run_experiment.py --exp-name exp_m2_k3 \
  --override-json '{"data": {"multiframe_k": 3, "cache_dir": "cache/conditions_m2_k3_512x384"}}'

# 4. E-Core 종합 평가 + Counterfactual 인과 민감도 테스트 실행
.venv/bin/python evaluate.py \
  --checkpoint outputs/runs/phase3_full_training/sd15_controlnet/checkpoint-final \
  --exp-name phase3_eval \
  --config outputs/runs/phase3_full_training/resolved_config.yaml \
  --config-override-json '{"model": {"output_dir": "outputs"}}' \
  --val-samples 500 --holdout-samples -1 --batch-size 8 --run-counterfactual \
  --scheduler-type dpm_solver --num-inference-steps 15 --guidance-scale 2.5 --cfg-rescale 0.7

# 5. TensorBoard 학습 곡선 모니터링
.venv/bin/tensorboard --logdir outputs/runs/phase3_full_training
```

---

## 10. 학습 결과(`outputs/`) 핵심 파일 위치 및 해석 방법

### 10.1. 주요 디렉토리 및 파일 구조

| 경로 | 핵심 파일 | 내용 및 해석 방법 |
|---|---|---|
| `outputs/splits/` | `train_ids.txt`, `val_ids.txt`, `split_summary.json` | Leak-Free 시퀀스 분할 ID 목록과 요약 통계(Train 33 / Val 9 / Holdout `05, 37` 교집합 0건 확인) |
| `outputs/runs/phase3_full_training/` | `resolved_config.yaml`, `train_summary.json`, `run.log` | 재현 가능한 확정 설정 스냅샷, 학습 시간(`190.35분`)·최고 `val_loss`(`0.09599`)·Peak VRAM(`13,989 MB`) 요약 |
| `outputs/runs/phase3_full_training/sd15_controlnet/` | `checkpoint-final/` *(권장)*, `checkpoint-best/`, `logs/` | • `checkpoint-final/`: 최종 12k EMA 가중치(`controlnet/`, `physics_adapter.pt`, `global_3d_encoder.pt`, `domain_prompt.pt`, `ema_model.bin`)<br>• `logs/`: TensorBoard 이벤트 로그 |
| `outputs/samples/` | `conditions_grid.png`, `latest_grid.png`, `step_012000_grid.png`, `{fid}.png` | 8개 격리 Holdout 샘플(`seq 05`, `seq 37`)의 입력 2D 레이더 조건 맵 및 최종 생성 CAM(4×2 그리드 및 개별 이미지) |
| `outputs/samples/` | `consistency_grid.png`, `{fid}_consistency.png` | `[2D Condition \| Seed 42 \| Seed 123 \| Seed 777]` 비교 시트 — **도로·차량 위치(기하)는 시드와 무관하게 고정되고 차량 색상·하늘·조명(외관)만 변할수록 우수** |
| `outputs/samples/` | `diagnostic_4panel_summary.png` | 8개 Holdout 샘플의 **4-패널 정합성 진단 통합 시트**:<br>① `2D Radar Condition` · ② `Real CAM + RPC Overlay` · ③ `Gen CAM + RPC Overlay + Det BBox(초록)` · ④ `Depth Anything V2 Abs Diff(어두울수록 기하 일치)` |
| `outputs/eval/phase3_full_training/` | `metrics.json`, `diagnostic_sheets/`, `gen_holdout_371/`, `gen_val_500/`, `counterfactual_40/` | • `metrics.json`: Pillar 1·2·3 전체 정량 지표 JSON<br>• `diagnostic_sheets/{fid}_4panel.png`: 샘플별 고해상도 4-패널 시트<br>• `counterfactual_40/{fid}_{orig,del,shift}.png`: 동일 시드 레이더 삭제(`del`)·수평 이동(`shift`) 인과 검증 이미지 |

### 10.2. 최종 정량 평가 결과 요약 (`RTX 4080 SUPER 16 GB`, `12,000 steps`, `DPM-Solver++ 15 steps`, `CFG=2.5`)

#### Holdout (`seq 05 & 37`, 371프레임) & Validation (`9개 시퀀스`, 500프레임)

| 평가 지표 | 목표 방향 | 초기 Baseline (7k) | **최종 모델 (M1+M3, 12k) ★** | Real CAM Oracle (상한선) | 지표 해석 |
|---|---|---:|---:|---:|---|
| **Holdout FD-DINOv2** | ↓ 낮을수록 우수 | 2549.26 | **1203.21** | 0.00 | 구조·의미론적 분포 거리 **-52.8%** 단축 |
| **Holdout FID / CMMD** | ↓ 낮을수록 우수 | 170.41 / 289.16 | **113.85 / 271.77** | 0.00 | 지각적·시맨틱 사실성 대폭 향상 |
| **Holdout Paired DINOv2 Cos** | ↑ 높을수록 우수 | 0.2276 | **0.5929** | 1.0000 | 동일 RPC 대응 실제 CAM과의 구조 유사도 **2.6배** |
| **Holdout Paired VGG16 Dist** | ↓ 낮을수록 우수 | 0.00854 | **0.00690** | 0.0000 | 5-layer VGG16 지각 거리 **-19.2%** 개선 |
| **Holdout RDC Spearman $\rho$** | ↑ 높을수록 우수 | 0.6366 (80.7%) | **0.7926 (100.5%)** | **0.7885** (100%) | 4D Radar 깊이 순위 일치도 **Oracle 수준 도달** |
| **Holdout RDC AbsRel / RMSE** | ↓ 낮을수록 우수 | 0.3678 / 23.73m | **0.2707 / 18.61m** | **0.2741 / 18.62m** | 깊이 절대 오차 Oracle(`18.62m`)과 동등 |
| **Holdout RDC $\delta_1$ (<1.25)** | ↑ 높을수록 우수 | 0.4192 (75.6%) | **0.5475 (98.7%)** | **0.5545** (100%) | **Real CAM Oracle의 98.7% 달성** |
| **Holdout ODA vs GT 매칭 (Rec%)** | ↑ 높을수록 우수 | 1 / 1157 (0.09%) | **134 / 1157 (11.58%)** | 968 (83.66%) | `Car` Recall `13.4%`, `F1 0.0702`, `CtrErr 22.7px` (Baseline 대비 **134배**) |
| **Holdout ODA vs Real mAP50 / F1** | ↑ 높을수록 우수 | 0.0069 / 0.0687 | **0.0261 / 0.1810** | 1.000 / 1.000 | 실제 CAM 검출 객체 대비 위치 정렬 F1 **2.63배** |
| **Val 500 FD-DINOv2 / FID / CMMD** | ↓ 낮을수록 우수 | 2207.51 / 150.46 / 116.75 | **1040.01 / 91.30 / 105.14** | 0.00 | 9개 미학습 시퀀스에서 **Sub-100 FID (`91.30`)** 달성 |
| **Val 500 Paired DINO-Cos / VGG** | ↑ / ↓ | 0.2106 / 0.00851 | **0.5179 / 0.00630** | 1.0000 / 0.0000 | Val 전역 구조·지각 일치도 대폭 향상 |
| **Val 500 RDC $\rho$ / $\delta_1$** | ↑ 높을수록 우수 | 0.5426 / 0.3593 | **0.7043 (95.7%) / 0.4483 (94.4%)** | **0.7358 / 0.4749** | Val 전역에서 Oracle 대비 **94~96%** 기하 정합 |
| **Val 500 ODA vs GT / vs Real F1** | ↑ 높을수록 우수 | — / 0.0552 | **0.0707 (215매칭) / 0.1492** | — / 1.000 | Val 객체 정렬 F1 **2.70배** 향상 |
| **Multi-Seed Depth L1 / Std** | ↓ 낮을수록 우수 | 0.0762 / — | **0.0364 / 0.0238** | — | 시드 변경에도 3D 깊이 구조 견고히 고정 |
| **Multi-Seed BBox IoU / VGG Div** | ↑ / 적정 | 0.0482 / — | **0.3239 / 0.0067** | — | 시드 간 차량 위치 일관성 **6.7배** + 외관 다양성 유지 |
| **Disentanglement Ratio (DR)** | ↑ 높을수록 우수 | 13.53 | **65.57** | — | 기하 고정 + 비점유 외관 다양성 분리도 **4.85배** |
| **Counterfactual Deletion Drop** | ↑ 높을수록 우수 | — | **91.3%** (`n=14` 검출 차량) | — | 차량 레이더 점 제거 시 검출 신뢰도 `91.3%` 급락 → **인과적 RPC 제어 입증** |
| **Counterfactual Shift Error (`+60px`)** | ↓ 낮을수록 우수 | — | **29.1 px** (`1280px` 폭의 `2.3%`) | — | 차량 레이더 점 평행 이동 시 생성 차량이 이동 위치를 추적 |

#### 거리 구간별 RDC 정밀 분해 (Holdout 371프레임)

| 거리 구간 | 초기 Baseline (AbsRel / RMSE / $\delta_1$) | **최종 모델 M1+M3 12k (AbsRel / RMSE / $\delta_1$)** | Real CAM Oracle (AbsRel / RMSE / $\delta_1$) |
|---|---|---|---|
| **Near (`< 25m`)** | 0.5139 / 11.48m / 0.4217 | **0.3538 / 8.43m / 0.5531** | 0.3828 / 9.76m / 0.5992 |
| **Mid (`25 ~ 50m`)** | 0.2931 / 14.62m / 0.4823 | **0.2252 / 10.90m / 0.6071** | 0.2091 / 9.88m / 0.6138 |
| **Far (`50 ~ 70m`)** | 0.4099 / 26.97m / 0.1682 | **0.3066 / 20.91m / 0.3247** | 0.3038 / 19.87m / 0.2688 |
| **Very Far (`> 70m`)** | 0.5594 / 53.39m / 0.0339 | **0.4476 / 43.90m / 0.1100** | 0.4631 / 44.16m / 0.0370 |
