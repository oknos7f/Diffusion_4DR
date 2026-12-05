# Diffusion_4DR 성능 고도화 및 평가 체계 개선 계획 (`ENHANCEMENT.md`)

> **문서 목적**: 4D Imaging Radar Point Cloud(**RPC**)만을 입력으로 받아 기하학적으로 정합된 1인칭 단안 카메라 이미지(**CAM**)를 생성하는 **Diffusion_4DR** 프로젝트의 현행 파이프라인 진단, 최신 문헌(2023–2026) 기반 단기·중기·장기 성능 개선 후보, 그리고 정량적·정성적 신규 평가 체계를 정리한 연구 로드맵입니다.
>
> **연구 불변 원칙 및 확정 정책**
> - **No LiDAR**: 학습·추론·평가 전 과정에서 LiDAR 점군 및 LiDAR 외부 보정 행렬을 일절 사용하지 않습니다.
> - **RPC-Only Inference**: 최종 추론 단계에서는 오직 4D Radar 점군(`velodyne/*.bin`)과 4D Radar→Camera 보정(`calib/*.txt`)만 입력으로 사용합니다.
> - **Strict Frozen Base Model**: Base Diffusion Backbone(SD 1.5 U-Net 및 VAE)은 100% 동결 상태를 엄격히 유지하며(Base U-Net LoRA 미사용), 외부 조건 인코더·ControlNet·Learnable Domain Token만 학습합니다.
> - **4:3 Native Aspect Ratio**: 원본 카메라(`1280×960`, 4:3)의 종횡비를 그대로 보존하는 4:3 해상도(`512×384` 또는 `640×480`)로 전환하며, 1:1 정사각형(`512×512`) 비균등 압축을 폐기합니다.
> - **Leak-Free Evaluation**: 시퀀스 단위 격리 원칙(`seq 05`, `seq 37` Holdout 및 `val` 9개 시퀀스 분리)을 모든 개선안과 평가 프로토콜에서 엄격히 유지합니다.
> - **하드웨어 현실성**: 기본 학습 환경 **RTX 4080 SUPER (16 GB VRAM)** 및 로컬 검증 환경 **RTX 4050 (6 GB VRAM, `--local`)** 제약 내에서 실행 가능성을 함께 명시합니다.

---

## 목차
1. [현행 파이프라인 및 학습 주기 진단](#1-현행-파이프라인-및-학습-주기-진단)
2. [최신 유사 연구 및 기술 동향 (2023–2026)](#2-최신-유사-연구-및-기술-동향-20232026)
3. [단기 개선 방안 (Short-Term: 현 SD 1.5 ControlNet 파이프라인 고도화)](#3-단기-개선-방안-short-term-현-sd-15-controlnet-파이프라인-고도화)
4. [중기 개선 방안 (Mid-Term: 3D+2D 하이브리드 조건화 및 기하 손실 확장)](#4-중기-개선-방안-mid-term-3d2d-하이브리드-조건화-및-기하-손실-확장)
5. [장기 개선 방안 (Long-Term: 2-Stage Geometry Bridge · 차세대 백본 · 시계열 확장)](#5-장기-개선-방안-long-term-2-stage-geometry-bridge--차세대-백본--시계열-확장)
6. [신규 정량적 · 정성적 평가 체계](#6-신규-정량적--정성적-평가-체계)
7. [우선순위 매트릭스 및 단계별 실험(Ablation) 로드맵](#7-우선순위-매트릭스-및-단계별-실험ablation-로드맵)
8. [참고 문헌](#8-참고-문헌)

---

## 1. 현행 파이프라인 및 학습 주기 진단

### 1.1. 현재 아키텍처 및 데이터 흐름 요약

```mermaid
flowchart LR
    RPC["4D Radar Point Cloud (N, 8)\nX, Y, Z, V_r, Range, Power, Alpha, Beta"] --> PROJ["Pinhole 투영 & Gaussian Splatting\n1280x960 -> 512x512 RGB uint8 PNG"]
    PROJ --> PA["RadarPhysicsConditioningAdapter\n3ch -> 12ch 물리특징 -> ZeroConv 1x1 -> 3ch"]
    PA --> CN["Trainable ControlNet\n(SD 1.5 U-Net Encoder 복사, 361M)"]
    EMPTY["Fixed Empty Prompt ''\nCLIP Embed (1, 77, 768)"] --> CN
    EMPTY --> UNET["Frozen SD 1.5 Base U-Net\n(bf16, 0 trainable)"]
    CAM["Paired CAM (1280x960 -> 512x512)"] --> VAE_E["Frozen SD 1.5 VAE Encoder"]
    VAE_E --> NOISE["DDPM Noise Injection\n(Uniform t, eps-pred MSE)"]
    NOISE --> UNET
    CN -->|"Zero-Conv Multi-scale Residuals"| UNET
    UNET --> LOSS["MSE Loss (model_pred, noise)"]
    UNET -.->|"Inference: DDIM 25 steps, CFG=1.0"| VAE_D["Frozen VAE Decoder -> Gen CAM"]
```

- **데이터셋 분할 (`src/dataset.py`)**: TJ4DRadSet 7,757프레임(44시퀀스) 중 Train 5,706프레임(33시퀀스), Val 1,669프레임(9시퀀스), Holdout 371프레임(`seq 05`, `seq 37`, 대표 8샘플 격리).
- **학습 루프 (`src/trainer.py`, `hpo_runner.py`, `config.yaml`)**:
  - Optuna 10 trials, `MedianPruner` (`n_startup_trials=3`, `n_warmup_steps=1000`, `val_loss_frequency=250`), `max_train_steps=7000`, `batch_size ∈ {4, 8, 16}`, `lr ∈ [1e-5, 1e-4]`.
  - `FlexibleEMAModel`로 ControlNet + PhysicsAdapter 추적, 결정론적 RNG(`seed=2026`)로 `val_loss`(최대 120배치) 측정.
  - 최종 Best Trial에 대해 검증셋 500장 생성 후 **Inception Score(IS)** 1개 지표만 산출.

### 1.2. 코드 및 데이터셋 분석으로 도출한 핵심 병목 (Root-Cause Audit)

| 영역 | 발견된 핵심 병목 / 구조적 한계 | 근거 파일 / 데이터셋 사실 | 심각도 |
|---|---|---|---|
| **투영 물리 왜곡 (Critical)** | **Gaussian Splatting Halo의 물리량 오염**: `_splat_tier_painter()`가 검은 배경 `(0, 0, 0)` 위에 `alpha` 블렌딩을 수행함. `G`(Log-Nearness)는 가까울수록 1.0, 멀수록 0.10이고 `B`(Doppler `V_r`)는 `0 m/s = 0.5`인데, 스플랫 외곽 halo 픽셀(`alpha ≈ 0.2~0.5`)은 0 쪽으로 감쇠됨. 이후 `RadarPhysicsConditioningAdapter`가 `occupancy = (power > 0.004) \| (nearness > 0.004)`로 halo까지 활성 픽셀로 포함하고 `(B - 0.5) * 2.0`으로 역산하므로, **모든 근거리 정지 점 주변에 '초원거리(Z≈300m) + 고속 접근(V_r≪0)' 가짜 링(artifact ring)**이 생성됨. | `src/dataset.py` (`_splat_tier_painter`), `src/models_arch/sd15_model.py` (`_extract_physics_channels`) | **최상 (Critical)** |
| **양자화 & 3ch 병목** | 2D 투영 맵을 `uint8` PNG(`cache/conditions_2d/*.png`)로 저장해 깊이/속도 정밀도를 256단계로 손실시키고, 어댑터가 `3ch → 12ch → 3ch`로 다시 압축해 ControlNet에 전달함. | `hpo_runner.py`, `src/models_arch/sd15_model.py` | **높음** |
| **종횡비 왜곡** | 원본 CAM은 `1280×960`(**4:3**, `fx=1110.42 ≈ fy=1110.32`)인데 `512×512`(**1:1**)로 비균등 리사이즈함. 수평 축이 1.333배 압축되어 차량 비율이 SD 1.5 자연 이미지 사전 분포와 어긋나고 원형 스플랫이 물리 공간에서 타원으로 왜곡됨. | `src/dataset.py` (`rgb_transforms`, `project_radar_to_2d`) | **높음** |
| **미보상 도플러(`V_r`)** | TJ4DRadSet의 `V_r`은 **자차 속도 미보상 상대 시선 속도(RRV)**임. 정지 6개 시퀀스(`02, 04, 08, 41, 42, 43`)는 점의 **98.70%**가 `V_r=0`인 반면, 나머지 38개 시퀀스는 **99.40%**가 음수임. 동일 정적 배경(건물·가로수·주차 차량)의 B채널 값이 자차 속도에 따라 매 프레임 달라짐. | `dataset/DATASET.md` Sec. 3 (`V_r` 분포) | **높음** |
| **극심한 희소성 & 편향** | `conditions_grid.png` 확인 결과 특히 교차로(`seq 37`)는 전체 픽셀의 **85~90% 이상이 빈 검은 영역**. `label_2` 상자의 **26.5%**에 레이더 점이 0개(보행자는 70.3%가 3점 미만). 또한 886개 프레임(6개 정지 시퀀스)은 이전 프레임과 90% 이상 동일한 중복 레이더 점군이며, 전 점의 **5.87%**가 `Z = -0.0`(`Beta = 0`) 수평면 아티팩트임. | `dataset/DATASET.md` Sec. 3 & 6, `outputs/samples/conditions_grid.png` | **높음** |
| **도메인 갭 & 낭비되는 Cross-Attn** | Frozen SD 1.5 U-Net은 LAION-5B 일반 도메인(회화·항공사진·동물 등) 사전 분포를 가지며(`outputs/samples/latest_grid.png` 참조), Cross-Attention 전체에 무정보 빈 문자열 `""`만 주입됨. ControlNet 단독으로 도메인 전환 + 희소 기하 복원을 동시에 떠안음. | `src/models_arch/sd15_model.py`, `outputs/samples/latest_grid.png` | **최상 (Critical)** |
| **Condition-CFG 부재** | 학습 시 Condition Dropout이 없고, 추론(`generate()`)도 `guidance_scale = 1.0` 단일 패스만 수행함. 조건부/비조건부 차분 가이던스가 없어 구조 선명도가 저하됨. | `src/models_arch/sd15_model.py` (`forward`, `generate`) | **높음** |
| **손실/스케줄/증강 부재** | ① 데이터 증강 0건(33개 시퀀스, 5,706프레임에 과적합 위험), ② 표준 `DDPMScheduler`(Non-Zero Terminal SNR → 강한 역광/야간 조명 표현 취약), ③ 균일 MSE 손실(빈 하늘/노면이 그래디언트의 대부분 차지), ④ HPO Pruner가 ControlNet Sudden Convergence(1,500~3,000 steps) 이전인 `1,000 step`에서 잠재 MSE만으로 조기 탈락시킴. | `src/dataset.py`, `src/trainer.py`, `config.yaml` | **중~높음** |
| **평가 지표 부실** | `val_loss`(잠재 MSE)와 **Inception Score(IS)**만 존재. IS는 ImageNet 클래스 다양성을 보상하므로 도심 주행과 무관한 환각 이미지가 더 높은 점수를 받을 수 있으며, **4D Radar ↔ 생성 CAM 기하 정합성** 및 **데이터 증강 실효성**을 전혀 측정하지 못함. | `src/trainer.py`, `hpo_runner.py` | **최상 (Critical)** |

---

## 2. 최신 유사 연구 및 기술 동향 (2023–2026)

본 연구의 특수성(**희소 4D Radar 단독 → 조밀 1인칭 CAM 생성**, **No LiDAR**, **이미지 데이터 증강 목적**)에 직접 적용 가능한 최신 연구 동향은 다음 5개 축으로 요약됩니다.

| 연구 분야 | 대표 논문 / 프레임워크 | 핵심 아이디어 | Diffusion_4DR 적용 시사점 |
|---|---|---|---|
| **ControlNet 구조·정합성 고도화** | **ControlNet++** (ECCV 2024), **Uni-ControlNet** (NeurIPS 2023), **ControlNet-XS** (2023), **SparseCtrl** (ECCV 2024) | ① 1-step 복원 이미지에 사전학습 판별 모델(깊이/분할)로 **Cycle-Consistency Reward Loss** 부과(ControlNet++). ② Local(2D) + Global(Token) **이중 어댑터 결합**(Uni-ControlNet). ③ 희소 조건 전용 인코더(SparseCtrl). | 잠재 MSE의 한계를 넘는 **Depth/Semantic Consistency 보조 손실**과 **3D Global + 2D Local 이중 조건화** 설계의 직접적 근거. |
| **Diffusion 학습 안정화 & 동적 범위** | **Min-SNR-γ** (ICCV 2023), **Zero Terminal SNR & v-prediction** (WACV 2024), **Offset Noise** (2023) | 타임스텝별 그래디언트 충돌을 `Min-SNR (γ=5)`로 균형화하고, 최종 타임스텝 SNR을 0으로 맞춰 극단적 명암(야간·역광) 복원력 확보. | ControlNet의 **Sudden Convergence 가속** 및 TJ4DRadSet의 강한 빛/어둠 장면 재현에 즉시 적용 가능. |
| **4D Radar 단독 Ego-Motion & 다중 프레임 누적** | **REVE** (Radar Ego-Velocity Estimator), **Radar4Motion** (2024), **RbFT-Net** (2026), **View-of-Delft (VoD)** | IMU/LiDAR/GNSS 없이 4D Radar `(X, Y, Z, V_r)`만으로 **3-Point RANSAC Doppler LSQ** 수행 → 자차 속도 추정, 정적/동적 분리, 다중 프레임 정합 누적. | 배포된 미보상 `V_r` 문제를 100% **RPC 단독**으로 해결하고, 점군 밀도를 2~4배 증강 가능. |
| **희소 4D Radar → 조밀 깊이/레이아웃 브리지** | **Depth Anything V2** (NeurIPS 2024), **Prompt Depth Anything** (CVPR 2025), **RadarCam-Depth** (ICRA 2024), **R4Det** (CVPR), **GRADE** (2026) | LiDAR GT 없이 단안 파운데이션 모델(Depth Anything V2)을 교사(Teacher)로 활용해 희소 4D Radar로부터 조밀 깊이/구조 맵을 먼저 복원한 뒤 생성·인식 모델의 조건으로 활용. | **No LiDAR 원칙을 지키면서** 85~90% 빈 픽셀 문제를 근본 해결하는 **장기 2-Stage Geometry Bridge** 아키텍처의 핵심 기반. |
| **자율주행 생성 모델 & 현대적 평가 지표** | **MagicDrive / MagicDriveDiT** (ICLR 2024/2025), **DrivingDiffusion** (ECCV 2024), **Panacea** (CVPR 2024), **CMMD** (CVPR 2024), **FD-DINOv2** (NeurIPS 2023), **4D-RaDiff / RadarGen** (2025–2026) | ① Inception 기반 IS/FID의 편향을 **CMMD(CLIP-MMD)** 및 **FD-DINOv2**로 대체. ② 생성 이미지를 사전학습 인식기(객체 검출기/분할기/깊이 추정기)에 통과시켜 **mAP · mIoU · Depth RMSE**로 제어 충실도 정량화. ③ **다운스트림 증강 성능 향상(ΔmAP)**으로 최종 가치 입증. | IS 중심의 현행 평가를 **5대 다축 정량·정성 평가 프레임워크**로 전면 개편하는 표준 기준선. |

---

## 3. 단기 개선 방안 (Short-Term: 현 SD 1.5 ControlNet 파이프라인 고도화)

> **목표 기간**: 1~2주 내 순차 검증 · **하드웨어**: RTX 4080 SUPER (16 GB) 그대로 유지 · **특징**: 기존 SD 1.5 + ControlNet 골격을 유지하면서 코드상 물리 버그와 학습 비효율을 즉시 제거하는 고임팩트 개선안.

### S1. Gaussian Splatting 물리 왜곡(Halo Artifact) 제거 및 무손실 Float 다채널 입력화
- **대상 모듈**: `src/dataset.py` (`_splat_tier_painter`, `project_radar_to_2d`), `src/models_arch/sd15_model.py` (`RadarPhysicsConditioningAdapter`)
- **문제 원인**: 현재 검은 배경 `(0, 0, 0)` 위에 alpha blending으로 스플래팅하여, halo 픽셀에서 `nearness`가 원거리로 오인되고 `doppler`가 `-0.7` 수준의 강한 음속으로 왜곡됨. 또한 8-bit PNG 저장 시 정밀도가 256단계로 양자화되고 `12ch → 3ch` 병목으로 물리 정보가 소실됨.
- **개선 후보**:
  1. **정규화 가중 스플래팅(Normalized Weight-Accumulated Splatting)**: 각 픽셀에 가우시안 가중치 $w_{ij}$와 가중 합 $\sum w_{ij} \mathbf{f}_k$를 별도 누적한 뒤, **깊이 정렬된 활성 영역 내에서 $\mathbf{f}(u,v) = \frac{\sum w \mathbf{f}}{\sum w}$로 정규화**하고, 감쇠 강도/점유 신뢰도 $c(u,v) = \min(1, \sum w)$를 독립 채널로 분리. (Halo에서도 원거리·허위 도플러 왜곡 0%).
  2. **무손실 다채널 Float 텐서 파이프라인**: 8-bit PNG 캐시 대신 compressed `.npz` (`float16`) 또는 PyTorch GPU On-the-fly Rasterization으로 전환.
  3. **ControlNet 직접 다채널 조건 주입 (`conditioning_channels = 8 ~ 12`)**: `12ch → 3ch` 압축 병목을 제거하고, `[Power, Log-Nearness, V_abs, Dynamic_Prob, Splat_Confidence, Point_Density, X_ray_depth, Y_ray_depth, Z_zero_flag]` 등 물리 채널을 ControlNet의 `controlnet_cond_embedding` 첫 합성곱 층으로 직접 입력(또는 잔차 어댑터 출력 채널을 ControlNet 입력 채널과 일치).

### S2. 4D Radar 단독 RANSAC Ego-Motion 추정 및 절대 도플러(`V_abs`)·동적 분리 채널 도입
- **대상 모듈**: `src/dataset.py` (신규 전처리 모듈 `estimate_radar_ego_velocity`)
- **원리 (No LiDAR / No GNSS / 100% RPC-Only)**:
  - 정적 배경 점 $i$의 단위 시선 벡터 $\mathbf{u}_i = \frac{[X_i, Y_i, Z_i]^T}{\text{Range}_i}$와 측정 상대 시선 속도 $V_{r,i}$는 자차 속도 $\mathbf{v}_{\text{ego}} \in \mathbb{R}^3$에 대해 $V_{r,i} \approx -\mathbf{u}_i^T \mathbf{v}_{\text{ego}}$를 만족함.
  - 프레임 내 점군에 **3-Point RANSAC + Least-Squares**를 적용(Power 가중 포함)하여 자차 속도 $\hat{\mathbf{v}}_{\text{ego}}$를 추정.
  - 각 점의 **보상된 절대 시선 속도** $V_{\text{abs}, i} = V_{r, i} + \mathbf{u}_i^T \hat{\mathbf{v}}_{\text{ego}}$ 및 **동적 객체 확률** $p_{\text{dyn}, i} = 1 - \exp\left(-\frac{V_{\text{abs}, i}^2}{2\sigma_v^2}\right)$ ($\sigma_v \approx 0.5\text{ m/s}$) 산출.
- **기대 효과**: 정지 6개 시퀀스와 주행 38개 시퀀스 간 도플러 분포 불일치를 완벽히 해소하며, 주행 차량·자전거·보행자(동적)와 건물·가로수·주차 차량(정적)을 모델이 명확히 구분해 생성할 수 있음.

### S3. 4:3 네이티브 종횡비 보존 해상도 전환 (`512×384` / `640×480`) — *[확정]*
- **대상 모듈**: `config.yaml`, `src/dataset.py`, `src/models_arch/sd15_model.py`
- **적용 방안** *(기존 `512×512` 1:1 비균등 리사이즈 폐기)*:
  - **`512×384` (잠재 격자 `64×48`, 기본 권장)**: `1280×960`의 정확한 4:3 비율 유지, 기존 `512×512` 대비 픽셀·VRAM·연산량 **25% 절감** → RTX 4080 SUPER에서 배치 크기 확대 및 학습 속도 향상.
  - **`640×480` (잠재 격자 `80×60`, 고해상도 옵션)**: `1280×960`의 정확히 1/2 정수 축소, 소형 객체(원거리 차량·보행자) 해상도 보존에 유리(VRAM은 `512×512` 대비 약 +17%, 16 GB 내 충분).
- **효과**: 수평 1.333배 압축 왜곡 제거 → SD 1.5의 차량/인물 비율 사전 지식과 완벽 정합, 원형 스플랫의 등방성(isotropy) 회복.

### S4. 도메인 갭 해소: Strict Frozen Base SD 1.5 기반 Learnable Domain Prompt Embedding — *[확정]*
- **대상 모듈**: `src/models_arch/sd15_model.py`, `src/trainer.py`
- **문제 원인**: 고정 빈 프롬프트 `""` + 완전 Frozen SD 1.5는 LAION-5B 일반 도메인을 출력하려는 강한 관성을 가짐.
- **적용 방안 (Base U-Net 100% 동결 원칙 엄수)**:
  - **Learnable Dataset-Level Prompt Token**: `empty_prompt_embeds` (`[1, 77, 768]`)를 고정 상수 대신 **학습 가능한 도메인 임베딩(Textual Inversion / Soft Prompt, 예: 8~16개 토큰)**으로 대체하고, ControlNet·PhysicsAdapter와 함께 EMA로 추적·학습함.
  - 추론 시 텍스트 프롬프트는 일절 입력받지 않으며(100% RPC-Only), Base U-Net 가중치를 단 하나도 수정하지 않으면서 학습된 고정 도메인 토큰이 "중국 도심 1인칭 블랙박스 카메라" 사전 분포를 안정적으로 활성화함.

### S5. 학습 목적 함수 · 노이즈 스케줄 · Condition-CFG 고도화
- **대상 모듈**: `src/models_arch/sd15_model.py`, `src/trainer.py`, `config.yaml`
- **세부 개선 항목**:
  1. **Min-SNR-γ Loss Weighting (`gamma = 5.0`)**: 각 타임스텝 $t$의 손실에 $w(t) = \frac{\min(\text{SNR}(t), \gamma)}{\text{SNR}(t)}$ 가중치를 적용하여 저/고주파 타임스텝 간 그래디언트 충돌을 완화하고 ControlNet의 **Sudden Convergence 도달 스텝 단축**.
  2. **Offset Noise (단기 즉시 적용) / Zero-Terminal SNR + v-prediction (확장)**:
     - 즉시 적용: `noise = torch.randn_like(latents) + 0.05 * torch.randn(B, 4, 1, 1)` 형태의 **Offset Noise**만 추가해도 TJ4DRadSet의 강한 역광·야간/고가도로 하부 암부 재현력이 즉각 개선됨.
     - 확장 적용: `DDPMScheduler`의 `rescale_betas_zero_snr=True` + `v_prediction` 전환(단, Zero-SNR 시 `snr==0` division-by-zero 클램핑 필수).
  3. **Condition Dropout (`p = 0.10 ~ 0.15`) + 추론 시 Control-CFG (`s = 2.0 ~ 4.5`)**: 학습 시 10~15% 확률로 `radar_condition`을 0 텐서로 마스킹하고, 추론 시 $\hat{\epsilon} = \epsilon_{\varnothing} + s \cdot (\epsilon_{c} - \epsilon_{\varnothing})$ 적용(선택적으로 `CFG Rescale 0.7` 병행). 레이더 조건에 대한 구조적 충실도와 객체 경계 선명도가 극적으로 향상됨.
  4. **Radar-Aware Spatial Loss Weighting**: 잠재 해상도(`64×48` 등)로 다운샘플링된 Radar 활성 영역 및 근거리(예: $Z < 50\text{m}$) 마스크 $M_{\text{radar}}$에 대해 픽셀별 가중치 $W = 1.0 + \lambda \cdot M_{\text{radar}}$ ($\lambda \in [0.5, 2.0]$)를 부여해, 빈 하늘/노면보다 **차량·보행자·도로 구조물** 복원에 그래디언트를 집중.

### S6. 물리 정합 데이터 증강 · 정지 프레임 불균형 보정 · HPO 정책 개선
- **대상 모듈**: `src/dataset.py`, `src/trainer.py`, `hpo_runner.py`, `config.yaml`
- **세부 개선 항목**:
  1. **정지·중복 프레임 리샘플링**: `DATASET.md`에서 확인된 6개 정지 시퀀스(`02, 04, 08, 41, 42, 43`, 886개 >90% 중복 프레임)와 5쌍의 바이트 동일 PNG가 학습을 편향시키지 않도록 **프레임 간 Radar 변화량/시퀀스 길이 역비례 `WeightedRandomSampler`** 적용. 또한 `include_unlabeled_train_frames: true` 활성화로 누락된 유효 학습 프레임 11장(`seq 06, 38`) 복구.
  2. **동기화 물리 데이터 증강 (Synchronized RPC-CAM Augmentation)**:
     - **Random Resized Crop / Scale Jitter (0.85~1.0x)**: CAM을 크롭할 때 카메라 내부 행렬 `P2`의 주점 $(c_x, c_y)$과 초점거리 $(f_x, f_y)$를 동일하게 보정하여 RPC를 재투영 → 33개 시퀀스의 시점 다양성을 기하학적으로 무손실 확장.
     - **Radar 물리 섭동 증강**: 학습 시 랜덤 포인트 드롭아웃(10~20%), 미세 Power(±1 dB) / `V_r`(±0.2 m/s) 지터, 그리고 `Z == -0.0` (`Beta == 0`, 5.87%) 수평면 아티팩트 점을 별도 플래그 채널로 명시화.
     - **동기화 좌우 반전 (Horizontal Flip — 조건부 Ablation)**: CAM 반전 시 `u -> W-1-u` 및 `X_cam, vx_ray` 부호 반전으로 2배 데이터 확보 가능. *(단, 중국 우측통행 차선·표지판 반전 부작용 가능성이 있으므로 Ablation으로 검증 후 채택 여부 결정)*
  3. **HPO Pruner & 탐색 공간 보정**:
     - `n_warmup_steps`를 `1000` → **`2500`**으로 상향하여 ControlNet Sudden Convergence 이전에 유망 Trial이 잠재 MSE만으로 조기 종료되는 문제 방지.
     - 학습률 상한을 `[1e-5, 2e-4]`로 확장하고, `max_train_steps`를 `10,000 ~ 15,000`까지 확대 검증(현재 5,706프레임 / `batch_size=8` 기준 7,000 steps ≈ 9.8 epochs).
     - `val_loss` 외에 저비용 **주기적 기하/분포 프록시 지표**(예: 64샘플 CMMD + Depth Consistency)를 Optuna 보조 기록 및 최종 모델 선정 기준으로 도입.

---

## 4. 중기 개선 방안 (Mid-Term: 3D+2D 하이브리드 조건화 및 기하 손실 확장)

> **목표 기간**: 1~2개월 · **하드웨어**: RTX 4080 SUPER (16 GB) 내 학습 가능 · **특징**: 2D 투영만의 구조적 한계(시야 외 정보 손실, 단일 프레임 희소성, 잠재 MSE의 기하 감독 부재)를 아키텍처·손실 수준에서 돌파.

### M1. Dual-Path 3D + 2D 하이브리드 조건화 (Global 3D Cross-Attn + Local 2D ControlNet)
- **핵심 통찰**:
  - TJ4DRadSet 4D Radar의 수평 시야는 **113°**로 단안 카메라(**59.9°**)보다 약 2배 넓음. 현재 2D 투영 시 카메라 FOV 밖의 4D Radar 정보(교차로 진입 차량, 도로 폭, 양측 건물/가로수 밀도, 자차 주행 속도)가 전량 버려짐.
  - 동시에 SD 1.5 U-Net 및 ControlNet의 모든 Cross-Attention 층이 빈 문자열 `""`으로 낭비되고 있으며, 코드베이스에 이미 `src/encoders/pointnet_plusplus.py` 및 `src/encoders/pointpillars.py`가 프로토타입으로 존재함.
- **제안 아키텍처 (`DualPathRadarControlNet`)**:
  ```mermaid
  flowchart TB
      RPC["Raw 4D Radar (N, 8)\n+ RANSAC v_ego & V_abs"] --> P2D["Path A: Local 2D Projection\nNormalized Splat Float Tensor (C, H, W)"]
      RPC --> P3D["Path B: Global 3D Encoder\nImproved PointPillars / PointTransformer\n(Wide 113 deg FOV + Scene Stats)"]
      P2D --> CN["ControlNet / Multi-Scale Adapter\n(Pixel-Aligned Spatial Residuals)"]
      P3D --> TOK["Scene & Object Tokens (B, K, 768)\n+ Zero-Init IP-Adapter / Cross-Attn Proj"]
      TOK -->|"Cross-Attention (Global Context)"| UNET["SD 1.5 U-Net"]
      CN -->|"Residual Skip Injection (Local Geometry)"| UNET
  ```
- **기대 효과**: Local Path가 픽셀 단위 객체 위치를 고정하고, Global 3D Path가 장면 유형(도심 교차로/고가도로/가로수길), 교통 밀도, 자차 주행 상태 등 전역 맥락을 Cross-Attention에 공급하여 **빈 픽셀 영역(하늘·노면·원거리 배경)의 환각을 대폭 억제**.

### M2. 4D Radar 단독 다중 프레임 시간 누적 (Ego-Compensated Multi-Frame Accumulation)
- **문제 원인**: 단일 프레임 4D Radar는 중앙값 2,220점(최소 93점)에 불과해 객체 실루엣(특히 보행자·자전거·원거리 승용차)이 불완전함.
- **해결 방안 (No LiDAR / No GNSS / 100% RPC-Only)**:
  - S2의 4D Radar 단독 RANSAC Ego-Velocity 추정 + 경량 **Doppler-ICP / Point-to-Plane 정합**으로 시퀀스 내 과거 $K$개 프레임($t-K, \dots, t-1$, 예: $K=2 \sim 4$)의 **정적(Static) 점군**을 현재 프레임 $t$ 좌표계로 워핑·누적.
  - 동적(Dynamic) 점은 Ghosting(잔상) 방지를 위해 현재 프레임 $t$만 유지하거나, 시간차 채널 $\Delta t \in \{0, -1, -2, \dots\}$를 추가해 *RbFT-Net* 방식의 시간 앵커(Temporal Anchor)로 구분 제공.
  - *(※ 운용 구분: 단일 프레임 독립 추론 모드와 스트리밍 누적 추론 모드를 별도 벤치마크하여 공정 비교)*

### M3. ControlNet++ 스타일 Cycle-Consistency & Foundation-Model Distillation 보조 손실
- **원리 (ControlNet++, ECCV 2024 차용)**:
  - 표준 잠재 MSE 손실은 최종 복원 이미지가 입력 Radar 기하를 따르는지 직접 감독하지 않음.
  - 학습 중 낮은 노이즈 타임스텝($t \le t_{\text{thresh}}$, 예: $t \le 250$)에 해당하는 배치 샘플에 한해 1-step 추정 $\hat{x}_0 = \frac{x_t - \sqrt{1-\bar{\alpha}_t}\hat{\epsilon}}{\sqrt{\bar{\alpha}_t}}$를 계산하고 Frozen VAE Decoder로 경량 디코딩(gradient checkpointing 활용)한 뒤 다음 보조 손실 부과:
    1. **Radar-Anchored Depth Consistency Loss**: Frozen **Depth Anything V2**로 $\hat{I}_0$의 상대 깊이 $\hat{D}$를 추출하여, Radar 투영 위치 $(u_i, v_i)$에서 실제 Radar 깊이 $Z_{\text{cam}, i}$와 scale/shift-invariant L1 손실 계산.
    2. **Perceptual Structure Loss (DINOv2 / LPIPS)**: $\hat{I}_0$와 실제 CAM $I$ 간 DINOv2 패치 토큰 코사인 유사도 또는 LPIPS 손실 부과 → 차량 형태와 도로 구조의 의미론적 왜곡 억제.
- **16 GB VRAM 최적화 전략**: 매 스텝 전체 배치가 아닌, $t \le 250$ 조건을 만족하는 마이크로 배치 내 최대 1~2장 및 `256×192` 다운샘플 해상도에서만 선택적으로 보조 손실을 계산해 VRAM 오버헤드를 2 GB 이하로 통제.

### M4. 경량 제어 어댑터(ControlNet-XS / T2I-Adapter) 비교 및 고속 샘플러 전환
- **ControlNet-XS / Multi-Scale Adapter 탐색**: 현재 ControlNet은 361M 파라미터로 5,706프레임 규모 대비 과매개변수화(over-parameterized)되어 과적합 및 느린 수렴 위험이 있음. 더 작은 용량의 ControlNet-XS 또는 T2I-Adapter와 비교 실험하여 소규모 데이터셋 최적 용량 탐색.
- **고속 ODE 샘플러 전환**: `DDIMScheduler` (25 steps) → **`DPMSolverMultistepScheduler` (DPM-Solver++ 2M Karras)** 또는 **`UniPCMultistepScheduler`** (12~15 steps) 적용으로 생성 품질 유지·향상 및 평가·대량 증강 생성 속도 ~2배 가속.

---

## 5. 장기 개선 방안 (Long-Term: 2-Stage Geometry Bridge · 차세대 백본 · 시계열 확장)

> **목표 기간**: 3~6개월+ · **특징**: 희소 4D Radar-to-Camera 생성의 근본적 난제(Ill-posed 3D Completion, 소형 객체 디테일, 시계열 깜빡임, 제어 가능한 데이터 증강)를 해결하는 차세대 연구 방향.

### L1. 2-Stage "Dense Geometry Bridge" 아키텍처 (No-LiDAR Camera-Distilled Pseudo-GT)
- **핵심 패러다임 전환**:
  - 희소 4D Radar 점군(85~90% 빈 픽셀)에서 단일 네트워크로 곧바로 포토리얼리스틱 RGB를 생성하는 것은 **(1) 3D 기하 보완(Sparse-to-Dense Completion)**과 **(2) 텍스처·조명 렌더링(Photorealistic Synthesis)**이라는 두 가지 고난도 역문제를 동시에 푸는 구조임.
  - **No-LiDAR 100% 준수 Pseudo-GT 구축**: 학습 단계에서만 이미 존재하는 paired CAM 이미지에 오프라인으로 **Depth Anything V2 (Dense Depth)** 및 **Mask2Former / OneFormer (Semantic Layout: Road, Car, Truck, Pedestrian, Cyclist, Building, Vegetation, Sky)**를 실행해 조밀 기하·의미론 의사 정답(Pseudo-GT)을 생성함. *(추론 시에는 CAM 미사용, 오직 RPC만 입력!)*

```mermaid
flowchart LR
    subgraph TrainOnly["오프라인 Pseudo-GT 구축 (학습 전용, No LiDAR)"]
        CAM_TR["Paired Train CAM"] --> DA2["Depth Anything V2\n(Dense Pseudo-Depth)"]
        CAM_TR --> SEG["Mask2Former / OneFormer\n(Dense Semantic Layout)"]
    end

    subgraph Stage1["Stage 1: Radar-to-Dense Geometry Network (RPC-Only)"]
        RPC_IN["4D Radar RPC\n(3D + 2D Multi-Ch)"] --> R2G["Lightweight Geometry Predictor\n(Sparse-to-Dense UNet / Transformer)"]
        R2G --> PRED_D["Predicted Dense Depth"]
        R2G --> PRED_S["Predicted Semantic Layout"]
    end

    DA2 -.->|"Supervision"| PRED_D
    SEG -.->|"Supervision"| PRED_S

    subgraph Stage2["Stage 2: Multi-Condition Diffusion Renderer"]
        PRED_D --> COND["Multi-Condition ControlNet / DiT"]
        PRED_S --> COND
        RPC_IN -->|"Exact Sparse 3D Anchors"| COND
        COND --> OUT["High-Fidelity Generated CAM"]
    end
```

- **기대 효과**: ControlNet/Diffusion은 조밀한 Depth·Semantic 조건 입력 시 이미 검증된 초고충실도 렌더링 성능을 발휘함. Stage 1이 희소 4D Radar를 조밀 기하 브리지로 변환하고, Stage 2가 원본 Radar 앵커와 결합해 렌더링함으로써 **원거리 차량·보행자 형태, 차선, 도로 경계 정합성을 비약적으로 끌어올릴 수 있음**.

### L2. 차세대 생성 백본 전환 (SDXL / SD 3.5 Medium / FLUX.1 + Flow Matching & 16-ch VAE)
- **전환 동기**: SD 1.5의 4-channel VAE는 512 해상도에서 원거리 보행자·자전거·신호등·표지판 등 소형 고주파 객체의 복원 한계가 명확함. 이미 코드베이스에 `src/models_arch/sd3_model.py` (MM-DiT + Flow Matching 프로토타입)가 준비되어 있음.
- **16 GB VRAM (RTX 4080 SUPER) 기반 현실적 전환 전략**:

| 백본 후보 | 핵심 강점 | RTX 4080 SUPER (16 GB) 학습 전략 (Base Backbone 100% 동결 기준) | 권장 단계 |
|---|---|---|---|
| **SDXL + ControlNet-XS** | SD 1.5 대비 월등한 사실성·구도, 넓은 생태계 | Frozen SDXL `bf16` + Gradient Checkpointing + `micro_bs=1~2` + Latent 사전 캐싱 기반 ControlNet-XS 학습 | 장기 1차 |
| **SD 3.5 Medium (2.5B) + Flow Matching** | **16-ch VAE**(소형 객체 선명도 대폭 향상), **MM-DiT Joint Attention**(3D Radar 토큰 자연 통합) | Frozen Base Transformer **FP8/NF4 양자화** + Latent/Embedding 사전 캐싱 + `AdamW8bit` + 경량 ControlNet/조건 어댑터 학습 | 장기 2차 (추천) |
| **FLUX.1-dev + ControlNet** | 최고 수준 포토리얼리즘 및 기하 일관성 | 12B 규모로 16 GB에서는 ControlNet 학습 메모리 제약이 큼; **24 GB+ VRAM(RTX 4090/A100)** 환경 확보 시 권장 | 인프라 확장 시 |

### L3. 시계열 일관성 확장 (Temporal Video Diffusion / Driving World Model)
- **동기**: TJ4DRadSet은 44개 연속 주행 시퀀스(94~285프레임)로 구성. 현행 프레임 독립 생성은 연속 프레임 간 차량 색상·배경 건물·조명이 깜빡여(flickering) 객체 추적(Tracking) 및 시계열 인식 증강에 제약이 큼.
- **방향**:
  1. **Temporal Attention 삽입 (AnimateDiff / SparseCtrl / MagicDrive 스타일)**: 공간 ControlNet 학습 완료 후, Frozen 공간 가중치 사이에 경량 Temporal Self-Attention 층을 추가하여 8~16프레임 4D Radar 클립을 동시 생성.
  2. **Autoregressive Latent Warping**: 이전 생성 프레임 $\hat{I}_{t-1}$을 S2의 4D Radar 자차 이동량으로 워핑한 저신뢰도 힌트를 다음 프레임 조건에 결합해 장기 시퀀스 일관성 유지.

### L4. 제어 가능한 데이터 증강 엔진화 (Appearance / Weather / Lighting Disentanglement)
- **연구 최종 가치 실현**: 본 연구는 **"이미지 데이터 증강"**이 핵심 목표임.
- **방향**: 학습 시 실제 CAM에서 추출한 **전역 외관·조명 스타일 벡터**(CLIP Image Style Embedding 또는 휘도·색온도·대비 히스토그램을 병목 차원으로 압축해 기하 정보를 제거)를 조건으로 분리(Disentangle) 주입. 추론 시에는 **동일 4D Radar 기하 구조**를 100% 유지하면서 맑음·흐림·강한 역광·황혼·야간·우천 스타일을 자유롭게 조합해 **1개의 RPC로부터 기하학적으로 동일한 N장의 다중 환경 증강 CAM**을 합성.

### L5. 카메라 내부 파라미터 일반화 및 다중 4D Radar 데이터셋 공동 학습
- **문제**: 현재 `sd15_model.py`에 TJ4DRadSet의 `fx, fy, cx, cy`가 하드코딩되어 타 데이터셋으로 일반화 불가.
- **방향**: 픽셀별 **Plücker Ray Embedding** $(\mathbf{d}, \mathbf{o} \times \mathbf{d})$을 조건 채널로 표준화하여 **View-of-Delft (VoD)**, **K-Radar**, **Dual-Radar** 등 타 4D Imaging Radar 데이터셋과의 공동 사전학습(Pre-training) 및 TJ4DRadSet 미세조정(Fine-tuning) 체계 구축.

---

## 6. 신규 정량적 · 정성적 평가 체계

현행 `val_loss`(잠재 MSE) + **Inception Score(IS)** 체계는 ① ImageNet 클래스 편향(주행과 무관한 환각 이미지가 고득점), ② 입력 4D Radar와의 기하 정합성 측정 불가, ③ 데이터 증강 실효성 미검증이라는 치명적 맹점을 가집니다. 이를 대체하는 **5대 다축(Multi-Pillar) 평가 프로토콜**을 수립합니다.

> **평가 데이터 원칙**: 모든 정량 평가는 **Val 전체 1,669프레임(9시퀀스)** 및 **Holdout `seq 05, 37`(371프레임, 대표 8프레임 포함)**에서 수행하며, 평가에만 사용하는 GT `label_2` 및 실제 CAM은 추론 입력으로 일절 전달하지 않습니다.

### 6.1. 정량적 평가 체계 (4 Pillars)

#### Pillar 1. 분포 사실성 및 지각적 품질 (Perceptual & Distributional Realism — IS 대체)

| 지표 | 특징 및 측정 대상 | 도입 근거 | 목표 방향 |
|---|---|---|---|
| **CMMD** *(주 지표 권장)* | **CLIP ViT-L/14 + RBF Kernel MMD** (Jayasumana et al., CVPR 2024) | Inception-v3 편향 제거, 가우시안 가정 불필요, **소표본(371~1,669장)에서도 비편향·안정적**이며 인간 평가와 최고 상관관계. | ↓ 낮을수록 우수 |
| **FD-DINOv2** *(주 지표 권장)* | **DINOv2 ViT-L/14 Fréchet Distance** (Stein et al., NeurIPS 2023) | 자기지도 시각 표현 기반으로 도로·차량 구조와 확산 모델 품질을 공정하게 평가. | ↓ 낮을수록 우수 |
| **FID** *(비교 기준선)* | Inception-v3 Fréchet Distance (Val 1,669장 기준) | MagicDrive, DrivingDiffusion, Panacea 등 기존 자율주행 생성 문헌과의 직접 비교용. | ↓ 낮을수록 우수 |
| **LPIPS / DISTS** | 동일 RPC에 대응하는 실제 CAM 대비 지각·텍스처 유사도 | 생성 다양성으로 인해 픽셀 단위 PSNR/SSIM은 불리하므로, 지각 공간(Alex/VGG LPIPS, DISTS)을 보조 지표로 활용. | ↓ 낮을수록 우수 |

#### Pillar 2. 4D Radar ↔ 생성 CAM 기하학적 정합성 (Geometric & Physical Alignment — 최핵심!)

> *"생성된 CAM의 차량·보행자·도로·건물이 입력 4D Radar의 3D 물리 좌표와 정확히 일치하는가?"*

1. **RDC (Radar-Anchored Depth Consistency) — 라벨 불필요(Label-Free)**:
   - 생성 CAM $\hat{I}$에 Frozen **Depth Anything V2**를 실행해 조밀 깊이 맵 $\hat{D}(u, v)$ 예측.
   - 입력 4D Radar 점의 카메라 투영 좌표 $(u_i, v_i)$에서 $\hat{D}(u_i, v_i)$를 샘플링하고, 실제 Radar 깊이 $Z_{\text{cam}, i}$와 affine-invariant (scale & shift 최소제곱 정합) 정렬 후 **AbsRel, RMSE(m), $\delta_1$ (<1.25), Spearman 순위 상관계수($\rho$)** 계산.
   - **Oracle 정규화**: 실제 CAM $I$에 동일 계산을 수행한 $\text{RDC}_{\text{real}}$을 상한선(Upper Bound)으로 함께 보고하여 **기하 정합 달성률($\text{RDC}_{\text{gen}} / \text{RDC}_{\text{real}}$)** 제시.
   - **거리 구간별 분해**: TJ4DRadSet 난이도 기준에 맞춰 **Near (<25m) / Mid (25~50m) / Far (50~70m, >70m)** 구간별 성능 리포트.

2. **ODA (Object-Level Detection Alignment) — 평가 전용 `label_2` 활용**:
   - 생성 CAM $\hat{I}$에 사전학습 2D 객체 검출기(**YOLOv8-L / RT-DETR / GroundingDINO**)를 실행.
   - **(A) GT `label_2` 2D BBox 대조** 및 **(B) Real CAM 검출 결과(Pseudo-Oracle) 대조**로 **2D mAP@0.5, Recall, Precision, Mean Box Center Error(px), Class-wise F1** 계산.
   - *데이터셋 정제 주의사항 (`DATASET.md` Sec. 6 반영)*: `label_2`의 2D bbox는 영상 경계로 잘려 있지 않으며 절댓값 $10^4$ 초과 이상치 108건이 존재하므로, 평가 스크립트에서 반드시 `z > 0` 필터링 및 `[0, 1280] × [0, 960]` 경계 클리핑 전처리 후 평가.
   - **레이더 밀도·클래스 층화 분석**: GT 박스 내 레이더 점 수(`pts >= 3` vs `pts = 1~2` vs `pts = 0`) 및 클래스(`Car, Truck, Cyclist, Pedestrian`)별 Recall을 분리 집계하여 *"레이더 반사가 존재하는 객체의 생성 충실도"*와 *"미반사 객체 누락률"*을 명확히 분리 진단.

3. **SLA (Scene Layout & Semantic Alignment)**:
   - 생성 CAM $\hat{I}$와 실제 CAM $I$에 Frozen **Mask2Former / OneFormer** (Cityscapes/Mapillary Vistas 사전학습)를 적용하여 핵심 주행 클래스(`Road, Sidewalk, Car, Truck/Bus, Pedestrian/Rider, Building, Vegetation, Sky`)의 **Semantic mIoU** 측정.

#### Pillar 3. 조건 제어력 · 다중 시드 일관성 · 인과 민감도 (Controllability & Causal Fidelity)

1. **Multi-Seed Structural Consistency vs. Appearance Diversity**:
   - 동일 RPC에 대해 독립 시드 $K$개(`seeds = [42, 123, 777, 1024, 2026]`)로 생성한 이미지 집합 $\{\hat{I}^{(k)}\}_{k=1}^K$에 대해:
     - **기하·구조 일관성 (높은 일관성 요구)**:
       - **Cross-Seed Depth Std / L1**: 시드 간 Depth Anything V2 깊이 맵 편차 (↓ 낮을수록 기하 구조가 견고히 고정됨).
       - **Cross-Seed Semantic mIoU**: 시드 간 Mask2Former 분할 맵 평균 IoU (↑ 높을수록 도로·차량 레이아웃 일관).
       - **Cross-Seed BBox Agreement**: 시드 간 검출된 차량 바운딩 박스의 평균 매칭 IoU (↑).
     - **외관 다양성 (증강 가치 — Mode Collapse 방지)**:
       - **Conditional LPIPS Diversity**: 시드 쌍 간 평균 LPIPS (너무 낮으면 Mode Collapse, 적정 범위 유지가 이상적).
     - **Disentanglement Ratio (신규 제안 지표)**:
       $$\text{DR} = \frac{\text{Variance}_{\text{seed}}(\text{Empty / Appearance Regions})}{\text{Variance}_{\text{seed}}(\text{Radar-Occupied / Structural Depth}) + \epsilon}$$
       레이더로 고정된 객체·깊이 구조는 시드 변화에도 안정적이면서, 비조건부 외관(차량 색상, 하늘, 조명)만 풍부하게 변할수록 높은 값을 가짐.

2. **Counterfactual Perturbation Sensitivity Test (인과적 조건 민감도 테스트)**:
   - 모델이 실제로 입력 4D Radar를 보고 객체를 생성하는지, 아니면 데이터셋의 "평균적 도로 장면"만 암기해 그리는지 검증하는 인과 테스트:
     - **Object Deletion Test**: 특정 차량 영역의 레이더 점 클러스터만 제거한 RPC $\text{RPC}_{\text{del}}$로 생성했을 때, 해당 BBox 위치에서 검출기 신뢰도가 하락하는 비율(**Deletion Drop Rate**).
     - **Object Shift Test**: 차량 클러스터를 수평으로 $\Delta u \in \{\pm 40, \pm 80\}\text{ px}$ 평행 이동한 RPC $\text{RPC}_{\text{shift}}$로 생성했을 때, 생성된 차량의 검출 중심 이동량 $\Delta \hat{u}$와 실제 $\Delta u$ 간의 오차(**Shift Tracking Error, px**).

#### Pillar 4. 다운스트림 이미지 데이터 증강 실효성 (Downstream Augmentation Utility — 궁극 검증)

| 프로토콜 | 실험 구성 | 평가 대상 | 핵심 지표 |
|---|---|---|---|
| **Protocol A: TSTR** *(Train on Synthetic, Test on Real)* | 생성 CAM(Train 5,706 RPC 기반) + 원본 `label_2`로만 2D 객체 검출기(YOLOv8 / Faster R-CNN) 학습 | 실제 Val / Holdout CAM | Synthetic-Only mAP@0.5 (Real-Only 대비 달성률 %) |
| **Protocol B: Real + Syn 증강 이득** | Real Train 단독 vs. **Real Train + Multi-Seed 생성 CAM(1x~3x 증강)** 혼합 학습 | 실제 Holdout (`seq 05, 37`) 및 악조건 Val (`seq 30, 31, 34` 역광) | **ΔmAP (+AP gain)**, 특히 소수 클래스(`Pedestrian, Cyclist, Truck`) 개선폭 |
| **Protocol C: Low-Data Regime** | 실제 학습 CAM의 10% · 25%만 사용 + 생성 CAM으로 나머지 RPC 보강 | 실제 Val / Holdout CAM | 소량 라벨 환경에서의 성능 회복률 |

### 6.2. 체계적 정성적 평가 프로토콜 (Pillar 5: Structured Qualitative Protocol)

단순 이미지 그리드 육안 확인을 넘어, 재현 가능하고 편향 없는 정성적 진단 체계를 정립합니다.

1. **4-패널 정합성 진단 시각화 (Diagnostic Visual Sheet)**:
   - 모든 평가 샘플에 대해 `[① 2D Radar Condition | ② Real CAM + RPC Overlay | ③ Gen CAM + RPC Overlay + Det BBox | ④ Depth Anything V2 Diff Map]` 4-패널 시트를 자동 생성.
   - **개인정보/배포 규정 준수 (`DATASET.md` Sec. 9 `隐私问题.txt`)**: 논문·보고서에 실제 CAM을 수록할 경우 반드시 차량 번호판·보행자 얼굴·표지판 블러 처리를 적용하는 후처리 파이프라인을 평가 도구에 포함.

2. **층화 스트레스 테스트 갤러리 (Stratified Stress-Test Gallery)**:
   - 기존 8개 Holdout 샘플(`seq 05`, `seq 37`)에 더해, Val 셋에서 다음 5가지 난이도 범주의 대표 프레임을 고정 선정하여 비교:
     - **그룹 A (`00~26` 보정)** vs. **그룹 B (`27~43` 보정)** 교차 검증
     - **고밀도 장면** (>3,500점) vs. **극희소 장면** (<500점, 예: `seq 24` 또는 원거리 교차로)
     - **정지 장면** (`V_r = 0`, `seq 41`) vs. **고속/다수 동적 객체 장면**
     - **악조명 장면**: 강한 역광·렌즈 플레어(`seq 30, 31, 34`), 고가도로 하부·어두운 장면
     - **근거리 소형 VRU 장면**: 보행자·자전거가 근거리(<25m)에 다수 존재하는 장면

3. **실패 유형 분류표 (Failure Mode Taxonomy) 및 블라인드 인간 평가 루브릭**:
   - 정성 리뷰 시 발생 오류를 6가지 코드로 태깅해 정량화: `FM-1 위치 이탈(Misalignment)`, `FM-2 미반사 객체 누락(Miss)`, `FM-3 허위 차량 환각(Ghost Object)`, `FM-4 비율·형태 붕괴(Deformation)`, `FM-5 도메인 붕괴/비현실 텍스처(Domain Drift)`, `FM-6 시드 간 기하 붕괴(Seed Instability)`.
   - 블라인드 A/B 평가 루브릭(1~5점 리커트 척도): **시각 사실성(Photorealism)**, **레이더 기하 일치도(Geometric Alignment)**, **소형 객체 선명도(VRU Fidelity)**, **아티팩트 부재(Artifact-Free)**.

---

## 7. 우선순위 매트릭스 및 단계별 실험(Ablation) 로드맵

### 7.1. 개선 후보 종합 우선순위 매트릭스

| ID | 구분 | 개선 항목 | 예상 성능 임팩트 | 구현 난이도 | 16 GB VRAM 호환 | 선행 의존성 |
|---|---|---|---|---|---|---|
| **E-Core** | 평가 | **신규 평가 파이프라인 구축 (CMMD, FD-DINOv2, RDC, ODA, Multi-Seed Consistency)** | **최상** (모든 실험의 나침반) | 중 | O (오프라인 평가) | 없음 (최우선 권장) |
| **S1** | 단기 | **정규화 Splatting(Halo 버그 제거) + Float 다채널 조건 텐서** | **최상** | 중하 | O | 없음 |
| **S5** | 단기 | **Min-SNR-γ + Offset Noise + Condition Dropout & Control-CFG + Spatial Loss** | **최상** | 낮음 | O | 없음 |
| **S4** | 단기 | **Strict Frozen Base 기반 Learnable Domain Prompt Token** *(확정)* | **최상** | 낮음 | O | 없음 |
| **S3** | 단기 | **4:3 네이티브 해상도 (`512×384` / `640×480`) 전환** *(확정)* | **높음** | 낮음 | O (`512×384`는 VRAM -25%) | 없음 |
| **S2** | 단기 | **4D Radar 단독 RANSAC Ego-Motion 추정 (`V_abs` + 동적/정적 마스크)** | **높음** | 중 | O (CPU 전처리) | S1과 결합 시 시너지 극대화 |
| **S6** | 단기 | **동기화 물리 증강 + 정지 프레임 가중 샘플링 + HPO Pruner 보정** | **중~높음** | 낮음~중 | O | 없음 |
| **M1** | 중기 | **Dual-Path 3D + 2D 하이브리드 조건화 (Global 3D Cross-Attn + Local ControlNet)** | **높음** | 중상 | O | S1, S2 |
| **M3** | 중기 | **ControlNet++ 스타일 Depth/DINOv2 Cycle-Consistency 보조 손실** | **높음** | 중상 | O (저스텝 부분 디코딩) | S5, E-Core |
| **M2** | 중기 | **4D Radar 단독 다중 프레임 시간 누적 (Doppler-ICP)** | **중~높음** | 중상 | O | S2 |
| **M4** | 중기 | **DPM-Solver++ / UniPC 고속 샘플러 & ControlNet-XS 용량 비교** | **중** (속도 2x) | 낮음~중 | O | S5 |
| **L1** | 장기 | **2-Stage Dense Geometry Bridge (Camera-Distilled Depth/Semantic → Diffusion)** | **최상 (패러다임 전환)** | 높음 | O (2단계 분리 학습) | S1, S2, E-Core |
| **L2** | 장기 | **차세대 백본 전환 (SDXL / SD 3.5 Medium Flow Matching & 16-ch VAE)** | **최상** | 높음 | O (FP8/조건 어댑터/캐싱 필수) | S1~S5 교훈 반영 |
| **L4** | 장기 | **외관·기상 스타일 분리 제어 증강 엔진화 + Downstream ΔmAP 검증** | **높음 (연구 완성)** | 중상 | O | M1 또는 L1 |
| **L3** | 장기 | **Temporal Video Diffusion 시계열 일관성 확장** | **높음** | 높음 | 제한적 (클립 길이 제한) | L1 또는 L2 |
| **L5** | 장기 | **Plücker Ray 일반화 및 VoD / K-Radar 교차 데이터셋 공동 학습** | **중~높음** | 높음 | O | L1/L2 안정화 이후 |

### 7.2. 권장 단계별 실행(Ablation) 로드맵

```mermaid
flowchart LR
    P0["Phase 0: 평가 기준선 구축\nE-Core (CMMD, FD-DINOv2, RDC, ODA)\n현행 SD 1.5 Baseline 7k step 측정"] --> P1["Phase 1: 단기 물리·학습 핵심 수정\nS1 (Halo 제거/Float) + S3 (4:3)\n+ S4 (Domain Token) + S5 (CFG/Min-SNR)"]
    P1 --> P2["Phase 2: 4D Radar 물리 고도화\nS2 (RANSAC V_abs/Dynamic)\n+ S6 (증강/불균형 보정/HPO 개선)"]
    P2 --> P3["Phase 3: 중기 구조·손실 확장\nM1 (3D+2D Dual-Path)\n+ M2 (Multi-Frame) + M3 (Cycle Loss)"]
    P3 --> P4["Phase 4: 장기 패러다임 도약\nL1 (2-Stage Dense Geometry Bridge)\n+ L2 (SD3.5/SDXL) + L4 (증강 ΔmAP 입증)"]
```

1. **Phase 0 (Baseline + 신규 평가 고정)**: 코드 수정 전, 현행 SD 1.5 ControlNet Baseline을 RTX 4080 SUPER에서 `7,000 steps` 학습한 체크포인트에 대해 신규 평가 지표(**CMMD, FD-DINOv2, RDC, ODA, Multi-Seed Consistency**) 기준 점수를 확보.
2. **Phase 1 (Quick-Win Ablation, 가장 큰 성능 도약 기대)**: `S1 → S3 → S5 → S4`를 1개씩 누적 적용(Cumulative Ablation)하며 각 항목의 CMMD·RDC·ODA 개선 기여도를 정량 기록.
3. **Phase 2 (Radar 물리 & 데이터 효율 극대화)**: `S2 (RANSAC V_abs + Dynamic Mask)`와 `S6 (정지 프레임 리샘플링 + 동기화 크롭/레이더 증강 + HPO 보정)` 적용.
4. **Phase 3 (아키텍처·손실 심화)**: `M1 (3D+2D Dual-Path)` → `M3 (ControlNet++ Depth/DINOv2 Loss)` → `M2 (다중 프레임 누적)` 순으로 검증하여 2D ControlNet 단일 경로의 상한선 돌파.
5. **Phase 4 (차세대 아키텍처 & 증강 실효성 최종 입증)**: `L1 (2-Stage Dense Geometry Bridge)` 및 `L2 (SD 3.5 Medium / SDXL)` 도입 후, **Pillar 4 (TSTR 및 Real + Synthetic ΔmAP)**를 통해 본 연구의 궁극적 목적인 **이미지 데이터 증강 효과**를 최종 입증.

---

## 8. 참고 문헌

1. **ControlNet**: Zhang et al., *"Adding Conditional Control to Text-to-Image Diffusion Models"*, ICCV 2023.
2. **ControlNet++**: Li et al., *"ControlNet++: Improving Conditional Controls with Efficient Consistency Feedback"*, ECCV 2024.
3. **Uni-ControlNet**: Zhao et al., *"Uni-ControlNet: All-in-One Control to Text-to-Image Diffusion Models"*, NeurIPS 2023.
4. **ControlNet-XS**: Zavadski et al., *"ControlNet-XS: Designing an Efficient and Effective Architecture for Controlling Text-to-Image Diffusion Models"*, ECCV 2024.
5. **SparseCtrl**: Guo et al., *"SparseCtrl: Adding Sparse Controls to Text-to-Video Diffusion Models"*, ECCV 2024.
6. **Min-SNR Weighting**: Hang et al., *"Efficient Diffusion Training via Min-SNR Weighting Strategy"*, ICCV 2023.
7. **Zero Terminal SNR**: Lin et al., *"Common Diffusion Noise Schedules and Sample Steps are Flawed"*, WACV 2024.
8. **TJ4DRadSet**: Zheng et al., *"TJ4DRadSet: A 4D Radar Dataset for Autonomous Driving"*, IEEE ITSC 2022.
9. **View-of-Delft (VoD) & 4D Radar Ego-Motion**: Palffy et al., *"Multi-Class Road User Detection With 3+1D Radar in the View-of-Delft Dataset"*, IEEE RA-L 2022; Kellner et al. / REVE / Radar4Motion (RANSAC Doppler Ego-Velocity Estimation).
10. **Depth Anything V2 & Prompt Depth Anything**: Yang et al., *"Depth Anything V2"*, NeurIPS 2024; Lin et al., *"Prompting Depth Anything for 4K Resolution Accurate Metric Depth Estimation"*, CVPR 2025.
11. **4D Radar-Camera Depth Completion**: Li et al., *"RadarCam-Depth"*, ICRA 2024; *"R4Det"*, CVPR; *"RbFT-Net"* & *"GRADE"* (2025–2026).
12. **Autonomous Driving Generation & Evaluation**: Gao et al., *"MagicDrive: Street View Generation with Diverse 3D Geometry Control"*, ICLR 2024; Li et al., *"DrivingDiffusion"*, ECCV 2024; Wen et al., *"Panacea"*, CVPR 2024; *"4D-RaDiff"* & *"RadarGen"* (2025–2026).
13. **Modern Generative Metrics**: Jayasumana et al., *"Rethinking FID: Towards a Better Evaluation Metric for Image Generation (CMMD)"*, CVPR 2024; Stein et al., *"Exposing Flaws of Generative Model Evaluation Metrics and Their Unfair Treatment of Diffusion Models (FD-DINOv2)"*, NeurIPS 2023.
