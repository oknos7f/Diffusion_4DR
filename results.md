# 4D Radar-Conditioned Diffusion Pipeline 개편 결과 보고서 (`results.md`)

---

## 1. 문제 상황 및 에러 내용

### 1.1 기존 파이프라인(PointNet++ 기반 임베딩 결합 방식)의 구조적 한계
1. **공간 기하 정보 손실 (Spatial Geometry Loss)**:
   - 기존 파이프라인(`src/encoders/pointnet_plusplus.py`, `src/models_arch/sd15_model.py`)은 4D Radar 3차원 포인트 클라우드 `[x, y, z, power, doppler]`를 `PhysicsAwareRadarEncoder`(PointNet++)로 처리한 뒤, `nn.Linear(n_balls_l2, 77)` 선형 투영을 통해 `[Batch, 77, 768]` 형태의 1D 토큰 시퀀스로 압축하여 Stable Diffusion 1.5의 Cross-Attention 텍스트 임베딩(`encoder_hidden_states`)을 대체하였습니다.
   - 이 과정에서 카메라 이미지 평면 `(x, y)`와의 픽셀 단위 2D 기하학적 정렬(Spatial Alignment) 정보가 소실되어, 특정 거리 및 방위각에 위치한 차량·보행자·구조물 등의 객체가 생성 이미지에서 누락되거나 잘못된 위치에 생성되는 문제가 발생했습니다.
2. **E2E 검증 중 발생한 런타임 이슈 및 예외**:
   - **이슈 A (오프라인/로컬 캐시 환경에서의 `CLIPTextModel` 네트워크 대기 현상)**:
     - 로컬 HuggingFace 캐시(`models--runwayml--stable-diffusion-v1-5`)에 `vae`, `unet`, `scheduler`, `tokenizer`만 캐싱되어 있고 `text_encoder` 가중치 파일은 캐싱되어 있지 않은 상태에서 `CLIPTextModel.from_pretrained("runwayml/stable-diffusion-v1-5", subfolder="text_encoder")` 호출 시 원격 허브 연결 대기 및 타임아웃(`SIGTERM` / `OSError`)이 발생했습니다.
   - **이슈 B (`bitsandbytes` CUDA 13.2 바이너리 부재 경고)**:
     - Windows CUDA 13.2 환경에서 `bitsandbytes` 로드 시 `libbitsandbytes_cuda132.dll` 부재로 인해 `RuntimeError` 경고가 발생하며 `use_8bit_adam=True` 설정 시 학습 루프에서 예외가 발생할 수 있는 취약점이 확인되었습니다.

---

## 2. 원인 분석

1. **Cross-Attention 단독 조건 주입의 한계**:
   - Stable Diffusion 1.5의 U-Net Cross-Attention 레이어는 전역적 의미론(Global Semantics)을 주입하도록 설계되어 있어, 희소하고 정밀한 3D/2D 센서 좌표계 기하 구조를 공간 해상도별 Feature Map(`64×64`, `32×32`, `16×16`, `8×8`)에 직접 전달하지 못합니다.
2. **센서 물리적 사양 및 전체 데이터셋(9,000개) 기준 정규화**:
   - 기존 `polar_to_cartesian`에 하드코딩된 센서 물리 스펙은 실제 데이터 수집 센서의 물리적 한계를 반영하고 있습니다:
     - **Grid Bins**: Range `256` (`[0.0, 255.0]`), Azimuth `107` (`[-53.0°, +53.0°]`), Elevation `37` (`[0.0°, 36.0°]`, 중심 광축 `18.0°`)
     - **Cartesian Physical Limits**: $x \in [0.0, 255.0]$, $y \in [-203.7, 203.7]$, $z \in [0.0, 149.9]$
     - **Doppler Physical Limits**: 전체 9,000개 데이터셋 기준 센서 물리 한계인 `[-20.0, 20.0] m/s` (`valid_doppler = np.clip(valid_doppler / 20.0, -1.0, 1.0)`)
     - **Power Physical Limits**: `10 * np.log10(np.clip(raw_power, 1e-6, None))` (dB 변환 후 상위 $K=4096$ 포인트 기준 `[p_min, p_max] -> [0.0, 1.0]` 정규화)
   - `dataset/samples` 내 8개 파일은 전체 9,000개 데이터셋의 극히 일부(검증용 샘플)이므로, 샘플 8개의 국소적 분포가 아닌 기존 `polar_to_cartesian`에 하드코딩된 센서 물리 한계(`Range: [0.0, 255.0]`, `Doppler: [-20.0, 20.0]`, `Elevation: [0.0°, 36.0°]`, `Azimuth: [-53.0°, 53.0°]`)와 `config.yaml`의 데이터셋 사양(`rgb_raw_width: 2560`, `rgb_raw_height: 720`, `rgb_target_resolution: 512`, `rpc_num_points: 4096`, `train_idx_path`, `val_idx_path`)을 엄격히 준수해야 외부 학습 서버 업로드 시 전체 9,000개 데이터셋에서 왜곡 없이 학습됩니다.
3. **고정 빈 프롬프트(`""`) 조건화 요구사항 분석**:
   - SD 1.5 U-Net 및 ControlNet의 `CrossAttnDownBlock2D` 블록은 `encoder_hidden_states` (`(B, 77, 768)`) 입력을 필수 인자로 요구합니다. 텍스트 프롬프트 간섭을 완전히 배제하기 위해 `""` (empty string)에 대응하는 `(1, 77, 768)` 고정 임베딩 버퍼를 제공하며, 로컬 캐시 우선 로드(`local_files_only=True`) 및 오프라인 환경에서의 고정 영벡터(`torch.zeros((1, 77, 768))`) 폴백 메커니즘을 적용했습니다.

---

## 3. 자체 해결 방법 및 구현 변경 사항

### 3.1 센서 하드코딩 물리 스펙을 보존한 전처리 파이프라인 개편 (`src/dataset.py`)
1. **센서 물리 스펙 기반 포인트 클라우드 추출 (`extract_radar_point_cloud`)**:
   - 기존 `polar_to_cartesian`의 하드코딩 센서 상수(`range_val=256`, `azimuth_val=107`, `elevation_val=37`, `rho_1d=[0, 255]`, `azimuth_1d=deg2rad([-53, 53])`, `phi_1d=deg2rad([0, 36])`, `power_db = 10 * log10(clip(raw_power, 1e-6, None))`)를 그대로 보존하여 상위 `rpc_num_points=4096`개 포인트를 **`(Azimuth, Elevation, Range, Doppler, Power)`** 구조의 `(N, 5)` 배열로 추출합니다.
2. **카메라-레이더 캘리브레이션 기반 2D 사영 (`project_radar_to_2d`)**:
   - **구면 좌표계 $\to$ 3D 레이더 직교 좌표계 $(x, y, z)$**:
     $$r_{\text{proj}} = r \cos(\phi), \quad x = r_{\text{proj}} \cos(a) \in [0.0, 255.0], \quad y = r_{\text{proj}} \sin(a) \in [-203.7, 203.7], \quad z = r \sin(\phi) \in [0.0, 149.9]$$
   - **외부 파라미터(Extrinsic $[R_{\text{ext}} \mid \mathbf{t}_{\text{ext}}]$) 변환**:
     - 고각 범위 `[0°, 36°]`의 중심 광축(`18.0°`)을 카메라 수평 광축에 정렬하는 Pitch 회전 및 좌표축 변환(`Radar [X_fwd, Y_left, Z_up] -> Camera [X_right, Y_down, Z_fwd]`)을 수행합니다.
   - **내부 파라미터(Intrinsic $K$) 및 `config.yaml` 해상도 규격 반영**:
     - `config.yaml`의 스테레오 원본 규격(`rgb_raw_width: 2560`, `rgb_raw_height: 720`)에서 좌측 단안 카메라 크롭(`mono_width: 1280`, `mono_height: 720`) 기준 초점거리($f_x = 640 / \tan(53^\circ) \approx 482.27$, $f_y = 360 / \tan(18^\circ) \approx 1107.97$, $c_x = 640, c_y = 360$)를 적용하고, `rgb_target_resolution: 512`로 스케일링하여 2D 픽셀 좌표 `(x, y)`로 사영합니다.
3. **3채널 선형 변환 (RGB Feature Mapping)**:
   - 기존 `polar_to_cartesian`의 센서 물리 한계를 그대로 사용하여 `[0, 255]` 범위의 3채널 RGB 값으로 선형 매핑합니다:
     - **$R = \text{Doppler}$**: 센서 물리 한계 `[-20.0, 20.0]` 기준 선형 변환
       $$R = \text{clip}\left(\frac{\text{Doppler} - (-20.0)}{20.0 - (-20.0)}, 0.0, 1.0\right) \times 255.0$$
     - **$G = \text{Range}$**: 센서 물리 한계 `[0.0, 255.0]` 기준 선형 변환
       $$G = \text{clip}\left(\frac{\text{Range} - 0.0}{255.0 - 0.0}, 0.0, 1.0\right) \times 255.0$$
     - **$B = \text{Power}$**: 유효 포인트의 dB 반사 강도 `[p_min, p_max]` 기준 선형 변환
       $$B = \text{clip}\left(\frac{\text{Power}_{\text{dB}} - P_{\min}}{P_{\max} - P_{\min}}, 0.0, 1.0\right) \times 255.0$$
4. **배경 및 다중 포인트 충돌 처리 (Depth Ordering & Aggregation)**:
   - 빈 픽셀 영역(배경)은 `(0, 0, 0)`으로 초기화합니다.
   - 동일 픽셀에 여러 포인트가 겹칠 경우 **Depth Ordering (`agg_mode="depth_max"`)**을 통해 원거리 포인트부터 근거리 포인트 순(`np.lexsort((valid_power, -r_vec))`)으로 렌더링하여 근거리 객체가 우선순위를 갖도록 처리하며, 최댓값 집계(`"max"`) 및 평균 누적(`"accumulate"`) 모드도 지원합니다.
5. **데이터셋 및 사전 분할 인덱스 호환성 (`RadarCameraDataset`)**:
   - `config.yaml`에 정의된 `train_idx_path: "dataset/splits/train_idx.npy"` 및 `val_idx_path: "dataset/splits/val_idx.npy"`를 로드하여 전체 9,000개 데이터셋의 사전 분리된 학습/검증 분할을 그대로 사용합니다.

### 3.2 ControlNet 기반 모델 아키텍처 및 외부 서버 학습 파이프라인 (`src/models_arch/sd15_model.py`, `src/trainer.py`, `hpo_runner.py`, `config.yaml`)
1. **PointNet++ 및 텍스트 인코더 교체 로직 제거**:
   - 기존 `PhysicsAwareRadarEncoder` 결합 코드를 제거하고, `StableDiffusionControlNetRadarConditioned` 클래스를 구현했습니다.
2. **Base SD 1.5 U-Net 및 VAE Freeze(Lock) 처리**:
   - `self.unet`과 `self.vae`의 모든 가중치에 대해 `requires_grad = False` 및 `.eval()` 모드를 강제하여 Base 모델을 완전히 동결했습니다(`unet_trainable = 0`, `vae_trainable = 0`).
3. **Trainable ControlNet 및 Zero-Convolution 초기화 검증**:
   - `ControlNetModel.from_unet(self.unet, conditioning_channels=3, load_weights_from_unet=True)`를 통해 SD 1.5 U-Net 인코더 블록 및 미들 블록의 가중치를 복제한 Trainable Copy(`361,279,120` 파라미터)를 생성했습니다.
   - 입력부 `controlnet_cond_embedding.conv_out`, 각 Skip-Connection(`controlnet_down_blocks`), Middle Block(`controlnet_mid_block`)의 **Zero-Convolution** 가중치/편향을 0으로 초기화 및 검증(`max|w| = 0.0`)했습니다.
4. **학습 중/종료 후 `dataset/samples` 검증 연동**:
   - 학습 중 매 `val_loss_frequency` (500 step)마다 `dataset/samples`의 8개 샘플을 통해 `sample_{global_step}.png`를 생성하여 시각적 검증을 수행하며, HPO 완료 후 최우수 모델 평가(`calculate_is_for_best_model`) 시에도 `dataset/samples`에 대한 최종 검증 이미지(`final_samples.png`)와 검증 데이터셋(`val_idx.npy`, 1,000개 샘플)에 대한 Inception Score(IS)를 산출합니다.

---

## 4. `dataset/samples` 기반 추론 테스트 (실행 확인 및 디버깅)

`test_e2e.py`를 통해 `dataset/samples` 내 8개의 4D Radar 샘플 전체에 대한 2D 사영 전처리, ControlNet + Frozen SD 1.5 U-Net 1-Step 추론 생성, 그리고 1-Step 학습 Forward/Backward 그래디언트 흐름 검증을 완주했습니다.

### 4.1 실행 로그 요약
```text
======================================================================
[E2E Verification] 4D Radar 2D Projection + ControlNet SD 1.5 Pipeline
======================================================================
[1/4] Found 8 radar samples in 'dataset\samples': ['0900667.npy', '1000205.npy', '1000386.npy', '1100447.npy', '1600296.npy', '1600397.npy', '1800474.npy', '1800580.npy']
  - 0900667.npy: raw=(2, 256, 107, 37) -> pts=(4096, 5) (Az,El,R,D,P) -> 2D Map=(512, 512, 3), active_pixels=14321, R(Doppler)=[118,138], G(Range)=[17,109], B(Power)=[1,196]
  - 1000205.npy: raw=(2, 256, 107, 37) -> pts=(4096, 5) (Az,El,R,D,P) -> 2D Map=(512, 512, 3), active_pixels=18174, R(Doppler)=[116,137], G(Range)=[8,213], B(Power)=[1,216]
  - 1000386.npy: raw=(2, 256, 107, 37) -> pts=(4096, 5) (Az,El,R,D,P) -> 2D Map=(512, 512, 3), active_pixels=16140, R(Doppler)=[117,138], G(Range)=[35,193], B(Power)=[1,237]
  - 1100447.npy: raw=(2, 256, 107, 37) -> pts=(4096, 5) (Az,El,R,D,P) -> 2D Map=(512, 512, 3), active_pixels=17385, R(Doppler)=[117,139], G(Range)=[35,111], B(Power)=[1,180]
  - 1600296.npy: raw=(2, 256, 107, 37) -> pts=(4096, 5) (Az,El,R,D,P) -> 2D Map=(512, 512, 3), active_pixels=16775, R(Doppler)=[123,136], G(Range)=[26,144], B(Power)=[1,140]
  - 1600397.npy: raw=(2, 256, 107, 37) -> pts=(4096, 5) (Az,El,R,D,P) -> 2D Map=(512, 512, 3), active_pixels=19451, R(Doppler)=[119,137], G(Range)=[15,117], B(Power)=[1,170]
  - 1800474.npy: raw=(2, 256, 107, 37) -> pts=(4096, 5) (Az,El,R,D,P) -> 2D Map=(512, 512, 3), active_pixels=18188, R(Doppler)=[117,138], G(Range)=[9,161], B(Power)=[1,255]
  - 1800580.npy: raw=(2, 256, 107, 37) -> pts=(4096, 5) (Az,El,R,D,P) -> 2D Map=(512, 512, 3), active_pixels=17060, R(Doppler)=[117,138], G(Range)=[9,129], B(Power)=[1,211]
[2/4] Batch Condition Tensor prepared: shape=torch.Size([8, 3, 512, 512]), range=[0.000, 1.000]
[3/4] Initializing ControlNet + Frozen SD 1.5 Model on device=cuda, dtype=torch.bfloat16...
  - Architecture verified: U-Net trainable=0 (Frozen), VAE trainable=0 (Frozen), ControlNet trainable=361,279,120, Zero-Conv max|w|=0.0, Empty Prompt Embeds=(1, 77, 768)
[4/4] Running 1-Step E2E Inference & Training Forward-Pass Check on dataset/samples...
  - 1-Step Inference Output: shape=(8, 3, 512, 512), range=[0.000, 1.000]
  - 1-Step Training Forward/Backward Loss=0.2102, ControlNet Grad Norm Sum=0.4655
======================================================================
[SUCCESS] All E2E checks completed without errors!
======================================================================
```

### 4.2 산출물 저장 경로
- **2D 사영 Condition Map 이미지 (8종)**: `outputs/e2e_verification/conditions_2d/*_cond.png`
- **1-Step ControlNet + SD 1.5 생성 이미지 (8종)**: `outputs/e2e_verification/generated_rgb/*_gen_1step.png`
