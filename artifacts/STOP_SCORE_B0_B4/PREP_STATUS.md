# B0–B4 준비 및 실행 방법

## 구현된 작업과 보존 경계

- ZIP은 `vendor/quickdraw-early-classification-main`에 원본 그대로 해제했습니다. ZIP SHA256: `66ee13ee0c32bed46c8bad48338cc95a91108bf16938aa1ca35ce8df994a62b2`.
- 입력 모델은 `runs/resnet18_64_seed0_30ep/last.pt`의 epoch 30, 64×64 ResNet-18입니다. 추출기는 체크포인트·클래스 순서를 검사하고 `eval()` 및 gradient 비활성으로 고정합니다.
- 프로젝트 `data.py`의 `prefix_bbox_v1`, `prefix_count`, 3채널 grayscale 및 `x / 127.5 - 1` 정규화를 사용합니다. 클래스 순서와 split 크기는 기존 데이터와 일치합니다.
- validation partition 원본 50,000 ID를 전부 검사했습니다. model_selection 10k, screening 20k, calibration 20k의 disjoint exact cover이며, ID는 class-major packed ResNet 행과 동일합니다. 실제 valid 50k 전부에 대해 ID→label 및 10개 시점의 관찰 점 수 규칙을 검사했습니다. TEASER/CALIMERA 분할은 사용하지 않습니다.
- 과거 TEASER/CALIMERA cache는 500 shard, 각 shard에 `[N,10,20]` logits와 ID가 있으나 확인한 manifest에는 split/체크포인트/rendering/원본 validation partition 대응이 없습니다. 기존 A/B/C ID와 이 실험의 ID 동일성을 입증할 수 없어 재사용하지 않습니다. 반복 탐색하지 않고 새 logits를 추출하도록 했습니다.
- 이전 256행 smoke cache는 `cache/smoke/`로 분리했습니다. 정식 캐시는 `cache/full/<checkpoint SHA prefix>/<split>/<group>/`만 사용하고 smoke 파일은 정식 완료 파일로 인정되지 않습니다.

## 팀 코드 재사용과 학습 동작

`runner.py`는 vendor의 `build_features`, `targets`, `ScoreHead`, `qd.agc`, `stopping_metrics`, `paired_bootstrap`을 사용합니다. B0는 max-softmax, B1–B4는 팀 정의 그대로입니다. Current는 history feature의 첫 52차원이고, history는 63차원입니다. 완성 예측과 label은 target에만 사용됩니다.

head는 유효한 모든 `(sketch, nominal timestep)` 쌍에서 flat index를 `torch.randint`로 **복원 추출**합니다. 업데이트 수는 팀 구현과 같은 `int(epochs * (N*10) / batch_size)`이며, 현재 전체 train에서 head당 2,563회입니다. BCE-with-logits, AdamW, cosine scheduler, 200 step마다 model_selection BCE 평가 및 최저 BCE checkpoint 선택을 유지합니다. epoch/shuffle 방식으로 바꾸지 않았습니다. 중복 prefix도 명목 timestep과 one-hot을 유지합니다.

`latest.pt`는 head/optimizer/scheduler/step/best 상태, 샘플 Generator, CPU/CUDA/Python/NumPy RNG와 설정 digest를 보관합니다. 검증 주기와 SIGINT/SIGTERM 처리 때 atomic 저장합니다. 정지 명령은 현재 optimizer update 뒤 저장하도록 신호를 보냅니다. best head는 별도 atomic checkpoint로 저장합니다. 완료된 head는 재실행하지 않습니다.

단계는 명령별로 분리되어 있습니다.

1. train 및 valid logits 추출 (valid는 원본 partition별 shard)
2. head 학습/선택: train과 valid/model_selection만 사용; screening, calibration, test shard를 열지 않음
3. screening: threshold 후보만 생성
4. 독립 calibration: screening 후보를 고정하고 calibration partition으로 AGC 검정
5. `freeze`: 모든 조건/seed를 포함한 설정 파일과 hash 기록
6. test logits 추출과 test 평가는 각각 명시적으로 실행. freeze 전에 test logits 추출은 차단됨.

screening/calibration 결과로 seed를 제외하거나 고르지 않습니다. AGC 초기 시점들이 허용되지 않는 경우에도 해당 seed를 계속 기록하며, `None` threshold와 마지막 시점 강제 정지를 저장합니다. δ=0.01은 조건·seed 전체에 대한 동시 보장이라고 표현하지 않습니다.

## 소규모 검사와 처리량 측정

- 공통 `tests/test_stop_features.py`를 실행해 current/history 모두 미래 logits에 불변이고 feature 길이가 52/63임을 확인했습니다. `.venv`에는 PyYAML이 없어 해당 테스트 함수 로드 시 YAML 모듈만 no-op 처리했습니다. 연구 기능에 PyYAML은 사용하지 않습니다.
- `runner.py self-check`는 CUDA에서 8-update 연속 학습과 3 update 후 중단·재개 학습을 비교했습니다. head/optimizer/scheduler/step/best, sampling Generator, CPU/CUDA RNG와 보조 RNG 및 best checkpoint가 bitwise 일치했습니다.
- 별도 mapping 검사에서 팀 partition ID 50,000개 모두 실제 valid store 행의 label 및 prefix 관찰 점 수 규칙과 일치했습니다.
- 실제 train 표본 240개(20개 클래스 모두, 길이 10–157점)에서 렌더링+10시점 ResNet 추론+atomic 저장 포함 2.61초(약 92 sketch/s), model_selection 표본 240개(20개 클래스, 길이 9–147점)에서 2.43초(약 99 sketch/s)를 측정했습니다. 각 시점 raw logits와 `n_obs`가 저장됐습니다. 이는 256행 측정 하나만으로 낸 추정이 아닙니다.
- 16,384 pair head update 5회는 실제 표본 feature를 replacement sampling 및 CPU gather한 뒤 GPU 학습하는 방식으로 측정했습니다. 중앙값은 52차원 7.95ms, 63차원 9.99ms. model_selection forward는 표본 240 sketch에서 측정하고 10k로 단순 외삽했습니다.
- 팀 AGC의 후보 탐색/고정 sequence 검정은 합성 1,000행으로 한 번만 시간 확인했습니다(후보 약 0.54s, 검정 약 0.001s). 이 결과는 AGC 보정 결과가 아닙니다.
- batch=64와 batch=1 logits 차이의 기존 30건 확인 최대 절대오차는 3.81e-6입니다.

측정 기록은 `throughput_benchmark.json`, `agc_smoke_timing.json`, `data_mapping_check.json`에 있습니다. `.venv`에서 PyYAML을 포함한 패키지는 설치하지 않았습니다.

## 시간·저장공간·메모리 예상

L4 GPU, 64 batch 추출 기준의 실측은 길이와 파일 저장 변동을 포함해 약 92–99 sketch/s였습니다. train 140만 개는 약 4.0–4.3시간, valid/test 10만 개는 약 17–18분입니다. split 순서·길이·스토리지 영향이 있어 전체 추출은 **약 3.5–6시간** 범위로 예상합니다.

B1–B4 × 3 seed = 12 heads, 총 30,756 optimizer update입니다. 표본 240개 기반 update는 작은 RAM 표본에서 측정했으므로 전체 1.4M feature의 shard별 random gather 비용을 정확히 재현하지 않습니다. 이 비용과 12개 head 간 변동을 고려해 head 학습·선택은 **약 5–45분** 범위로 예상합니다. feature 생성은 240 sketch에서 0.006초였지만 전체 shard I/O가 미측정이라 head 범위에 여유를 뒀습니다. AGC 후보 탐색은 합성 1k 행에서 0.54초였고 20k×13개 설정으로 선형 외삽 시 약 2.5분입니다. 실제 후보 loop 횟수에 따라 달라져 screening/calibration 합계는 **약 1–10분**으로 봅니다. test 평가는 이 시간 범위에 포함하지 않았습니다.

추정 저장량은 raw logits 약 1.3GB, history feature 3.53GB, target/체크포인트/메타데이터 약 0.2GB입니다. 약 **5GB**, 여유를 포함해 6GB 이상 확보를 권합니다. 현재 여유 디스크는 116GiB입니다. history feature는 CPU mmap으로 shard 접근하며, feature 추출은 작은 shard 단위입니다. train feature를 VRAM에 통째로 올리지 않습니다. host RSS/page cache는 약 3.5–6GB 범위로 예상하며, 추출 batch 2,048개에서 이미지 임시 배열도 수백 MB 이내입니다. 측정된 작은 head GPU peak는 약 66MB였고 선택 데이터가 10k로 커진 경우와 workspace를 포함해도 VRAM **0.5GB 미만**으로 예상합니다. 실제 전체 작업 peak는 실행 중 status/log로 확인해야 합니다.

## 정식 실행 명령

아래 순서로 각 단계가 끝난 것을 `status.sh`와 로그에서 확인한 뒤 다음을 시작합니다. 지금은 어떤 정식 단계도 실행하지 않았습니다.

```bash
# 1) 전체 train logits, tmux 독립 실행
artifacts/STOP_SCORE_B0_B4/launch.sh extract train

# 2) train 추출 완료 후 validation partitions 추출
artifacts/STOP_SCORE_B0_B4/launch.sh extract valid

# 3) 12개 head 학습/선택
artifacts/STOP_SCORE_B0_B4/launch.sh train-heads

# 4) 학습 완료 후 screening → 독립 calibration → 설정 고정
artifacts/STOP_SCORE_B0_B4/launch.sh screen
artifacts/STOP_SCORE_B0_B4/launch.sh calibrate
artifacts/STOP_SCORE_B0_B4/launch.sh freeze

# 5) 고정된 뒤 test를 명시적으로 추출하고 평가
artifacts/STOP_SCORE_B0_B4/launch.sh extract test
artifacts/STOP_SCORE_B0_B4/launch.sh test
```

진행 확인: `artifacts/STOP_SCORE_B0_B4/status.sh` (또는 `tmux attach -t b0b4_train-heads`, 로그는 `artifacts/STOP_SCORE_B0_B4/logs/`).
안전 중단: `artifacts/STOP_SCORE_B0_B4/stop.sh train-heads` 또는 `stop.sh extract_train`; 완료 shard/head는 유지됩니다.
재개: 같은 단계로 `artifacts/STOP_SCORE_B0_B4/resume.sh train-heads` 또는 `resume.sh extract train`; 유효 완료 shard와 완료 head를 건너뜁니다.
