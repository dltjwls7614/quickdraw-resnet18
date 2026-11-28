# QuickDraw ResNet-18 조기 분류 실험

이 저장소는 QuickDraw 공식 20개 클래스에서 64×64 ResNet-18을 학습하고, prefix 관찰 시점별 분류 결과 위에서 정지 정책을 비교한 실험 기록입니다. ResNet-18 baseline, TEASER/CALIMERA 및 수정된 same-timestep 결합, B0–B4 정지 점수와 AGC 보정을 포함합니다.

GitHub에 올리기 전 VM에서 정리한 공유용 export입니다. 모델 가중치, 원본 QuickDraw 데이터, logits/feature 캐시는 포함하지 않았습니다. 필요한 외부 파일과 기대 SHA256은 [MODEL_ARTIFACTS.md](MODEL_ARTIFACTS.md)에 적었습니다. 현재 외부 다운로드 위치는 제공되지 않았습니다.

## 폴더 구조

```text
run.py, data.py, verify.py            ResNet-18 학습·평가와 데이터 렌더러
execute_resnet18_64.sh                 기존 baseline 학습·평가·재개 흐름
artifacts/TEASER_CALIMERA/             TEASER, CALIMERA, 수정 결합 및 검증 코드
artifacts/STOP_SCORE_B0_B4/            B0–B4 추출, 학습, 선택, AGC, test 코드
vendor/quickdraw-early-classification-main/
  qd/                                  재사용된 팀 공통 정책·AGC·feature 코드
  configs/                             팀 공통 stop-score YAML
  data_splits/validation_partitions.npz 팀 공통 valid 분할(데이터 캐시 아님)
data/manifest.json                    QuickDraw source/split metadata; 원본 데이터 미포함
results/                               baseline과 소규모 최종 결과 요약
```

## 환경 설치

기록된 실행 환경은 Python 3.10.12, PyTorch 2.8.0, torchvision 0.23.0, NumPy 2.2.6, Pillow 11.3.0, scikit-learn 1.7.2, SciPy 1.15.3, CUDA 12.8, NVIDIA L4입니다. 다른 GPU/CPU 환경은 수치·속도가 달라질 수 있습니다.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-experiments.txt
```

그 다음 해당 장치에 맞는 PyTorch와 torchvision 조합을 [공식 설치 안내](https://pytorch.org/get-started/locally/)에 따라 설치하세요. 설치된 조합이 서로 맞는지 `python verify.py`로 CPU 기본 검사를 할 수 있습니다. CUDA 사용 여부는 `python -c "import torch; print(torch.cuda.is_available())"`로 별도 확인하세요.

TEASER/CALIMERA 및 수정 결합의 현재 runner는 CUDA를 직접 사용합니다. CPU 전용 실행은 검증되지 않았습니다. baseline 평가의 CPU 사용은 `--allow-cpu` 옵션을 사용하세요.

## 데이터와 모델 파일 준비

원본 데이터는 Google QuickDraw Sketch-RNN 공식 클래스별 NPZ 파일에서 준비합니다. 저장소에는 데이터를 넣지 않습니다.

```bash
python data.py prepare --data data
```

기존 학습 코드는 `data/packed/{train,valid,test}/<class>/`를 사용합니다. B0–B4는 팀원과 같은 클래스 순서와 valid 분할을 사용합니다. `vendor/quickdraw-early-classification-main/data_splits/validation_partitions.npz`는 10,000 model-selection / 20,000 screening / 20,000 calibration ID를 보관하며 Git에 포함됩니다.

ResNet-18 epoch 30 체크포인트는 포함하지 않습니다. 파일을 `runs/resnet18_64_seed0_30ep/last.pt`에 배치하세요. 기대 SHA256은 `8e005a8c7897067297f5b81e7b634ea73acb9288ced938e50b1345ef4a5ceb63`입니다. 다른 위치를 쓰려면 실행 전에 그 위치에서 위 경로로 심볼릭 링크를 만들거나 관련 스크립트의 `CKPT` 경로를 수정해야 합니다. B0–B4의 frozen evaluator는 그 경로를 기준으로 체크포인트와 고정 설정 해시를 확인합니다.

TEASER/CALIMERA의 SVM/KernelRidge joblib 모델과 B1–B4 head 12개도 별도 파일입니다. 요구되는 표준 배치 위치와 체크섬은 [MODEL_ARTIFACTS.md](MODEL_ARTIFACTS.md)에 있습니다. 필요한 모델이 없으면 평가만 실행할 수 없습니다.

## 실행 순서

### 1. ResNet-18 baseline

전체 baseline 학습 및 기존 final-test 정책 평가:

```bash
bash execute_resnet18_64.sh
```

중단 후 같은 스크립트를 다시 실행하면 마지막 checkpoint에서 재개합니다. 이미 학습된 모델만 평가하려면:

```bash
python run.py evaluate --data data \
  --checkpoint runs/resnet18_64_seed0_30ep/last.pt \
  --out results/resnet18_64_seed0_30ep_official_test --threshold 0.90
```

이 baseline 스크립트는 baseline test를 다시 열므로, 연구 보고서에는 과거 test 재사용 사실을 함께 적으세요.

### 2. TEASER / CALIMERA / 수정된 결합

ResNet 모델과 데이터를 준비한 뒤 validation 캐시·선택·모델 피팅을 시작합니다.

```bash
bash artifacts/TEASER_CALIMERA/launch.sh
bash artifacts/TEASER_CALIMERA/status.sh
bash artifacts/TEASER_CALIMERA/stop.sh
```

`launch.sh`를 다시 실행하면 완료 shard와 모델을 재사용합니다. 후속 validation replay는 다음과 같습니다.

```bash
bash artifacts/TEASER_CALIMERA/run_followup.sh
```

수정된 결합 설정 선택은 `artifacts/TEASER_CALIMERA/corrected_validation/run_corrected_validation.py`입니다. 이 단계는 TEASER/CALIMERA validation cache와 모델 파일을 요구합니다. 완료 모델로 기존 정책 test 평가만 실행할 경우:

```bash
python artifacts/TEASER_CALIMERA/formal_test_runner.py
```

수정된 same-timestep AND 조합의 별도 test addendum runner는 다음 파일입니다. 이 runner는 `artifacts/TEASER_CALIMERA/reused_prior_results/`의 이전 aggregate와 기존 6개 정책 per-sketch CSV를 읽어 재사용합니다. 대형 CSV는 Git export에 없으므로 [EXTERNAL_ARTIFACTS.md](EXTERNAL_ARTIFACTS.md)에 기록된 경로와 SHA로 받아야 exact addendum 재실행이 가능합니다. 이 입력 aggregate 안의 무효화된 combined 설정은 runner의 최종 정책 비교에 사용되지 않습니다.

```bash
python artifacts/TEASER_CALIMERA/official_test_corrected_combination_2026-11-25/runner.py
```

이 test 실행은 원본 test split을 다시 평가합니다. 수정 결합 선택은 앞서 test를 본 뒤 validation 구현 오류를 고쳐 다시 선택한 설정입니다. 따라서 새 설정의 test 결과는 미사용 confirmatory holdout 결과가 아닙니다. 과거 잘못된 선택은 `invalidated_previous_selection.json`과 `invalidated_history.json`에 수정 이력으로만 보관했고 최종 결과 표에서 분리했습니다. 수정 결합은 두 논문의 공식 정책이 아니라 실험적인 same-timestep AND입니다.

### 3. B0–B4 학습과 AGC

데이터와 epoch 30 ResNet을 둔 뒤 정식 학습·screening·독립 calibration·freeze를 시작합니다. `launch.sh`는 tmux 세션 `b0b4_formal`을 만듭니다.

```bash
bash artifacts/STOP_SCORE_B0_B4/launch.sh formal
bash artifacts/STOP_SCORE_B0_B4/status.sh
bash artifacts/STOP_SCORE_B0_B4/stop.sh
bash artifacts/STOP_SCORE_B0_B4/resume.sh formal
```

완료된 모델로 cached test logits만 평가하려면 head 12개, `stages/frozen_settings.json`, test logits cache를 표준 위치에 둔 뒤:

```bash
.venv/bin/python artifacts/STOP_SCORE_B0_B4/official_test.py evaluate
```

test logits cache가 아직 없다면 `test_launch.sh`가 test logits 추출부터 평가·검증·ZIP까지 실행합니다. 이것은 test를 실제로 열고 GPU 추출을 수행합니다.

```bash
bash artifacts/STOP_SCORE_B0_B4/test_launch.sh
bash artifacts/STOP_SCORE_B0_B4/test_status.sh
bash artifacts/STOP_SCORE_B0_B4/test_stop.sh
bash artifacts/STOP_SCORE_B0_B4/test_resume.sh
```

중단은 Ctrl-C를 보내며 완료 shard는 원자 저장되어 재개 시 검증 후 재사용합니다. `evaluate`만 실행할 때는 logits 캐시가 필요하지만 CNN 추출은 하지 않습니다.

## 핵심 결과

| 실험 | 정지 정확도 | Mean Earliness | 비고 |
|---|---:|---:|---|
| ResNet-18 + fixed 0.90 | 91.94% | 50.65% | test batch-1 latency 평균 11.8845 ms; 이전 test 평가 |
| 수정된 TEASER+CALIMERA AND | 92.240% | 56.465% | 고정된 C-matched control 대비 accuracy +0.196 pp, earliness +5.508 pp |
| B0 Max Softmax + AGC | 93.282% | 55.098% | harmful gap 2.642% |
| B1 Correctness 현재 | 93.425% ± 0.043 pp | 53.538% ± 0.225 pp | seed 3개 평균 ± 표본 SD |
| B2 Correctness 현재+이력 | 93.514% ± 0.022 pp | 53.325% ± 0.177 pp | seed 3개 평균 ± 표본 SD |
| B3 Harmful 현재 | 93.389% ± 0.024 pp | 53.471% ± 0.126 pp | seed 3개 평균 ± 표본 SD |
| B4 Harmful 현재+이력 | 93.462% ± 0.027 pp | 53.123% ± 0.174 pp | seed 3개 평균 ± 표본 SD |

B0–B4 test의 B1–B4 평균 harmful gap은 2.546%–2.636% 범위였습니다. fixed 0.90 test harmful gap은 3.798%, 누적 조건부 최댓값은 9.613%였습니다. 지표, seed별 수치, AUROC, 비용과 bootstrap 구간은 `results/stop_score/`와 `results/teaser_calimera/`에 있습니다.

모든 CNN 비용은 Conv2d와 Linear의 multiply-accumulate를 셉니다. 비교 편의상 **1 MAC = 1 FLOP**으로 표기합니다. softmax·정렬·entropy·특징 생성·비선형 함수·bias·pooling·정규화·데이터 렌더링 등은 MAC 합계에서 제외됩니다. baseline과 TEASER/CALIMERA의 latency는 당시 측정 정의에 한정됩니다. B0–B4 공식 test 결과에는 별도 batch-1 온라인 latency 측정이 없으며, logits 추출 처리량을 latency로 해석하면 안 됩니다.

## 결과 해석과 한계

- 공식 test split은 이전 TEASER/CALIMERA 분석에서도 사용됐습니다. B0–B4 결과 또한 탐색적 평가로 해석해야 합니다.
- 수정 결합 validation 선택은 이전 test 결과 관찰 뒤 이루어졌습니다. corrected combined 결과를 독립적인 사전등록 test로 표현하지 않습니다.
- 이전 combined 선택 오류와 새 선택 결과는 분리되어 있습니다. `corrected_validation/invalidated_previous_selection.json` 및 corrected test의 `invalidated_history.json`은 이력 추적 파일이며 최종 결과가 아닙니다.
- AGC calibration 검정 결과와 test empirical harmful risk는 별도 필드/파일에 저장되어 있습니다. delta를 모든 정책·seed의 동시 보장으로 확대 해석하지 않습니다.
- 모델 파일과 대형 per-sketch 결과는 별도 전달 대상입니다. 아직 다운로드 위치가 없습니다. 임의의 다운로드 링크는 제공하지 않았습니다.
