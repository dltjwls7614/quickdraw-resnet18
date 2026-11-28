# TEASER/CALIMERA 수정 이력

최종 비교에는 `official_test_corrected_combination_2026-11-25/`의 수정 결합 결과만 사용합니다. 이전 combined 선택 `gamma=100, v=1, alpha=1`과 이에 맞춘 fixed control은 validation 상태 갱신 오류로 무효화되어 최종 비교에서 제외했습니다. 당시 기록은 `invalidated_previous_selection.json` 및 `invalidated_history.json` 안에 이력으로만 남겼습니다.

수정 후 `combined_policy.py:combined_step`을 validation replay와 순차 test 평가에서 공통 사용하도록 했습니다. 검사는 CALIMERA 대기 중 TEASER 연속 카운터 유지, 서로 다른 시점 추천을 합치지 않는 same-timestep AND, 중복 prefix에서 카운터 미갱신, 100% 강제 정지, 단독 TEASER보다 이른 정지 금지를 확인합니다. 검사는 통과했습니다.

수정 validation 선택은 공식 test 결과를 이미 관찰한 뒤 수행됐습니다. 따라서 수정 결합의 test 결과도 독립 미사용 holdout 결과가 아니라 탐색적 결과입니다. 전체 test를 다시 보정하거나 이전 오류 결과와 혼합하지 않았습니다.
