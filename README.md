# OIBC 2026 — 태양광 집합자원(VPP) 구성 최적화 및 하루 전 발전량 예측

빅데이터 개론(2026 가을) 팀 프로젝트. 2026 POSTECH OIBC 빅데이터 경진대회 데이터를 사용한다.

## 폴더 구조
```
handover 2/
├── 01_participant_dataset/   # 대회 제공 데이터 (레포에 포함하지 않음)
└── project/                  # 이 레포
    ├── common.py             # 데이터 읽기, 검증 구간, 페널티 W 계산
    ├── step1_baseline_validation.py
    ├── step2_forecast_improve.py
    ├── step2b_forecast_more.py
    ├── step2c_forecast_round3.py
    ├── step3_group_calibration.py
    ├── step4_composition.py
    ├── step5_submission.py   # 최종 제출 파일 → submission/
    ├── step5_figures.py      # 발표용 그림 → figures/
    ├── docs/index.html       # 진행 기록 페이지
    └── outputs/              # 점수 요약 csv
```

## 실행
```bash
pip install pandas numpy pyarrow lightgbm
python step1_baseline_validation.py   # 기준선 검증 W
python step2_forecast_improve.py      # 예측 개선 Ablation
python step3_group_calibration.py     # 팀 단위 보정 (효과 없음)
python step4_composition.py           # 팀 나누기 최적화
python step2b_forecast_more.py        # 예측 추가 개선 (데이터, 앞뒤 시간 예보, 설정)
python step4_composition.py --pred step2b_val_pred_sites.parquet --tag step4b
python step2c_forecast_round3.py      # 예측 3라운드 (시간 창, 발전소 성능 점수, 평균)
python step4_composition.py --pred step2c_val_pred_sites.parquet --tag step4c   # 최종 구성
python step5_submission.py            # 대회 평가 구간 제출 파일
python step5_figures.py               # 발표용 그림
```

## 검증 설계
- 학습 2022-06 ~ 2024-05, 검증 2024-06 ~ 2025-05 (대회 평가 구간은 정답 비공개)
- 발전 실적이 없는 (발전소, 시각)은 예측과 함께 채점에서 제외
