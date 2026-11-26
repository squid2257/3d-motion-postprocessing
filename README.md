# 3D Motion Data Post-Processing

인머러 3D 모션 후처리 과제입니다. BAD 안무 쇼츠 영상에서 BlazePose로 관절을 뽑고 후처리했습니다.

영상: https://www.youtube.com/shorts/uIO2KRy8y9k

## 실행

```
conda env create -f environment.yml
conda activate ai_ml_final
```

추출한 관절 데이터(`data/raw_keypoints`의 npz)를 같이 올려 두어서 2번부터 실행해도 됩니다.

1. `python scripts/p1_create_raw_keypoints.py` - 영상 다운로드, 관절 추출 (mediapipe 0.10.21)
2. `python scripts/p1_2_post_processing.py` - 후처리 후 `data/processed`에 저장, Viser로 재생 (http://localhost:8080, Ctrl+C로 종료)
3. `python scripts/p1_3_evaluate_motion.py` - 단계별 지표 출력, `outputs/motion`에 그래프 저장
4. `python scripts/p1_4_smoothing_test.py` - 스무딩 방법 비교
5. `python scripts/p1_5_experiments.py` - 튕김 배수, 몸통 고정, 순서, 바닥 맞춤 방식 비교

후처리는 스무딩(Savitzky-Golay) → 뼈 길이 고정 → 가슴 튕김 복원 → 바닥 맞춤 순서로 했고, 최종 결과는 `_refined`, 제공된 높이 보정 결과는 `_target`으로 저장됩니다.

## Unity

교수님 Unity 프로젝트에서 아래 두 스크립트를 `unity/` 폴더의 파일로 바꿔서 썼습니다.

- `Assets/Scripts/ExtractingEditor/BlazeDataExtraction.cs`
- `Assets/Scripts/MotionDataFile/BlazePoseDataFile.cs`

CSV 폴더로 `data/processed`를 고르고 `Select CSV Data`를 `_refined.csv`(1번)로 맞추면 됩니다. `_refined.csv`는 이미 스무딩한 데이터라 `Unity smoothing (5 frames)`는 끄고 봤습니다.
