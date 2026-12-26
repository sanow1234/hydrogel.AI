# Hydrogel.AI

알지네이트 하이드로겔의 가교제 농도와 교류 주파수에 따른 컨덕턴스를 네 가지 회귀 모델로 예측하고 비교하는 프로젝트입니다.

## 로컬 대시보드

프로젝트 폴더에서 다음 명령을 실행합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy matplotlib
.\.venv\Scripts\python.exe dashboard.py
```

브라우저에서 `http://127.0.0.1:8501/`로 접속합니다. 저장된 학습 계수로 예측하거나 현재 CSV로 모델을 다시 학습하고 평가할 수 있습니다.

## 전체 학습 파이프라인 및 Streamlit

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --split both
.\.venv\Scripts\python.exe -m streamlit run app.py
```

실제 데이터 파일은 `data/hydrogel_data.csv`입니다. 무작위 분리는 학습 80%와 테스트 20%를 사용하고, 농도별 분리는 1 M과 5 M으로 학습하고 2 M으로 평가합니다.

## 평가 결과

`results/numpy_validation/`에는 실제 CSV로 동일한 회귀식을 NumPy 최소제곱법으로 학습한 기준 결과, 회귀계수, 예측값, 잔차 및 Matplotlib 그래프가 포함되어 있습니다.

- [평가 결과 보고서](results/numpy_validation/report.html)
- [분리 방식 비교 CSV](results/numpy_validation/split_comparison.csv)
- [모델별 평가 지표 CSV](results/numpy_validation/model_metrics.csv)

## GitHub Pages

저장소의 Settings → Pages에서 `main` 브랜치와 루트(`/`)를 선택하면 공개 대시보드를 열 수 있습니다.

공개 대시보드 주소

```text
https://sanow1234.github.io/hydrogel.AI/
```

GitHub Pages 대시보드는 실제 학습된 회귀계수를 사용하여 브라우저에서 모델별 예측값을 계산하고 그래프를 표시합니다. 학습 데이터와 전체 평가 지표도 확인할 수 있습니다. 새 모델의 학습은 로컬 Python 대시보드에서 실행합니다.

기준 학습 결과를 갱신한 후 `python export_pages.py`를 실행하면 정적 대시보드 파일을 다시 생성할 수 있습니다.
