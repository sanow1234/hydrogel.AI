from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from models import create_models
from preprocessing import FEATURE_COLUMNS, TARGET_COLUMN, validate_prediction_features


SAVED_MODELS_DIR = Path(__file__).resolve().parent / "saved_models"


def _model_parts(model):
    """학습된 회귀기, 입력 변환기, 변환 후 실제 특성 이름을 가져온다."""
    if isinstance(model, Pipeline):
        regression = model.named_steps["regression"]
        transformer = model[:-1]
        feature_names = list(transformer.get_feature_names_out())
    else:
        # 모델 A는 원본 입력을 그대로 사용하므로 별도의 변환기가 없다.
        regression = model
        transformer = None
        feature_names = list(getattr(model, "feature_names_in_", FEATURE_COLUMNS))
    return regression, transformer, feature_names


def print_model_summary(name: str, model, train_count: int) -> None:
    """회귀계수는 각 입력 특성의 가중치, 절편은 회귀식의 상수항이다."""
    regression, _, feature_names = _model_parts(model)
    print(f"\n모델 {name}")
    print(f"학습 데이터 개수: {train_count}개")
    print(f"절편: {regression.intercept_:.10g}")
    print("회귀계수:")

    terms = [f"{regression.intercept_:.10g}"]
    for feature, coefficient in zip(feature_names, regression.coef_):
        # PolynomialFeatures는 곱을 공백, 제곱을 ^2로 표현한다.
        term = feature.replace(" ", " * ")
        print(f"  {term}: {coefficient:.10g}")
        terms.append(f"{coefficient:+.10g} * ({term})")
    print(f"회귀식: {TARGET_COLUMN} = {' '.join(terms)}")


def train_models(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """동일한 학습 데이터로 네 모델의 회귀계수를 독립적으로 추정한다."""
    models = create_models()

    for name, model in models.items():
        # Pipeline 내부 변환기도 학습 데이터에 대해서만 fit된다.
        model.fit(X_train, y_train)
        print_model_summary(name, model, len(y_train))

    return models


def save_models(models: dict, model_dir: str | Path = SAVED_MODELS_DIR) -> None:
    """모델별 전체 회귀 모델과 입력 변환 정보를 각각 joblib로 저장한다."""
    directory = Path(model_dir)
    directory.mkdir(parents=True, exist_ok=True)

    for name, model in models.items():
        regression, transformer, feature_names = _model_parts(model)
        check_is_fitted(regression)
        model_path = directory / f"model_{name}.joblib"
        transform_path = directory / f"model_{name}_transform.joblib"

        # 전체 Pipeline을 저장하므로 원래 단위의 데이터로 즉시 예측할 수 있다.
        joblib.dump(model, model_path)
        joblib.dump({
            "input_columns": FEATURE_COLUMNS.copy(),
            "output_column": TARGET_COLUMN,
            "transformed_feature_names": feature_names,
            "transformer": transformer,
        }, transform_path)
        print(f"모델 {name} 저장: {model_path}, {transform_path}")


def load_model(model_name: str, model_dir: str | Path = SAVED_MODELS_DIR):
    """저장된 모델을 재학습 없이 불러온다."""
    name = model_name.upper()
    if name not in ("A", "B", "C", "D"):
        raise ValueError(f"모델 이름은 A, B, C, D 중 하나여야 합니다: {model_name}")
    path = Path(model_dir) / f"model_{name}.joblib"
    if not path.is_file():
        raise FileNotFoundError(f"저장된 모델이 없습니다. 먼저 학습을 실행하세요: {path}")
    model = joblib.load(path)
    check_is_fitted(model)
    return model


def predict_from_saved(
    model_name: str,
    X: pd.DataFrame,
    model_dir: str | Path = SAVED_MODELS_DIR,
):
    """원래 농도(M)와 주파수(Hz)를 받아 컨덕턴스(S)를 예측한다."""
    X = validate_prediction_features(X)
    model = load_model(model_name, model_dir)
    # 저장된 Pipeline이 모델별 로그, 상호작용 및 제곱항을 자동으로 구성한다.
    return model.predict(X)
