from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures

from preprocessing import FEATURE_COLUMNS, log_frequency


def log_frequency_feature_names(transformer, input_features):
    """회귀계수와 실제 입력 특성의 이름을 연결할 때 사용한다."""
    return [f"log10({name})" for name in input_features]


def log_frequency_transformer() -> ColumnTransformer:
    """가교제 농도는 그대로 사용하고 주파수에만 상용로그(log10)를 적용한다."""
    return ColumnTransformer(
        transformers=[
            ("concentration", "passthrough", [FEATURE_COLUMNS[0]]),
            (
                "log_frequency",
                FunctionTransformer(
                    log_frequency, feature_names_out=log_frequency_feature_names,
                ),
                [FEATURE_COLUMNS[1]],
            ),
        ],
        verbose_feature_names_out=False,
    )


def create_models() -> dict:
    """네 가지 회귀 모델을 생성한다. c는 농도, f는 주파수, L은 log10(f)이다."""
    # A: G = b0 + b1*c + b2*f
    model_a = LinearRegression()

    # B: G = b0 + b1*c + b2*L
    model_b = Pipeline([
        ("log_transform", log_frequency_transformer()),
        ("regression", LinearRegression()),
    ])

    # C: G = b0 + b1*c + b2*L + b3*c*L
    model_c = Pipeline([
        ("log_transform", log_frequency_transformer()),
        ("interaction", PolynomialFeatures(
            degree=2, interaction_only=True, include_bias=False
        )),
        ("regression", LinearRegression()),
    ])

    # D: G = b0 + b1*c + b2*L + b3*c**2 + b4*c*L + b5*L**2
    model_d = Pipeline([
        ("log_transform", log_frequency_transformer()),
        ("polynomial", PolynomialFeatures(degree=2, include_bias=False)),
        ("regression", LinearRegression()),
    ])

    return {"A": model_a, "B": model_b, "C": model_c, "D": model_d}
