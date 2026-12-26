from pathlib import Path
from typing import BinaryIO, Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


FEATURE_COLUMNS = ["crosslinker_M", "frequency_Hz"]
TARGET_COLUMN = "conductance_S"
REQUIRED_COLUMNS = [*FEATURE_COLUMNS, TARGET_COLUMN]
RANDOM_TEST_SIZE = 0.2
RANDOM_STATE = 42
TRAIN_CONCENTRATIONS = (1.0, 5.0)
TEST_CONCENTRATIONS = (2.0,)


def log_frequency(frequency):
    """상용로그 변환으로 주파수의 자릿수 차이를 줄인다."""
    values = np.asarray(frequency, dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("로그 변환에는 유한하고 0보다 큰 주파수가 필요합니다.")
    return np.log10(values)


def _check_columns(data: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise ValueError(f"필수 열이 없습니다: {', '.join(missing)}")


def _physical_errors(data: pd.DataFrame) -> pd.DataFrame:
    """농도와 컨덕턴스는 0 이상, 교류 주파수는 0보다 커야 한다."""
    invalid = data.lt(0)
    invalid["frequency_Hz"] = data["frequency_Hz"] <= 0
    return invalid


def _remove_invalid_rows(data: pd.DataFrame, invalid: pd.DataFrame, reason: str, report=print):
    """열별 오류 개수와 제거되는 행 개수를 출력한다."""
    rows = invalid.any(axis=1)
    counts = ", ".join(f"{column}={count}" for column, count in invalid.sum().items())
    report(f"{reason}: {counts} / 제거 행 {int(rows.sum())}개")
    return data.loc[~rows].copy()


def load_data(csv_path: str | Path | BinaryIO, *, report: Callable[[str], None] = print) -> pd.DataFrame:
    """CSV 경로 또는 업로드된 파일을 동일한 전처리 과정으로 정제한다."""
    if isinstance(csv_path, (str, Path)):
        source = Path(csv_path)
        if not source.is_file():
            raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {source}")
        label = str(source)
    else:
        source = csv_path
        source.seek(0)
        label = getattr(source, "name", "업로드된 CSV")
    try:
        # CSV의 문자 값을 먼저 읽어 True/False 등도 숫자 변환 단계에서 검사한다.
        data = pd.read_csv(source, encoding="utf-8-sig", dtype=str)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ValueError(f"CSV를 읽을 수 없습니다 ({label}): {error}") from error

    if not isinstance(data.index, pd.RangeIndex):
        raise ValueError(f"CSV의 헤더와 데이터 행의 열 개수가 일치하지 않습니다: {label}")
    _check_columns(data, REQUIRED_COLUMNS)
    data = data[REQUIRED_COLUMNS].copy()
    original_count = len(data)
    report(f"\n원본 데이터: {original_count}개")
    report(f"CSV 자료형(숫자 변환 전): {data.dtypes.astype(str).to_dict()}")

    # 통계량으로 결측값을 채우지 않고 실제로 측정된 유효한 행만 사용한다.
    data = data.replace(r"^\s*$", np.nan, regex=True)
    data = _remove_invalid_rows(data, data.isna(), "결측값", report)

    # 숫자로 변환할 수 없는 문자열은 NaN으로 표시하여 검사한다.
    data = data.apply(pd.to_numeric, errors="coerce").astype(float)
    data = _remove_invalid_rows(data, data.isna(), "숫자 변환 실패", report)
    data = _remove_invalid_rows(data, ~np.isfinite(data), "무한대 또는 비유한 값", report)
    data = _remove_invalid_rows(
        data, _physical_errors(data),
        "물리적 유효성 위반 (농도 < 0, 주파수 <= 0, 컨덕턴스 < 0)", report,
    )

    # 세 열이 모두 같은 행만 제거한다. 컨덕턴스가 다른 반복 측정값은 유지한다.
    duplicate_count = int(data.duplicated().sum())
    data = data.drop_duplicates().reset_index(drop=True)
    report(f"완전 중복 제거: {duplicate_count}개")
    report(f"최종 자료형: {data.dtypes.astype(str).to_dict()}")
    report(f"전처리 완료: {len(data)}개 유지, {original_count - len(data)}개 제거")

    if len(data) < 2:
        raise ValueError("전처리 후 유효한 데이터가 2개 미만이어서 학습·테스트 분리가 불가능합니다.")
    return data


def validate_prediction_features(data: pd.DataFrame) -> pd.DataFrame:
    """저장된 모델에 전달할 원래 단위의 두 입력 열을 검사한다."""
    _check_columns(data, FEATURE_COLUMNS)
    X = data[FEATURE_COLUMNS].astype(str).apply(pd.to_numeric, errors="coerce").astype(float)
    if X.empty:
        raise ValueError("예측할 입력 데이터가 없습니다.")
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("예측 입력의 crosslinker_M과 frequency_Hz는 유한한 숫자여야 합니다.")
    if (X["crosslinker_M"] < 0).any():
        raise ValueError("예측 입력의 crosslinker_M은 0 이상이어야 합니다.")
    if (X["frequency_Hz"] <= 0).any():
        raise ValueError("예측 입력의 frequency_Hz는 0보다 커야 합니다.")
    return X


def split_data(
    data: pd.DataFrame,
    test_size: float = RANDOM_TEST_SIZE,
    random_state: int = RANDOM_STATE,
    *,
    method: str = "random",
    test_concentrations: list[float] | float | None = None,
):
    """변환 및 학습 전에 원본 데이터를 한 번 분할하여 모든 모델에 공유한다."""
    if method == "random":
        if test_concentrations is not None:
            raise ValueError("테스트 농도를 지정하려면 concentration 분리 방식을 사용하세요.")

        # 같은 농도·주파수의 반복 측정이 학습과 테스트 양쪽에 들어가면
        # 이미 본 실험 조건을 평가하게 되므로, 동일 조건은 하나의 그룹으로 분리한다.
        groups = data.groupby(FEATURE_COLUMNS, sort=False).ngroup()
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state,
        )
        try:
            train_idx, test_idx = next(splitter.split(data, groups=groups))
        except ValueError as error:
            raise ValueError(
                f"무작위 분리 실패: 서로 다른 실험 조건 또는 분리 비율을 확인하세요. ({error})"
            ) from error
        train_data = data.iloc[train_idx]
        test_data = data.iloc[test_idx]
        print(f"\n분리 방식: 무작위 실험 조건 그룹 분리 (random_state={random_state})")

    elif method == "concentration":
        if test_concentrations is None:
            # 기본 연구 조건에서는 양 끝 농도(1, 5 M)로 학습하여 2 M의 보간 성능을 평가한다.
            expected = set(TRAIN_CONCENTRATIONS + TEST_CONCENTRATIONS)
            available = set(data["crosslinker_M"].unique())
            if available != expected:
                raise ValueError("기본 농도별 분리에는 1 M, 2 M, 5 M 데이터가 필요합니다. 다른 데이터는 테스트 농도를 지정하세요.")
            test_concentrations = TEST_CONCENTRATIONS
        try:
            concentrations = np.atleast_1d(test_concentrations).astype(float)
        except (ValueError, TypeError) as error:
            raise ValueError("테스트용 가교제 농도는 숫자로 지정해야 합니다.") from error
        if (
            concentrations.ndim != 1
            or concentrations.size == 0
            or not np.isfinite(concentrations).all()
            or (concentrations < 0).any()
        ):
            raise ValueError("테스트용 가교제 농도는 유한하고 0 이상의 숫자여야 합니다.")

        available = data["crosslinker_M"].unique()
        missing = concentrations[~np.isin(concentrations, available)]
        if missing.size:
            raise ValueError(
                f"데이터에 없는 테스트 농도: {missing.tolist()} M. "
                f"사용 가능한 농도: {sorted(available.tolist())} M"
            )

        is_test = data["crosslinker_M"].isin(concentrations)
        train_data = data.loc[~is_test]
        test_data = data.loc[is_test]
        print(f"\n분리 방식: 지정 농도 전체 테스트 분리 ({concentrations.tolist()} M)")
    else:
        raise ValueError("분리 방식은 random 또는 concentration이어야 합니다.")

    if train_data.empty or test_data.empty:
        raise ValueError("학습 및 테스트 데이터에 각각 최소 1개의 관측값이 필요합니다. 분리 조건을 확인하세요.")
    total = len(data)
    print(f"학습 데이터: {len(train_data)}개 ({len(train_data) / total:.2%}) / "
          f"테스트 데이터: {len(test_data)}개 ({len(test_data) / total:.2%})")

    return (
        train_data[FEATURE_COLUMNS],
        test_data[FEATURE_COLUMNS],
        train_data[TARGET_COLUMN],
        test_data[TARGET_COLUMN],
    )
