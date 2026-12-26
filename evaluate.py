from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocessing import FEATURE_COLUMNS


RESULTS_DIR = Path(__file__).resolve().parent / "results"


def calculate_metrics(y_true, y_pred) -> dict:
    """실제 컨덕턴스와 예측 컨덕턴스로 세 가지 회귀 평가 지표를 계산한다."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    # MAE = (1/n) * Σ|실제값 - 예측값|
    # 평균 절대 오차이며, 실측값과 예측값의 차이 크기를 S 단위로 나타낸다.
    mae = mean_absolute_error(y_true, y_pred)

    # RMSE = sqrt((1/n) * Σ(실제값 - 예측값)^2)
    # 큰 오차에 더 큰 가중치를 주며, 제곱근을 취해 원래 단위(S)로 환산한다.
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # R² = 1 - Σ(실제값 - 예측값)^2 / Σ(실제값 - 실제값 평균)^2
    # 1에 가까울수록 설명력이 높고, 평균을 예측하는 기준보다 나쁘면 음수가 될 수 있다.
    # 표본이 하나뿐이거나 실제값이 모두 같으면 분모가 0이므로 R²는 결측값으로 기록한다.
    r2 = np.nan
    if len(y_true) >= 2 and not np.all(y_true == y_true[0]):
        r2 = r2_score(y_true, y_pred)

    return {"mae_S": mae, "rmse_S": rmse, "r2": r2}


def evaluate_models(models: dict, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    """기존 함수의 입력과 결과 표 형식을 유지한 테스트 평가 기능이다."""
    results = []

    for name, model in models.items():
        y_pred = model.predict(X_test)
        metrics = calculate_metrics(y_test, y_pred)
        results.append({
            "Model": name,
            "MAE (S)": metrics["mae_S"],
            "RMSE (S)": metrics["rmse_S"],
            "R2": metrics["r2"],
        })

    return pd.DataFrame(results).set_index("Model")


def evaluate_split(
    models: dict,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    *,
    split_method: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    """학습된 네 모델을 동일한 분할로 평가하고 저장할 결과 표를 생성한다."""
    if split_method not in ("random", "concentration"):
        raise ValueError(f"알 수 없는 평가 분리 방식: {split_method}")
    if set(models) != {"A", "B", "C", "D"}:
        raise ValueError("비교 평가에는 모델 A, B, C, D가 모두 필요합니다.")
    if X_train.empty or X_test.empty:
        raise ValueError("평가에 사용할 학습 및 테스트 데이터가 모두 필요합니다.")

    train_min = X_train["crosslinker_M"].min()
    train_max = X_train["crosslinker_M"].max()
    held_out = sorted(X_test["crosslinker_M"].unique().tolist())
    metadata = {
        "split_method": split_method,
        "test_size": test_size if split_method == "random" else np.nan,
        "random_state": random_state if split_method == "random" else np.nan,
        "held_out_concentrations_M": (
            ",".join(map(str, held_out)) if split_method == "concentration" else ""
        ),
        "train_concentration_min_M": train_min,
        "train_concentration_max_M": train_max,
        "train_count": len(X_train),
        "test_count": len(X_test),
        "train_ratio": len(X_train) / (len(X_train) + len(X_test)),
        "test_ratio": len(X_test) / (len(X_train) + len(X_test)),
    }

    # 각 관측값에서 한 번만 예측하여 지표, 잔차, 모델 비교에 동일한 예측값을 사용한다.
    prediction_frames = []
    datasets = [("train", X_train, y_train), ("test", X_test, y_test)]
    for dataset, X, y in datasets:
        if not X.index.equals(y.index):
            raise ValueError(f"{dataset} 입력과 실제 컨덕턴스의 행 순서가 일치하지 않습니다.")

        condition = "all"
        if dataset == "test" and split_method == "concentration":
            # 농도 범위 안쪽의 미학습 농도는 보간, 범위 바깥쪽의 농도는 외삽이다.
            # 이 분류에는 전체 데이터나 테스트 농도의 범위를 사용하지 않는다.
            in_range = X["crosslinker_M"].between(train_min, train_max)
            condition = np.where(in_range, "interpolation", "extrapolation")

        for name in ("A", "B", "C", "D"):
            predicted = models[name].predict(X)
            prediction_frames.append(pd.DataFrame({
                **metadata,
                "model": name,
                "dataset": dataset,
                "concentration_condition": condition,
                "sample_id": X.index.to_numpy(),
                **{column: X[column].to_numpy() for column in FEATURE_COLUMNS},
                "actual_conductance_S": y.to_numpy(),
                "predicted_conductance_S": predicted,
            }))

    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics = summarize_metrics(predictions, metadata)
    residuals = calculate_residuals(predictions)
    comparison = compare_models(metrics, metadata)

    print_evaluation_summary(split_method, metrics, comparison)
    return {
        "model_metrics.csv": metrics,
        "predictions.csv": predictions,
        "residuals.csv": residuals,
        "model_comparison.csv": comparison,
    }


def summarize_metrics(predictions: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    """전체 학습·테스트 지표와 농도별 보간·외삽 테스트 지표를 집계한다."""
    rows = []

    for (name, dataset), group in predictions.groupby(["model", "dataset"], sort=False):
        scopes = [("all", group)]
        if dataset == "test" and metadata["split_method"] == "concentration":
            scopes.extend(group.groupby("concentration_condition", sort=False))

        for condition, observations in scopes:
            rows.append({
                **metadata,
                "model": name,
                "dataset": dataset,
                "concentration_condition": condition,
                "n_samples": len(observations),
                **calculate_metrics(
                    observations["actual_conductance_S"],
                    observations["predicted_conductance_S"],
                ),
            })

    metrics = pd.DataFrame(rows)
    train = metrics.loc[metrics["dataset"] == "train"].set_index("model")
    is_test = metrics["dataset"] == "test"

    # 일반화 오차 차이 = 테스트 지표 - 전체 학습 지표. 학습 행은 결측값으로 둔다.
    # MAE/RMSE의 양수 차이와 R²의 음수 차이는 과적합 가능성을 검토하는 데 활용한다.
    for metric, gap in [("mae_S", "mae_gap_S"), ("rmse_S", "rmse_gap_S"), ("r2", "r2_gap")]:
        metrics[gap] = (metrics[metric] - metrics["model"].map(train[metric])).where(is_test)

    return metrics


def calculate_residuals(predictions: pd.DataFrame) -> pd.DataFrame:
    """관측값별 잔차와 동일 농도·주파수에 속하는 관측값의 오차를 집계한다."""
    residuals = predictions.copy()

    # 잔차가 양수이면 모델이 실제값보다 낮게 예측했고, 음수이면 높게 예측했다.
    residuals["residual_S"] = residuals["actual_conductance_S"] - residuals["predicted_conductance_S"]
    residuals["absolute_error_S"] = residuals["residual_S"].abs()
    residuals["squared_error_S2"] = residuals["residual_S"] ** 2

    # 농도별 및 주파수별 요약은 해당 조건에 속한 각 행에 같은 값으로 기록한다.
    # 이후 시각화에서는 모델·데이터 구분·조건별로 중복 없이 하나의 요약값을 사용할 수 있다.
    for column, label in [("crosslinker_M", "concentration"), ("frequency_Hz", "frequency")]:
        group = residuals.groupby(["split_method", "model", "dataset", column], sort=False)
        residuals[f"{label}_n_samples"] = group["residual_S"].transform("size")
        residuals[f"{label}_mean_residual_S"] = group["residual_S"].transform("mean")
        residuals[f"{label}_mae_S"] = group["absolute_error_S"].transform("mean")
        residuals[f"{label}_rmse_S"] = np.sqrt(group["squared_error_S2"].transform("mean"))

    return residuals


def compare_models(metrics: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    """모델 구조를 한 단계씩 변경했을 때 동일 테스트 조건의 지표 변화를 계산한다."""
    comparisons = [
        ("A", "B", "log_frequency"),
        ("B", "C", "interaction"),
        ("C", "D", "quadratic"),
    ]
    rows = []
    test_metrics = metrics.loc[metrics["dataset"] == "test"]

    for condition, group in test_metrics.groupby("concentration_condition", sort=False):
        by_model = group.set_index("model")
        for before, after, effect in comparisons:
            first = by_model.loc[before]
            second = by_model.loc[after]
            # 변화량은 변경 후 - 변경 전. 음수 MAE/RMSE와 양수 R²가 개선 방향이다.
            rows.append({
                **metadata,
                "dataset": "test",
                "concentration_condition": condition,
                "from_model": before,
                "to_model": after,
                "effect": effect,
                "n_samples": first["n_samples"],
                "delta_mae_S": second["mae_S"] - first["mae_S"],
                "delta_rmse_S": second["rmse_S"] - first["rmse_S"],
                "delta_r2": second["r2"] - first["r2"],
            })

    return pd.DataFrame(rows)


def print_evaluation_summary(split_method: str, metrics: pd.DataFrame, comparison: pd.DataFrame) -> None:
    columns = [
        "model", "dataset", "concentration_condition", "n_samples", "mae_S", "rmse_S", "r2",
        "mae_gap_S", "rmse_gap_S", "r2_gap",
    ]
    print(f"\n[{split_method}] 모델 성능 평가")
    print(metrics[columns].to_string(index=False, na_rep="N/A"))

    print("\n모델 구조별 변화량 (변경 후 - 변경 전)")
    comparison_columns = [
        "concentration_condition", "from_model", "to_model", "effect",
        "delta_mae_S", "delta_rmse_S", "delta_r2",
    ]
    print(comparison[comparison_columns].to_string(index=False, na_rep="N/A"))

    # 테스트 오차 증가만으로 과적합을 확정할 수 없다. 특히 외삽에서는 학습 범위 차이의 영향도 받는다.
    overall_test = metrics.loc[
        (metrics["dataset"] == "test") & (metrics["concentration_condition"] == "all")
    ]
    print("\n학습·테스트 오차 비교 (과적합 가능성 검토)")
    for row in overall_test.itertuples(index=False):
        if row.mae_gap_S > 0 or row.rmse_gap_S > 0:
            review = "테스트 오차 증가, 일반화 성능 및 과적합 가능성 검토 필요"
        else:
            review = "테스트 MAE와 RMSE 증가가 관찰되지 않음"
        print(f"모델 {row.model}: {review}")
    print("농도 외삽과 학습·테스트 분포 차이도 오차 증가에 영향을 줄 수 있습니다.")


def save_evaluation_results(
    evaluations: list[dict[str, pd.DataFrame]],
    results_dir: str | Path = RESULTS_DIR,
) -> None:
    """이번 실행의 분리 방식별 결과를 동일한 구조의 네 CSV로 저장한다."""
    if not evaluations:
        raise ValueError("저장할 모델 평가 결과가 없습니다.")

    directory = Path(results_dir)
    directory.mkdir(parents=True, exist_ok=True)
    tables = {
        filename: pd.concat([evaluation[filename] for evaluation in evaluations], ignore_index=True)
        for filename in ("model_metrics.csv", "predictions.csv", "residuals.csv", "model_comparison.csv")
    }
    tables["split_comparison.csv"] = compare_split_performance(tables["model_metrics.csv"])
    if not tables["split_comparison.csv"].empty:
        print("\n분리 방식별 모델 성능 비교 (농도별 - 무작위)")
        print(tables["split_comparison.csv"].to_string(index=False, na_rep="N/A"))
    for filename, table in tables.items():
        path = directory / filename
        table.to_csv(path, index=False, encoding="utf-8-sig", na_rep="")
        print(f"평가 결과 저장: {path} ({len(table)}행)")


def compare_split_performance(metrics: pd.DataFrame) -> pd.DataFrame:
    """동일 모델의 전체 테스트 지표를 분리 방식 간에 비교한다."""
    test = metrics.loc[
        (metrics["dataset"] == "test") & (metrics["concentration_condition"] == "all")
    ]
    columns = ["model", "n_samples", "mae_S", "rmse_S", "r2"]
    random = test.loc[test["split_method"] == "random", columns]
    concentration = test.loc[test["split_method"] == "concentration", columns]
    comparison = random.merge(concentration, on="model", suffixes=("_random", "_concentration"),
                              validate="one_to_one")
    # 양수 오차 변화량은 농도별 분리에서 오차가 증가했음을 뜻한다.
    for metric in ("mae_S", "rmse_S", "r2"):
        comparison[f"delta_{metric}"] = comparison[f"{metric}_concentration"] - comparison[f"{metric}_random"]
    return comparison
