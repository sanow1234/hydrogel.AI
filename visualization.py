from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, to_hex
from matplotlib.lines import Line2D

from preprocessing import FEATURE_COLUMNS, TARGET_COLUMN
from train import load_model


MODEL_NAMES = ("A", "B", "C", "D")
ACTUAL = "actual_conductance_S"
PREDICTED = "predicted_conductance_S"
# 학습, 전체 테스트, 보간, 외삽을 모든 그래프에서 같은 색과 기호로 표시한다.
SERIES = (
    ("train", "all", "Train", "#64748b", "o"),
    ("test", "all", "Test", "#0072b2", "s"),
    ("test", "interpolation", "Test interpolation", "#009e73", "^"),
    ("test", "extrapolation", "Test extrapolation", "#d55e00", "D"),
)


def _limits(values):
    """공통 축 범위를 계산하며 값이 일정해도 축이 표시되도록 여유를 둔다."""
    low, high = float(np.min(values)), float(np.max(values))
    padding = (high - low) * 0.04 if low != high else (abs(low) * 0.04 or 1e-12)
    return low - padding, high + padding


def _observation_groups(data: pd.DataFrame):
    """학습·테스트 및 보간·외삽 조건별 관측값을 구분한다."""
    for dataset, condition, label, color, marker in SERIES:
        subset = data.loc[
            (data["dataset"] == dataset) & (data["concentration_condition"] == condition)
        ]
        if not subset.empty:
            yield subset, label, color, marker


def _save_figure(fig, path: Path) -> None:
    """보고서에 삽입할 수 있도록 고해상도 PNG로 저장한다."""
    try:
        fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
        print(f"그래프 저장: {path}")
    finally:
        plt.close(fig)


def plot_regression(predictions: pd.DataFrame, path: Path, split_method: str) -> None:
    """실제값과 예측값의 일치 정도를 네 모델의 공통 축에서 비교한다."""
    limits = _limits(predictions[[ACTUAL, PREDICTED]].to_numpy())
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), layout="constrained")
    for ax, name in zip(axes.flat, MODEL_NAMES):
        data = predictions.loc[predictions["model"] == name]
        # 대각선 y=x 위의 점은 실제값과 예측값이 일치하는 관측값이다.
        ax.plot(limits, limits, color="#374151", linestyle="--", linewidth=1, label="Perfect prediction")
        for group, label, color, marker in _observation_groups(data):
            ax.scatter(group[ACTUAL], group[PREDICTED], color=color, marker=marker,
                       alpha=0.78, s=27, label=label)
        ax.set(xlim=limits, ylim=limits, title=f"Model {name}",
               xlabel="Measured conductance (S)", ylabel="Predicted conductance (S)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle(f"Measured vs predicted conductance | {split_method}")
    _save_figure(fig, path)


def _frequency_curves(models: dict, predictions: pd.DataFrame):
    """Matplotlib과 Plotly에서 사용할 동일한 주파수 응답 곡선을 계산한다."""
    observed = predictions.loc[predictions["model"] == "A"]
    concentrations = sorted(observed["crosslinker_M"].unique())
    curves = {}
    # 각 농도의 측정 주파수 범위 안에서 예측용 좌표를 만든다. 학습에는 사용하지 않는다.
    for name, model in models.items():
        for concentration, group in observed.groupby("crosslinker_M", sort=True):
            frequency = np.geomspace(group["frequency_Hz"].min(), group["frequency_Hz"].max(), 120)
            grid = pd.DataFrame({"crosslinker_M": concentration, "frequency_Hz": frequency})
            curves[name, concentration] = (frequency, model.predict(grid))

    y_limits = _limits(np.concatenate([observed[ACTUAL].to_numpy(), *(v for _, v in curves.values())]))
    return observed, concentrations, curves, y_limits


def plot_frequency_regression(models: dict, predictions: pd.DataFrame, path: Path, split_method: str) -> None:
    """실측 농도별 주파수 응답 곡선과 실제 컨덕턴스를 모델별로 표시한다."""
    observed, concentrations, curves, y_limits = _frequency_curves(models, predictions)
    color_limits = _limits(concentrations) if len(concentrations) == 1 else (concentrations[0], concentrations[-1])
    norm = Normalize(*color_limits)
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True, layout="constrained")
    handles = [Line2D([], [], color="#374151", linewidth=1.8, label="Model prediction")]
    handles.extend(Line2D([], [], color="#374151", marker=marker, linestyle="None", label=label)
                   for _, label, _, marker in _observation_groups(observed))
    for ax, name in zip(axes.flat, MODEL_NAMES):
        for concentration in concentrations:
            frequency, conductance = curves[name, concentration]
            marker = "." if frequency[0] == frequency[-1] else None
            ax.plot(frequency, conductance, color=cmap(norm(concentration)), linewidth=1.8, marker=marker)
        for group, _, _, marker in _observation_groups(observed):
            ax.scatter(group["frequency_Hz"], group[ACTUAL], c=group["crosslinker_M"],
                       cmap=cmap, norm=norm, marker=marker, s=27, edgecolors="#333333", linewidths=0.3)
        ax.set(xscale="log", ylim=y_limits, title=f"Model {name}",
               xlabel="Frequency (Hz, log scale)", ylabel="Conductance (S)")
        ax.grid(alpha=0.2)
        ax.legend(handles=handles, fontsize=8)
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes.ravel().tolist(),
                            label="Crosslinker concentration (M)", shrink=0.82)
    if len(concentrations) == 1:
        colorbar.set_ticks(concentrations)
    fig.suptitle(f"Frequency response by concentration | {split_method}")
    _save_figure(fig, path)


def plot_metric_comparison(metrics: pd.DataFrame, path: Path, split_method: str) -> None:
    """MAE, RMSE, R²를 각각 독립된 축에서 모델별로 비교한다."""
    groups = list(_observation_groups(metrics))
    positions = np.arange(len(MODEL_NAMES))
    bar_width = 0.8 / len(groups)
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    # R²가 정의되지 않은 경우 0으로 대체하지 않고 N/A로 표시한다.
    for ax, (column, title) in zip(axes, [("mae_S", "MAE (S)"), ("rmse_S", "RMSE (S)"), ("r2", "R²")]):
        for index, (group, label, color, _) in enumerate(groups):
            values = group.set_index("model")[column].reindex(MODEL_NAMES).to_numpy(dtype=float)
            x = positions + (index - (len(groups) - 1) / 2) * bar_width
            valid = np.isfinite(values)
            ax.bar(x, np.where(valid, values, np.nan), width=bar_width * 0.92, color=color, label=label)
            for missing_x in x[~valid]:
                ax.annotate("N/A", (missing_x, 0), xytext=(0, 4), textcoords="offset points",
                            ha="center", fontsize=7, rotation=90)
        ax.axhline(0, color="#374151", linewidth=0.8)
        ax.set(xticks=positions, xticklabels=[f"Model {name}" for name in MODEL_NAMES], title=title, ylabel=title)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle(f"Regression performance comparison | {split_method}")
    _save_figure(fig, path)


def plot_residuals(residuals: pd.DataFrame, output_dir: Path, split_method: str) -> None:
    """예측값, 농도, 주파수에 따른 관측별 잔차를 네 모델에서 비교한다."""
    max_abs = float(residuals["residual_S"].abs().max()) * 1.07 or 1e-12
    for column, xlabel, filename in (
        (PREDICTED, "Predicted conductance (S)", "residuals_vs_predicted.png"),
        ("crosslinker_M", "Crosslinker concentration (M)", "residuals_vs_concentration.png"),
        ("frequency_Hz", "Frequency (Hz, log scale)", "residuals_vs_frequency.png"),
    ):
        fig, axes = plt.subplots(2, 2, figsize=(11, 9), sharex=True, sharey=True, layout="constrained")
        for ax, name in zip(axes.flat, MODEL_NAMES):
            data = residuals.loc[residuals["model"] == name]
            # 수평선 y=0은 예측값과 실제값이 정확히 일치하는 기준이다.
            ax.axhline(0, color="#374151", linestyle="--", linewidth=1)
            for group, label, color, marker in _observation_groups(data):
                ax.scatter(group[column], group["residual_S"], color=color, marker=marker,
                           alpha=0.78, s=25, label=label)
            if column == "frequency_Hz":
                ax.set_xscale("log")
            ax.set(title=f"Model {name}", xlabel=xlabel, ylabel="Residual (S)", ylim=(-max_abs, max_abs))
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
        fig.suptitle(f"Residuals (measured − predicted) | {split_method}")
        _save_figure(fig, output_dir / filename)

    # 동일한 구간과 정규화된 빈도를 사용하여 학습·테스트 표본 수 차이를 보완한다.
    edges = _residual_bins(residuals)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), sharex=True, sharey=True, layout="constrained")
    for ax, name in zip(axes.flat, MODEL_NAMES):
        data = residuals.loc[residuals["model"] == name]
        for group, label, color, _ in _observation_groups(data):
            ax.hist(group["residual_S"], bins=edges, weights=np.ones(len(group)) / len(group),
                    alpha=0.55, color=color, label=label)
        ax.axvline(0, color="#374151", linestyle="--", linewidth=1)
        ax.set(title=f"Model {name}", xlabel="Residual (S)", ylabel="Fraction of observations")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle(f"Residual distribution | {split_method}")
    _save_figure(fig, output_dir / "residual_distribution.png")


def _residual_bins(residuals: pd.DataFrame):
    max_abs = float(residuals["residual_S"].abs().max()) or 1e-12
    return np.linspace(-max_abs * 1.01, max_abs * 1.01, 21)


def _surface_data(models: dict, data: pd.DataFrame, grid_size: int):
    """두 시각화 도구에서 같은 입력 격자와 예측 곡면을 사용한다."""
    concentration, frequency, conductance = data["crosslinker_M"], data["frequency_Hz"], data[TARGET_COLUMN]
    c_values = np.linspace(concentration.min(), concentration.max(), grid_size)
    f_values = np.geomspace(frequency.min(), frequency.max(), grid_size)
    c_grid, f_grid = np.meshgrid(c_values, f_values)
    grid = pd.DataFrame({FEATURE_COLUMNS[0]: c_grid.ravel(), FEATURE_COLUMNS[1]: f_grid.ravel()})
    surfaces = {name: model.predict(grid).reshape(c_grid.shape) for name, model in models.items()}
    z_limits = _limits(np.concatenate([conductance.to_numpy(), *(s.ravel() for s in surfaces.values())]))
    return c_grid, f_grid, surfaces, z_limits


def plot_predictions(
    models: dict, data: pd.DataFrame, grid_size: int = 80,
    *, output_path: Path | None = None, show: bool = True, split_method: str = "",
):
    """기존 3차원 회귀 곡면 함수. 실제 관측 범위 내에서 공통 예측 좌표를 사용한다."""
    concentration, frequency, conductance = data["crosslinker_M"], data["frequency_Hz"], data[TARGET_COLUMN]
    # 예측용 격자 좌표는 실제 측정 범위에서 생성하며 학습에는 사용하지 않는다.
    c_grid, f_grid, surfaces, (z_min, z_max) = _surface_data(models, data, grid_size)
    # 모든 모델에 같은 z축 범위와 색상 척도를 적용한다.
    norm = Normalize(vmin=z_min, vmax=z_max)
    # 주파수 축은 log10(Hz) 좌표로 표시하며 모델 입력은 실제 Hz를 사용한다.
    log_f_grid = np.log10(f_grid)
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), subplot_kw={"projection": "3d"}, layout="constrained")
    for ax, (name, surface) in zip(axes.flat, surfaces.items()):
        ax.plot_surface(c_grid, log_f_grid, surface, cmap="viridis", norm=norm,
                        rcount=grid_size, ccount=grid_size, alpha=0.75)
        if {"dataset", "concentration_condition"}.issubset(data.columns):
            for group, label, color, marker in _observation_groups(data):
                ax.scatter(group["crosslinker_M"], np.log10(group["frequency_Hz"]), group[TARGET_COLUMN],
                           color=color, marker=marker, s=19, label=label, depthshade=False)
        else:
            ax.scatter(concentration, np.log10(frequency), conductance, color="black", s=12, label="Measured data")
        ax.set(title=f"Model {name}", xlabel="Crosslinker concentration (M)",
               ylabel="log10(Frequency / Hz)", zlabel="Conductance (S)", zlim=(z_min, z_max))
        ax.view_init(elev=25, azim=-55)
        ax.legend(loc="upper left", fontsize=8)
    fig.colorbar(ScalarMappable(norm=norm, cmap="viridis"), ax=axes.ravel().tolist(),
                 label="Predicted conductance (S)", shrink=0.72)
    fig.suptitle("Alginate hydrogel conductance prediction" + (f" | {split_method}" if split_method else ""))
    if output_path is not None:
        if show:
            fig.savefig(output_path, dpi=240, bbox_inches="tight", facecolor="white")
            print(f"그래프 저장: {output_path}")
        else:
            _save_figure(fig, output_path)
    if show:
        plt.show()


def _read_result(path: Path, required: set[str]) -> pd.DataFrame:
    """평가 단계에서 생성한 CSV와 필수 열을 검사한다."""
    if not path.is_file():
        raise FileNotFoundError(f"평가 결과 파일이 없습니다. 학습 및 평가를 먼저 실행하세요: {path}")
    try:
        data = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ValueError(f"평가 결과 파일을 읽을 수 없습니다: {path} ({error})") from error
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"{path.name}에 필수 열이 없습니다: {', '.join(sorted(missing))}")
    if data.empty:
        raise ValueError(f"평가 결과에 관측값이 없습니다: {path}")
    return data


def _load_models_for_split(predictions: pd.DataFrame, model_dir: Path) -> dict:
    """다른 실행 결과를 섞지 않도록 모델의 예측값과 CSV 예측값을 비교한다."""
    models = {}
    for name in MODEL_NAMES:
        data = predictions.loc[predictions["model"] == name]
        if data.empty:
            raise ValueError(f"모델 {name}의 예측 결과가 없습니다.")
        model = load_model(name, model_dir)
        expected = data[PREDICTED].to_numpy(dtype=float)
        actual = model.predict(data[FEATURE_COLUMNS])
        scale = max(float(np.max(np.abs(expected))), float(data[ACTUAL].abs().max()))
        if not np.allclose(actual, expected, rtol=1e-8, atol=scale * 1e-10):
            raise ValueError(f"모델 {name}과 평가 CSV 예측값이 일치하지 않습니다. 모델 및 결과 폴더를 확인하세요: {model_dir}")
        models[name] = model
    return models


def generate_visualizations(results_dir: str | Path, model_dir: str | Path) -> None:
    """저장된 평가 결과와 학습 모델에서 분리 방식별 그래프를 생성한다."""
    results_dir, model_dir = Path(results_dir), Path(model_dir)
    common = {"split_method", "model", "dataset", "concentration_condition"}
    observation_columns = common | set(FEATURE_COLUMNS) | {ACTUAL, PREDICTED}
    predictions = _read_result(results_dir / "predictions.csv", observation_columns)
    metrics = _read_result(results_dir / "model_metrics.csv", common | {"mae_S", "rmse_S", "r2"})
    residuals = _read_result(results_dir / "residuals.csv", observation_columns | {"residual_S"})
    methods = predictions["split_method"].unique().tolist()
    if not set(methods).issubset({"random", "concentration"}):
        raise ValueError("평가 CSV에 알 수 없는 데이터 분리 방식이 포함되어 있습니다.")
    if any(set(table["split_method"]) != set(methods) for table in (metrics, residuals)):
        raise ValueError("평가 CSV들의 분리 방식이 일치하지 않습니다.")

    # 전체 모델을 먼저 검사하여 잘못된 분리 방식의 모델을 사용하지 않도록 한다.
    models_by_method = {}
    for method in methods:
        directory = model_dir / method if len(methods) > 1 else model_dir
        predicted = predictions.loc[predictions["split_method"] == method]
        models_by_method[method] = _load_models_for_split(predicted, directory)

    for method, models in models_by_method.items():
        output = results_dir / "figures" / method
        output.mkdir(parents=True, exist_ok=True)
        predicted = predictions.loc[predictions["split_method"] == method]
        scores = metrics.loc[metrics["split_method"] == method]
        errors = residuals.loc[residuals["split_method"] == method]
        # 실제 관측값은 네 모델에 동일하게 저장되므로 한 모델의 행만 사용한다.
        measured = predicted.loc[predicted["model"] == "A"].rename(columns={ACTUAL: TARGET_COLUMN})
        plot_regression(predicted, output / "regression_actual_vs_predicted.png", method)
        plot_frequency_regression(models, predicted, output / "regression_frequency_curves.png", method)
        plot_metric_comparison(scores, output / "model_metrics.png", method)
        plot_predictions(models, measured, output_path=output / "regression_surfaces_3d.png",
                         show=False, split_method=method)
        plot_residuals(errors, output, method)

    if len(methods) > 1:
        plot_split_comparison(metrics, results_dir / "figures" / "split_comparison.png")


def _split_metric_groups(metrics: pd.DataFrame):
    """모델별 전체 테스트 지표를 분리 방식별로 선택한다."""
    test = metrics.loc[
        (metrics["dataset"] == "test") & (metrics["concentration_condition"] == "all")
    ]
    for method, label, color in (("random", "Random split", "#0072b2"),
                                 ("concentration", "Concentration split", "#d55e00")):
        group = test.loc[test["split_method"] == method]
        if not group.empty:
            yield group.set_index("model").reindex(MODEL_NAMES), label, color


def plot_split_comparison(metrics: pd.DataFrame, path: Path) -> None:
    """두 분리 방식의 전체 테스트 성능을 같은 모델끼리 비교한다."""
    groups = list(_split_metric_groups(metrics))
    positions = np.arange(len(MODEL_NAMES))
    width = 0.8 / len(groups)
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    for ax, (key, title) in zip(axes, [("mae_S", "MAE (S)"), ("rmse_S", "RMSE (S)"), ("r2", "R²")]):
        for i, (group, label, color) in enumerate(groups):
            values = group[key].to_numpy(dtype=float)
            x = positions + (i - (len(groups) - 1) / 2) * width
            ax.bar(x, values, width=width * 0.92, label=label, color=color)
            for missing_x in x[~np.isfinite(values)]:
                ax.annotate("N/A", (missing_x, 0), xytext=(0, 4), textcoords="offset points", ha="center")
        ax.axhline(0, color="#374151", linewidth=0.8)
        ax.set(xticks=positions, xticklabels=MODEL_NAMES, title=title, ylabel=title, xlabel="Model")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("Test performance by split method")
    _save_figure(fig, path)


# Plotly 그래프는 Streamlit에서 확대, 범례 선택, 데이터 확인에 사용한다.
PLOTLY_SYMBOLS = {"o": "circle", "s": "square", "^": "triangle-up", "D": "diamond"}


def _plotly_grid(**kwargs):
    from plotly.subplots import make_subplots

    return make_subplots(2, 2, subplot_titles=[f"Model {name}" for name in MODEL_NAMES], **kwargs)


def _plotly_layout(figure, height: int = 720):
    figure.update_layout(
        template="plotly_white", height=height,
        margin=dict(l=55, r=25, t=70, b=45),
        legend=dict(orientation="h", x=0, y=1.08, yanchor="bottom"),
    )
    return figure


def interactive_regression(predictions: pd.DataFrame):
    """실제값과 예측값의 산점도 및 완전 일치 기준선을 표시한다."""
    import plotly.graph_objects as go

    figure = _plotly_grid(shared_xaxes="all", shared_yaxes="all")
    limits = _limits(predictions[[ACTUAL, PREDICTED]].to_numpy())
    for index, name in enumerate(MODEL_NAMES):
        row, col = divmod(index, 2)
        row, col = row + 1, col + 1
        data = predictions.loc[predictions["model"] == name]
        figure.add_trace(go.Scatter(
            x=limits, y=limits, mode="lines", line=dict(color="#374151", dash="dash"),
            name="Perfect prediction", legendgroup="reference", showlegend=index == 0,
            hoverinfo="skip",
        ), row=row, col=col)
        for group, label, color, marker in _observation_groups(data):
            figure.add_trace(go.Scatter(
                x=group[ACTUAL], y=group[PREDICTED], mode="markers",
                name=label, legendgroup=label, showlegend=index == 0,
                marker=dict(color=color, symbol=PLOTLY_SYMBOLS[marker], size=7, opacity=0.8),
                customdata=group[FEATURE_COLUMNS].to_numpy(),
                hovertemplate="Measured: %{x:.6g} S<br>Predicted: %{y:.6g} S<br>Concentration: %{customdata[0]:.6g} M<br>Frequency: %{customdata[1]:.6g} Hz<extra></extra>",
            ), row=row, col=col)
        figure.update_xaxes(title_text="Measured conductance (S)", range=limits, row=row, col=col)
        figure.update_yaxes(title_text="Predicted conductance (S)", range=limits, row=row, col=col)
    return _plotly_layout(figure)


def interactive_frequency(models: dict, predictions: pd.DataFrame):
    """실제 측정 범위에서 계산한 농도별 주파수 응답과 관측점을 표시한다."""
    import plotly.graph_objects as go

    observed, concentrations, curves, y_limits = _frequency_curves(models, predictions)
    color_limits = _limits(concentrations) if len(concentrations) == 1 else (concentrations[0], concentrations[-1])
    norm = Normalize(*color_limits)
    cmap = plt.get_cmap("viridis")
    figure = _plotly_grid(shared_xaxes="all", shared_yaxes="all")
    for index, name in enumerate(MODEL_NAMES):
        row, col = divmod(index, 2)
        row, col = row + 1, col + 1
        for concentration in concentrations:
            frequency, conductance = curves[name, concentration]
            figure.add_trace(go.Scatter(
                x=frequency, y=conductance, mode="lines+markers" if frequency[0] == frequency[-1] else "lines",
                line=dict(color=to_hex(cmap(norm(concentration))), width=2),
                name=f"{concentration:.6g} M", showlegend=False,
                hovertemplate=f"Concentration: {concentration:.6g} M<br>Frequency: %{{x:.6g}} Hz<br>Prediction: %{{y:.6g}} S<extra></extra>",
            ), row=row, col=col)
        for group, label, _, marker in _observation_groups(observed):
            figure.add_trace(go.Scatter(
                x=group["frequency_Hz"], y=group[ACTUAL], mode="markers", name=label,
                legendgroup=label, showlegend=index == 0, customdata=group["crosslinker_M"],
                marker=dict(color=group["crosslinker_M"], coloraxis="coloraxis", size=7,
                            symbol=PLOTLY_SYMBOLS[marker], line=dict(color="#334155", width=0.5)),
                hovertemplate="Concentration: %{customdata:.6g} M<br>Frequency: %{x:.6g} Hz<br>Measured: %{y:.6g} S<extra></extra>",
            ), row=row, col=col)
        figure.update_xaxes(type="log", title_text="Frequency (Hz, log scale)", row=row, col=col)
        figure.update_yaxes(title_text="Conductance (S)", range=y_limits, row=row, col=col)
    figure.update_layout(coloraxis=dict(colorscale="Viridis", cmin=color_limits[0], cmax=color_limits[1],
                                         colorbar=dict(title="Concentration (M)")))
    return _plotly_layout(figure)


def interactive_metrics(metrics: pd.DataFrame):
    """학습, 전체 테스트, 보간, 외삽의 MAE·RMSE·R²를 비교한다."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    measures = [("mae_S", "MAE (S)"), ("rmse_S", "RMSE (S)"), ("r2", "R²")]
    figure = make_subplots(1, 3, subplot_titles=[title for _, title in measures])
    for col, (key, title) in enumerate(measures, start=1):
        for group, label, color, _ in _observation_groups(metrics):
            values = group.set_index("model")[key].reindex(MODEL_NAMES).to_numpy(dtype=float)
            # 정의되지 않는 R²는 빈 막대로 남긴다. 평가 표에는 N/A가 표시된다.
            figure.add_trace(go.Bar(
                x=[f"Model {name}" for name in MODEL_NAMES],
                y=[float(value) if np.isfinite(value) else None for value in values],
                marker_color=color, name=label, legendgroup=label, showlegend=col == 1,
                hovertemplate="%{x}<br>%{y:.6g}<extra>%{fullData.name}</extra>",
            ), row=1, col=col)
        figure.update_yaxes(title_text=title, zeroline=True, row=1, col=col)
    figure.update_layout(barmode="group")
    return _plotly_layout(figure, height=440)


def interactive_split_comparison(metrics: pd.DataFrame):
    """무작위와 농도별 분리의 테스트 지표를 모델별로 표시한다."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    measures = [("mae_S", "MAE (S)"), ("rmse_S", "RMSE (S)"), ("r2", "R²")]
    figure = make_subplots(1, 3, subplot_titles=[title for _, title in measures])
    for col, (key, title) in enumerate(measures, start=1):
        for group, label, color in _split_metric_groups(metrics):
            values = group[key].to_numpy(dtype=float)
            figure.add_trace(go.Bar(
                x=[f"Model {name}" for name in MODEL_NAMES],
                y=[float(value) if np.isfinite(value) else None for value in values],
                marker_color=color, name=label, legendgroup=label, showlegend=col == 1,
            ), row=1, col=col)
        figure.update_yaxes(title_text=title, zeroline=True, row=1, col=col)
    figure.update_layout(barmode="group")
    return _plotly_layout(figure, height=440)


def interactive_surfaces(models: dict, predictions: pd.DataFrame, grid_size: int = 60):
    """모델별 3차원 곡면과 실측점을 회전 및 확대 가능한 그래프로 제공한다."""
    import plotly.graph_objects as go

    measured = predictions.loc[predictions["model"] == "A"].rename(columns={ACTUAL: TARGET_COLUMN})
    c_grid, f_grid, surfaces, z_limits = _surface_data(models, measured, grid_size)
    figure = _plotly_grid(specs=[[{"type": "scene"}, {"type": "scene"}], [{"type": "scene"}, {"type": "scene"}]])
    symbols = {"o": "circle", "s": "square", "^": "diamond-open", "D": "diamond"}
    for index, name in enumerate(MODEL_NAMES):
        row, col = divmod(index, 2)
        row, col = row + 1, col + 1
        figure.add_trace(go.Surface(
            x=c_grid, y=np.log10(f_grid), z=surfaces[name], customdata=f_grid,
            colorscale="Viridis", cmin=z_limits[0], cmax=z_limits[1], opacity=0.78,
            showscale=index == 0, colorbar=dict(title="Conductance (S)", len=0.75),
            hovertemplate="Concentration: %{x:.6g} M<br>Frequency: %{customdata:.6g} Hz<br>Predicted: %{z:.6g} S<extra></extra>",
        ), row=row, col=col)
        for group, label, color, marker in _observation_groups(measured):
            figure.add_trace(go.Scatter3d(
                x=group["crosslinker_M"], y=np.log10(group["frequency_Hz"]), z=group[TARGET_COLUMN],
                mode="markers", marker=dict(color=color, size=4, symbol=symbols[marker]),
                name=label, legendgroup=label, showlegend=index == 0, customdata=group["frequency_Hz"],
                hovertemplate="Concentration: %{x:.6g} M<br>Frequency: %{customdata:.6g} Hz<br>Measured: %{z:.6g} S<extra></extra>",
            ), row=row, col=col)
    figure.update_scenes(
        xaxis_title="Concentration (M)", yaxis_title="log10(Frequency / Hz)",
        zaxis=dict(title="Conductance (S)", range=z_limits), aspectmode="cube",
        camera=dict(eye=dict(x=1.6, y=-1.8, z=1.1)),
    )
    return _plotly_layout(figure, height=820)


def interactive_residual_distribution(residuals: pd.DataFrame):
    """공통 잔차 구간에서 그룹별 상대 빈도를 비교한다."""
    import plotly.graph_objects as go

    edges = _residual_bins(residuals)
    figure = _plotly_grid(shared_xaxes="all", shared_yaxes="all")
    for index, name in enumerate(MODEL_NAMES):
        row, col = divmod(index, 2)
        row, col = row + 1, col + 1
        data = residuals.loc[residuals["model"] == name]
        for group, label, color, _ in _observation_groups(data):
            figure.add_trace(go.Histogram(
                x=group["residual_S"], histnorm="probability", opacity=0.6,
                xbins=dict(start=edges[0], end=edges[-1], size=edges[1] - edges[0]),
                marker_color=color, name=label, legendgroup=label, showlegend=index == 0,
            ), row=row, col=col)
        figure.add_vline(x=0, line_dash="dash", line_color="#374151", row=row, col=col)
        figure.update_xaxes(title_text="Residual (S)", range=[edges[0], edges[-1]], row=row, col=col)
        figure.update_yaxes(title_text="Fraction of observations", row=row, col=col)
    figure.update_layout(barmode="overlay")
    return _plotly_layout(figure)


def interactive_residuals(residuals: pd.DataFrame, column: str = PREDICTED):
    """예측값, 농도 또는 주파수에 따른 잔차를 비교한다."""
    import plotly.graph_objects as go

    labels = {PREDICTED: "Predicted conductance (S)", "crosslinker_M": "Concentration (M)",
              "frequency_Hz": "Frequency (Hz, log scale)"}
    if column not in labels:
        raise ValueError(f"지원하지 않는 잔차 그래프 입력: {column}")
    figure = _plotly_grid(shared_xaxes="all", shared_yaxes="all")
    max_abs = float(residuals["residual_S"].abs().max()) * 1.07 or 1e-12
    for index, name in enumerate(MODEL_NAMES):
        row, col = divmod(index, 2)
        row, col = row + 1, col + 1
        data = residuals.loc[residuals["model"] == name]
        for group, label, color, marker in _observation_groups(data):
            figure.add_trace(go.Scatter(
                x=group[column], y=group["residual_S"], mode="markers", marker=dict(color=color, symbol=PLOTLY_SYMBOLS[marker], size=7),
                name=label, legendgroup=label, showlegend=index == 0,
                customdata=group[FEATURE_COLUMNS].to_numpy(),
                hovertemplate="Residual: %{y:.6g} S<br>Concentration: %{customdata[0]:.6g} M<br>Frequency: %{customdata[1]:.6g} Hz<extra></extra>",
            ), row=row, col=col)
        figure.add_hline(y=0, line_dash="dash", line_color="#374151", row=row, col=col)
        figure.update_xaxes(title_text=labels[column], type="log" if column == "frequency_Hz" else "linear", row=row, col=col)
        figure.update_yaxes(title_text="Residual (S)", range=[-max_abs, max_abs], row=row, col=col)
    return _plotly_layout(figure)
