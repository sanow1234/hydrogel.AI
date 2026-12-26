"""Offline numerical verification of the existing Hydrogel.AI regression equations.

Run with the project virtual environment when pandas/scikit-learn are unavailable.
Only the actual input CSV is used. These are NumPy least-squares results, not joblib models.
"""
import argparse
import csv
import hashlib
from html import escape
from io import StringIO
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
INPUT = ROOT / "data" / "hydrogel_data.csv"
NAMES = ("A", "B", "C", "D")
FEATURES = {
    "A": ["crosslinker_M", "frequency_Hz"],
    "B": ["crosslinker_M", "log10(frequency_Hz)"],
    "C": ["crosslinker_M", "log10(frequency_Hz)", "crosslinker_M * log10(frequency_Hz)"],
    "D": ["crosslinker_M", "log10(frequency_Hz)", "crosslinker_M^2", "crosslinker_M * log10(frequency_Hz)", "log10(frequency_Hz)^2"],
}
COLORS = {"train": "#64748b", "test": "#0072b2", "interpolation": "#009e73"}


def read_data(content=None):
    content = INPUT.read_bytes() if content is None else content
    reader = csv.DictReader(StringIO(content.decode("utf-8-sig")))
    if reader.fieldnames != ["crosslinker_M", "frequency_Hz", "conductance_S"]:
        raise ValueError("CSV 열 이름을 확인하세요.")
    data = np.array([[float(row[key]) for key in reader.fieldnames] for row in reader])
    if data.shape != (69, 3) or not np.isfinite(data).all():
        raise ValueError("69개의 유효한 측정 데이터가 필요합니다.")
    if not ((data[:, 0] >= 0).all() and (data[:, 1] > 0).all() and (data[:, 2] >= 0).all()):
        raise ValueError("농도, 주파수 또는 컨덕턴스의 값 범위를 확인하세요.")
    if len(np.unique(data[:, :2], axis=0)) != len(data):
        raise ValueError("동일한 농도와 주파수의 중복 측정 조건이 있습니다.")
    if dict(zip(*np.unique(data[:, 0], return_counts=True))) != {1.: 23, 2.: 23, 5.: 23}:
        raise ValueError("1 M, 2 M, 5 M 각각 23개의 측정값이 필요합니다.")
    return data


def design(name, inputs):
    c, f = np.asarray(inputs).T
    if name == "A":
        return np.column_stack((c, f))
    L = np.log10(f)
    if name == "B":
        return np.column_stack((c, L))
    if name == "C":
        return np.column_stack((c, L, c * L))
    return np.column_stack((c, L, c**2, c * L, L**2))


def fit(name, data):
    X, y = design(name, data[:, :2]), data[:, 2]
    # LinearRegression(fit_intercept=True) centers X and y, then solves the
    # minimum-norm least-squares problem. This also handles rank-deficient D.
    center, target_mean = X.mean(axis=0), y.mean()
    rcond = max(X.shape) * np.finfo(float).eps
    coefficients, _, rank, _ = np.linalg.lstsq(X - center, y - target_mean, rcond=rcond)
    intercept = float(target_mean - center @ coefficients)
    return coefficients, intercept, int(rank)


def predict(name, model, inputs):
    coefficients, intercept, _ = model
    return design(name, inputs) @ coefficients + intercept


def scores(actual, predicted):
    residual = np.asarray(actual) - np.asarray(predicted)
    denominator = np.sum((actual - np.mean(actual))**2)
    return dict(mae_S=float(np.mean(np.abs(residual))), rmse_S=float(np.sqrt(np.mean(residual**2))),
                r2=float(1 - np.sum(residual**2) / denominator) if denominator > 0 and len(actual) >= 2 else np.nan)


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if isinstance(value, (float, np.floating)) and np.isnan(value) else value
                             for key, value in row.items()})


def save_figure(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def panels(title, folder, filename, draw, *, projection=None):
    kwargs = {"projection": projection} if projection else {}
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), subplot_kw=kwargs, layout="constrained")
    for name, ax in zip(NAMES, axes.flat):
        draw(ax, name)
        ax.set_title(f"Model {name}")
    fig.suptitle(title)
    save_figure(fig, folder / filename)


def make_figures(method, data, train_idx, test_idx, models, predictions, metrics):
    folder = OUT / "figures" / method
    folder.mkdir(parents=True, exist_ok=True)
    datasets = [("train", train_idx), ("test", test_idx)]
    tag = "2 M interpolation" if method == "concentration" else "Test"
    group_colors = {"train": COLORS["train"], "test": COLORS["interpolation"] if method == "concentration" else COLORS["test"]}
    labels = {"train": "Train", "test": tag}
    y = data[:, 2]
    all_predicted = np.concatenate([predictions[name] for name in NAMES])
    low, high = min(y.min(), all_predicted.min()), max(y.max(), all_predicted.max())
    padding = (high - low) * .05 or 1e-12
    limits = (low - padding, high + padding)

    def parity(ax, name):
        ax.plot(limits, limits, "--", color="#333333", label="Perfect prediction")
        for dataset, indices in datasets:
            ax.scatter(y[indices], predictions[name][indices], color=group_colors[dataset], label=labels[dataset], s=26, alpha=.8)
        ax.set(xlabel="Measured conductance (S)", ylabel="Predicted conductance (S)", xlim=limits, ylim=limits, aspect="equal")
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    panels(f"Measured vs predicted | {method}", folder, "regression_actual_vs_predicted.png", parity)

    concentrations = np.unique(data[:, 0])
    cmap = plt.get_cmap("viridis")
    norm = Normalize(concentrations.min(), concentrations.max())
    def frequency(ax, name):
        for c in concentrations:
            group = data[data[:, 0] == c]
            f = np.geomspace(group[:, 1].min(), group[:, 1].max(), 120)
            ax.plot(f, predict(name, models[name], np.column_stack((np.full(len(f), c), f))), color=cmap(norm(c)), label=f"{c:g} M")
        for dataset, indices in datasets:
            ax.scatter(data[indices, 1], y[indices], c=data[indices, 0], cmap=cmap, norm=norm,
                       marker="o" if dataset == "train" else "^", s=24, edgecolor="#333333", linewidth=.3)
        ax.set(xscale="log", xlabel="Frequency (Hz, log scale)", ylabel="Conductance (S)")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    panels(f"Frequency response by concentration | {method}", folder, "regression_frequency_curves.png", frequency)

    c_grid, f_grid = np.meshgrid(np.linspace(data[:, 0].min(), data[:, 0].max(), 80),
                                 np.geomspace(data[:, 1].min(), data[:, 1].max(), 80))
    points = np.column_stack((c_grid.ravel(), f_grid.ravel()))
    surfaces = {name: predict(name, models[name], points).reshape(c_grid.shape) for name in NAMES}
    z_min = min(y.min(), *(surface.min() for surface in surfaces.values()))
    z_max = max(y.max(), *(surface.max() for surface in surfaces.values()))
    z_norm = Normalize(z_min, z_max)
    def surface(ax, name):
        ax.plot_surface(c_grid, np.log10(f_grid), surfaces[name], cmap="viridis", norm=z_norm, alpha=.75)
        for dataset, indices in datasets:
            ax.scatter(data[indices, 0], np.log10(data[indices, 1]), y[indices], color=group_colors[dataset], s=14, label=labels[dataset], depthshade=False)
        ax.set(xlabel="Crosslinker (M)", ylabel="log10(Frequency / Hz)", zlabel="Conductance (S)", zlim=(z_min, z_max))
        ax.view_init(elev=25, azim=-55)
        ax.legend(fontsize=8)
    panels(f"Regression surfaces | {method}", folder, "regression_surfaces_3d.png", surface, projection="3d")

    residuals = {name: y - predictions[name] for name in NAMES}
    max_abs = max(np.max(np.abs(value)) for value in residuals.values()) * 1.05 or 1e-12
    for column, xlabel, filename in [("predicted", "Predicted conductance (S)", "residuals_vs_predicted.png"),
                                    ("concentration", "Crosslinker concentration (M)", "residuals_vs_concentration.png"),
                                    ("frequency", "Frequency (Hz, log scale)", "residuals_vs_frequency.png")]:
        def residual_plot(ax, name):
            x = {"predicted": predictions[name], "concentration": data[:, 0], "frequency": data[:, 1]}[column]
            ax.axhline(0, linestyle="--", color="#333333")
            for dataset, indices in datasets:
                ax.scatter(x[indices], residuals[name][indices], color=group_colors[dataset], label=labels[dataset], s=24, alpha=.8)
            ax.set(xlabel=xlabel, ylabel="Residual (S)", ylim=(-max_abs, max_abs))
            if column == "frequency":
                ax.set_xscale("log")
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        panels(f"Residuals | {method}", folder, filename, residual_plot)

    bins = np.linspace(-max_abs, max_abs, 21)
    def histogram(ax, name):
        for dataset, indices in datasets:
            ax.hist(residuals[name][indices], bins=bins, weights=np.ones(len(indices)) / len(indices), color=group_colors[dataset], alpha=.55, label=labels[dataset])
        ax.axvline(0, linestyle="--", color="#333333")
        ax.set(xlabel="Residual (S)", ylabel="Fraction of observations")
        ax.legend(fontsize=8)
    panels(f"Residual distribution | {method}", folder, "residual_distribution.png", histogram)

    groups = [(dataset, label, group_colors[dataset], [row for row in metrics if row["split_method"] == method and row["dataset"] == dataset and row["concentration_condition"] == "all"])
              for dataset, label in labels.items()]
    metric_chart(groups, folder / "model_metrics.png", f"Performance comparison | {method}")


def metric_chart(groups, path, title):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    x = np.arange(len(NAMES))
    width = .8 / len(groups)
    for ax, (key, label) in zip(axes, [("mae_S", "MAE (S)"), ("rmse_S", "RMSE (S)"), ("r2", "R²")]):
        for i, (_, group_label, color, rows) in enumerate(groups):
            ordered = {row["model"]: row[key] for row in rows}
            ax.bar(x + (i - (len(groups)-1)/2)*width, [ordered[name] for name in NAMES], width*.92, label=group_label, color=color)
        ax.axhline(0, color="#333333", linewidth=.8)
        ax.set(xticks=x, xticklabels=NAMES, title=label, xlabel="Model", ylabel=label)
        ax.grid(axis="y", alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle(title)
    save_figure(fig, path)


def write_report():
    """실제 평가 결과를 별도 라이브러리 설치 없이 열어볼 수 있는 HTML로 정리한다."""
    with (OUT / "model_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        metrics = list(csv.DictReader(stream))
    with (OUT / "split_comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
        comparison = list(csv.DictReader(stream))

    def table(headers, rows):
        head = "".join(f"<th>{escape(str(value))}</th>" for value in headers)
        body = "".join("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
        return f'<div class="table"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'

    def number(value):
        return f"{float(value):.6g}" if value else "N/A"

    def figure(path, label):
        return f'<figure><a href="{path}"><img src="{path}" alt="{escape(label)}" loading="lazy"></a><figcaption>{escape(label)}</figcaption></figure>'

    headers = ["모델", "무작위 MAE (S)", "무작위 RMSE (S)", "무작위 R²", "농도별 MAE (S)", "농도별 RMSE (S)", "농도별 R²"]
    rows = [[r["model"], *(number(r[f"{key}_{split}"]) for split in ("random", "concentration") for key in ("mae_S", "rmse_S", "r2"))] for r in comparison]
    counts = []
    for method, label in [("random", "무작위 분리"), ("concentration", "농도별 분리")]:
        row = next(r for r in metrics if r["split_method"] == method)
        counts.append([label, row["train_count"], f"{float(row['train_ratio']):.2%}", row["test_count"], f"{float(row['test_ratio']):.2%}"])

    content = f'''<section id="both"><h2>두 분리 방식의 테스트 성능 비교</h2>
    {table(["분리 방식","학습 개수","학습 비율","테스트 개수","테스트 비율"], counts)}
    {table(headers, rows)}
    {figure("figures/split_comparison.png", "모델별 MAE, RMSE, R² 비교")}
    <h3>농도별 분리 − 무작위 분리</h3>
    {table(["모델", "MAE 변화 (S)", "RMSE 변화 (S)", "R² 변화"], [[r['model'], number(r['delta_mae_S']), number(r['delta_rmse_S']), number(r['delta_r2'])] for r in comparison])}</section>'''
    for method, label in [("random", "무작위 분리"), ("concentration", "농도별 분리")]:
        rows = [r for r in metrics if r["split_method"] == method and r["concentration_condition"] == "all"]
        row = rows[0]
        content += f'''<section id="{method}" hidden><h2>{label}</h2>
        <p>학습 {row['train_count']}개 ({float(row['train_ratio']):.2%}) · 테스트 {row['test_count']}개 ({float(row['test_ratio']):.2%})</p>'''
        content += table(["모델", "데이터", "표본 수", "MAE (S)", "RMSE (S)", "R²"], [[r["model"], "학습" if r["dataset"] == "train" else "테스트", r["n_samples"], number(r["mae_S"]), number(r["rmse_S"]), number(r["r2"])] for r in rows])
        content += f'<div class="plots">{figure(f"figures/{method}/model_metrics.png", "학습·테스트 지표 비교")}{figure(f"figures/{method}/regression_actual_vs_predicted.png", "실제값과 예측값")}{figure(f"figures/{method}/regression_frequency_curves.png", "농도별 주파수 응답")}{figure(f"figures/{method}/regression_surfaces_3d.png", "3차원 회귀 곡면")}{figure(f"figures/{method}/residual_distribution.png", "잔차 분포")}{figure(f"figures/{method}/residuals_vs_predicted.png", "예측값에 따른 잔차")}{figure(f"figures/{method}/residuals_vs_concentration.png", "농도에 따른 잔차")}{figure(f"figures/{method}/residuals_vs_frequency.png", "주파수에 따른 잔차")}</div></section>'

    html = f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Hydrogel.AI – 평가 결과</title>
    <style>body{{font:15px/1.6 system-ui,sans-serif;color:#172735;background:#f4f7fa;margin:0}}main{{max-width:1150px;margin:auto;padding:32px 20px}}h1{{margin:0;font-size:32px}}h2{{margin:22px 0 10px}}h3{{margin:20px 0 8px}}p{{margin:6px 0 16px;color:#46586b}}label{{font-weight:600}}select{{padding:10px;border:1px solid #bfccd6;border-radius:6px;margin-left:8px;background:white;font:inherit}}section{{margin-top:20px;background:white;padding:22px;border:1px solid #dbe3ea;border-radius:10px}}.table{{overflow:auto;margin:12px 0 20px}}table{{width:100%;border-collapse:collapse;white-space:nowrap;text-align:right}}th,td{{padding:10px 12px;border-bottom:1px solid #e3e8ee}}th{{background:#edf2f6}}th:first-child,td:first-child{{text-align:left}}figure{{margin:16px 0}}img{{width:100%;height:auto}}figcaption{{font-size:13px;color:#46586b}}.plots{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,450px),1fr));gap:16px}}a{{color:#076ba5}}.links{{display:flex;flex-wrap:wrap;gap:18px;margin:24px 0}}</style></head>
    <body><main><h1>Hydrogel.AI</h1><p>실제 69개 관측값 · NumPy 최소제곱 수치 검증 · Matplotlib 그래프</p>
    <label for="method">평가 분리 방식</label><select id="method"><option value="both">두 방식 비교</option><option value="random">무작위 분리</option><option value="concentration">농도별 분리 (1·5 M 학습, 2 M 테스트)</option></select>
    {content}<div class="links"><a href="model_metrics.csv">전체 평가 지표 CSV</a><a href="split_comparison.csv">분리 방식 비교 CSV</a><a href="predictions.csv">예측값 CSV</a><a href="residuals.csv">잔차 CSV</a><a href="model_parameters.csv">회귀계수 CSV</a><a href="split_membership.csv">데이터 분할 CSV</a></div>
    <script>document.getElementById('method').addEventListener('change',function(){{document.querySelectorAll('section').forEach(section=>section.hidden=section.id!==this.value)}});</script></main></body></html>'''
    (OUT / "report.html").write_text(html, encoding="utf-8")


def main(output_dir=None):
    global OUT
    if output_dir is not None:
        OUT = Path(output_dir).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    # 학습에 실제 사용한 CSV의 바이트를 한 번만 읽고 동일한 해시를 기록한다.
    content = INPUT.read_bytes()
    data = read_data(content)
    # GroupShuffleSplit uses RandomState permutation of sorted unique group IDs.
    # Every input pair in this CSV is unique; test groups are the first ceil(.2*69) IDs.
    permutation = np.random.RandomState(42).permutation(len(data))
    random_test = np.sort(permutation[:14])
    splits = {"random": (np.setdiff1d(np.arange(len(data)), random_test), random_test),
              "concentration": (np.flatnonzero(np.isin(data[:, 0], [1., 5.])), np.flatnonzero(data[:, 0] == 2.))}
    metrics, predictions, parameters, memberships, model_comparison = [], [], [], [], []
    for method, (train_idx, test_idx) in splits.items():
        assert (len(train_idx), len(test_idx)) == ((55, 14) if method == "random" else (46, 23))
        assert not np.intersect1d(train_idx, test_idx).size
        assert len(np.union1d(train_idx, test_idx)) == len(data)
        if method == "concentration":
            assert set(data[train_idx, 0]) == {1., 5.} and set(data[test_idx, 0]) == {2.}
        metadata = dict(split_method=method, test_size=.2 if method == "random" else "", random_state=42 if method == "random" else "",
                        held_out_concentrations_M="2.0" if method == "concentration" else "",
                        train_concentration_min_M=float(data[train_idx, 0].min()), train_concentration_max_M=float(data[train_idx, 0].max()),
                        train_count=len(train_idx), test_count=len(test_idx), train_ratio=len(train_idx)/len(data), test_ratio=len(test_idx)/len(data))
        for dataset, indices in [("train", train_idx), ("test", test_idx)]:
            for i in indices:
                memberships.append(dict(split_method=method, dataset=dataset, sample_id=int(i), crosslinker_M=data[i, 0], frequency_Hz=data[i, 1]))
        models = {name: fit(name, data[train_idx]) for name in NAMES}
        values = {name: predict(name, model, data[:, :2]) for name, model in models.items()}
        for name, model in models.items():
            coefficients, intercept, rank = model
            parameters.append(dict(split_method=method, model=name, intercept_S=intercept, feature_names=json.dumps(FEATURES[name]),
                                   coefficients=json.dumps(coefficients.tolist()), rank=rank, feature_count=len(coefficients)))
            train_scores = scores(data[train_idx, 2], values[name][train_idx])
            for dataset, indices in [("train", train_idx), ("test", test_idx)]:
                condition = "interpolation" if method == "concentration" and dataset == "test" else "all"
                for i in indices:
                    predictions.append(dict(**metadata, model=name, dataset=dataset, concentration_condition=condition, sample_id=int(i),
                                            crosslinker_M=data[i, 0], frequency_Hz=data[i, 1], actual_conductance_S=data[i, 2], predicted_conductance_S=values[name][i]))
                score = scores(data[indices, 2], values[name][indices])
                scopes = ["all", "interpolation"] if condition == "interpolation" else ["all"]
                for scope in scopes:
                    metrics.append(dict(**metadata, model=name, dataset=dataset, concentration_condition=scope, n_samples=len(indices), **score,
                                        mae_gap_S=score["mae_S"]-train_scores["mae_S"] if dataset=="test" else "",
                                        rmse_gap_S=score["rmse_S"]-train_scores["rmse_S"] if dataset=="test" else "",
                                        r2_gap=score["r2"]-train_scores["r2"] if dataset=="test" else ""))
        for scope in (["all", "interpolation"] if method == "concentration" else ["all"]):
            group = {row["model"]: row for row in metrics if row["split_method"] == method and row["dataset"] == "test" and row["concentration_condition"] == scope}
            for first, second, effect in [("A", "B", "log_frequency"), ("B", "C", "interaction"), ("C", "D", "quadratic")]:
                model_comparison.append(dict(**metadata, dataset="test", concentration_condition=scope, from_model=first, to_model=second,
                                             effect=effect, n_samples=len(test_idx), **{f"delta_{key}": group[second][key]-group[first][key] for key in ("mae_S","rmse_S","r2")}))
        make_figures(method, data, train_idx, test_idx, models, values, metrics)

    residuals = [dict(**row, residual_S=row["actual_conductance_S"]-row["predicted_conductance_S"]) for row in predictions]
    for row in residuals:
        row["absolute_error_S"] = abs(row["residual_S"])
        row["squared_error_S2"] = row["residual_S"]**2
    for column, label in [("crosslinker_M", "concentration"), ("frequency_Hz", "frequency")]:
        groups = defaultdict(list)
        for row in residuals:
            groups[tuple(row[key] for key in ("split_method", "model", "dataset", column))].append(row)
        for group in groups.values():
            errors = np.array([row["residual_S"] for row in group])
            for row in group:
                row.update({f"{label}_n_samples": len(group), f"{label}_mean_residual_S": errors.mean(),
                            f"{label}_mae_S": np.abs(errors).mean(), f"{label}_rmse_S": np.sqrt(np.mean(errors**2))})

    overall = {(row["split_method"], row["model"]): row for row in metrics if row["dataset"] == "test" and row["concentration_condition"] == "all"}
    comparison = []
    for name in NAMES:
        random, concentration = overall["random", name], overall["concentration", name]
        comparison.append(dict(model=name, **{f"{key}_{method}": row[key] for method, row in [("random", random), ("concentration", concentration)]
                                              for key in ("n_samples", "mae_S", "rmse_S", "r2")},
                               **{f"delta_{key}": concentration[key]-random[key] for key in ("mae_S", "rmse_S", "r2")}))
    metric_chart([(method, label, color, [overall[method, name] for name in NAMES]) for method, label, color in
                  [("random", "Random split", "#0072b2"), ("concentration", "Concentration split", "#d55e00")]],
                 OUT / "figures" / "split_comparison.png", "Test performance by split method")
    for filename, rows in [("model_metrics.csv", metrics), ("predictions.csv", predictions), ("residuals.csv", residuals),
                           ("model_comparison.csv", model_comparison), ("split_comparison.csv", comparison),
                           ("model_parameters.csv", parameters), ("split_membership.csv", memberships)]:
        write_csv(filename, rows)
    (OUT / "execution.json").write_text(json.dumps({"method": "NumPy centered minimum-norm least squares; Matplotlib",
        "numpy_version": np.__version__, "matplotlib_version": matplotlib.__version__, "input_sha256": hashlib.sha256(content).hexdigest(),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "random_state": 42, "random_test_size": .2, "concentration_train_M": [1,5], "concentration_test_M": [2]}, indent=2), encoding="utf-8")
    write_report()
    for method in splits:
        print(f"\n{method}: train {len(splits[method][0])}, test {len(splits[method][1])}")
        for name in NAMES:
            result = overall[method, name]
            print(f"{name}: MAE={result['mae_S']:.8g}, RMSE={result['rmse_S']:.8g}, R²={result['r2']:.8g}")
    print(f"\nResults: {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hydrogel.AI 최소제곱 학습 및 평가")
    parser.add_argument("--output-dir", type=Path)
    main(parser.parse_args().output_dir)
