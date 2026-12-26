"""Hydrogel.AI local results dashboard, served using Python's standard library."""

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread
from urllib.parse import unquote, urlsplit
from uuid import uuid4


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "numpy_validation"
ASSETS = ROOT / "dashboard_assets"
DATA = ROOT / "data" / "hydrogel_data.csv"
RUNS = RESULTS / "runs"
ACTIVE_RUN = RESULTS / "active_run.json"
TRAIN_LOCK = Lock()
TRAIN_STATE = {"status": "idle", "message": "현재 학습된 모델을 사용할 수 있습니다."}
SPLITS = {"random": "무작위 분리", "concentration": "농도별 분리"}
CSV_FILES = {
    "model_metrics.csv": "평가 지표",
    "split_comparison.csv": "분리 방식 비교",
    "model_comparison.csv": "모델 구조 비교",
    "model_parameters.csv": "회귀계수",
    "predictions.csv": "예측값",
    "residuals.csv": "잔차 및 조건별 오차",
    "split_membership.csv": "학습·테스트 배정",
}
FIGURES = {
    "model_metrics.png": "학습·테스트 평가 지표",
    "regression_actual_vs_predicted.png": "실측값과 예측값의 일치도",
    "regression_frequency_curves.png": "농도별 주파수 응답",
    "regression_surfaces_3d.png": "3차원 회귀 곡면",
    "residual_distribution.png": "잔차 분포",
    "residuals_vs_predicted.png": "예측값별 잔차",
    "residuals_vs_concentration.png": "농도별 잔차",
    "residuals_vs_frequency.png": "주파수별 잔차",
}


def active_results_dir():
    if not ACTIVE_RUN.is_file():
        return RESULTS
    run_id = json.loads(ACTIVE_RUN.read_text(encoding="utf-8"))["run_id"]
    if not isinstance(run_id, str) or len(run_id) != 12 or any(c not in "0123456789abcdef" for c in run_id):
        raise ValueError("저장된 학습 실행 ID가 유효하지 않습니다.")
    return RUNS / run_id


def load_snapshot(directory=None):
    """Read the completed evaluation, coefficients, and provenance from disk."""
    directory = active_results_dir() if directory is None else directory
    snapshot = {}
    for name in CSV_FILES:
        with (directory / name).open(encoding="utf-8-sig", newline="") as stream:
            snapshot[name] = list(csv.DictReader(stream))
        if not snapshot[name]:
            raise ValueError(f"평가 결과가 비어 있습니다: {name}")
    execution_path = directory / "execution.json"
    snapshot["execution"] = json.loads(execution_path.read_text(encoding="utf-8"))
    timestamp = snapshot["execution"].get("trained_at")
    trained_at = datetime.fromisoformat(timestamp).astimezone() if timestamp else datetime.fromtimestamp(execution_path.stat().st_mtime).astimezone()
    snapshot["trained_at"] = trained_at.strftime("%Y-%m-%d %H:%M:%S")
    snapshot["source_matches"] = DATA.is_file() and hashlib.sha256(DATA.read_bytes()).hexdigest() == snapshot["execution"]["input_sha256"]
    return snapshot


def training_status():
    with TRAIN_LOCK:
        return dict(TRAIN_STATE)


def train_in_background(run_id):
    """Train into a fresh directory and publish it only after a complete evaluation."""
    directory = RUNS / run_id
    try:
        directory.mkdir(parents=True, exist_ok=False)
        with (directory / "training.log").open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, "-u", str(RESULTS / "reproduce.py"), "--output-dir", str(directory)],
                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=300, check=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        snapshot = load_snapshot(directory)
        if not snapshot["source_matches"]:
            raise ValueError("학습 도중 데이터가 변경되었습니다. 현재 CSV로 다시 학습하세요.")
        if len(snapshot["model_parameters.csv"]) != 8 or len(snapshot["predictions.csv"]) != 552:
            raise ValueError("학습 결과의 모델 또는 예측값 개수가 예상과 다릅니다.")
        for path in [directory / "figures" / "split_comparison.png", *(directory / "figures" / method / name for method in SPLITS for name in FIGURES)]:
            if not path.is_file():
                raise ValueError(f"시각화 결과가 없습니다: {path.name}")
        temporary_pointer = RESULTS / f"active_run_{run_id}.tmp"
        temporary_pointer.write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
        temporary_pointer.replace(ACTIVE_RUN)
        with TRAIN_LOCK:
            TRAIN_STATE.update(status="complete", message="모델 8개 학습 및 평가가 완료되었습니다.", run_id=run_id)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        with TRAIN_LOCK:
            TRAIN_STATE.update(status="error", message=f"학습을 완료하지 못했습니다. {error}", run_id=run_id)


def start_training():
    with TRAIN_LOCK:
        if TRAIN_STATE["status"] == "running":
            return dict(TRAIN_STATE)
        run_id = uuid4().hex[:12]
        TRAIN_STATE.update(status="running", message="현재 CSV로 네 모델을 각각 학습하고 평가 중입니다.", run_id=run_id)
        Thread(target=train_in_background, args=(run_id,), daemon=True).start()
        return dict(TRAIN_STATE)


def display_value(key, value):
    if value is None or value == "":
        return "—"
    labels = {
        "split_method": SPLITS,
        "dataset": {"train": "학습", "test": "테스트"},
        "concentration_condition": {"all": "전체", "interpolation": "보간", "extrapolation": "외삽"},
        "effect": {"log_frequency": "로그 주파수", "interaction": "상호작용항", "quadratic": "제곱항"},
    }
    if key in labels:
        return labels[key].get(str(value), str(value))
    if key in ("train_ratio", "test_ratio", "test_size"):
        return f"{float(value):.2%}"
    try:
        numeric = float(value)
        return f"{numeric:.9g}" if math.isfinite(numeric) else "N/A"
    except (ValueError, TypeError):
        return str(value)


def table(name, columns, rows, *, scroll=False, filterable=False):
    headings = "".join(f'<th scope="col">{escape(label)}</th>' for _, label in columns)
    body = []
    for row in rows:
        attributes = ""
        if filterable:
            attributes = " ".join(f'data-{attribute}="{escape(str(row.get(key, "")), quote=True)}"'
                                  for attribute, key in (("split", "split_method"), ("model", "model"), ("dataset", "dataset")))
        cells = []
        for key, _ in columns:
            raw = row.get(key, "")
            value = display_value(key, raw)
            css = "number" if key not in ("model", "split_method", "dataset", "concentration_condition", "from_model", "to_model", "effect", "random_dataset", "holdout_dataset", "formula", "description") else ""
            cells.append(f'<td class="{css}" title="{escape(str(raw), quote=True)}">{escape(value)}</td>')
        body.append(f'<tr {attributes}>{"".join(cells)}</tr>')
    return f'<div class="table-wrap {"scroll-table" if scroll else ""}"><table id="{name}"><thead><tr>{headings}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def figure(path, label):
    url = f"/figures/{path}"
    return f'<figure class="figure-card"><a href="{url}" target="_blank" rel="noopener"><img src="{url}" alt="{escape(label, quote=True)}" loading="lazy"></a><figcaption>{escape(label)}<a href="{url}" target="_blank" rel="noopener">원본 열기 ↗</a></figcaption></figure>'


def coefficients_table(parameters):
    features = ["crosslinker_M", "frequency_Hz", "log10(frequency_Hz)", "crosslinker_M^2", "crosslinker_M * log10(frequency_Hz)", "log10(frequency_Hz)^2"]
    rows = []
    for row in parameters:
        coefficients = dict(zip(json.loads(row["feature_names"]), json.loads(row["coefficients"])))
        rows.append({**row, **coefficients})
    columns = [("split_method", "분리 방식"), ("model", "모델"), ("intercept_S", "절편 (S)")]
    columns.extend(zip(features, ["c", "f", "log₁₀(f)", "c²", "c·log₁₀(f)", "log₁₀(f)²"]))
    columns.extend([("rank", "랭크"), ("feature_count", "특성 수")])
    return table("coefficients-table", columns, rows)


def condition_error_rows(residuals, label, column):
    unique = {}
    for row in residuals:
        key = (row["split_method"], row["model"], row["dataset"], float(row[column]))
        unique.setdefault(key, row)
    order = {"random": 0, "concentration": 1, "train": 0, "test": 1}
    return [unique[key] for key in sorted(unique, key=lambda k: (order[k[0]], k[1], order[k[2]], k[3]))]


def raw_observations(snapshot):
    base = {row["sample_id"]: dict(row) for row in snapshot["predictions.csv"]
            if row["split_method"] == "random" and row["model"] == "A"}
    for row in snapshot["split_membership.csv"]:
        base[row["sample_id"]]["random_dataset" if row["split_method"] == "random" else "holdout_dataset"] = display_value("dataset", row["dataset"])
    return sorted(base.values(), key=lambda row: int(row["sample_id"]))


def render_dashboard(snapshot):
    metrics = snapshot["model_metrics.csv"]
    comparison = snapshot["split_comparison.csv"]
    parameters = snapshot["model_parameters.csv"]
    observations = raw_observations(snapshot)
    residuals = snapshot["residuals.csv"]
    split_rows = [next(row for row in metrics if row["split_method"] == method) for method in SPLITS]
    count_cards = "".join(
        f'<div class="summary-card"><span>{SPLITS[row["split_method"]]}</span><strong>{row["train_count"]} <small>학습</small> / {row["test_count"]} <small>테스트</small></strong><div class="split-bar"><i style="width:{float(row["train_ratio"])*100:.2f}%"></i></div><span class="card-detail">{display_value("train_ratio", row["train_ratio"])} / {display_value("test_ratio", row["test_ratio"])}</span></div>'
        for row in split_rows
    )
    compare_columns = [("model", "모델"), ("mae_S_random", "무작위 MAE (S)"), ("rmse_S_random", "무작위 RMSE (S)"), ("r2_random", "무작위 R²"),
                       ("mae_S_concentration", "농도별 MAE (S)"), ("rmse_S_concentration", "농도별 RMSE (S)"), ("r2_concentration", "농도별 R²")]
    gap_columns = [("model", "모델"), ("delta_mae_S", "Δ MAE (S)"), ("delta_rmse_S", "Δ RMSE (S)"), ("delta_r2", "Δ R²")]
    metric_columns = [("split_method", "분리 방식"), ("model", "모델"), ("dataset", "데이터"), ("concentration_condition", "조건"), ("n_samples", "표본 수"),
                      ("mae_S", "MAE (S)"), ("rmse_S", "RMSE (S)"), ("r2", "R²"), ("mae_gap_S", "MAE 차이 (S)"), ("rmse_gap_S", "RMSE 차이 (S)"), ("r2_gap", "R² 차이")]
    model_comparison_columns = [("split_method", "분리 방식"), ("concentration_condition", "조건"), ("from_model", "이전 모델"), ("to_model", "이후 모델"),
                                ("effect", "변경 특성"), ("n_samples", "표본 수"), ("delta_mae_S", "Δ MAE (S)"), ("delta_rmse_S", "Δ RMSE (S)"), ("delta_r2", "Δ R²")]
    prediction_columns = [("split_method", "분리 방식"), ("model", "모델"), ("dataset", "데이터"), ("concentration_condition", "조건"), ("sample_id", "관측 ID"),
                          ("crosslinker_M", "농도 (M)"), ("frequency_Hz", "주파수 (Hz)"), ("actual_conductance_S", "실측 (S)"), ("predicted_conductance_S", "예측 (S)"),
                          ("residual_S", "잔차 (S)"), ("absolute_error_S", "절대 오차 (S)"), ("squared_error_S2", "제곱 오차 (S²)")]
    raw_columns = [("sample_id", "관측 ID"), ("crosslinker_M", "가교제 농도 (M)"), ("frequency_Hz", "주파수 (Hz)"), ("actual_conductance_S", "컨덕턴스 (S)"),
                   ("random_dataset", "무작위 분리 배정"), ("holdout_dataset", "농도별 분리 배정")]
    split_columns = [("split_method", "분리 방식"), ("train_count", "학습 개수"), ("train_ratio", "학습 비율"), ("test_count", "테스트 개수"),
                     ("test_ratio", "테스트 비율"), ("random_state", "난수 시드"), ("held_out_concentrations_M", "제외 농도 (M)"),
                     ("train_concentration_min_M", "최소 학습 농도 (M)"), ("train_concentration_max_M", "최대 학습 농도 (M)")]
    summaries = []
    for label, column, title, unit in (("concentration", "crosslinker_M", "농도별 오차", "M"), ("frequency", "frequency_Hz", "주파수별 오차", "Hz")):
        rows = condition_error_rows(residuals, label, column)
        columns = [("split_method", "분리 방식"), ("model", "모델"), ("dataset", "데이터"), (column, f"조건 ({unit})"),
                   (f"{label}_n_samples", "표본 수"), (f"{label}_mean_residual_S", "평균 잔차 (S)"), (f"{label}_mae_S", "MAE (S)"), (f"{label}_rmse_S", "RMSE (S)")]
        summaries.append(f'<h3>{title} <span class="count">{len(rows)}개 조건</span></h3>{table(label + "-errors", columns, rows, scroll=True)}')
    galleries = "".join(f'<h3>{SPLITS[method]}</h3><div class="figure-grid">' + "".join(figure(f"{method}/{name}", label) for name, label in FIGURES.items()) + "</div>" for method in SPLITS)
    downloads = "".join(f'<a class="download" href="/download/{name}">{escape(label)} <span>CSV ↓</span></a>' for name, label in CSV_FILES.items())
    stale = "" if snapshot["source_matches"] else '<p class="alert">현재 데이터 CSV와 평가 당시 CSV의 해시가 다릅니다. 이 페이지는 저장된 기존 평가 결과를 표시합니다.</p>'
    source = snapshot["execution"]

    return f'''<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Hydrogel.AI | 회귀 분석 대시보드</title><link rel="stylesheet" href="/assets/dashboard.css"><script src="/assets/dashboard.js" defer></script></head>
<body><div class="workspace"><aside class="sidebar"><a class="brand" href="#predict"><span class="brand-mark">H</span><span>Hydrogel.AI<small>회귀 분석</small></span></a><nav aria-label="대시보드 섹션"><a class="nav-primary" href="#predict">컨덕턴스 예측</a><a href="#overview">모델 성능 비교</a><a href="#metrics">전체 평가 지표</a><a href="#coefficients">회귀식 및 계수</a><a href="#charts">시각화</a><a href="#observations">예측값 및 잔차</a><a href="#errors">조건별 오차</a><a href="#data">원본 데이터</a><a href="#downloads">결과 파일</a></nav><div class="sidebar-source">학습된 회귀 모델<br><span>NumPy · Matplotlib</span></div></aside>
<main><header class="page-header"><div><h1>학습된 모델로 컨덕턴스 예측</h1><p>알지네이트 하이드로겔 · 가교제 농도와 교류 주파수에 따른 회귀 예측</p></div><span class="source-state"><span class="dot"></span>모델 A–D 학습 완료</span></header>{stale}
<section id="predict" class="prediction-section"><div class="section-heading"><div><h2>예측 조건 입력</h2><p>두 분리 방식에서 실제 학습된 회귀 모델 4개를 사용합니다.</p></div><button id="train-button" class="button secondary" type="button">현재 CSV로 다시 학습</button></div>
<div class="model-strip">{''.join(f'<article class="model-card"><span class="model-letter">{name}</span><div><strong>Model {name}</strong><span>{description}</span></div></article>' for name, description in [('A','다중 선형 회귀'),('B','로그 주파수'),('C','상호작용항'),('D','2차 다항 회귀')])}</div>
<div class="training-status"><span class="dot"></span><span>마지막 학습: {escape(snapshot['trained_at'])} · 무작위 55개 / 농도별 46개 학습</span><span id="training-message" aria-live="polite"></span></div>
<form id="prediction-form" class="prediction-form"><label>가교제 농도 (M)<input name="concentration" type="number" min="0" step="any" required placeholder="가교제 농도"></label><label>교류 주파수 (Hz)<input name="frequency" type="number" min="0" step="any" required placeholder="교류 주파수"></label><button class="button primary" type="submit">예측 실행</button></form>
<p id="prediction-message" aria-live="polite">농도와 주파수를 입력해 모델별 예측값을 확인하세요.</p>
<div id="prediction-results" hidden><h3>모델별 예측 컨덕턴스</h3><div class="chart-legend"><span><i class="swatch random"></i>무작위 분리 학습</span><span><i class="swatch concentration"></i>농도별 분리 학습</span></div><div id="prediction-bars" class="bar-chart" role="img" aria-label="모델별 컨덕턴스 예측값 비교"></div>
<div class="table-wrap"><table id="prediction-output"><thead><tr><th>모델</th><th>무작위 분리 예측 (S)</th><th>농도별 분리 예측 (S)</th></tr></thead><tbody>{''.join(f'<tr><td>{name}</td><td class="number">—</td><td class="number">—</td></tr>' for name in ('A','B','C','D'))}</tbody></table></div>
<h3>입력 농도에서의 주파수 응답</h3><p>회귀 곡선 위 점은 입력한 주파수에서의 예측값입니다.</p><div class="chart-legend model-legend"><span><i style="background:#176fa5"></i>A</span><span><i style="background:#00977d"></i>B</span><span><i style="background:#ba7425"></i>C</span><span><i style="background:#8054ad"></i>D</span></div><div class="response-grid"><div class="response-card"><h4>무작위 분리</h4><canvas id="curve-random" aria-label="무작위 분리 모델 주파수 응답 그래프" role="img"></canvas></div><div class="response-card"><h4>농도별 분리</h4><canvas id="curve-concentration" aria-label="농도별 분리 모델 주파수 응답 그래프" role="img"></canvas></div></div></div></section>
<div class="details-intro"><div><h2>학습 및 평가 상세 정보</h2><p>필요한 항목을 펼쳐 원본 데이터와 학습 결과를 확인할 수 있습니다.</p></div><button id="toggle-details" class="button secondary" type="button">모두 펼치기</button></div>
<details id="overview" class="detail-panel"><summary><span>전체 성능 비교</span><small>분리 방식 및 테스트 지표</small></summary><div class="detail-body"><div class="section-heading"><div><h3>분리 방식별 성능</h3><p>두 분리 방식에서 동일한 모델 A–D의 테스트 성능을 비교합니다.</p></div><a class="button secondary" href="/download/split_comparison.csv">비교 CSV 내려받기</a></div>
<div class="summary-grid"><div class="summary-card"><span>원본 관측값</span><strong>{len(observations)} <small>개</small></strong><span class="card-detail">1 · 2 · 5 M / 0.05–20 Hz</span></div>{count_cards}<div class="summary-card"><span>전체 예측 및 잔차</span><strong>{len(residuals)} <small>건</small></strong><span class="card-detail">4개 모델 × 2개 분리 방식</span></div></div>
{table("split-details", split_columns, split_rows)}
<h3>테스트 MAE · RMSE · R²</h3>{table("test-comparison", compare_columns, comparison)}
{figure("split_comparison.png", "두 분리 방식의 테스트 성능 비교")}
<h3>분리 방식에 따른 성능 변화</h3><p>Δ는 농도별 분리 지표에서 무작위 분리 지표를 뺀 값입니다.</p>{table("split-delta", gap_columns, comparison)}</div></details>
<details id="metrics" class="detail-panel"><summary><span>전체 평가 지표</span><small>MAE · RMSE · R²</small></summary><div class="detail-body"><div class="section-heading"><p>학습·테스트 및 2 M 보간의 지표와 일반화 오차 차이입니다.</p><a class="button secondary" href="/download/model_metrics.csv">평가 CSV</a></div>{table("all-metrics", metric_columns, metrics)}
<h3>모델 구조 변경 효과</h3><p>Δ는 변경 후 모델의 지표에서 변경 전 모델의 지표를 뺀 값입니다.</p>{table("model-change", model_comparison_columns, snapshot["model_comparison.csv"])}</div></details>
<details id="coefficients" class="detail-panel"><summary><span>회귀식 및 학습 계수</span><small>모델 8개</small></summary><div class="detail-body"><div class="section-heading"><p>c = 농도(M), f = 주파수(Hz), L = log₁₀(f), G = 컨덕턴스(S)</p><a class="button secondary" href="/download/model_parameters.csv">회귀계수 CSV</a></div>
{table("formulas", [("model", "모델"), ("description", "회귀 유형"), ("formula", "회귀식")], [{"model":"A","description":"다중 선형 회귀","formula":"G = β₀ + β₁c + β₂f"},{"model":"B","description":"로그 주파수 회귀","formula":"G = β₀ + β₁c + β₂L"},{"model":"C","description":"상호작용 회귀","formula":"G = β₀ + β₁c + β₂L + β₃cL"},{"model":"D","description":"2차 다항 회귀","formula":"G = β₀ + β₁c + β₂L + β₃c² + β₄cL + β₅L²"}])}
{coefficients_table(parameters)}<p class="note">농도별 분리의 D는 5개 입력 특성 중 독립적인 특성이 4개입니다. 표시한 계수는 최소 노름 최소제곱 해입니다.</p></div></details>
<details id="charts" class="detail-panel"><summary><span>학습·평가 시각화</span><small>회귀 곡면 및 잔차 그래프 17개</small></summary><div class="detail-body"><p>그래프를 클릭하면 원본 해상도로 열립니다.</p>{galleries}</div></details>
<details id="observations" class="detail-panel"><summary><span>관측별 예측값 및 잔차</span><small>{len(residuals)}개 관측별 예측</small></summary><div class="detail-body"><div class="section-heading"><p>학습·테스트 관측값과 모델별 예측·실측 차이를 모두 확인할 수 있습니다.</p><a class="button secondary" href="/download/residuals.csv">잔차 CSV</a></div><div class="filters"><label>분리 방식<select id="filter-split"><option value="">전체</option><option value="random">무작위</option><option value="concentration">농도별</option></select></label><label>모델<select id="filter-model"><option value="">전체</option><option>A</option><option>B</option><option>C</option><option>D</option></select></label><label>데이터<select id="filter-dataset"><option value="">전체</option><option value="train">학습</option><option value="test">테스트</option></select></label><label>검색<input id="filter-search" type="search" placeholder="관측값, 농도, 주파수"></label><button id="reset-filters" class="button secondary" type="button">초기화</button><span id="row-count" aria-live="polite">{len(residuals)} / {len(residuals)}개 표시</span></div>{table("observation-table", prediction_columns, residuals, scroll=True, filterable=True)}</div></details>
<details id="errors" class="detail-panel"><summary><span>농도·주파수 조건별 오차</span><small>조건별 평균 잔차 및 MAE·RMSE</small></summary><div class="detail-body"><p>동일한 모델 및 분리 방식에서 각 조건에 속하는 관측값의 오차를 집계했습니다.</p>{''.join(summaries)}</div></details>
<details id="data" class="detail-panel"><summary><span>학습·테스트 원본 데이터</span><small>{len(observations)}개 실제 관측값</small></summary><div class="detail-body"><div class="section-heading"><p>{len(observations)}개 실제 측정값의 두 분리 방식별 학습·테스트 배정입니다.</p><a class="button secondary" href="/download/split_membership.csv">분할 CSV</a></div>{table("raw-observations", raw_columns, observations, scroll=True)}</div></details>
<details id="downloads" class="detail-panel"><summary><span>결과 파일 다운로드</span><small>CSV 원본 7개</small></summary><div class="detail-body"><p>표의 숫자는 읽기 쉽게 유효숫자 9자리로 표시하며, CSV와 셀에 마우스를 올렸을 때의 값에는 저장된 정밀도가 유지됩니다.</p><div class="download-grid">{downloads}</div><p class="note">계산 환경: NumPy {escape(source["numpy_version"])} · Matplotlib {escape(source["matplotlib_version"])} · 무작위 시드 {source["random_state"]}</p></div></details>
<footer>Hydrogel.AI · 실제 데이터의 최소제곱 회귀 수치 검증 결과</footer></main></div></body></html>'''


def predicted_values(snapshot, concentration, frequency):
    """Apply the stored coefficients and original feature definitions."""
    log_frequency = math.log10(frequency)
    values = {"crosslinker_M": concentration, "frequency_Hz": frequency, "log10(frequency_Hz)": log_frequency,
              "crosslinker_M^2": concentration**2, "crosslinker_M * log10(frequency_Hz)": concentration * log_frequency,
              "log10(frequency_Hz)^2": log_frequency**2}
    rows = []
    for row in snapshot["model_parameters.csv"]:
        terms = json.loads(row["feature_names"])
        weights = json.loads(row["coefficients"])
        predicted = float(row["intercept_S"]) + math.fsum(weight * values[term] for weight, term in zip(weights, terms, strict=True))
        if not math.isfinite(predicted):
            raise ValueError("입력값에서 유한한 예측값을 계산할 수 없습니다.")
        rows.append({"split_method": row["split_method"], "model": row["model"], "predicted_conductance_S": predicted})
    return rows


def predict(snapshot, concentration, frequency):
    if not math.isfinite(concentration) or concentration < 0:
        raise ValueError("가교제 농도는 0 이상의 유한한 숫자여야 합니다.")
    if not math.isfinite(frequency) or frequency <= 0:
        raise ValueError("주파수는 0보다 큰 유한한 숫자여야 합니다.")
    rows = predicted_values(snapshot, concentration, frequency)
    training = [row for row in snapshot["predictions.csv"] if row["dataset"] == "train" and row["model"] == "A"]
    conditions = {}
    for method in SPLITS:
        group = [row for row in training if row["split_method"] == method]
        c = {float(row["crosslinker_M"]) for row in group}
        f = [float(row["frequency_Hz"]) for row in group]
        if not min(c) <= concentration <= max(c) or not min(f) <= frequency <= max(f):
            condition = "학습 범위 외삽"
        elif concentration in c:
            condition = "학습 농도 범위"
        else:
            condition = "농도 보간"
        conditions[method] = condition
    # 실제 측정 주파수 구간과 사용자 입력점을 포함한 모델 예측 곡선을 계산한다.
    observed_frequencies = [float(row["frequency_Hz"]) for row in training]
    minimum, maximum = min(min(observed_frequencies), frequency), max(max(observed_frequencies), frequency)
    log_min, log_max = math.log10(minimum), math.log10(maximum)
    frequencies = sorted({minimum, maximum, frequency, *(10 ** (log_min + (log_max - log_min) * i / 80) for i in range(1, 80))})
    curves = {(row["split_method"], row["model"]): [] for row in rows}
    for f in frequencies:
        for row in predicted_values(snapshot, concentration, f):
            curves[row["split_method"], row["model"]].append(row["predicted_conductance_S"])
    return {"predictions": rows, "conditions": conditions, "frequency_Hz": frequencies,
            "curves": [{"split_method": method, "model": model, "predictions_S": values} for (method, model), values in curves.items()]}


class DashboardHandler(BaseHTTPRequestHandler):
    def send_content(self, body, content_type, status=200, download=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, value, status=200):
        self.send_content(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"), "application/json; charset=utf-8", status)

    def do_GET(self):
        path = unquote(urlsplit(self.path).path)
        try:
            if path == "/":
                self.send_content(render_dashboard(load_snapshot()).encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/health":
                data = load_snapshot()
                self.send_json({"status": "ok", "source_matches": data["source_matches"], "predictions": len(data["predictions.csv"])})
            elif path == "/api/train/status":
                self.send_json(training_status())
            elif path in ("/assets/dashboard.css", "/assets/dashboard.js"):
                name = path.rsplit("/", 1)[1]
                media = "text/css; charset=utf-8" if name.endswith(".css") else "text/javascript; charset=utf-8"
                self.send_content((ASSETS / name).read_bytes(), media)
            elif path.startswith("/download/") and path.removeprefix("/download/") in CSV_FILES:
                name = path.removeprefix("/download/")
                self.send_content((active_results_dir() / name).read_bytes(), "text/csv; charset=utf-8", download=name)
            elif path.startswith("/figures/"):
                name = path.removeprefix("/figures/")
                valid = {"split_comparison.png"} | {f"{method}/{filename}" for method in SPLITS for filename in FIGURES}
                if name not in valid:
                    self.send_error(404)
                    return
                self.send_content((active_results_dir() / "figures" / name).read_bytes(), "image/png")
            else:
                self.send_error(404)
        except (OSError, ValueError, KeyError) as error:
            self.send_content(f"결과 데이터를 열 수 없습니다: {error}".encode("utf-8"), "text/plain; charset=utf-8", 503)

    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in ("/api/predict", "/api/train"):
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                raise ValueError("잘못된 예측 요청입니다.")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("JSON 객체로 입력값을 전달하세요.")
            if path == "/api/train":
                if payload.get("start") is not True:
                    raise ValueError("학습 시작 요청을 확인하세요.")
                self.send_json(start_training(), 202)
            else:
                self.send_json(predict(load_snapshot(), float(payload["concentration"]), float(payload["frequency"])))
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            self.send_json({"error": str(error)}, 400)
        except OSError as error:
            self.send_json({"error": f"저장된 모델 계수를 읽을 수 없습니다: {error}"}, 503)


def main():
    parser = argparse.ArgumentParser(description="Hydrogel.AI 로컬 평가 대시보드")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    load_snapshot()
    with ThreadingHTTPServer(("127.0.0.1", args.port), DashboardHandler) as server:
        print(f"Hydrogel.AI dashboard: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
