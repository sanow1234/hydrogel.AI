"""Export the trained-model dashboard as a static GitHub Pages site."""

import json
from pathlib import Path

from dashboard import RESULTS, load_snapshot, render_dashboard, SPLITS


ROOT = Path(__file__).resolve().parent


def browser_model_data(snapshot):
    parameters = []
    for row in snapshot["model_parameters.csv"]:
        parameters.append({
            "split_method": row["split_method"],
            "model": row["model"],
            "intercept_S": float(row["intercept_S"]),
            "feature_names": json.loads(row["feature_names"]),
            "coefficients": json.loads(row["coefficients"]),
        })
    training = [row for row in snapshot["predictions.csv"]
                if row["dataset"] == "train" and row["model"] == "A"]
    domains = {}
    for method in SPLITS:
        rows = [row for row in training if row["split_method"] == method]
        concentrations = sorted({float(row["crosslinker_M"]) for row in rows})
        frequencies = [float(row["frequency_Hz"]) for row in rows]
        domains[method] = {"concentrations": concentrations,
                           "min_frequency": min(frequencies), "max_frequency": max(frequencies)}
    return {"parameters": parameters, "domains": domains}


def export():
    # Use the reproducible baseline results committed alongside the site assets.
    snapshot = load_snapshot(RESULTS)
    if not snapshot["source_matches"]:
        raise ValueError("현재 CSV와 기준 모델의 학습 데이터가 일치하지 않습니다.")
    page = render_dashboard(snapshot)
    page = page.replace('href="/assets/dashboard.css"', 'href="dashboard_assets/dashboard.css"')
    page = page.replace('src="/assets/dashboard.js"', 'src="dashboard_assets/dashboard.js"')
    page = page.replace('href="/download/', 'href="results/numpy_validation/')
    page = page.replace('href="/figures/', 'href="results/numpy_validation/figures/')
    page = page.replace('src="/figures/', 'src="results/numpy_validation/figures/')
    page = page.replace('<button id="train-button" class="button secondary" type="button">현재 CSV로 다시 학습</button>',
                        '<a class="button secondary" href="https://github.com/sanow1234/hydrogel.AI#로컬-대시보드">로컬 재학습 방법 ↗</a>')
    page = page.replace('두 분리 방식에서 실제 학습된 회귀 모델 4개를 사용합니다.',
                        '두 분리 방식의 실제 학습 계수로 브라우저에서 예측합니다. 새 학습은 로컬 Python 대시보드에서 실행할 수 있습니다.')
    data = json.dumps(browser_model_data(snapshot), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    marker = '<script src="dashboard_assets/dashboard.js" defer></script>'
    page = page.replace(marker, f'<script id="static-model-data" type="application/json">{data}</script>'
                        '<script src="dashboard_assets/prediction.js" defer></script>' + marker)
    assert 'id="static-model-data"' in page and 'id="train-button"' not in page
    (ROOT / "index.html").write_text(page, encoding="utf-8")
    (ROOT / ".nojekyll").touch()
    print(f"GitHub Pages dashboard exported to {ROOT / 'index.html'}")


if __name__ == "__main__":
    export()
