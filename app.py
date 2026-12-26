from hashlib import sha256
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import pandas as pd
import streamlit as st

from evaluate import compare_split_performance, evaluate_split, save_evaluation_results
from preprocessing import (
    FEATURE_COLUMNS, REQUIRED_COLUMNS, RANDOM_STATE, RANDOM_TEST_SIZE,
    TRAIN_CONCENTRATIONS, TEST_CONCENTRATIONS, load_data, split_data, validate_prediction_features,
)
from train import save_models, train_models
from visualization import (
    MODEL_NAMES, PREDICTED, generate_visualizations, interactive_frequency,
    interactive_metrics, interactive_regression, interactive_residual_distribution,
    interactive_residuals, interactive_split_comparison, interactive_surfaces,
)


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "hydrogel_data.csv"
SPLIT_LABELS = {"random": "무작위 분리", "concentration": "농도별 분리", "both": "두 방식 비교"}


def load_uploaded_data(content: bytes):
    """업로드한 CSV를 기존 전처리 함수로 읽고 세션 내에서만 유지한다."""
    token = sha256(content).hexdigest()
    record = st.session_state.get("hydrogel_data")
    if record is not None and record["token"] == token:
        return record

    # 파일이 달라지면 이전 데이터에 대한 학습 모델과 예측 결과를 제거한다.
    st.session_state.pop("hydrogel_run", None)
    st.session_state.pop("hydrogel_data", None)
    messages = []
    try:
        data = load_data(BytesIO(content), report=messages.append)
        record = {"token": token, "data": data, "messages": messages, "error": None}
    except (ValueError, OSError) as error:
        record = {"token": token, "messages": messages, "error": str(error)}
    st.session_state.hydrogel_data = record
    return record


def show_data_summary(data: pd.DataFrame, messages: list[str], expanded: bool) -> None:
    columns = st.columns(3)
    columns[0].metric("유효 관측값", f"{len(data):,}개")
    columns[1].metric("가교제 농도 수준", f"{data['crosslinker_M'].nunique():,}개")
    columns[2].metric("주파수 수준", f"{data['frequency_Hz'].nunique():,}개")
    with st.expander("전처리 내역 및 데이터 미리보기", expanded=expanded):
        st.text("\n".join(messages))
        st.dataframe(data, hide_index=True, use_container_width=True)


def train_and_evaluate(data, configuration, method):
    """기존 분할·학습·평가 함수를 순서대로 실행한다."""
    X_train, X_test, y_train, y_test = split_data(
        data, test_size=RANDOM_TEST_SIZE, random_state=RANDOM_STATE, method=method,
    )
    models = train_models(X_train, y_train)
    evaluation = evaluate_split(
        models, X_train, X_test, y_train, y_test,
        split_method=method, test_size=RANDOM_TEST_SIZE, random_state=RANDOM_STATE,
    )
    return {
        "configuration": configuration,
        "run_id": uuid4().hex[:12],
        "method": method,
        "models": models,
        "evaluation": evaluation,
        "X_train": X_train,
        "train_count": len(X_train),
        "test_count": len(X_test),
        "figures": {},
        "prediction": None,
    }


def show_prediction(run: dict) -> None:
    st.subheader("컨덕턴스 예측")
    with st.form(key=f"predict_{run['run_id']}"):
        left, right = st.columns(2)
        concentration = left.number_input("가교제 농도 (M)", min_value=0.0, value=None, format="%.8g")
        frequency = right.number_input("교류 주파수 (Hz)", min_value=0.0, value=None, format="%.8g")
        submit = st.form_submit_button("4개 모델로 예측", type="primary")

    if submit:
        run["prediction"] = None
        if concentration is None or frequency is None:
            st.error("농도와 주파수를 모두 입력하세요.")
        else:
            try:
                X = validate_prediction_features(pd.DataFrame({
                    FEATURE_COLUMNS[0]: [concentration], FEATURE_COLUMNS[1]: [frequency],
                }))
                # 모델에 원래 입력 단위를 전달하면 기존 Pipeline이 필요한 변환을 처리한다.
                values = {name: float(run["models"][name].predict(X)[0]) for name in MODEL_NAMES}
                run["prediction"] = {"concentration": concentration, "frequency": frequency, "values": values}
            except ValueError as error:
                st.error(str(error))

    result = run["prediction"]
    if result is not None:
        st.caption(f"입력 조건 · {result['concentration']:.8g} M / {result['frequency']:.8g} Hz")
        train = run["X_train"]
        c_min, c_max = train["crosslinker_M"].min(), train["crosslinker_M"].max()
        f_min, f_max = train["frequency_Hz"].min(), train["frequency_Hz"].max()
        if not c_min <= result["concentration"] <= c_max or not f_min <= result["frequency"] <= f_max:
            st.info("예측 조건은 학습 농도 또는 주파수 범위를 벗어나는 외삽 조건입니다.")
        for column, name in zip(st.columns(4), MODEL_NAMES):
            column.metric(f"Model {name}", f"{result['values'][name]:.6g} S")


def show_evaluation(run: dict) -> None:
    st.subheader("모델 성능 평가")
    columns = st.columns(3)
    total = run["train_count"] + run["test_count"]
    columns[0].metric("학습 관측값", f"{run['train_count']:,}개 ({run['train_count'] / total:.1%})")
    columns[1].metric("테스트 관측값", f"{run['test_count']:,}개 ({run['test_count'] / total:.1%})")
    columns[2].metric("평가 모델", "4개")

    metrics = run["evaluation"]["model_metrics.csv"]
    fields = ["model", "dataset", "concentration_condition", "n_samples", "mae_S", "rmse_S", "r2",
              "mae_gap_S", "rmse_gap_S", "r2_gap"]
    st.dataframe(
        metrics[fields], hide_index=True, use_container_width=True,
        column_config={
            "model": "모델", "dataset": "학습/테스트", "concentration_condition": "농도 조건",
            "n_samples": "표본 수", "mae_S": st.column_config.NumberColumn("MAE (S)", format="%.6g"),
            "rmse_S": st.column_config.NumberColumn("RMSE (S)", format="%.6g"),
            "r2": st.column_config.NumberColumn("R²", format="%.6g"),
            "mae_gap_S": st.column_config.NumberColumn("MAE 차이 (S)", format="%.6g"),
            "rmse_gap_S": st.column_config.NumberColumn("RMSE 차이 (S)", format="%.6g"),
            "r2_gap": st.column_config.NumberColumn("R² 차이", format="%.6g"),
        },
    )
    st.caption("차이는 테스트 지표에서 학습 지표를 뺀 값입니다. R²가 정의되지 않는 경우 빈 값으로 표시됩니다.")
    with st.expander("모델 구조 변경 효과 (A → B → C → D)"):
        comparison = run["evaluation"]["model_comparison.csv"]
        st.dataframe(comparison[["concentration_condition", "from_model", "to_model", "effect",
                                 "delta_mae_S", "delta_rmse_S", "delta_r2"]],
                     hide_index=True, use_container_width=True)


def show_figure(run: dict, key: str, factory) -> None:
    """동일한 세션의 학습 모델에서 생성한 그래프 객체를 재사용한다."""
    if key not in run["figures"]:
        with st.spinner("그래프를 계산하고 있습니다."):
            run["figures"][key] = factory()
    st.plotly_chart(run["figures"][key], use_container_width=True, theme=None, key=f"{run['run_id']}_{key}")


def show_visualizations(run: dict) -> None:
    st.subheader("시각화")
    evaluation = run["evaluation"]
    predictions = evaluation["predictions.csv"]
    residuals = evaluation["residuals.csv"]
    models = run["models"]
    view = st.radio("그래프 선택", ["평가 지표", "회귀 그래프", "3차원 회귀 곡면", "잔차"], horizontal=True)
    if view == "평가 지표":
        show_figure(run, "metrics", lambda: interactive_metrics(evaluation["model_metrics.csv"]))
    elif view == "회귀 그래프":
        show_figure(run, "regression", lambda: interactive_regression(predictions))
        show_figure(run, "frequency", lambda: interactive_frequency(models, predictions))
    elif view == "3차원 회귀 곡면":
        st.caption("곡면은 실제 관측 범위에서 계산한 예측값이고 점은 실제 측정값입니다. 주파수 축은 log10으로 표시합니다.")
        show_figure(run, "surfaces", lambda: interactive_surfaces(models, predictions))
    else:
        show_figure(run, "residual_distribution", lambda: interactive_residual_distribution(residuals))
        labels = {PREDICTED: "예측 컨덕턴스", "crosslinker_M": "가교제 농도", "frequency_Hz": "주파수"}
        variable = st.selectbox("잔차 그래프의 x축", list(labels), format_func=labels.get)
        show_figure(run, f"residual_{variable}", lambda: interactive_residuals(residuals, variable))


def show_exports(run: dict) -> None:
    """기존 저장 기능을 활용하여 결과를 다운로드하거나 별도 실행 폴더에 저장한다."""
    with st.expander("결과 다운로드 및 저장"):
        for column, (filename, table) in zip(st.columns(4), run["evaluation"].items()):
            column.download_button(filename, table.to_csv(index=False).encode("utf-8-sig"),
                                   file_name=filename, mime="text/csv", key=f"{run['run_id']}_{filename}")

        # UI에서 학습한 결과를 CLI 결과와 섞지 않도록 실행별 저장 폴더를 사용한다.
        if st.button("모델, CSV 및 Matplotlib PNG 저장", key=f"save_{run['run_id']}"):
            model_dir = PROJECT_DIR / "saved_models" / "streamlit" / run["run_id"]
            result_dir = PROJECT_DIR / "results" / "streamlit" / run["run_id"]
            try:
                with st.spinner("모델과 그래프를 저장하고 있습니다."):
                    save_models(run["models"], model_dir)
                    save_evaluation_results([run["evaluation"]], result_dir)
                    generate_visualizations(result_dir, model_dir)
                run["saved_to"] = (model_dir, result_dir)
            except (OSError, ValueError) as error:
                st.error(f"저장 중 오류가 발생했습니다: {error}")
        if "saved_to" in run:
            model_dir, result_dir = run["saved_to"]
            st.success(f"저장 완료 · {model_dir.relative_to(PROJECT_DIR)} · {result_dir.relative_to(PROJECT_DIR)}")


def show_split_comparison(bundle: dict) -> None:
    """두 분리 방식의 모델별 지표와 실제 분리 비율을 비교한다."""
    runs = bundle["runs"]
    st.subheader("무작위 분리와 농도별 분리 비교")
    counts = []
    for method, run in runs.items():
        train_count, test_count = run["train_count"], run["test_count"]
        total = train_count + test_count
        counts.append({"분리 방식": SPLIT_LABELS[method], "학습 데이터": train_count,
                       "학습 비율": f"{train_count / total:.2%}", "테스트 데이터": test_count,
                       "테스트 비율": f"{test_count / total:.2%}"})
    st.dataframe(pd.DataFrame(counts), hide_index=True, use_container_width=True)
    metrics = pd.concat([run["evaluation"]["model_metrics.csv"] for run in runs.values()], ignore_index=True)
    comparison = compare_split_performance(metrics)
    st.dataframe(comparison, hide_index=True, use_container_width=True)
    st.caption("변화량(delta)은 농도별 분리 지표에서 무작위 분리 지표를 뺀 값입니다.")
    if "comparison_figure" not in bundle:
        bundle["comparison_figure"] = interactive_split_comparison(metrics)
    st.plotly_chart(bundle["comparison_figure"], use_container_width=True, theme=None,
                    key=f"split_comparison_{bundle['run_id']}")
    st.download_button("분리 방식 비교 CSV", comparison.to_csv(index=False).encode("utf-8-sig"),
                       file_name="split_comparison.csv", mime="text/csv", key=f"comparison_download_{bundle['run_id']}")

    if st.button("두 분리 방식의 모델·평가 결과·PNG 저장", key=f"save_both_{bundle['run_id']}"):
        models_dir = PROJECT_DIR / "saved_models" / "streamlit" / bundle["run_id"]
        results_dir = PROJECT_DIR / "results" / "streamlit" / bundle["run_id"]
        try:
            with st.spinner("두 분리 방식의 결과를 저장하고 있습니다."):
                for method, run in runs.items():
                    save_models(run["models"], models_dir / method)
                save_evaluation_results([run["evaluation"] for run in runs.values()], results_dir)
                generate_visualizations(results_dir, models_dir)
            bundle["saved_to"] = results_dir
        except (OSError, ValueError) as error:
            st.error(f"저장 중 오류가 발생했습니다: {error}")
    if "saved_to" in bundle:
        st.success(f"저장 완료 · {bundle['saved_to'].relative_to(PROJECT_DIR)}")


def main() -> None:
    st.set_page_config(page_title="Hydrogel.AI", page_icon="🧪", layout="wide")
    st.title("Hydrogel.AI")
    st.caption("알지네이트 하이드로겔의 가교제 농도 및 교류 주파수에 따른 컨덕턴스 회귀 분석")

    with st.sidebar:
        st.header("데이터 및 학습 설정")
        uploaded = st.file_uploader("학습 데이터 CSV", type=["csv"])

    if uploaded is None and not DATA_PATH.is_file():
        st.session_state.pop("hydrogel_data", None)
        st.session_state.pop("hydrogel_run", None)
        st.info("사이드바에서 실제 측정 데이터 CSV를 업로드하세요. 학습 및 평가는 데이터가 준비된 후 진행됩니다.")
        st.markdown("필수 CSV 열")
        st.code(",".join(REQUIRED_COLUMNS), language="text")
        return

    try:
        content = uploaded.getvalue() if uploaded is not None else DATA_PATH.read_bytes()
        record = load_uploaded_data(content)
    except OSError as error:
        st.error(f"데이터 파일을 읽을 수 없습니다: {error}")
        return
    if record["error"]:
        st.error(record["error"])
        if record["messages"]:
            st.text("\n".join(record["messages"]))
        return
    data = record["data"]

    with st.sidebar:
        if uploaded is None:
            st.caption("사용 중인 데이터 · data/hydrogel_data.csv")
        method = st.radio("학습·테스트 분리 방식", list(SPLIT_LABELS), format_func=SPLIT_LABELS.get)
        valid_selection = True
        if method in ("random", "both"):
            st.caption("무작위 분리 · 학습 80%, 테스트 20%, random_state=42")
        if method in ("concentration", "both"):
            st.caption("농도별 분리 · 학습 1 M, 5 M / 테스트 2 M")
            valid_selection = set(data["crosslinker_M"].unique()) == set(TRAIN_CONCENTRATIONS + TEST_CONCENTRATIONS)
            if not valid_selection:
                st.error("농도별 분리에는 1 M, 2 M, 5 M의 데이터가 모두 필요합니다.")
        train_clicked = st.button("모델 학습 및 평가 실행", type="primary", disabled=not valid_selection,
                                  use_container_width=True)

    configuration = (record["token"], method)
    bundle = st.session_state.get("hydrogel_run")
    if bundle is not None and bundle["configuration"] != configuration:
        st.session_state.pop("hydrogel_run", None)
        bundle = None

    if train_clicked:
        st.session_state.pop("hydrogel_run", None)
        bundle = None
        try:
            with st.spinner("데이터를 분리하고 4개 모델을 학습·평가하고 있습니다."):
                methods = ["random", "concentration"] if method == "both" else [method]
                runs = {selected: train_and_evaluate(data, configuration, selected) for selected in methods}
                bundle = {"configuration": configuration, "run_id": uuid4().hex[:12], "runs": runs}
            st.session_state.hydrogel_run = bundle
        except (ValueError, OSError) as error:
            st.error(f"학습 및 평가 실패: {error}")

    show_data_summary(data, record["messages"], expanded=bundle is None)
    if bundle is None:
        st.info("분리 방식을 선택한 다음 모델 학습 및 평가를 실행하세요.")
        return

    if method == "both":
        show_split_comparison(bundle)
        selected = st.radio("상세 평가 및 예측에 사용할 분리 방식", list(bundle["runs"]),
                            format_func=SPLIT_LABELS.get, horizontal=True)
    else:
        selected = method
    run = bundle["runs"][selected]
    st.caption(f"학습 완료 · {SPLIT_LABELS[selected]}")
    show_evaluation(run)
    show_prediction(run)
    show_visualizations(run)
    show_exports(run)


if __name__ == "__main__":
    main()
