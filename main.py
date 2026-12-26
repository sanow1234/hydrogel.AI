import argparse
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "hydrogel_data.csv"
MODEL_DIR = PROJECT_DIR / "saved_models"
RESULTS_DIR = PROJECT_DIR / "results"


def main() -> int:
    parser = argparse.ArgumentParser(description="알지네이트 하이드로겔 회귀 모델 학습, 평가, 시각화 및 예측")
    parser.add_argument("--split", choices=["random", "concentration", "both"], default="random",
                        help="학습·테스트 분리 방식 (both: 두 방식 모두 평가, 기본값: random)")
    parser.add_argument("--test-size", type=float, default=0.2,
                        help="무작위 분리 시 테스트 실험 조건의 비율 (기본값: 0.2)")
    parser.add_argument("--test-concentrations", type=float, nargs="+",
                        help="테스트에 사용할 가교제 농도(M), 기본 연구 조건: 2 M")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR,
                        help="모델 저장 또는 불러오기 폴더")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                        help="이번 실행의 평가 결과 CSV 저장 폴더")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--predict-model", choices=["A", "B", "C", "D"],
                         help="입력값에 대해 예측할 저장된 모델")
    actions.add_argument("--visualize-only", action="store_true",
                         help="기존 평가 CSV와 저장된 모델로 그래프만 생성")
    parser.add_argument("--concentration", type=float, help="예측용 가교제 농도(M)")
    parser.add_argument("--frequency", type=float, help="예측용 주파수(Hz)")
    args = parser.parse_args()

    try:
        if args.visualize_only:
            # 원본 CSV 없이 기존 평가 결과와 학습된 모델로 시각화할 수 있다.
            required = ("predictions.csv", "model_metrics.csv", "residuals.csv")
            missing = [str(args.results_dir / name) for name in required if not (args.results_dir / name).is_file()]
            if missing:
                print("평가 결과 파일이 아직 제공되지 않았습니다. 학습 및 평가를 먼저 실행하세요.")
                for path in missing:
                    print(path)
                return 1
            from visualization import generate_visualizations

            generate_visualizations(args.results_dir, args.model_dir)
            print("\n시각화를 완료했습니다.")
            return 0

        if args.predict_model:
            if args.concentration is None or args.frequency is None:
                parser.error("예측할 때 --concentration과 --frequency를 모두 지정해야 합니다.")

            import pandas as pd
            from train import predict_from_saved

            # 이미 저장된 모델을 불러오는 예측에는 학습용 CSV가 필요하지 않다.
            X = pd.DataFrame({
                "crosslinker_M": [args.concentration],
                "frequency_Hz": [args.frequency],
            })
            prediction = predict_from_saved(args.predict_model, X, args.model_dir)
            print(f"모델 {args.predict_model} 예측 컨덕턴스: {prediction[0]:.10g} S")
            return 0

        if args.concentration is not None or args.frequency is not None:
            parser.error("예측용 입력값을 지정할 때 --predict-model을 함께 사용해야 합니다.")
        if args.split == "random" and args.test_concentrations is not None:
            parser.error("--test-concentrations는 concentration 분리에서 사용합니다.")
        if not DATA_PATH.is_file():
            print(f"데이터 파일이 아직 제공되지 않았습니다: {DATA_PATH}")
            return 1

        from preprocessing import RANDOM_STATE, load_data, split_data
        from train import train_models, save_models
        from evaluate import evaluate_split, save_evaluation_results

        data = load_data(DATA_PATH)
        methods = ["random", "concentration"] if args.split == "both" else [args.split]

        # 두 분리 방식을 모두 실행할 때도 같은 원본 데이터에서 먼저 분할 조건을 검증한다.
        splits = {
            method: split_data(
                data, test_size=args.test_size, random_state=RANDOM_STATE,
                method=method,
                test_concentrations=args.test_concentrations if method == "concentration" else None,
            )
            for method in methods
        }

        evaluations = []
        for method, (X_train, X_test, y_train, y_test) in splits.items():
            print(f"\n[{method}] 모델 학습")
            models = train_models(X_train, y_train)
            evaluations.append(evaluate_split(
                models, X_train, X_test, y_train, y_test,
                split_method=method, test_size=args.test_size, random_state=RANDOM_STATE,
            ))
            # 두 방식의 학습 모델은 서로 다른 폴더에 저장하여 덮어쓰기를 방지한다.
            model_dir = args.model_dir / method if args.split == "both" else args.model_dir
            save_models(models, model_dir)

        save_evaluation_results(evaluations, args.results_dir)
        print("\n모델 학습, 평가 및 저장을 완료했습니다.")

        from visualization import generate_visualizations

        generate_visualizations(args.results_dir, args.model_dir)
        print("시각화를 완료했습니다.")
        return 0

    except ImportError as error:
        print(f"필요한 라이브러리를 불러올 수 없습니다: {error}")
        print("설치 명령: python -m pip install -r requirements.txt")
        return 1
    except (ValueError, OSError) as error:
        print(f"오류: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
