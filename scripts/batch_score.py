import argparse

from rental_pricing.batch_scoring import BatchScoring


def main():
    parser = argparse.ArgumentParser(
        description="Batch prediction for rental nightly prices."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to input CSV file.",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Path to output predictions CSV.",
    )

    parser.add_argument(
        "--model-uri",
        default=None,
        help="Optional MLflow model URI. Defaults to champion.",
    )

    args = parser.parse_args()

    scorer = BatchScoring()

    scorer.run(
        input_path=args.input,
        output_path=args.output,
        model_uri=args.model_uri,
    )


if __name__ == "__main__":
    main()