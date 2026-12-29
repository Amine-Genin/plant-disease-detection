"""
Main entry point for Plant Disease Detection CLI.
Only orchestrates commands and prints formatted results.
"""

import argparse
import sys

import tensorflow as tf

import config
import model

def main() -> None:
    """Parse CLI arguments and dispatch to the model module."""
    parser = argparse.ArgumentParser(description="Plant Disease Detection CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train the model")
    train_parser.add_argument(
        "--batch-size",
        type=int,
        default=config.BATCH_SIZE,
        help=f"Batch size for training (default: {config.BATCH_SIZE})"
    )

    predict_parser = subparsers.add_parser("predict", help="Run inference")
    group = predict_parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, help="Path to a single image")
    group.add_argument("--folder", type=str, help="Path to a folder containing images")

    args = parser.parse_args()
    logger = model.logger

    try:
        if args.command == "train":
            logger.info("Starting training workflow")
            train_ds, val_ds, test_ds, class_names = model.load_data(
                config.DATA_DIR,
                batch_size=args.batch_size
            )
            model_instance = model.build_model(num_classes=len(class_names))
            history = model.train(model_instance, train_ds, val_ds, len(class_names))

            logger.info("Loading best saved model for final evaluation")
            best_model = tf.keras.models.load_model(str(config.MODEL_PATH))
            model.evaluate(best_model, test_ds, class_names, history)
            logger.info("Training workflow completed successfully")

        elif args.command == "predict":
            if args.image:
                result = model.predict_single(args.image, show=True)
                print("\n" + "=" * 50)
                print("INFERENCE RESULT")
                print("=" * 50)
                print(f"Predicted Disease Class: {result['class']}")
                print(f"Confidence Level:        {result['confidence_pct']:.2%}")
                print("-" * 50)
                print("Top 3 Predictions:")
                for rank, item in enumerate(result["top3"], start=1):
                    print(f"  {rank}. {item['class']}: {item['confidence']:.2%}")
                print("=" * 50 + "\n")

            elif args.folder:
                csv_path = model.predict_folder(args.folder)
                print("\n" + "=" * 50)
                print("BATCH INFERENCE COMPLETE")
                print("=" * 50)
                print(f"Results exported to: {csv_path}")
                print("=" * 50 + "\n")

    except Exception as error:
        logger.critical(f"CLI execution failed: {error}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
