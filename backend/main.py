# main.py
# 메인 실행 파일 및 사용 예시 (수정된 버전)

import os
import argparse
import matplotlib

matplotlib.use('Agg')  # GUI 없이 실행
import matplotlib.pyplot as plt

from model import CrackDetectionModel
from data_processor import DataProcessor
from trainer import ModelTrainer
from evaluator import ModelEvaluator
from predictor import CrackPredictor

# utils에서 필요한 함수들만 import
try:
    from utils import (
        setup_gpu, set_random_seed, visualize_dataset_distribution,
        create_project_structure, download_sample_dataset,
        estimate_training_time, create_experiment_log,
        print_system_info, cleanup_temp_files, save_config, load_config
    )

    # 상수들
    DEFAULT_CONFIG = {
        'img_height': 227,
        'img_width': 227,
        'batch_size': 32,
        'epochs': 50,
        'learning_rate': 0.001,
        'threshold': 0.5,
        'validation_split': 0.2,
        'test_split': 0.1
    }
    SUPPORTED_IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    SUPPORTED_VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv')
except ImportError as e:
    print(f"일부 utils 함수를 가져올 수 없습니다: {e}")
    # 기본값 설정
    DEFAULT_CONFIG = {
        'img_height': 227,
        'img_width': 227,
        'batch_size': 32,
        'epochs': 50,
        'learning_rate': 0.001,
        'threshold': 0.5
    }
    SUPPORTED_IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png')
    SUPPORTED_VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mov')


def setup_matplotlib_fonts():
    """matplotlib 폰트 설정 (영어 전용)"""
    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['axes.unicode_minus'] = False
    print("Using English fonts for matplotlib")


def train_model_pipeline(config):
    """Model training pipeline"""
    print("=== Concrete Crack Detection Model Training Started ===")

    # GPU setup and seed setting
    try:
        setup_gpu()
        set_random_seed(config.get('random_seed', 42))
    except Exception as e:
        print(f"GPU 설정을 건너뜁니다: {e}")

    # English font setting for matplotlib
    setup_matplotlib_fonts()

    # 1. Data processor initialization
    data_processor = DataProcessor(
        img_height=config['img_height'],
        img_width=config['img_width']
    )

    # 2. Model creation
    model_creator = CrackDetectionModel(
        img_height=config['img_height'],
        img_width=config['img_width']
    )

    # Model type based creation
    if config.get('model_type') == 'transfer':
        model = model_creator.create_transfer_learning_model(
            base_model_name=config.get('base_model', 'VGG16')
        )
        print(f"Transfer learning model created: {config.get('base_model', 'VGG16')}")
    elif config.get('model_type') == 'advanced':
        model = model_creator.create_advanced_cnn_model()
        print("Advanced CNN model created")
    else:
        model = model_creator.create_cnn_model()
        print("Basic CNN model created")

    # 모델 컴파일 (accuracy + precision + recall 통합)
    import tensorflow as tf
    model_creator.compile_model(
        learning_rate=config['learning_rate'],
        optimizer_type=config.get('optimizer', 'adam'),
    )

    # Model structure output
    print("Model Structure:")
    model.summary()

    # 3. Data loader creation
    try:
        train_generator, val_generator = data_processor.create_data_generators(
            train_dir=config['train_dir'],
            validation_dir=config['validation_dir'],
            batch_size=config['batch_size'],
            augmentation=config.get('data_augmentation', True)
        )

        print(f"Training data: {train_generator.samples}")
        print(f"Validation data: {val_generator.samples}")

    except Exception as e:
        print(f"Data loading error: {e}")
        print("Please check dataset path and structure.")
        return None

    # 4. Training time estimation
    try:
        estimate_training_time(
            dataset_size=train_generator.samples,
            epochs=config['epochs'],
            batch_size=config['batch_size']
        )
    except Exception as e:
        print(f"Training time estimation skipped: {e}")

    # 5. Model training
    print("Starting training...")

    # Simple callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5
        )
    ]

    # Training execution
    history = model.fit(
        train_generator,
        epochs=config['epochs'],
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )

    # 6. Save results
    os.makedirs('models', exist_ok=True)
    model_path = 'models/crack_detection_model.h5'
    model.save(model_path)
    print(f"Model saved to {model_path}")

    # 7. Final results
    if history and 'val_accuracy' in history.history:
        final_accuracy = history.history['val_accuracy'][-1]
        print(f"Final validation accuracy: {final_accuracy:.4f} ({final_accuracy * 100:.1f}%)")

        results = {
            'accuracy': final_accuracy,
            'final_loss': history.history['val_loss'][-1] if 'val_loss' in history.history else 0
        }
        return model, results

    return model, None


def predict_pipeline(model_path, input_path, config):
    """Prediction pipeline"""
    print("=== Crack Detection Prediction Started ===")

    # Load model
    model_creator = CrackDetectionModel()
    model_creator.load_model(model_path)

    # Initialize predictor
    predictor = CrackPredictor(
        model=model_creator.get_model(),
        img_height=config['img_height'],
        img_width=config['img_width'],
        threshold=config['threshold']
    )

    # Process based on input type
    if os.path.isfile(input_path):
        # Single file
        if input_path.lower().endswith(SUPPORTED_IMAGE_EXTENSIONS):
            # Image file
            print(f"Processing image file: {input_path}")
            result = predictor.visualize_single_prediction(input_path)
            return [result]

        elif input_path.lower().endswith(SUPPORTED_VIDEO_EXTENSIONS):
            # Video file
            print(f"Processing video file: {input_path}")
            output_path = input_path.replace('.', '_processed.')
            results = predictor.process_video(input_path, output_path)
            return results

    elif os.path.isdir(input_path):
        # Directory
        print(f"Processing directory: {input_path}")
        results = predictor.predict_from_directory(input_path)

        # Generate report
        os.makedirs('results', exist_ok=True)
        report_path = os.path.join('results', 'prediction_report.txt')
        predictor.create_detection_report(results, report_path)

        return results

    else:
        print(f"Unsupported input format: {input_path}")
        return []


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Concrete Crack Detection System')
    parser.add_argument('mode', choices=['train', 'predict', 'demo'],
                        help='Execution mode')
    parser.add_argument('--config', default='config.json',
                        help='Config file path')
    parser.add_argument('--model', help='Model file path (predict mode)')
    parser.add_argument('--input', help='Input path (predict mode)')
    parser.add_argument('--data-dir', default='dataset',
                        help='Dataset directory')

    args = parser.parse_args()

    # Default configuration
    default_config = DEFAULT_CONFIG.copy()
    default_config.update({
        'train_dir': os.path.join(args.data_dir, 'train'),
        'validation_dir': os.path.join(args.data_dir, 'validation'),
        'test_dir': os.path.join(args.data_dir, 'test'),
        'model_save_path': 'models',
        'results_dir': 'results',
        'log_dir': 'logs'
    })

    # Load config file if exists
    if os.path.exists(args.config):
        try:
            file_config = load_config(args.config)
            default_config.update(file_config)
        except (OSError, ValueError) as e:
            print(f"Config file loading failed, using defaults: {e}")
    else:
        # Create default config file
        try:
            save_config(default_config, args.config)
            print(f"Default config file created at {args.config}")
        except OSError as e:
            print(f"Config file creation failed, using defaults: {e}")

    config = default_config

    # System information
    try:
        print_system_info()
    except Exception as e:
        print("=== System Info ===")
        print(f"Python version and system info display skipped: {e}")
    print()

    if args.mode == 'train':
        # Training mode
        print("Running in training mode.")

        # Create project structure
        try:
            create_project_structure()
        except OSError as e:
            print(f"Project structure creation skipped: {e}")

        # Check dataset
        if os.path.exists(config['train_dir']):
            try:
                visualize_dataset_distribution(args.data_dir)
            except Exception as e:
                print(f"Dataset visualization skipped: {e}")
        else:
            print("Dataset not found. Please check dataset path.")
            try:
                download_sample_dataset()
            except Exception as e:
                print(f"Download guide display failed: {e}")
            return

        # Train model
        model, results = train_model_pipeline(config)

        if model is not None:
            print("\nTraining completed successfully!")
            if results:
                print(f"Final accuracy: {results.get('accuracy', 0):.4f}")

    elif args.mode == 'predict':
        # Prediction mode
        if not args.model or not args.input:
            print("Prediction mode requires --model and --input arguments.")
            return

        if not os.path.exists(args.model):
            print(f"Model file not found: {args.model}")
            return

        if not os.path.exists(args.input):
            print(f"Input path not found: {args.input}")
            return

        print("Running in prediction mode.")
        results = predict_pipeline(args.model, args.input, config)

        print(f"\nPrediction completed. Processed {len(results)} items")

    elif args.mode == 'demo':
        # Demo mode
        print("Running in demo mode.")
        demo_mode(config)


def demo_mode(config):
    """Demo mode - Interactive interface"""
    print("=== Concrete Crack Detection Demo ===")
    print("1. Train Model")
    print("2. Image Prediction")
    print("3. Dataset Analysis")
    print("4. Exit")

    while True:
        try:
            choice = input("\nSelect (1-4): ").strip()

            if choice == '1':
                # Model training demo
                print("\n=== Model Training Demo ===")
                data_dir = input("Dataset path (default: dataset): ").strip() or 'dataset'

                if not os.path.exists(data_dir):
                    print("Dataset path does not exist.")
                    continue

                demo_config = config.copy()
                demo_config.update({
                    'train_dir': os.path.join(data_dir, 'train'),
                    'validation_dir': os.path.join(data_dir, 'validation'),
                    'test_dir': os.path.join(data_dir, 'test'),
                    'epochs': 5  # Short for demo
                })

                model, results = train_model_pipeline(demo_config)

                if results:
                    print(f"Training complete! Accuracy: {results.get('accuracy', 0):.4f}")

            elif choice == '2':
                # Image prediction demo
                print("\n=== Image Prediction Demo ===")
                model_path = input("Model file path: ").strip()
                image_path = input("Image file path: ").strip()

                if not os.path.exists(model_path):
                    print("Model file not found.")
                    continue

                if not os.path.exists(image_path):
                    print("Image file not found.")
                    continue

                results = predict_pipeline(model_path, image_path, config)

            elif choice == '3':
                # Dataset analysis demo
                print("\n=== Dataset Analysis Demo ===")
                data_dir = input("Dataset path (default: dataset): ").strip() or 'dataset'

                if not os.path.exists(data_dir):
                    print("Dataset path does not exist.")
                    continue

                try:
                    visualize_dataset_distribution(data_dir)
                except Exception as e:
                    print(f"Dataset analysis failed: {e}")

            elif choice == '4':
                print("Exiting demo.")
                try:
                    cleanup_temp_files()
                except OSError:
                    pass
                break

            else:
                print("Please enter a valid choice (1-4).")

        except KeyboardInterrupt:
            print("\nDemo interrupted.")
            try:
                cleanup_temp_files()
            except OSError:
                pass
            break
        except Exception as e:
            print(f"Error occurred: {e}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nProgram interrupted.")
        try:
            cleanup_temp_files()
        except OSError:
            pass
    except Exception as e:
        print(f"Unexpected error occurred: {e}")
        try:
            cleanup_temp_files()
        except OSError:
            pass