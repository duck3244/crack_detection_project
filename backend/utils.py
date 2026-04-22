# utils.py
# 유틸리티 함수들

import os
import shutil
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from datetime import datetime
import json


def setup_gpu():
    """GPU 설정 최적화"""
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            # GPU 메모리 증가 허용
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"GPU {len(gpus)}개를 사용할 수 있습니다.")
        except RuntimeError as e:
            print(f"GPU 설정 오류: {e}")
    else:
        print("GPU를 찾을 수 없습니다. CPU를 사용합니다.")


def set_random_seed(seed=42):
    """재현 가능한 결과를 위한 시드 설정"""
    tf.random.set_seed(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)
    print(f"랜덤 시드가 {seed}로 설정되었습니다.")


def create_project_structure(base_dir='crack_detection_project'):
    """프로젝트 디렉토리 구조 생성"""
    directories = [
        'dataset/train/Negative',
        'dataset/train/Positive',
        'dataset/validation/Negative',
        'dataset/validation/Positive',
        'dataset/test/Negative',
        'dataset/test/Positive',
        'models',
        'logs',
        'results',
        'predictions'
    ]

    for directory in directories:
        full_path = os.path.join(base_dir, directory)
        os.makedirs(full_path, exist_ok=True)

    print(f"프로젝트 구조가 {base_dir}에 생성되었습니다.")
    return base_dir


def download_sample_dataset(save_dir='dataset'):
    """샘플 데이터셋 다운로드 가이드"""
    print("=== 샘플 데이터셋 다운로드 가이드 ===")
    print()
    print("1. Mendeley Data 'Concrete Crack Images for Classification':")
    print("   URL: https://data.mendeley.com/datasets/5y9wdsg2zt/2")
    print("   - 40,000개의 고품질 콘크리트 이미지")
    print("   - 균열 있음/없음 각각 20,000개")
    print()
    print("2. Kaggle 'Concrete Crack Images Dataset':")
    print("   URL: https://www.kaggle.com/arunrk7/surface-crack-detection")
    print("   - 다양한 표면 균열 이미지")
    print()
    print("3. GitHub 공개 데이터셋:")
    print("   - 검색 키워드: 'concrete crack dataset'")
    print("   - 다양한 오픈소스 데이터셋 활용 가능")
    print()
    print(f"다운로드한 데이터를 {save_dir} 폴더에 정리해주세요.")


def visualize_dataset_distribution(dataset_dir):
    """Dataset distribution visualization"""
    splits = ['train', 'validation', 'test']
    classes = ['Negative', 'Positive']

    data = {}

    for split in splits:
        data[split] = {}
        for class_name in classes:
            class_path = os.path.join(dataset_dir, split, class_name)
            if os.path.exists(class_path):
                count = len([f for f in os.listdir(class_path)
                             if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                data[split][class_name] = count
            else:
                data[split][class_name] = 0

    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Distribution by split
    split_totals = [sum(data[split].values()) for split in splits]
    axes[0].bar(splits, split_totals)
    axes[0].set_title('Number of Images by Split')
    axes[0].set_ylabel('Number of Images')

    for i, total in enumerate(split_totals):
        axes[0].text(i, total + max(split_totals) * 0.01, str(total),
                     ha='center', va='bottom')

    # Distribution by class
    x = np.arange(len(splits))
    width = 0.35

    negative_counts = [data[split]['Negative'] for split in splits]
    positive_counts = [data[split]['Positive'] for split in splits]

    axes[1].bar(x - width / 2, negative_counts, width, label='No Crack')
    axes[1].bar(x + width / 2, positive_counts, width, label='With Crack')

    axes[1].set_title('Image Distribution by Class')
    axes[1].set_ylabel('Number of Images')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(splits)
    axes[1].legend()

    plt.tight_layout()
    plt.show()
    plt.close(fig)

    # Statistics output
    total_images = sum(split_totals)
    total_negative = sum(negative_counts)
    total_positive = sum(positive_counts)

    print(f"=== Dataset Statistics ===")
    print(f"Total Images: {total_images:,}")
    print(f"No Crack: {total_negative:,} ({total_negative / total_images * 100:.1f}%)")
    print(f"With Crack: {total_positive:,} ({total_positive / total_images * 100:.1f}%)")

    return data


def calculate_dataset_statistics(dataset_dir):
    """데이터셋 통계 계산 (이미지 크기, 픽셀 분포 등)"""
    import cv2
    from collections import defaultdict

    stats = defaultdict(list)

    for split in ['train', 'validation', 'test']:
        for class_name in ['Negative', 'Positive']:
            class_path = os.path.join(dataset_dir, split, class_name)

            if not os.path.exists(class_path):
                continue

            image_files = [f for f in os.listdir(class_path)
                           if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

            # 샘플 이미지들의 통계 계산 (전체는 시간이 오래 걸림)
            sample_size = min(100, len(image_files))
            sample_files = np.random.choice(image_files, sample_size, replace=False)

            for img_file in sample_files:
                img_path = os.path.join(class_path, img_file)
                img = cv2.imread(img_path)

                if img is not None:
                    height, width = img.shape[:2]
                    stats['widths'].append(width)
                    stats['heights'].append(height)
                    stats['aspects'].append(width / height)

                    # 채널별 평균
                    mean_bgr = np.mean(img, axis=(0, 1))
                    stats['mean_b'].append(mean_bgr[0])
                    stats['mean_g'].append(mean_bgr[1])
                    stats['mean_r'].append(mean_bgr[2])

    # 결과 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # 이미지 크기 분포
    axes[0, 0].hist(stats['widths'], bins=30, alpha=0.7, label='Width')
    axes[0, 0].hist(stats['heights'], bins=30, alpha=0.7, label='Height')
    axes[0, 0].set_title('이미지 크기 분포')
    axes[0, 0].set_xlabel('픽셀')
    axes[0, 0].set_ylabel('빈도')
    axes[0, 0].legend()

    # 종횡비 분포
    axes[0, 1].hist(stats['aspects'], bins=30, alpha=0.7)
    axes[0, 1].set_title('종횡비 분포')
    axes[0, 1].set_xlabel('Width/Height')
    axes[0, 1].set_ylabel('빈도')

    # 픽셀 값 분포
    axes[1, 0].hist(stats['mean_r'], bins=30, alpha=0.7, label='Red', color='red')
    axes[1, 0].hist(stats['mean_g'], bins=30, alpha=0.7, label='Green', color='green')
    axes[1, 0].hist(stats['mean_b'], bins=30, alpha=0.7, label='Blue', color='blue')
    axes[1, 0].set_title('채널별 평균 픽셀값 분포')
    axes[1, 0].set_xlabel('픽셀값')
    axes[1, 0].set_ylabel('빈도')
    axes[1, 0].legend()

    # 요약 통계
    summary_text = f"""
평균 이미지 크기: {np.mean(stats['widths']):.1f} x {np.mean(stats['heights']):.1f}
크기 범위: {min(stats['widths'])}~{max(stats['widths'])} x {min(stats['heights'])}~{max(stats['heights'])}
평균 종횡비: {np.mean(stats['aspects']):.2f}
RGB 평균: ({np.mean(stats['mean_r']):.1f}, {np.mean(stats['mean_g']):.1f}, {np.mean(stats['mean_b']):.1f})
    """

    axes[1, 1].text(0.1, 0.5, summary_text, transform=axes[1, 1].transAxes,
                    fontsize=12, verticalalignment='center')
    axes[1, 1].set_title('요약 통계')
    axes[1, 1].axis('off')

    plt.tight_layout()
    plt.show()
    plt.close(fig)

    return stats


def save_config(config, filepath):
    """설정을 JSON 파일로 저장"""
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"설정이 {filepath}에 저장되었습니다.")


_REQUIRED_CONFIG_KEYS = {
    'img_height': int,
    'img_width': int,
    'batch_size': int,
    'epochs': int,
    'learning_rate': (int, float),
    'threshold': (int, float),
}


def validate_config(config):
    """필수 설정 키와 기본 타입을 검증한다.

    잘못된 설정으로 훈련이 시작된 뒤 몇 시간 뒤에 실패하는 것을 막기 위해
    로드 시점에서 미리 검사한다.
    """
    if not isinstance(config, dict):
        raise TypeError(f"config는 dict여야 합니다. 전달된 타입: {type(config).__name__}")

    missing = [k for k in _REQUIRED_CONFIG_KEYS if k not in config]
    if missing:
        raise KeyError(f"필수 설정 키가 누락되었습니다: {missing}")

    bad_types = []
    for key, expected_type in _REQUIRED_CONFIG_KEYS.items():
        if not isinstance(config[key], expected_type):
            bad_types.append(f"{key}={config[key]!r} (기대 타입: {expected_type})")
    if bad_types:
        raise TypeError(f"설정 값의 타입이 잘못되었습니다: {bad_types}")

    # 값의 범위 검사
    if config['img_height'] <= 0 or config['img_width'] <= 0:
        raise ValueError("img_height와 img_width는 양수여야 합니다.")
    if config['batch_size'] <= 0:
        raise ValueError("batch_size는 양수여야 합니다.")
    if config['epochs'] <= 0:
        raise ValueError("epochs는 양수여야 합니다.")
    if not 0 < config['learning_rate'] < 1:
        raise ValueError("learning_rate는 (0, 1) 범위여야 합니다.")
    if not 0 <= config['threshold'] <= 1:
        raise ValueError("threshold는 [0, 1] 범위여야 합니다.")


def load_config(filepath):
    """JSON 설정 파일 로드 및 검증"""
    with open(filepath, 'r', encoding='utf-8') as f:
        config = json.load(f)
    validate_config(config)
    print(f"설정을 {filepath}에서 로드했습니다.")
    return config


def create_experiment_log(experiment_name, config, results, save_dir='experiments'):
    """실험 로그 생성"""
    os.makedirs(save_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_data = {
        'experiment_name': experiment_name,
        'timestamp': timestamp,
        'config': config,
        'results': results
    }

    log_file = os.path.join(save_dir, f'{experiment_name}_{timestamp}.json')

    with open(log_file, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, indent=2, ensure_ascii=False, default=str)

    print(f"실험 로그가 {log_file}에 저장되었습니다.")
    return log_file


def compare_models(model_results, model_names=None):
    """여러 모델의 성능 비교"""
    if model_names is None:
        model_names = [f'Model_{i + 1}' for i in range(len(model_results))]

    metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc']

    # 데이터 준비
    data = {}
    for metric in metrics:
        data[metric] = []
        for result in model_results:
            if metric in result:
                data[metric].append(result[metric])
            else:
                data[metric].append(0)

    # 시각화
    fig_cmp, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    for i, metric in enumerate(metrics):
        if i < len(axes):
            axes[i].bar(model_names, data[metric])
            axes[i].set_title(f'{metric.replace("_", " ").title()}')
            axes[i].set_ylabel('Score')
            axes[i].set_ylim(0, 1)

            # 값 표시
            for j, value in enumerate(data[metric]):
                axes[i].text(j, value + 0.01, f'{value:.3f}',
                             ha='center', va='bottom')

    # 종합 성능 비교 (레이더 차트)
    if len(axes) > len(metrics):
        ax_radar = axes[len(metrics)]

        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
        angles = np.concatenate((angles, [angles[0]]))

        for i, model_name in enumerate(model_names):
            values = [data[metric][i] for metric in metrics]
            values += [values[0]]

            ax_radar.plot(angles, values, 'o-', linewidth=2, label=model_name)
            ax_radar.fill(angles, values, alpha=0.25)

        ax_radar.set_xticks(angles[:-1])
        ax_radar.set_xticklabels([m.replace('_', '\n') for m in metrics])
        ax_radar.set_ylim(0, 1)
        ax_radar.set_title('종합 성능 비교')
        ax_radar.legend()
        ax_radar.grid(True)

    plt.tight_layout()
    plt.show()
    plt.close(fig_cmp)


def backup_model(model_path, backup_dir='model_backups'):
    """모델 백업"""
    os.makedirs(backup_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = os.path.basename(model_path).split('.')[0]
    backup_path = os.path.join(backup_dir, f'{model_name}_backup_{timestamp}.h5')

    shutil.copy2(model_path, backup_path)
    print(f"모델이 {backup_path}에 백업되었습니다.")
    return backup_path


def cleanup_temp_files():
    """임시 파일 정리"""
    temp_files = ['temp_frame.jpg', 'temp_webcam_frame.jpg']

    for temp_file in temp_files:
        if os.path.exists(temp_file):
            os.remove(temp_file)
            print(f"{temp_file} 삭제됨")


def print_system_info():
    """시스템 정보 출력"""
    import platform
    import psutil

    print("=== 시스템 정보 ===")
    print(f"OS: {platform.system()} {platform.release()}")
    print(f"CPU: {platform.processor()}")
    print(f"메모리: {psutil.virtual_memory().total / (1024 ** 3):.1f} GB")
    print(f"Python: {platform.python_version()}")
    print(f"TensorFlow: {tf.__version__}")

    # GPU 정보
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        for i, gpu in enumerate(gpus):
            print(f"GPU {i}: {tf.config.experimental.get_device_details(gpu)}")
    else:
        print("GPU: 없음")


def estimate_training_time(dataset_size, epochs, batch_size=32):
    """훈련 시간 추정"""
    # 대략적인 추정 (실제는 하드웨어에 따라 다름)
    samples_per_epoch = dataset_size
    batches_per_epoch = samples_per_epoch // batch_size

    # GPU/CPU에 따른 배치당 시간 (초)
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        time_per_batch = 0.1  # GPU 사용시
        hardware = "GPU"
    else:
        time_per_batch = 0.5  # CPU 사용시
        hardware = "CPU"

    total_time_seconds = batches_per_epoch * epochs * time_per_batch
    total_time_minutes = total_time_seconds / 60
    total_time_hours = total_time_minutes / 60

    print(f"=== 훈련 시간 추정 ({hardware}) ===")
    print(f"데이터셋 크기: {dataset_size:,}개")
    print(f"에포크: {epochs}개")
    print(f"배치 크기: {batch_size}")
    print(f"에포크당 배치: {batches_per_epoch}개")
    print(f"예상 시간: {total_time_hours:.1f}시간 ({total_time_minutes:.0f}분)")

    return total_time_hours


# 상수 정의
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