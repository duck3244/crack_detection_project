# data_processor.py
# 데이터 전처리 및 데이터 제너레이터

import tensorflow as tf
from tensorflow import keras
import numpy as np
import cv2
import os
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import shutil

class DataProcessor:
    def __init__(self, img_height=227, img_width=227):
        self.img_height = img_height
        self.img_width = img_width
        
    def create_data_generators(self, train_dir, validation_dir, batch_size=32, 
                             augmentation=True):
        """데이터 제너레이터 생성"""
        if augmentation:
            # 데이터 증강을 위한 ImageDataGenerator
            train_datagen = keras.preprocessing.image.ImageDataGenerator(
                rescale=1./255,
                rotation_range=20,
                width_shift_range=0.2,
                height_shift_range=0.2,
                shear_range=0.2,
                zoom_range=0.2,
                horizontal_flip=True,
                vertical_flip=False,
                fill_mode='nearest',
                brightness_range=[0.8, 1.2],
                channel_shift_range=0.1
            )
        else:
            train_datagen = keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
        
        validation_datagen = keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
        
        train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=(self.img_height, self.img_width),
            batch_size=batch_size,
            class_mode='binary',
            classes=['Negative', 'Positive'],  # 균열 없음, 균열 있음
            shuffle=True
        )
        
        validation_generator = validation_datagen.flow_from_directory(
            validation_dir,
            target_size=(self.img_height, self.img_width),
            batch_size=batch_size,
            class_mode='binary',
            classes=['Negative', 'Positive'],
            shuffle=False
        )
        
        return train_generator, validation_generator
    
    def create_test_generator(self, test_dir, batch_size=32):
        """테스트 데이터 제너레이터 생성"""
        test_datagen = keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
        
        test_generator = test_datagen.flow_from_directory(
            test_dir,
            target_size=(self.img_height, self.img_width),
            batch_size=batch_size,
            class_mode='binary',
            classes=['Negative', 'Positive'],
            shuffle=False  # 테스트 시에는 순서 유지
        )
        
        return test_generator
    
    def preprocess_single_image(self, image_path):
        """단일 이미지 전처리"""
        try:
            # 이미지 로드
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"이미지를 로드할 수 없습니다: {image_path}")
            
            # BGR to RGB 변환
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # 크기 조정
            img = cv2.resize(img, (self.img_width, self.img_height))
            
            # 정규화
            img = img.astype('float32') / 255.0
            
            # 배치 차원 추가
            img = np.expand_dims(img, axis=0)
            
            return img
        except Exception as e:
            print(f"이미지 전처리 중 오류 발생: {e}")
            return None
    
    def preprocess_image_array(self, img_array):
        """numpy 배열 형태의 이미지 전처리"""
        # 크기 조정
        img = cv2.resize(img_array, (self.img_width, self.img_height))
        
        # 정규화
        img = img.astype('float32') / 255.0
        
        # 배치 차원 추가
        img = np.expand_dims(img, axis=0)
        
        return img
    
    def split_dataset(self, source_dir, output_dir, train_ratio=0.7, 
                     val_ratio=0.15, test_ratio=0.15):
        """데이터셋을 train/validation/test로 분할"""
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 0.001:
            raise ValueError("비율의 합이 1.0이 되어야 합니다.")
        
        # 출력 디렉토리 생성
        for split in ['train', 'validation', 'test']:
            for class_name in ['Negative', 'Positive']:
                os.makedirs(os.path.join(output_dir, split, class_name), exist_ok=True)
        
        for class_name in ['Negative', 'Positive']:
            class_path = os.path.join(source_dir, class_name)
            if not os.path.exists(class_path):
                print(f"경고: {class_path} 경로가 존재하지 않습니다.")
                continue
            
            # 이미지 파일 목록 가져오기
            images = [f for f in os.listdir(class_path) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            if len(images) == 0:
                print(f"경고: {class_name} 클래스에 이미지가 없습니다.")
                continue
            
            # 데이터 분할
            train_images, temp_images = train_test_split(
                images, test_size=(1 - train_ratio), random_state=42
            )
            
            val_size = val_ratio / (val_ratio + test_ratio)
            val_images, test_images = train_test_split(
                temp_images, test_size=(1 - val_size), random_state=42
            )
            
            # 파일 복사
            self._copy_files(images=train_images, 
                           src_dir=class_path,
                           dst_dir=os.path.join(output_dir, 'train', class_name))
            
            self._copy_files(images=val_images,
                           src_dir=class_path,
                           dst_dir=os.path.join(output_dir, 'validation', class_name))
            
            self._copy_files(images=test_images,
                           src_dir=class_path,
                           dst_dir=os.path.join(output_dir, 'test', class_name))
            
            print(f"{class_name} 클래스:")
            print(f"  Train: {len(train_images)}")
            print(f"  Validation: {len(val_images)}")
            print(f"  Test: {len(test_images)}")
    
    def _copy_files(self, images, src_dir, dst_dir):
        """파일 복사 헬퍼 함수"""
        for image in images:
            src_path = os.path.join(src_dir, image)
            dst_path = os.path.join(dst_dir, image)
            shutil.copy2(src_path, dst_path)
    
    def get_dataset_info(self, data_dir):
        """데이터셋 정보 출력"""
        total_images = 0
        
        print("=== 데이터셋 정보 ===")
        for split in ['train', 'validation', 'test']:
            split_path = os.path.join(data_dir, split)
            if not os.path.exists(split_path):
                continue
                
            print(f"\n{split.upper()}:")
            split_total = 0
            
            for class_name in ['Negative', 'Positive']:
                class_path = os.path.join(split_path, class_name)
                if os.path.exists(class_path):
                    count = len([f for f in os.listdir(class_path) 
                               if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                    print(f"  {class_name}: {count}개")
                    split_total += count
            
            print(f"  소계: {split_total}개")
            total_images += split_total
        
        print(f"\n전체 이미지: {total_images}개")
        return total_images
    
    def visualize_data_samples(self, data_generator, num_samples=8):
        """데이터 샘플 시각화"""
        # 데이터 배치 가져오기
        batch_images, batch_labels = next(data_generator)
        
        # 시각화
        plt.figure(figsize=(15, 8))
        for i in range(min(num_samples, len(batch_images))):
            plt.subplot(2, 4, i + 1)
            plt.imshow(batch_images[i])
            label = "균열 있음" if batch_labels[i] == 1 else "균열 없음"
            plt.title(f"{label}")
            plt.axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def create_balanced_dataset(self, source_dir, output_dir, max_samples_per_class=None):
        """균형 잡힌 데이터셋 생성"""
        class_counts = {}
        
        # 각 클래스의 이미지 개수 확인
        for class_name in ['Negative', 'Positive']:
            class_path = os.path.join(source_dir, class_name)
            if os.path.exists(class_path):
                images = [f for f in os.listdir(class_path) 
                         if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                class_counts[class_name] = len(images)
            else:
                class_counts[class_name] = 0
        
        # 최소 개수 또는 지정된 최대 개수로 설정
        if max_samples_per_class is None:
            target_count = min(class_counts.values())
        else:
            target_count = min(max_samples_per_class, min(class_counts.values()))
        
        print(f"각 클래스당 {target_count}개 이미지로 균형 맞춤")
        
        # 출력 디렉토리 생성
        for class_name in ['Negative', 'Positive']:
            os.makedirs(os.path.join(output_dir, class_name), exist_ok=True)
        
        # 균형 맞춘 데이터셋 생성
        for class_name in ['Negative', 'Positive']:
            class_path = os.path.join(source_dir, class_name)
            images = [f for f in os.listdir(class_path) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            # 랜덤 샘플링
            selected_images = np.random.choice(images, target_count, replace=False)
            
            # 파일 복사
            self._copy_files(images=selected_images,
                           src_dir=class_path,
                           dst_dir=os.path.join(output_dir, class_name))
        
        print("균형 잡힌 데이터셋 생성 완료")
