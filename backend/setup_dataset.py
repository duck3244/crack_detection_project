#!/usr/bin/env python3
# setup_dataset.py
# 데이터셋 구조 설정 및 샘플 데이터 생성 스크립트

import os
import shutil
import urllib.request
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import cv2

def create_dataset_structure(base_dir='dataset'):
    """올바른 데이터셋 구조 생성"""
    print("🏗️ 데이터셋 구조를 생성합니다...")
    
    # 필요한 디렉토리 구조
    directories = [
        'train/Negative',
        'train/Positive', 
        'validation/Negative',
        'validation/Positive',
        'test/Negative',
        'test/Positive'
    ]
    
    for directory in directories:
        full_path = os.path.join(base_dir, directory)
        os.makedirs(full_path, exist_ok=True)
        print(f"✅ 생성됨: {full_path}")
    
    return base_dir

def check_dataset_structure(base_dir='dataset'):
    """데이터셋 구조 확인"""
    print(f"\n🔍 데이터셋 구조 확인: {base_dir}")
    
    required_dirs = [
        'train/Negative',
        'train/Positive',
        'validation/Negative', 
        'validation/Positive',
        'test/Negative',
        'test/Positive'
    ]
    
    all_exist = True
    for directory in required_dirs:
        full_path = os.path.join(base_dir, directory)
        if os.path.exists(full_path):
            file_count = len([f for f in os.listdir(full_path) 
                            if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            print(f"✅ {directory}: {file_count}개 이미지")
        else:
            print(f"❌ {directory}: 없음")
            all_exist = False
    
    return all_exist

def create_sample_images(base_dir='dataset', samples_per_class=10):
    """테스트용 샘플 이미지 생성"""
    print(f"\n🎨 테스트용 샘플 이미지 생성 (클래스당 {samples_per_class}개)...")
    
    # 이미지 크기
    img_size = (227, 227, 3)
    
    splits = ['train', 'validation', 'test']
    classes = ['Negative', 'Positive']
    
    for split in splits:
        for class_name in classes:
            class_dir = os.path.join(base_dir, split, class_name)
            
            # 각 클래스별 샘플 이미지 생성
            for i in range(samples_per_class):
                if class_name == 'Negative':
                    # 균열 없는 이미지 (회색 콘크리트 텍스처)
                    img = generate_concrete_texture()
                else:
                    # 균열 있는 이미지 (균열 추가)
                    img = generate_concrete_with_crack()
                
                # 이미지 저장
                img_path = os.path.join(class_dir, f'sample_{i:03d}.jpg')
                cv2.imwrite(img_path, img)
            
            print(f"✅ {split}/{class_name}: {samples_per_class}개 생성")

def generate_concrete_texture(size=(227, 227)):
    """콘크리트 텍스처 생성"""
    # 기본 회색 배경
    img = np.random.randint(120, 160, size + (3,), dtype=np.uint8)
    
    # 노이즈 추가
    noise = np.random.randint(-20, 20, size + (3,), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # 텍스처 패턴 추가
    for _ in range(50):
        x = np.random.randint(0, size[0])
        y = np.random.randint(0, size[1])
        radius = np.random.randint(1, 3)
        color = np.random.randint(100, 180)
        cv2.circle(img, (y, x), radius, (color, color, color), -1)
    
    return img

def generate_concrete_with_crack(size=(227, 227)):
    """균열이 있는 콘크리트 텍스처 생성"""
    # 기본 콘크리트 텍스처
    img = generate_concrete_texture(size)
    
    # 균열 추가
    # 랜덤한 균열 패턴 생성
    crack_type = np.random.choice(['horizontal', 'vertical', 'diagonal', 'zigzag'])
    
    if crack_type == 'horizontal':
        y = np.random.randint(size[0]//4, 3*size[0]//4)
        cv2.line(img, (0, y), (size[1], y), (80, 80, 80), 2)
        cv2.line(img, (0, y), (size[1], y), (60, 60, 60), 1)
        
    elif crack_type == 'vertical':
        x = np.random.randint(size[1]//4, 3*size[1]//4)
        cv2.line(img, (x, 0), (x, size[0]), (80, 80, 80), 2)
        cv2.line(img, (x, 0), (x, size[0]), (60, 60, 60), 1)
        
    elif crack_type == 'diagonal':
        cv2.line(img, (0, 0), (size[1], size[0]), (80, 80, 80), 2)
        cv2.line(img, (0, 0), (size[1], size[0]), (60, 60, 60), 1)
        
    elif crack_type == 'zigzag':
        points = []
        for i in range(0, size[1], 20):
            y = size[0]//2 + np.random.randint(-30, 30)
            points.append((i, y))
        
        for i in range(len(points)-1):
            cv2.line(img, points[i], points[i+1], (80, 80, 80), 2)
            cv2.line(img, points[i], points[i+1], (60, 60, 60), 1)
    
    return img

def download_real_dataset():
    """실제 데이터셋 다운로드 안내"""
    print("\n📥 실제 데이터셋 다운로드 방법:")
    print()
    print("1. 🔗 Mendeley Data (추천):")
    print("   URL: https://data.mendeley.com/datasets/5y9wdsg2zt/2")
    print("   - 회원가입 후 ZIP 파일 다운로드")
    print("   - 40,000개 고품질 이미지")
    print()
    print("2. 🔗 Kaggle Dataset:")
    print("   URL: https://www.kaggle.com/datasets/arunrk7/surface-crack-detection")
    print("   - Kaggle 계정 필요")
    print("   - kaggle CLI 또는 웹에서 다운로드")
    print()
    print("3. 📂 다운로드 후 파일 정리:")
    print("   python setup_dataset.py --organize-data [다운로드한_폴더]")
    print()

def organize_downloaded_data(source_dir, target_dir='dataset', train_ratio=0.7, val_ratio=0.15):
    """다운로드한 데이터를 올바른 구조로 정리"""
    print(f"\n📁 데이터 정리: {source_dir} → {target_dir}")
    
    if not os.path.exists(source_dir):
        print(f"❌ 소스 디렉토리가 없습니다: {source_dir}")
        return False
    
    # 데이터셋 구조 생성
    create_dataset_structure(target_dir)
    
    # 소스에서 이미지 찾기
    image_files = []
    for root, dirs, files in os.walk(source_dir):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                full_path = os.path.join(root, file)
                # 파일 경로에서 클래스 추정
                if 'crack' in root.lower() or 'positive' in root.lower():
                    class_name = 'Positive'
                elif 'negative' in root.lower() or 'no' in root.lower():
                    class_name = 'Negative'
                else:
                    # 파일명으로 추정
                    if 'crack' in file.lower():
                        class_name = 'Positive'
                    else:
                        class_name = 'Negative'
                
                image_files.append((full_path, class_name))
    
    print(f"📊 발견된 이미지: {len(image_files)}개")
    
    # 클래스별 분리
    class_files = {'Negative': [], 'Positive': []}
    for file_path, class_name in image_files:
        class_files[class_name].append(file_path)
    
    print(f"   - Negative: {len(class_files['Negative'])}개")
    print(f"   - Positive: {len(class_files['Positive'])}개")
    
    # 각 클래스별로 train/val/test 분할
    for class_name, files in class_files.items():
        if len(files) == 0:
            continue
            
        np.random.shuffle(files)
        
        n_train = int(len(files) * train_ratio)
        n_val = int(len(files) * val_ratio)
        
        train_files = files[:n_train]
        val_files = files[n_train:n_train+n_val]
        test_files = files[n_train+n_val:]
        
        # 파일 복사
        for split, split_files in [('train', train_files), ('validation', val_files), ('test', test_files)]:
            target_class_dir = os.path.join(target_dir, split, class_name)
            
            for i, src_file in enumerate(split_files):
                file_ext = os.path.splitext(src_file)[1]
                dst_file = os.path.join(target_class_dir, f'{class_name.lower()}_{i:04d}{file_ext}')
                shutil.copy2(src_file, dst_file)
            
            print(f"✅ {split}/{class_name}: {len(split_files)}개 복사")
    
    print("\n✅ 데이터 정리 완료!")
    return True

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='데이터셋 설정 도구')
    parser.add_argument('--create-structure', action='store_true', 
                       help='데이터셋 폴더 구조만 생성')
    parser.add_argument('--create-samples', action='store_true',
                       help='테스트용 샘플 이미지 생성')
    parser.add_argument('--organize-data', type=str,
                       help='다운로드한 데이터 정리 (소스 디렉토리 지정)')
    parser.add_argument('--check', action='store_true',
                       help='현재 데이터셋 구조 확인')
    parser.add_argument('--dataset-dir', default='dataset',
                       help='타겟 데이터셋 디렉토리 (기본: dataset)')
    parser.add_argument('--samples', type=int, default=10,
                       help='샘플 이미지 개수 (기본: 10)')
    
    args = parser.parse_args()
    
    if args.check:
        check_dataset_structure(args.dataset_dir)
        
    elif args.create_structure:
        create_dataset_structure(args.dataset_dir)
        
    elif args.create_samples:
        create_dataset_structure(args.dataset_dir)
        create_sample_images(args.dataset_dir, args.samples)
        check_dataset_structure(args.dataset_dir)
        
    elif args.organize_data:
        organize_downloaded_data(args.organize_data, args.dataset_dir)
        check_dataset_structure(args.dataset_dir)
        
    else:
        # 기본 동작: 구조 생성 + 샘플 생성
        print("🚀 데이터셋 설정을 시작합니다...")
        create_dataset_structure(args.dataset_dir)
        create_sample_images(args.dataset_dir, args.samples)
        
        if check_dataset_structure(args.dataset_dir):
            print("\n✅ 데이터셋 설정이 완료되었습니다!")
            print(f"🎯 이제 다음 명령어로 훈련을 시작할 수 있습니다:")
            print(f"   python main.py train --data-dir {args.dataset_dir}")
        else:
            print("\n❌ 데이터셋 설정에 문제가 있습니다.")
        
        download_real_dataset()

if __name__ == "__main__":
    main()
