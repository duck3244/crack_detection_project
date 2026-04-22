# predictor.py
# 예측 및 시각화

from io import BytesIO

import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
from PIL import Image, UnidentifiedImageError
import tensorflow as tf


class CrackPredictor:
    def __init__(self, model, img_height=227, img_width=227, threshold=0.5):
        self.model = model
        self.img_height = img_height
        self.img_width = img_width
        self.threshold = threshold

    def preprocess_image(self, image_path):
        """단일 이미지 전처리"""
        try:
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"이미지를 로드할 수 없습니다: {image_path}")

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.img_width, self.img_height))
            img = img.astype('float32') / 255.0
            img = np.expand_dims(img, axis=0)

            return img
        except Exception as e:
            print(f"이미지 전처리 중 오류 발생: {e}")
            return None

    def predict_single_image(self, image_path):
        """단일 이미지 예측"""
        if self.model is None:
            print("모델이 로드되지 않았습니다.")
            return None

        img = self.preprocess_image(image_path)
        if img is None:
            return None

        prediction = self.model.predict(img)[0][0]

        result = "균열 있음" if prediction > self.threshold else "균열 없음"
        confidence = prediction if prediction > self.threshold else 1 - prediction

        return {
            'prediction': result,
            'confidence': confidence,
            'raw_score': prediction,
            'threshold_used': self.threshold
        }

    def predict_batch_images(self, image_paths, batch_size=32):
        """여러 이미지 일괄 예측 (실제 배치 추론)

        전처리된 이미지를 스택으로 묶어 model.predict를 한 번에 호출하므로
        하나씩 돌릴 때보다 GPU 활용도가 높다.
        """
        if self.model is None:
            print("모델이 로드되지 않았습니다.")
            return []

        results = []

        # 실패하는 경로는 건너뛰고, 성공한 이미지만 배치에 포함
        for start in range(0, len(image_paths), batch_size):
            chunk_paths = image_paths[start:start + batch_size]
            batch_images = []
            batch_paths = []
            for path in chunk_paths:
                img = self.preprocess_image(path)
                if img is None:
                    continue
                # preprocess_image는 (1, H, W, C)로 반환하므로 배치 축 제거 후 stack
                batch_images.append(img[0])
                batch_paths.append(path)

            if not batch_images:
                continue

            batch_array = np.stack(batch_images, axis=0)
            predictions = self.model.predict(batch_array, verbose=0).flatten()

            for path, prob in zip(batch_paths, predictions):
                prediction_label = "균열 있음" if prob > self.threshold else "균열 없음"
                confidence = float(prob if prob > self.threshold else 1 - prob)
                results.append({
                    'prediction': prediction_label,
                    'confidence': confidence,
                    'raw_score': float(prob),
                    'threshold_used': self.threshold,
                    'image_path': path,
                })

        return results

    def _preprocess_ndarray(self, rgb_array):
        """numpy RGB 배열을 모델 입력 텐서(H, W, 3)로 정규화."""
        resized = cv2.resize(rgb_array, (self.img_width, self.img_height))
        return resized.astype('float32') / 255.0

    def predict_bytes_batch(self, items, batch_size=32):
        """업로드된 이미지 바이트를 in-memory로 배치 추론.

        items: list[tuple[str, bytes]] — (filename, raw_bytes)
        반환: list[dict] — 입력 순서를 보존하고, 실패 항목도 error로 표시.
        """
        results = [None] * len(items)

        if self.model is None:
            for i, (filename, _) in enumerate(items):
                results[i] = {
                    'index': i,
                    'filename': filename,
                    'status': 'error',
                    'error': 'model_not_loaded',
                }
            return results

        processed = []  # list[tuple[int, np.ndarray]]
        for i, (filename, data) in enumerate(items):
            try:
                with Image.open(BytesIO(data)) as im:
                    im.verify()
                with Image.open(BytesIO(data)) as im:
                    rgb = np.asarray(im.convert('RGB'))
                tensor = self._preprocess_ndarray(rgb)
                processed.append((i, tensor))
            except UnidentifiedImageError:
                results[i] = {
                    'index': i,
                    'filename': filename,
                    'status': 'error',
                    'error': 'unidentified_image',
                }
            except Exception as exc:
                results[i] = {
                    'index': i,
                    'filename': filename,
                    'status': 'error',
                    'error': f'preprocess_failed:{type(exc).__name__}',
                }

        for start in range(0, len(processed), batch_size):
            chunk = processed[start:start + batch_size]
            batch_array = np.stack([tensor for _, tensor in chunk], axis=0)
            probs = self.model.predict(batch_array, verbose=0).flatten()
            for (idx, _), prob in zip(chunk, probs):
                score = float(prob)
                has_crack = score > self.threshold
                results[idx] = {
                    'index': idx,
                    'filename': items[idx][0],
                    'status': 'ok',
                    'data': {
                        'label': 'crack' if has_crack else 'no_crack',
                        'has_crack': has_crack,
                        'raw_score': score,
                        'confidence': score if has_crack else 1.0 - score,
                        'threshold_used': float(self.threshold),
                    },
                }

        return results

    def predict_from_directory(self, directory_path, file_extensions=('.jpg', '.jpeg', '.png')):
        """디렉토리 내 모든 이미지 예측"""
        image_paths = []

        for file_name in os.listdir(directory_path):
            if file_name.lower().endswith(file_extensions):
                image_paths.append(os.path.join(directory_path, file_name))

        if not image_paths:
            print(f"디렉토리에서 이미지 파일을 찾을 수 없습니다: {directory_path}")
            return []

        print(f"{len(image_paths)}개의 이미지를 처리합니다...")
        results = self.predict_batch_images(image_paths)

        # 결과 요약
        crack_count = sum(1 for r in results if r['prediction'] == '균열 있음')
        total_count = len(results)

        print(f"\n=== 예측 결과 요약 ===")
        print(f"전체 이미지: {total_count}개")
        print(f"균열 감지: {crack_count}개")
        print(f"균열 없음: {total_count - crack_count}개")
        print(f"균열 비율: {crack_count / total_count * 100:.1f}%")

        return results

    def visualize_single_prediction(self, image_path, save_path=None):
        """단일 이미지 예측 결과 시각화"""
        result = self.predict_single_image(image_path)
        if result is None:
            return

        # 원본 이미지 로드
        img = plt.imread(image_path)

        fig = plt.figure(figsize=(12, 6))

        # 원본 이미지
        plt.subplot(1, 2, 1)
        plt.imshow(img)
        plt.title('원본 이미지')
        plt.axis('off')

        # 예측 결과
        plt.subplot(1, 2, 2)
        plt.imshow(img)

        color = 'red' if result['prediction'] == '균열 있음' else 'green'
        title_text = f"예측: {result['prediction']}\n신뢰도: {result['confidence']:.2%}\n원점수: {result['raw_score']:.3f}"

        plt.title(title_text, color=color, fontsize=12, fontweight='bold')
        plt.axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"결과가 {save_path}에 저장되었습니다.")

        plt.show()
        plt.close(fig)
        return result

    def visualize_batch_predictions(self, image_paths, max_display=12):
        """여러 이미지 예측 결과 시각화"""
        results = self.predict_batch_images(image_paths[:max_display])

        if not results:
            print("예측할 수 있는 이미지가 없습니다.")
            return

        # 그리드 크기 계산
        n_images = len(results)
        cols = 4
        rows = (n_images + cols - 1) // cols

        fig = plt.figure(figsize=(16, 4 * rows))

        for i, result in enumerate(results):
            plt.subplot(rows, cols, i + 1)

            # 이미지 로드 및 표시
            img = plt.imread(result['image_path'])
            plt.imshow(img)

            # 제목 설정
            color = 'red' if result['prediction'] == '균열 있음' else 'green'
            file_name = os.path.basename(result['image_path'])
            title = f"{file_name}\n{result['prediction']}\n신뢰도: {result['confidence']:.1%}"

            plt.title(title, color=color, fontsize=10)
            plt.axis('off')

        plt.tight_layout()
        plt.show()
        plt.close(fig)

        return results

    def create_detection_report(self, results, save_path=None):
        """탐지 결과 보고서 생성"""
        if not results:
            print("보고서를 생성할 결과가 없습니다.")
            return

        # 통계 계산
        total_images = len(results)
        crack_images = [r for r in results if r['prediction'] == '균열 있음']
        no_crack_images = [r for r in results if r['prediction'] == '균열 없음']

        crack_count = len(crack_images)
        no_crack_count = len(no_crack_images)

        # 신뢰도 통계
        crack_confidences = [r['confidence'] for r in crack_images] if crack_images else [0]
        no_crack_confidences = [r['confidence'] for r in no_crack_images] if no_crack_images else [0]

        # 보고서 생성
        report = f"""
=== 콘크리트 균열 탐지 보고서 ===

1. 전체 통계
   - 총 분석 이미지: {total_images}개
   - 균열 감지: {crack_count}개 ({crack_count / total_images * 100:.1f}%)
   - 균열 없음: {no_crack_count}개 ({no_crack_count / total_images * 100:.1f}%)

2. 신뢰도 분석
   - 균열 있음 - 평균 신뢰도: {np.mean(crack_confidences):.1%}
   - 균열 있음 - 최대 신뢰도: {max(crack_confidences):.1%}
   - 균열 있음 - 최소 신뢰도: {min(crack_confidences):.1%}

   - 균열 없음 - 평균 신뢰도: {np.mean(no_crack_confidences):.1%}
   - 균열 없음 - 최대 신뢰도: {max(no_crack_confidences):.1%}
   - 균열 없음 - 최소 신뢰도: {min(no_crack_confidences):.1%}

3. 사용된 설정
   - 임계값: {self.threshold}
   - 이미지 크기: {self.img_height}x{self.img_width}

4. 균열이 감지된 이미지들
"""

        for i, result in enumerate(crack_images, 1):
            file_name = os.path.basename(result['image_path'])
            report += f"   {i}. {file_name} (신뢰도: {result['confidence']:.1%})\n"

        if not crack_images:
            report += "   - 균열이 감지된 이미지가 없습니다.\n"

        print(report)

        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report)
            print(f"\n보고서가 {save_path}에 저장되었습니다.")

        return report

    def set_threshold(self, new_threshold):
        """임계값 변경"""
        if 0 <= new_threshold <= 1:
            self.threshold = new_threshold
            print(f"임계값이 {new_threshold}로 변경되었습니다.")
        else:
            print("임계값은 0과 1 사이의 값이어야 합니다.")

    def compare_thresholds(self, image_paths, thresholds=[0.3, 0.5, 0.7, 0.9]):
        """다양한 임계값으로 예측 비교"""
        if not image_paths:
            print("비교할 이미지가 없습니다.")
            return

        original_threshold = self.threshold
        results_by_threshold = {}

        for threshold in thresholds:
            self.threshold = threshold
            results = self.predict_batch_images(image_paths)
            crack_count = sum(1 for r in results if r['prediction'] == '균열 있음')
            results_by_threshold[threshold] = {
                'crack_count': crack_count,
                'total_count': len(results),
                'crack_percentage': crack_count / len(results) * 100
            }

        # 결과 표시
        print("=== 임계값별 결과 비교 ===")
        print(f"{'임계값':<8} {'균열 감지':<8} {'전체':<8} {'비율':<8}")
        print("-" * 35)

        for threshold in thresholds:
            result = results_by_threshold[threshold]
            print(
                f"{threshold:<8.1f} {result['crack_count']:<8d} {result['total_count']:<8d} {result['crack_percentage']:<8.1f}%")

        # 그래프로 시각화
        fig = plt.figure(figsize=(10, 6))

        crack_counts = [results_by_threshold[t]['crack_count'] for t in thresholds]
        crack_percentages = [results_by_threshold[t]['crack_percentage'] for t in thresholds]

        plt.subplot(1, 2, 1)
        plt.bar(thresholds, crack_counts)
        plt.xlabel('Threshold')
        plt.ylabel('Crack Count')
        plt.title('균열 감지 개수 vs Threshold')
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.plot(thresholds, crack_percentages, 'o-', linewidth=2, markersize=8)
        plt.xlabel('Threshold')
        plt.ylabel('Crack Percentage (%)')
        plt.title('균열 감지 비율 vs Threshold')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()
        plt.close(fig)

        # 원래 임계값 복원
        self.threshold = original_threshold

        return results_by_threshold

    def process_video(self, video_path, output_path=None, skip_frames=30):
        """비디오에서 프레임별 균열 탐지"""
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print(f"비디오를 열 수 없습니다: {video_path}")
            return

        # 비디오 정보
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"비디오 정보: {width}x{height}, {fps}fps, {total_frames}프레임")

        # 출력 비디오 설정
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_results = []
        frame_count = 0
        crack_detections = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # 지정된 간격마다 처리
                if frame_count % skip_frames == 0:
                    # 임시 파일로 저장 후 예측
                    temp_path = 'temp_frame.jpg'
                    try:
                        cv2.imwrite(temp_path, frame)

                        result = self.predict_single_image(temp_path)

                        if result:
                            # 결과를 프레임에 표시
                            color = (0, 0, 255) if result['prediction'] == '균열 있음' else (0, 255, 0)
                            text = f"{result['prediction']} ({result['confidence']:.1%})"

                            cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                                        1, color, 2)

                            if result['prediction'] == '균열 있음':
                                crack_detections += 1

                            frame_results.append({
                                'frame': frame_count,
                                'time': frame_count / fps,
                                'prediction': result['prediction'],
                                'confidence': result['confidence']
                            })
                    finally:
                        # 예외 발생 시에도 임시 파일을 반드시 정리
                        if os.path.exists(temp_path):
                            os.remove(temp_path)

                if output_path:
                    out.write(frame)

                frame_count += 1

                if frame_count % 100 == 0:
                    print(f"처리됨: {frame_count}/{total_frames} 프레임")

        finally:
            cap.release()
            if output_path:
                out.release()
            cv2.destroyAllWindows()

        print(f"\n비디오 분석 완료!")
        print(f"분석된 프레임: {len(frame_results)}개")
        print(f"균열 감지된 프레임: {crack_detections}개")
        print(f"균열 감지 비율: {crack_detections / len(frame_results) * 100:.1f}%")

        return frame_results

    def real_time_webcam_detection(self):
        """실시간 웹캠 균열 탐지"""
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("웹캠을 열 수 없습니다.")
            return

        print("실시간 균열 탐지를 시작합니다. 'q'를 눌러 종료하세요.")

        frame_count = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # 5프레임마다 예측 수행 (성능 향상)
                if frame_count % 5 == 0:
                    # 임시 파일로 저장 후 예측
                    temp_path = 'temp_webcam_frame.jpg'
                    try:
                        cv2.imwrite(temp_path, frame)

                        result = self.predict_single_image(temp_path)

                        if result:
                            # 결과를 프레임에 표시
                            color = (0, 0, 255) if result['prediction'] == '균열 있음' else (0, 255, 0)
                            text = f"{result['prediction']} ({result['confidence']:.1%})"

                            cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                                        1, color, 2, cv2.LINE_AA)

                            # 신뢰도 바 표시
                            bar_width = int(300 * result['confidence'])
                            cv2.rectangle(frame, (10, 50), (310, 70), (255, 255, 255), -1)
                            cv2.rectangle(frame, (10, 50), (10 + bar_width, 70), color, -1)
                            cv2.putText(frame, f"Confidence: {result['confidence']:.1%}",
                                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    finally:
                        # 예외 발생 시에도 임시 파일을 반드시 정리
                        if os.path.exists(temp_path):
                            os.remove(temp_path)

                cv2.imshow('Real-time Crack Detection', frame)

                # 'q' 키로 종료
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

                frame_count += 1

        finally:
            cap.release()
            cv2.destroyAllWindows()
            if os.path.exists('temp_webcam_frame.jpg'):
                os.remove('temp_webcam_frame.jpg')

        print("실시간 탐지가 종료되었습니다.")

    def save_predictions_to_csv(self, results, csv_path):
        """예측 결과를 CSV 파일로 저장"""
        import pandas as pd

        if not results:
            print("저장할 결과가 없습니다.")
            return

        # DataFrame 생성
        df = pd.DataFrame(results)

        # 파일명만 추출
        if 'image_path' in df.columns:
            df['filename'] = df['image_path'].apply(lambda x: os.path.basename(x))

        # CSV 저장
        df.to_csv(csv_path, index=False, encoding='utf-8')
        print(f"예측 결과가 {csv_path}에 저장되었습니다.")

        return df