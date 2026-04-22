# evaluator.py
# 모델 평가 및 성능 측정

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve
)
import tensorflow as tf


class ModelEvaluator:
    def __init__(self, model):
        self.model = model

    def evaluate_model(self, test_generator, plot_results=True, threshold=0.5):
        """모델 종합 평가"""
        print(f"모델 평가를 시작합니다... (threshold={threshold})")

        # 예측 수행
        predictions = self.model.predict(test_generator)
        y_pred_prob = predictions.flatten()
        y_pred = (y_pred_prob > threshold).astype(int)
        y_true = test_generator.classes

        # 기본 메트릭 계산
        results = self._calculate_metrics(y_true, y_pred, y_pred_prob)

        # 결과 출력
        print("\n=== 모델 성능 평가 결과 ===")
        print(f"정확도 (Accuracy): {results['accuracy']:.4f}")
        print(f"정밀도 (Precision): {results['precision']:.4f}")
        print(f"재현율 (Recall): {results['recall']:.4f}")
        print(f"F1-Score: {results['f1_score']:.4f}")
        print(f"AUC-ROC: {results['auc_roc']:.4f}")
        print(f"AUC-PR: {results['auc_pr']:.4f}")

        # 분류 보고서
        print("\n=== 상세 분류 보고서 ===")
        print(classification_report(y_true, y_pred,
                                    target_names=['균열 없음', '균열 있음']))

        if plot_results:
            self._plot_evaluation_results(y_true, y_pred, y_pred_prob, results)

        return results

    def _calculate_metrics(self, y_true, y_pred, y_pred_prob):
        """성능 메트릭 계산"""
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

        # 기본 메트릭
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)

        # ROC-AUC
        fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
        auc_roc = auc(fpr, tpr)

        # Precision-Recall AUC
        precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_pred_prob)
        auc_pr = auc(recall_curve, precision_curve)

        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc_roc': auc_roc,
            'auc_pr': auc_pr,
            'fpr': fpr,
            'tpr': tpr,
            'precision_curve': precision_curve,
            'recall_curve': recall_curve
        }

    def _plot_evaluation_results(self, y_true, y_pred, y_pred_prob, results):
        """평가 결과 시각화"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # 1. Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
                    xticklabels=['균열 없음', '균열 있음'],
                    yticklabels=['균열 없음', '균열 있음'])
        axes[0, 0].set_title('Confusion Matrix')
        axes[0, 0].set_xlabel('예측')
        axes[0, 0].set_ylabel('실제')

        # 2. ROC Curve
        axes[0, 1].plot(results['fpr'], results['tpr'],
                        label=f'ROC Curve (AUC = {results["auc_roc"]:.3f})')
        axes[0, 1].plot([0, 1], [0, 1], 'k--')
        axes[0, 1].set_xlabel('False Positive Rate')
        axes[0, 1].set_ylabel('True Positive Rate')
        axes[0, 1].set_title('ROC Curve')
        axes[0, 1].legend()
        axes[0, 1].grid(True)

        # 3. Precision-Recall Curve
        axes[1, 0].plot(results['recall_curve'], results['precision_curve'],
                        label=f'PR Curve (AUC = {results["auc_pr"]:.3f})')
        axes[1, 0].set_xlabel('Recall')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].set_title('Precision-Recall Curve')
        axes[1, 0].legend()
        axes[1, 0].grid(True)

        # 4. Prediction Distribution
        axes[1, 1].hist(y_pred_prob[y_true == 0], alpha=0.5, label='No Crack', bins=30)
        axes[1, 1].hist(y_pred_prob[y_true == 1], alpha=0.5, label='With Crack', bins=30)
        axes[1, 1].axvline(x=0.5, color='red', linestyle='--', label='Threshold = 0.5')
        axes[1, 1].set_xlabel('Prediction Probability')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('Prediction Distribution')
        axes[1, 1].legend()
        axes[1, 1].grid(True)

        plt.tight_layout()
        plt.show()
        plt.close(fig)

    def plot_training_history(self, history):
        """훈련 과정 시각화"""
        if history is None:
            print("훈련 히스토리가 없습니다.")
            return

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Accuracy
        if 'accuracy' in history.history:
            axes[0, 0].plot(history.history['accuracy'], label='Training Accuracy')
            axes[0, 0].plot(history.history['val_accuracy'], label='Validation Accuracy')
            axes[0, 0].set_title('Model Accuracy')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Accuracy')
            axes[0, 0].legend()
            axes[0, 0].grid(True)

        # Loss
        if 'loss' in history.history:
            axes[0, 1].plot(history.history['loss'], label='Training Loss')
            axes[0, 1].plot(history.history['val_loss'], label='Validation Loss')
            axes[0, 1].set_title('Model Loss')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Loss')
            axes[0, 1].legend()
            axes[0, 1].grid(True)

        # Precision
        if 'precision' in history.history:
            axes[1, 0].plot(history.history['precision'], label='Training Precision')
            axes[1, 0].plot(history.history['val_precision'], label='Validation Precision')
            axes[1, 0].set_title('Model Precision')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Precision')
            axes[1, 0].legend()
            axes[1, 0].grid(True)

        # Recall
        if 'recall' in history.history:
            axes[1, 1].plot(history.history['recall'], label='Training Recall')
            axes[1, 1].plot(history.history['val_recall'], label='Validation Recall')
            axes[1, 1].set_title('Model Recall')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Recall')
            axes[1, 1].legend()
            axes[1, 1].grid(True)

        plt.tight_layout()
        plt.show()
        plt.close(fig)

    def analyze_misclassified_samples(self, test_generator, num_samples=10, threshold=0.5):
        """오분류 샘플 분석

        호출 전후로 test_generator를 reset하여 외부 호출자의 이터레이션 상태에
        영향을 주지 않는다. 이전 구현은 배치 인덱스를 누적 이동시켜 잘못된 샘플을
        가져오는 버그가 있었다.
        """
        # 예측 수행
        test_generator.reset()
        predictions = self.model.predict(test_generator)
        y_pred_prob = predictions.flatten()
        y_pred = (y_pred_prob > threshold).astype(int)
        y_true = test_generator.classes

        # 오분류된 인덱스 찾기
        misclassified_idx = np.where(y_pred != y_true)[0]

        if len(misclassified_idx) == 0:
            print("오분류된 샘플이 없습니다!")
            return

        print(f"총 {len(misclassified_idx)}개의 오분류 샘플을 찾았습니다.")

        # 랜덤하게 샘플 선택
        sample_idx = np.random.choice(misclassified_idx,
                                      min(num_samples, len(misclassified_idx)),
                                      replace=False)

        # 선택된 샘플이 포함된 배치들만 한 번씩 순회하여 수집
        needed_batches = {idx // test_generator.batch_size for idx in sample_idx}
        max_batch = max(needed_batches)

        test_generator.reset()
        collected = {}  # idx -> image array
        for batch_i in range(max_batch + 1):
            batch_x, _ = next(test_generator)
            if batch_i not in needed_batches:
                continue
            for idx in sample_idx:
                if idx // test_generator.batch_size == batch_i:
                    collected[int(idx)] = batch_x[idx % test_generator.batch_size]

        # 시각화
        fig, axes = plt.subplots(2, 5, figsize=(20, 8))
        axes = axes.flatten()

        for i, idx in enumerate(sample_idx):
            if i >= 10:
                break

            img = collected[int(idx)]
            true_label = "균열 있음" if y_true[idx] == 1 else "균열 없음"
            pred_label = "균열 있음" if y_pred[idx] == 1 else "균열 없음"
            confidence = y_pred_prob[idx]

            axes[i].imshow(img)
            axes[i].set_title(f"실제: {true_label}\n예측: {pred_label}\n신뢰도: {confidence:.3f}")
            axes[i].axis('off')

        for i in range(len(sample_idx), 10):
            axes[i].axis('off')

        plt.tight_layout()
        plt.show()
        plt.close(fig)

        test_generator.reset()

    def threshold_analysis(self, test_generator, thresholds=None):
        """다양한 threshold에 대한 성능 분석"""
        if thresholds is None:
            thresholds = np.arange(0.1, 1.0, 0.1)

        # 예측 수행
        predictions = self.model.predict(test_generator)
        y_pred_prob = predictions.flatten()
        y_true = test_generator.classes

        results = []
        for threshold in thresholds:
            y_pred = (y_pred_prob > threshold).astype(int)

            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

            accuracy = accuracy_score(y_true, y_pred)
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)

            results.append({
                'threshold': threshold,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1
            })

        # 결과 시각화
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        fig = plt.figure(figsize=(12, 8))

        for metric in metrics:
            values = [r[metric] for r in results]
            plt.plot(thresholds, values, marker='o', label=metric.replace('_', ' ').title())

        plt.xlabel('Threshold')
        plt.ylabel('Score')
        plt.title('Performance vs Threshold')
        plt.legend()
        plt.grid(True)
        plt.show()
        plt.close(fig)

        # 최적 threshold 찾기
        f1_scores = [r['f1_score'] for r in results]
        best_idx = np.argmax(f1_scores)
        best_threshold = thresholds[best_idx]

        print(f"최적 Threshold: {best_threshold:.2f}")
        print(f"최적 F1-Score: {f1_scores[best_idx]:.4f}")

        return results, best_threshold

    def class_activation_mapping(self, image_path, target_layer_name=None):
        """Grad-CAM을 사용한 클래스 활성화 맵 생성"""
        try:
            from tensorflow.keras.preprocessing import image as keras_image

            # 이미지 전처리
            img = keras_image.load_img(image_path, target_size=(227, 227))
            img_array = keras_image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = img_array / 255.0

            # 마지막 Conv 레이어 찾기
            if target_layer_name is None:
                for layer in reversed(self.model.layers):
                    if len(layer.output_shape) == 4:  # Conv layer
                        target_layer_name = layer.name
                        break

            if target_layer_name is None:
                print("Conv 레이어를 찾을 수 없습니다.")
                return

            # Grad-CAM 모델 생성
            grad_model = tf.keras.models.Model(
                [self.model.inputs],
                [self.model.get_layer(target_layer_name).output, self.model.output]
            )

            # Gradient 계산
            with tf.GradientTape() as tape:
                conv_outputs, predictions = grad_model(img_array)
                loss = predictions[:, 0]

            grads = tape.gradient(loss, conv_outputs)
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

            conv_outputs = conv_outputs[0]
            heatmap = tf.reduce_mean(tf.multiply(pooled_grads, conv_outputs), axis=-1)
            heatmap = np.maximum(heatmap, 0)
            heatmap /= np.max(heatmap)

            # 결과 시각화
            import cv2

            fig, axes = plt.subplots(1, 3, figsize=(15, 5))

            # 원본 이미지
            axes[0].imshow(img)
            axes[0].set_title('Original Image')
            axes[0].axis('off')

            # 히트맵
            axes[1].imshow(heatmap, cmap='jet')
            axes[1].set_title('Class Activation Map')
            axes[1].axis('off')

            # 오버레이
            heatmap_resized = cv2.resize(heatmap, (227, 227))
            overlay = np.uint8(255 * heatmap_resized)
            overlay = cv2.applyColorMap(overlay, cv2.COLORMAP_JET)
            overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

            original = np.array(img)
            superimposed = overlay * 0.6 + original * 0.4

            axes[2].imshow(superimposed.astype(np.uint8))
            axes[2].set_title('Overlay')
            axes[2].axis('off')

            plt.tight_layout()
            plt.show()
            plt.close(fig)

            return heatmap

        except Exception as e:
            print(f"Grad-CAM 생성 중 오류 발생: {e}")
            return None