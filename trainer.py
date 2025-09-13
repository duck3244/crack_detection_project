# trainer.py
# 모델 훈련 및 콜백 관리

import tensorflow as tf
from tensorflow import keras
import os
import datetime

class ModelTrainer:
    def __init__(self, model):
        self.model = model
        self.history = None
        self.callbacks = []
        
    def setup_callbacks(self, model_save_path='models', log_dir='logs',
                       early_stopping=True, reduce_lr=True, 
                       model_checkpoint=True, tensorboard=True):
        """콜백 설정"""
        callbacks = []
        
        # Early Stopping
        if early_stopping:
            early_stopping_cb = keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True,
                verbose=1
            )
            callbacks.append(early_stopping_cb)
        
        # Learning Rate Reduction
        if reduce_lr:
            reduce_lr_cb = keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=0.00001,
                verbose=1
            )
            callbacks.append(reduce_lr_cb)
        
        # Model Checkpoint
        if model_checkpoint:
            os.makedirs(model_save_path, exist_ok=True)
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            checkpoint_path = os.path.join(model_save_path, f'best_model_{timestamp}.h5')
            
            checkpoint_cb = keras.callbacks.ModelCheckpoint(
                filepath=checkpoint_path,
                monitor='val_accuracy',
                save_best_only=True,
                save_weights_only=False,
                mode='max',
                verbose=1
            )
            callbacks.append(checkpoint_cb)
        
        # TensorBoard
        if tensorboard:
            os.makedirs(log_dir, exist_ok=True)
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            log_path = os.path.join(log_dir, f'training_{timestamp}')
            
            tensorboard_cb = keras.callbacks.TensorBoard(
                log_dir=log_path,
                histogram_freq=1,
                write_graph=True,
                write_images=True,
                update_freq='epoch'
            )
            callbacks.append(tensorboard_cb)
        
        # Custom Learning Rate Scheduler
        def scheduler(epoch, lr):
            if epoch < 10:
                return lr
            else:
                return lr * tf.math.exp(-0.1)
        
        lr_scheduler = keras.callbacks.LearningRateScheduler(scheduler, verbose=1)
        callbacks.append(lr_scheduler)
        
        self.callbacks = callbacks
        return callbacks
    
    def train(self, train_generator, validation_generator, epochs=50,
              verbose=1, class_weight=None):
        """모델 훈련"""
        if not self.callbacks:
            print("콜백이 설정되지 않았습니다. 기본 콜백을 설정합니다.")
            self.setup_callbacks()
        
        # 클래스 불균형 처리를 위한 가중치 계산
        if class_weight is None:
            # 자동으로 클래스 가중치 계산
            total_samples = train_generator.samples
            class_counts = {}
            
            for class_name, class_idx in train_generator.class_indices.items():
                class_path = os.path.join(train_generator.directory, class_name)
                class_counts[class_idx] = len(os.listdir(class_path))
            
            max_count = max(class_counts.values())
            class_weight = {class_idx: max_count / count 
                          for class_idx, count in class_counts.items()}
            
            print(f"계산된 클래스 가중치: {class_weight}")
        
        print("모델 훈련을 시작합니다...")
        print(f"훈련 샘플: {train_generator.samples}")
        print(f"검증 샘플: {validation_generator.samples}")
        print(f"에포크: {epochs}")
        
        self.history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=validation_generator,
            callbacks=self.callbacks,
            class_weight=class_weight,
            verbose=verbose
        )
        
        print("훈련이 완료되었습니다!")
        return self.history
    
    def train_with_fine_tuning(self, train_generator, validation_generator,
                              epochs_initial=30, epochs_fine_tune=20,
                              fine_tune_from_layer=100):
        """전이 학습 + Fine Tuning"""
        print("=== 초기 훈련 단계 ===")
        
        # 1단계: 기본 모델 고정하고 훈련
        if hasattr(self.model, 'layers') and len(self.model.layers) > 0:
            # 기본 모델 찾기 (일반적으로 첫 번째 레이어)
            base_model = None
            for layer in self.model.layers:
                if hasattr(layer, 'trainable') and hasattr(layer, 'layers'):
                    base_model = layer
                    break
            
            if base_model is not None:
                base_model.trainable = False
                
                # 모델 재컴파일
                self.model.compile(
                    optimizer=keras.optimizers.Adam(learning_rate=0.001),
                    loss='binary_crossentropy',
                    metrics=['accuracy', 'precision', 'recall']
                )
        
        # 초기 훈련
        history1 = self.train(train_generator, validation_generator, 
                             epochs=epochs_initial)
        
        print("\n=== Fine-tuning 단계 ===")
        
        # 2단계: 일부 레이어 언프리즈하고 Fine-tuning
        if base_model is not None:
            base_model.trainable = True
            
            # 특정 레이어부터 trainable하게 설정
            for layer in base_model.layers[:fine_tune_from_layer]:
                layer.trainable = False
            
            # 낮은 학습률로 재컴파일
            self.model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=0.0001),
                loss='binary_crossentropy',
                metrics=['accuracy', 'precision', 'recall']
            )
        
        # Fine-tuning 훈련
        history2 = self.model.fit(
            train_generator,
            epochs=epochs_fine_tune,
            validation_data=validation_generator,
            callbacks=self.callbacks,
            verbose=1
        )
        
        # 히스토리 합치기
        combined_history = {}
        for key in history1.history.keys():
            combined_history[key] = history1.history[key] + history2.history[key]
        
        # 더미 히스토리 객체 생성
        class CombinedHistory:
            def __init__(self, history_dict):
                self.history = history_dict
        
        self.history = CombinedHistory(combined_history)
        
        print("Fine-tuning이 완료되었습니다!")
        return self.history
    
    def get_training_history(self):
        """훈련 히스토리 반환"""
        return self.history
    
    def save_training_results(self, save_dir='training_results'):
        """훈련 결과 저장"""
        if self.history is None:
            print("훈련 히스토리가 없습니다.")
            return
        
        os.makedirs(save_dir, exist_ok=True)
        
        # 히스토리를 numpy 배열로 저장
        import numpy as np
        
        history_dict = {}
        for key, values in self.history.history.items():
            history_dict[key] = np.array(values)
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        history_path = os.path.join(save_dir, f'training_history_{timestamp}.npz')
        
        np.savez(history_path, **history_dict)
        print(f"훈련 히스토리가 {history_path}에 저장되었습니다.")
        
        # 최종 모델도 저장
        model_path = os.path.join(save_dir, f'final_model_{timestamp}.h5')
        self.model.save(model_path)
        print(f"최종 모델이 {model_path}에 저장되었습니다.")
    
    def resume_training(self, train_generator, validation_generator, 
                       additional_epochs=10):
        """훈련 재개"""
        if self.history is None:
            print("이전 훈련 히스토리가 없습니다. 새로운 훈련을 시작합니다.")
            return self.train(train_generator, validation_generator, additional_epochs)
        
        print(f"훈련을 {additional_epochs} 에포크 더 진행합니다...")
        
        # 기존 에포크 수 계산
        initial_epoch = len(self.history.history['loss'])
        
        # 추가 훈련
        additional_history = self.model.fit(
            train_generator,
            epochs=initial_epoch + additional_epochs,
            initial_epoch=initial_epoch,
            validation_data=validation_generator,
            callbacks=self.callbacks,
            verbose=1
        )
        
        # 히스토리 합치기
        for key in self.history.history.keys():
            if key in additional_history.history:
                self.history.history[key].extend(additional_history.history[key])
        
        print("추가 훈련이 완료되었습니다!")
        return self.history