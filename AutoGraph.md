## Why do we need graphs in TensorFlow? 
Graphs는 (공통의 sub-expressions을 제거하거나 kernel fusing을 하는 등의) 모든 종류의 최적화를 할 수 있게 합니다. 또한 graphs는 계산에 대한 platform-independent 모델을 만들기 때문에, 모든 종류의 환경에서의 distributed training과 deployment를 단순화합니다. 이것은 특히 multiple GPU나 TPU에서 distributed training이나 TensorFlow Lite를 이용하여 mobile이나 IoT과 같은 다른 platform에서 모델을 deploy할 때에 중요합니다.

