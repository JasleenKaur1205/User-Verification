import tensorflow.keras.backend as K
from keras.utils import register_keras_serializable

@register_keras_serializable()
def euclidean_distance(vectors):
    x, y = vectors
    sum_square = K.sum(K.square(x - y), axis=1, keepdims=True)
    return K.sqrt(K.maximum(sum_square, K.epsilon()))
