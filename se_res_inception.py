import tensorflow as tf
from tensorflow.keras import layers, models

def SE_Block(inputs, reduction=4):
    channels = inputs.shape[-1]
    x = layers.GlobalAveragePooling1D()(inputs)
    x = layers.Dense(channels // reduction, activation='relu')(x)
    x = layers.Dense(channels, activation='sigmoid')(x)
    x_out = layers.Multiply()([inputs, x])
    return x_out
def Inception_Module(inputs, d_model):
    dim = d_model // 4
    
    bottleneck = layers.Conv1D(dim, kernel_size=1, padding='same')(inputs)
    p1 = layers.MaxPooling1D(pool_size=3, strides=1, padding='same')(inputs)
    p1 = layers.Conv1D(dim, kernel_size=1, padding='same')(p1)
    p2 = layers.Conv1D(dim, kernel_size=3, padding='same')(bottleneck)
    p3 = layers.Conv1D(dim, kernel_size=5, padding='same')(bottleneck)
    p4 = layers.Conv1D(dim, kernel_size=7, padding='same')(bottleneck)
    
    x_out = layers.Concatenate()([p1, p2, p3, p4])
    x_out = layers.ReLU()(x_out)
    return x_out

def Proposed_Model(input_shape, num_classes=5):
    inputs = tf.keras.Input(shape=input_shape)

    x = layers.Conv1D(filters=8, kernel_size=11, strides=2, padding='same')(inputs)
    x = layers.ReLU()(x)
    
    for d in [8, 16, 32]:
        shortcut = layers.Conv1D(filters=d, kernel_size=1, padding='same')(x)
        x = Inception_Module(x, d)
        x = Inception_Module(x, d)
        x = SE_Block(x)
        x = layers.Add()([x, shortcut])
        x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.GlobalAveragePooling1D()(x)
    outputs = layers.Dense(num_classes, activation='softmax', dtype='float32')(x) 
    model = models.Model(inputs=inputs, outputs=outputs, name="Proposed_Inception_SE_Model")
    return model


if __name__ == '__main__':
    SIGNAL_LENGTH = 320 
    NUM_CLASSES = 5
    model = Proposed_Model(input_shape=(SIGNAL_LENGTH, 1), num_classes=NUM_CLASSES)
    
    model.build((None, SIGNAL_LENGTH, 1))
    model.summary()

