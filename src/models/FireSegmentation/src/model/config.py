from easydict import EasyDict as edict
import numpy as np

C = edict()
config = C
cfg = C

# Model configuration
C.num_classes = 2
C.image_mean = np.array([0.485, 0.456, 0.406, 0.5])
C.image_std = np.array([0.229, 0.224, 0.225, 0.25])
C.image_width = 1280
C.image_height = 720
