# WEBCAM SETTINGS
SENDRATEMS = 83.33
RES_SCALE = 1.0
CAM_DFOV = 55.0 #diagonal field of view (not horizontal or vertical!)
CAM_ZOFFSET = 3.0

# SOLVER SETTINGS - enhances quality a lot, but slow
ENABLE_PRETRAINED_SKELETON = True
PRETRAINED_SKELETON_PATH = "debugging/SKDUMP2.json"
LM_MAX_STEPS = 3

#RTMW3D-Pose settings
RTMW3D_MODEL_VARIANT = "l" #l(large) or x(extra large) are the only variants
RTMW3D_DEVICE = "cuda:0" #0th CUDA enabled device


# YOLO SETTINGS - unused right now
YOLO_USE_FLOAT16 = True
YOLO_WEIGHTS = "yolo26m-depth.pt" #depth estimation yolo26 medium size
# n - nano
# s - small
# m - medium
# l - large
# x - large but with an x


#Potential alternative if pivoting to 2d->3d lifting: https://arxiv.org/html/2612.15952v1 - RF-Keypoint

# musings
# I could pivot from RTMW3D, which seems like a good idea considering how terrible it is at depth
# my options:
# 1. finish an mvp using RTMW3D
# 2. use a 2d model (like COCO133 RF-Keypoint) and monocular depth estimation to keep things on a single webcam
# 3. bite the bullet and succumb to the way everyone else does it and add multiwebcam support