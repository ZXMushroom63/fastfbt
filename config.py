# WEBCAM SETTINGS
SENDRATEMS = 83.33
RES_SCALE = 1.0
CAM_DFOV = 55.0 #diagonal field of view (not horizontal or vertical!)
CAM_ZOFFSET = 3.0

# SOLVER SETTINGS
ENABLE_PRETRAINED_SKELETON = True
PRETRAINED_SKELETON_PATH = "debugging/SKDUMP2.json"
LM_MAX_STEPS = 8

#RTMW3D-Pose settings
RTMW3D_MODEL_VARIANT = "x" #l(large) or x(extra large) are the only variants
RTMW3D_DEVICE = "cuda:0" #0th CUDA enabled device


# YOLO SETTINGS - unused right now
YOLO_USE_FLOAT16 = True
YOLO_WEIGHTS = "yolo26m.pt" #standard yolo26 medium size
# n - nano
# s - small
# m - medium
# l - large
# x - large but with an x


#Potential alternative if pivoting to 2d->3d lifting: https://arxiv.org/html/2612.15952v1 - RF-Keypoint