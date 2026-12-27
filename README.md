# fastfbt
work in progress, don't expect anything yet!

blender addon for CUDA on windows+linux that uses YOLO26+SAM3D-Body to inject webcam streams directly into keyframes. realtime not supported due to my hardware being physically not capable

planned supported features (base):
- [ ] customiseable countdown before recording
- [ ] orientation remapping 
  - (forward at start of recording is the same as the forward of the rootbone)
- [ ] bidirectional temporal smoothing for 3D pose
- [ ] joint/bone mapping w/ presets
  - ie: map a 177-keypoint human skeleton to a smaller or larger model
- [ ] bone masking in webui
  - ie: only insert keyframes for the torso + arms, etc. allows for iteration
- [ ] auto-open webgui on launch

future:
- [ ] WebUI redesign + actual stylesheet
- [ ] speed multiplier for recording
  - ie: get less noisy animations by recording at half speed
- [ ] keyframe downsampling
  - only insert keyframes on large movements
- [ ] SUPERHOT mode
  - only moves keyframes forward in time as you move, with customiseable sensitivity
- [ ] facial features mapping via standard VRChat shape keys
  - its a good standard and a lot of models use it

### models used
- YOLO26 standard
  - their pose model isn't detailed enough (17 2D keypoin)