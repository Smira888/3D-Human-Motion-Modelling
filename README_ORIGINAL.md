# 3D-Human-Motion-Modelling

The goal of this project is to build a pipeline that can take an input (like an image or a text prompt) and produce a 3D human motion sequence.

## Key Steps:
1. Mesh Reconstruction: Estimating the 3D body shape and pose from a single 2D image.
   
   Methodologies:
   
   Lifting-Based Approaches: First, a 2D pose estimator detects the keypoint locations in the image. Then, a second network "lifts" these 2D coordinates to 3D space.
   
   End-to-End Regression: A convolutional neural network (CNN) or a Vision Transformer (ViT), takes the image pixels as input and directly regresses the parameters of a body model like SMPL


3. Motion Prediction: Predicting future body movements based on an initial sequence of poses.

4. Motion Synthesis: Generating novel motions from scratch, for example, from a text description using a diffusion model.

## Architectures that can be used:
ViT, ResNet, Diffusion models(like MDM), UNITY

Datasets:
AMASS, Human3.6M, SMPL

## Further things we can try:
Realtime 3D Motion Reconstruction
Editable motion(inputting a command like "make the jump higher" and getting the edited motion)

## Research Paper References:
https://arxiv.org/abs/2508.10897

https://arxiv.org/pdf/2409.11920

https://arxiv.org/pdf/2405.04771
