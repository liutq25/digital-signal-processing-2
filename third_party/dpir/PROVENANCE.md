# DRUNet attribution

Source: https://github.com/cszn/DPIR (downloaded 2026-09-14).
Files: network_unet.py, basicblock.py, LICENSE, main_download_pretrained_models.py.
Only the basicblock import in network_unet.py was changed to a relative import.
The MIT license is included in LICENSE.
Weights: https://github.com/cszn/KAIR/releases/download/v1.0/drunet_color.pth

Kai Zhang et al., “Plug-and-Play Image Restoration with Deep Denoiser Prior,”
IEEE TPAMI 44(10), 6360–6376, 2022; https://arxiv.org/abs/2008.13751.

This project uses the authors' pretrained CNN. It does not claim to have trained
DRUNet or invented its architecture. The Fourier detector, evaluation pipeline,
and demonstration integration are local course-project work.
