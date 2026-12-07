# Environment used for release checks

The package runs from the repository root. Create an environment with `python -m venv .venv`; activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell. Install through that interpreter with `python -m pip`.

| Component | Version used for offline checks on Windows |
| --- | --- |
| Python | 3.12.3 |
| NumPy | 1.26.4 |
| SciPy | 1.17.1 |
| Matplotlib | 3.10.8 |
| opencv-contrib-python | 4.10.0.84 |
| PyTorch / torchvision | 2.10.0+cu130 / 0.25.0+cu130; checks ran on CPU |

The requirements specify direct dependencies. The table describes a tested environment, not a lockfile for every OS, accelerator, package index or historical training run. Use compatible torch and torchvision builds for your platform. Use one OpenCV distribution that exposes `cv2.optflow`; installing multiple OpenCV wheels into the same environment can select the wrong module. Both release-file verification and the seed-based Table III check use only the Python standard library. The empirical figure script (`scripts/reproduce_paper_figures.py`) uses NumPy, SciPy and Matplotlib and does not import PyTorch or OpenCV.

The CPU extraction option uses one OpenCV thread and disables OpenCL. Its event timer covers supplied geometry, frame decoding, warping and flow extraction. Landmark detection and archive writing are excluded. It should not be used as a replacement for the paper's original full-pipeline timing measurements.
