# Third-party acknowledgments

The 28×28 multi-ROI pyramid baseline (Zhang et al., ICCV 2025) and its exploratory signed-flow and macro-AU training recipes are not distributed in this repository; only its aggregate evaluation results are included under `results/` for figure and table verification.

ResNet-18 is constructed using torchvision. The shallow three-stream comparator follows the architecture described by Liong et al. (FG 2019), with two phases as specified in this study. PyTorch, torchvision, OpenCV, NumPy, SciPy and Matplotlib are installed as dependencies, not vendored. No third-party pretrained weights are bundled. A result row for a published comparator does not imply that its code or weights are distributed here.

The study adapters for HTNet, AMNet-OF, and DVAW-MC load separately obtained upstream modules. Their repositories, commit identifiers, normalized file hashes, and the benchmark-specific changes are documented in the [comparator guide](docs/COMPARATORS.md) and machine-readable configuration. FeatRef is our implementation of the paper specification. No license in this release grants rights to the separately obtained modules.
