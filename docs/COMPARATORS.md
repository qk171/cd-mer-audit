# Published-model comparators

The four adapters implement the comparisons in the manuscript. Three load pinned upstream modules locally; FeatRef is the study's PyTorch implementation of the published specification. The adapters require no changes to upstream files or pretrained weights. Models from third-party repositories remain subject to their own terms. Our repository does not redistribute them.

| Comparator | Upstream repository and commit | Active component |
| --- | --- | --- |
| HTNet | `wangzhifengharrison/HTNet` `91cf4bda0a2db50d638d46c04c5d7cf3b602d446` | `Model.py:HTNet`; official architecture, 139,582,982 parameters. Constructor uses 28-pixel inputs, patch size 7, dimension 256, three heads, three hierarchies and repeats `(2,2,10)`. |
| AMNet-OF | `yilin-succeed/amnet-jcrq2` `e43af869690d534346aaf4c711a6c639b815f8e6` | `CA_block.py:resnet18_pos_attention`. The wrapper takes only optical flow, adds a 2-to-180 stride-2 convolution, batch normalization and ReLU, removes the upstream unused ImageNet `fc`, and flattens the native `512 x 7 x 7` feature map into three logits; 2,602,531 active parameters. No RGB branch. |
| DVAW-MC | `cszyzhang/DVAW` `9e5e5a20d3e907e46981d2b6889acb63347fd07f` | `model/motion_classifier.py:MotionClassifier`, with three input and three output channels/classes, 907 parameters. No second view or other DVAW components. |
| FeatRef | No upstream checkout. Zhou et al., *Feature Refinement: An Expression-Specific Feature Learning and Fusion Method for Micro-Expression Recognition*, Pattern Recognition (2022). | `adapters/featref.py` is the audit implementation, not the authors' implementation. Two Basic-Inception streams consume horizontal and vertical flow. Each class has a softmax gate and a proposal detector; cross-entropy is augmented by 0.85 times proposal BCE with logits. Trainable parameters: 10,344,742. |

The `configs/comparators.json` file records the full commits, expected parameter counts, input sizes, and SHA-256 of each executable module with CRLF normalized to LF. HTNet was checked against a local Git checkout; AMNet and DVAW use the frozen modules plus the source-acquisition receipt identifying the upstream commits. The loader verifies the actual file hash before import, including when pointing directly to one module rather than a checkout. Only pinning a branch name is insufficient.

## Run a synthetic check

Use the repository requirements. HTNet additionally requires `einops` (`0.8.2` was used to validate these adapters). From the release root, obtain the three upstream repositories separately under their own terms, then run:

```sh
git clone https://github.com/wangzhifengharrison/HTNet /path/to/HTNet
git -C /path/to/HTNet checkout --detach 91cf4bda0a2db50d638d46c04c5d7cf3b602d446
git clone https://github.com/yilin-succeed/amnet-jcrq2 /path/to/AMNet
git -C /path/to/AMNet checkout --detach e43af869690d534346aaf4c711a6c639b815f8e6
git clone https://github.com/cszyzhang/DVAW /path/to/DVAW
git -C /path/to/DVAW checkout --detach 9e5e5a20d3e907e46981d2b6889acb63347fd07f
python -m pip install einops==0.8.2
python -m adapters.comparators htnet --upstream /path/to/HTNet
python -m adapters.comparators amnet_of --upstream /path/to/AMNet
python -m adapters.comparators dvaw_mc --upstream /path/to/DVAW
python -m adapters.comparators featref
```

The commands initialize models, verify trainable counts and produce logits on a synthetic CPU tensor. They do not train a model or read human-subject data. A separate release check compared each adapter to the archived study implementation at the same random initialization on a synthetic, nonconstant tensor; all four produced identical logits on CPU. This verifies the adapter assembly, not reproduction of the recognition results.

## Inputs and training

`prepare_input(name, encoded, mask)` expects a batch of the already encoded, aligned, two-phase SymFlow representation `(B, 2, 3, 112, 112)` and `masks/SYM112.npy`. It takes only phase 0 (onset to apex), zeros pixels outside the support mask and converts to float32. HTNet, FeatRef and DVAW-MC get 3 channels `(u,v,strain)` resized with PyTorch area interpolation to `28 x 28`; FeatRef ignores the third. AMNet-OF takes `(u,v)` at `112 x 112`. Do not substitute a second phase, raw flow, quantile-stretched input, or an ImageNet-normalized RGB tensor.

From `adapters.comparators` import `prepare_input`, `build_model`, `loss_for`, and `optimizer_for` to wire the modules into a local authorized-data pipeline. The benchmark used the following fixed recipe:

- Within each training fold and epoch, draw exactly as many examples as there are source events, with replacement. Sample a database uniformly, a present class within it uniformly, a subject within that cell uniformly, and an event of that subject uniformly. Keys were sorted before sampling; the event list followed source-manifest order. The NumPy PCG64 stream began at `seed + 10000` and continued across epochs.
- Train for 100 epochs, batch size 64 including a partial last batch. Reflect each sampled tensor horizontally with probability 1/2 and negate horizontal flow only, using the CPU Torch generator seeded with `seed + 1000003`. Seed the model with the fold seed; there were no target-label updates. CUDA used bfloat16 autocast, TF32 enabled and cuDNN benchmarking. The CPU check does not establish bitwise reproducibility across hardware.
- Per-epoch cosine annealing (period 100) follows each epoch. HTNet uses Adam `5e-5 -> 5e-6`, FeatRef Adam `3e-4 -> 3e-5`, DVAW-MC Adam `1e-3 -> 1e-4`, all with zero weight decay. AMNet-OF uses AdamW `3e-4 -> 3e-5`, weight decay `0.01`. All use unweighted cross-entropy, with the additional FeatRef proposal loss described above.
- For prediction, uniformly average the ten *weights/states* from epochs 91–100. Average every floating state entry including BatchNorm running statistics; take integer buffers from epoch 100. Do not recalibrate BatchNorm or replace this with mean logits. The retrospective audit uses the held-out per-epoch outputs from the same trajectories after sealing; it does not select the blind checkpoint.
- Composite LOSO uses seeds 2031–2033 for these four models. Three-core-database LODO and external MMEW use seeds 2031–2035. See `docs/RESULTS.md` for released aggregate values. The factory and recipe are reusable components; the optional comparators are not accepted by the compact-model reference benchmark CLI.

