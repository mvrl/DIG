# Third-party code and weights

DIG uses three pretrained location encoders exactly as released by their authors. Weights are
downloaded from their original hosts at first use, pinned to the exact revision the DIG models
were trained against. Small pieces of model code are vendored (verbatim or line-for-line) so
that the encoders load without their full training frameworks. Licenses of the pretrained
*weights* are those stated by their authors and may differ from the code license; users are
responsible for complying with them.

| component | what is used | where in this repo | source | license |
|---|---|---|---|---|
| GeoCLIP location encoder | `pip install geoclip==1.2.0`; weights bundled in the package | `dig/encoders/geoclip.py`; `dig/lae/refine.py::_gaussian_encoding_eager` is a copy of `geoclip/model/rff/functional.py::gaussian_encoding` without `@torch.jit.script`; `dig/lae/fast_refine.py` copies the Equal Earth constants of `geoclip/model/location_encoder.py` and re-evaluates its encoder layer by layer | https://github.com/VicenteVivan/geo-clip | MIT |
| SatCLIP ViT16-L40 location encoder | weights from HF `microsoft/SatCLIP-ViT16-L40` @ `0ef2acc0`; ports of `location_encoder.py` (SIREN) and `positional_encoding/spherical_harmonics.py`; `spherical_harmonics_ylm.py` vendored verbatim | `dig/encoders/satclip.py`, `dig/encoders/_satclip_ylm.py` | https://github.com/microsoft/satclip | MIT, Copyright (c) Microsoft Corporation |
| TTE location encoder | weights from HF `MVRL/TTE` @ `488591e7`; inference path of `tte/location_encoder.py` and the loading logic of `tte/model.py` | `dig/encoders/tte.py` | https://github.com/mvrl/TTE | MIT, Copyright (c) 2026 Multimodal Vision Research Lab @ WashU |
| PLONK | the AdaLN-MLP denoiser, time embedder, sigmoid scheduler, flow objective and Euler sampler are ports of PLONK's `plonk/models/networks/mlp.py`, `plonk/models/networks/transformers.py` (`FusedMLP`), `plonk/models/schedulers.py`, `plonk/models/losses.py`, `plonk/models/module.py`, `plonk/models/samplers/riemannian_flow_sampler.py` | `dig/nn.py`, `dig/dig/net.py`, `dig/dig/schedulers.py`, `dig/dig/flow.py` | https://github.com/nicolas-dufour/plonk | MIT, Copyright (c) 2024 Nicolas Dufour |
| yfcc100m (jfolz) | the md5 of the YFCC100M metadata dump used to verify the download | `scripts/data/build_yfcc44m.py` | https://pypi.org/project/yfcc100m/ | MIT |
| StreetCLIP | HF `geolocal/StreetCLIP` via `transformers`, image features | `dig/features/` | https://huggingface.co/geolocal/StreetCLIP | CC-BY-NC-4.0 |
| DINOv3 ViT-L/16 | HF `facebook/dinov3-vitl16-pretrain-lvd1689m` via `transformers`, image features (gated) | `dig/features/` | https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m | DINOv3 License |
| Natural Earth 10m land / minor islands; 110m/50m/10m coastline + lakes | land mask (`assets/land_mask.npy`); coastline outlines downloaded on first use by the figure code | `scripts/build_land_mask.py`, `dig/viz/coast.py` | https://www.naturalearthdata.com | public domain |
