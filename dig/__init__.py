"""DIG: Diffusion for Image Geolocalization with Location Representations.

* ``dig.lae``  -- the Location Autoencoder: a frozen pretrained location encoder E(p) paired with
  a learned decoder D(z) -> p on S^2, plus Levenberg-Marquardt refinement on E.
* ``dig.dig``  -- the diffusion model: rectified flow over E(p) conditioned on image features.
"""

__version__ = "0.1.0"
