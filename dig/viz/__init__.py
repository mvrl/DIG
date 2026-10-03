"""Figures: cosine-similarity globes along a sampling trajectory (``cosine``), Monte-Carlo
posterior surfaces/ridgelines (``posterior``), coastlines (``coast``)."""

from .coast import coastlines
from .cosine import cap_raster, cosine_fields, draw_disc, embed_pixels, hav, ortho_xy
from .posterior import SurfaceStyle, auto_extent, kde_on_grid, render_ridgeline, render_surface3d

__all__ = ["coastlines", "cap_raster", "cosine_fields", "draw_disc", "embed_pixels", "hav", "ortho_xy",
           "SurfaceStyle", "auto_extent", "kde_on_grid", "render_ridgeline", "render_surface3d"]
