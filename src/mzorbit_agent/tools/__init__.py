"""imzML bridge tools.

Each tool wraps the massflow core (data loading, preprocessing) and returns a
ToolResult. Import the specific module you need, e.g.
``from mzorbit_agent.tools.qc import load_imzml``. Modules are intentionally
not eagerly imported here so importing this package stays cheap and free of
heavy massflow import side effects.

Modules:
    qc           -- load_imzml, dataset_qc_summary
    preprocess   -- run_preprocessing
    recommender  -- recommend_preprocessing_plan
    spatial      -- build_spatial_preview, rasterize_coordinate_values
    mask         -- apply_spatial_png_mask and mask helpers
    doctor       -- run_self_check (environment diagnostics)
"""
