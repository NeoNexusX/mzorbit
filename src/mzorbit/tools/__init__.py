"""imzML bridge tools.

Each tool wraps the massflow core (data loading, preprocessing) and returns a
ToolResult. Import the specific module you need, e.g.
``from mzorbit.tools.load import load_imzml``. Modules are intentionally
not eagerly imported here so importing this package stays cheap and free of
heavy massflow import side effects.

Modules:
    load         -- load_imzml
    qc           -- dataset_qc_summary
    preprocess   -- run_preprocessing
    recommend    -- recommend_preprocessing_plan
    spatial      -- build_spatial_preview, rasterize_coordinate_values
    mask         -- apply_spatial_png_mask and mask helpers
    chemical     -- annotate_mz_with_local_library
"""
