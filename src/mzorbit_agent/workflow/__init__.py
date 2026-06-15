"""End-to-end orchestration.

Modules:
    pipeline    -- analyze_imzml_end_to_end (load -> QC -> preprocess ->
                   chemical annotation -> integrated conclusion)
    validation  -- validate_integrated_conclusion against a legacy baseline

Import the specific module you need, e.g.
``from mzorbit_agent.workflow.pipeline import analyze_imzml_end_to_end``.
"""
