"""Analysis pipeline modules for MicroLive.

These pipelines provide automated batch processing workflows
for common microscopy analysis tasks.

Available pipelines:
    - pipeline_particle_tracking: Full particle tracking workflow
    - pipeline_FRAP: FRAP (Fluorescence Recovery After Photobleaching) analysis
    - pipeline_folding_efficiency: Protein folding efficiency quantification
    - pipeline_FISH: Multi-cell spot detection and
      quantification for fixed-cell datasets (TIFF, LIF, CZI, or folder)
"""

# Note: Imports are intentionally lazy to avoid circular imports
# and speed up package loading. Import pipelines directly when needed:
#
#   from microlive.pipelines.pipeline_particle_tracking import pipeline_particle_tracking
#   from microlive.pipelines.pipeline_FRAP import segment_image, fit_model_to_frap
#   from microlive.pipelines.pipeline_folding_efficiency import pipeline_folding_efficiency
#   from microlive.pipelines.pipeline_FISH import pipeline_multicell_spot_detection
