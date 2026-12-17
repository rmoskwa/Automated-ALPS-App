"""
Configuration constants and default values for DTI-ALPS GUI.
"""

# Domain constants live in the engine (processing/constants.py). They are
# re-exported here (not redefined) so the GUI's existing ``config.X`` references
# keep resolving and the GUI and engine cannot disagree about a value. The
# engine is the source of truth -- change a value in processing/constants.py,
# not here. (noqa: these names are intentional re-exports, not dead imports.)
from ..processing.constants import (  # noqa: F401
    ADAPTIVE_SEARCH_RANGE,
    ALPS_METHODS,
    DEFAULT_ALPS_METHOD,
    DEFAULT_PE_DIRECTION,
    DEFAULT_READOUT_TIME,
    DEFAULT_ROI_METHOD,
    DEFAULT_RPE_SCHEME,
    FA_THRESHOLD,
    READOUT_TIME_RANGE,
    ROI_METHOD_OPTIONS,
    ROI_SHAPE_SIZES,
    START_FROM_FITTED,
    START_FROM_RAW,
    TENSOR_COMPONENTS,
    TENSOR_DXX_INDEX,
    TENSOR_DYY_INDEX,
    TENSOR_DZZ_INDEX,
    TENSOR_ORDER_FSL,
    TENSOR_ORDER_MRTRIX,
    AdaptiveSearchConfig,
)

# Application info
APP_NAME = "DTI-ALPS Processing Tool"
APP_VERSION = "0.1.0"

# Window dimensions
WINDOW_WIDTH = 1200
WINDOW_HEIGHT = 800
WINDOW_MIN_WIDTH = 900
WINDOW_MIN_HEIGHT = 600

# Phase encoding directions
PE_DIRECTIONS = ["AP", "PA", "LR", "RL", "SI", "IS"]

# RPE scheme options
RPE_SCHEMES = {
    "none": "No reverse PE (eddy correction only)",
    "pair": "Reverse PE b=0 volumes provided",
    "all": "All diffusion volumes have opposing PE",
    "header": "PE info from image headers",
}


# File type filters for file dialogs
NIFTI_FILETYPES = [("NIfTI files", "*.nii *.nii.gz"), ("All files", "*.*")]

JSON_FILETYPES = [("JSON files", "*.json"), ("All files", "*.*")]

# Sidebar navigation (PRD 0027): (page_id, label) per sidebar group, in display order.
# Pages are never numbered. The synB0 toggle shows/hides the mode-dependent pages.
SETUP_PAGES = [
    ("data", "Data Input"),
    ("synb0", "synB0-DISCO"),  # synB0 mode only: user provides the output directory
    ("roi", "ROI Placement"),
    ("output_setup", "Output Setup"),
]

RESULTS_PAGES = [
    ("results", "Batch Results"),
    ("results_viewing", "Results Viewing"),
    ("quality_report", "Quality Report"),
]

# Advanced processing: one page per tool, in engine run order; defaults suit almost
# every analysis, so the group starts collapsed.
ADVANCED_PAGES = [
    ("dwidenoise", "dwidenoise"),
    ("mrdegibbs", "mrdegibbs"),
    ("dwifslpreproc", "dwifslpreproc"),  # standard mode only
    ("eddy", "Eddy"),  # synB0 mode only: runs eddy with synB0 topup outputs
    ("dwi2tensor", "dwi2tensor"),
    ("tensor2metric", "tensor2metric"),
    ("registration", "Registration"),
]

STANDARD_ONLY_PAGES = frozenset({"dwifslpreproc"})
SYNB0_ONLY_PAGES = frozenset({"synb0", "eddy"})
# Hidden on the fitted start point (PRD 0028): the pages of stages an ROI-only
# run never executes, in either mode. Their form values are kept.
FITTED_HIDDEN_PAGES = frozenset(
    {"synb0", "dwidenoise", "mrdegibbs", "dwifslpreproc", "eddy", "dwi2tensor", "tensor2metric"}
)

# The Data Input "Start from" selector: label -> the protocol's ``start_from``.
START_FROM_LABELS = {
    "Full pipeline": START_FROM_RAW,
    "ROI only (fitted maps)": START_FROM_FITTED,
}
# What each "Run:" option starts from and runs, shown as its tooltip.
START_FROM_TOOLTIPS = {
    START_FROM_RAW: (
        "From raw diffusion data: preprocessing, tensor fit, registration and ROI analysis."
    ),
    START_FROM_FITTED: ("From maps already fitted elsewhere: registration and ROI analysis only."),
}

# The fitted-inputs "Tensor order" switch: label -> the protocol's ``tensor_order``.
TENSOR_ORDER_LABELS = {
    "MRtrix3 tensor order": TENSOR_ORDER_MRTRIX,
    "FSL tensor order": TENSOR_ORDER_FSL,
}

# CLI option definitions for dwidenoise
# Format: (option_name, option_type, description, default_value)
# option_type: "file", "dir", "string", "int", "flag", "prefix", "choice"
DWIDENOISE_OPTIONS = [
    ("-mask", "file", "Processing mask (recommended)", None),
    ("-extent", "string", "Patch size (e.g., 5,5,5)", None),
    ("-noise", "output", "Output noise level map", None),
    ("-datatype", "choice", "Precision for computation", None),
    ("-estimator", "choice", "Noise estimator algorithm", None),
    ("-nthreads", "int", "Thread count", None),
]

# Choices for dwidenoise options
DWIDENOISE_DATATYPE_CHOICES = ["float32", "float64"]
DWIDENOISE_ESTIMATOR_CHOICES = ["Exp1", "Exp2"]

# CLI option definitions for mrdegibbs
MRDEGIBBS_OPTIONS = [
    ("-axes", "string", "Slice axes (default: 0,1)", None),
    ("-nshifts", "int", "Subpixel shifts (default: 20)", None),
    ("-minW", "int", "Left TV window border (default: 1)", None),
    ("-maxW", "int", "Right TV window border (default: 3)", None),
    ("-nthreads", "int", "Thread count", None),
]

# CLI option definitions for dwifslpreproc
# Format: (option_name, option_type, description, default_value)
# option_type: "file", "dir", "string", "int", "flag", "prefix"
DWIFSLPREPROC_OPTIONS = [
    ("-eddy_mask", "file", "Processing mask for eddy", None),
    ("-eddy_slspec", "file", "Slice specification file", None),
    ("-eddy_options", "string", "Extra eddy flags (e.g., --repol)", None),
    ("-topup_options", "string", "Extra topup flags", None),
    ("-topup_files", "prefix", "Pre-computed topup prefix", None),
    ("-align_seepi", "flag", "Align SE-EPI to the diffusion data", False),
    ("-eddyqc_text", "dir", "Text QC output directory", None),
    ("-eddyqc_all", "dir", "Full QC output directory", None),
    ("-json_import", "file", "Import JSON metadata", None),
    ("-nocleanup", "flag", "Keep intermediate files", False),
    ("-nthreads", "int", "Thread count", None),
    ("-scratch", "dir", "Scratch directory", None),
]

# CLI option definitions for dwi2tensor
DWI2TENSOR_OPTIONS = [
    ("-ols", "flag", "Use ordinary least-squares (instead of IWLS)", False),
    ("-iter", "int", "IWLS iterations (default: 2)", None),
    ("-mask", "file", "Processing mask", None),
    ("-b0", "output", "Output b0 image", None),
    ("-dkt", "output", "Output kurtosis tensor", None),
    ("-predicted_signal", "output", "Output predicted signal", None),
    ("-nthreads", "int", "Thread count", None),
]

# CLI option definitions for tensor2metric (FA and V1 always computed)
TENSOR2METRIC_OPTIONS = [
    ("-mask", "file", "Processing mask", None),
    ("-adc", "output", "Mean diffusivity output", None),
    ("-ad", "output", "Axial diffusivity output", None),
    ("-rd", "output", "Radial diffusivity output", None),
    ("-cl", "output", "Linearity metric output", None),
    ("-cp", "output", "Planarity metric output", None),
    ("-cs", "output", "Sphericity metric output", None),
    ("-modulate", "choice", "Modulation (none/FA/eigval)", None),
    ("-num", "int", "Eigenvalue number for vector output", None),
    ("-nthreads", "int", "Thread count", None),
]

# Choices for tensor2metric -modulate option
TENSOR2METRIC_MODULATE_CHOICES = ["none", "FA", "eigval"]

# Registration parameters (FSL FLIRT/FNIRT)
# Brain extraction info (dwi2mask is used automatically, no user-configurable options)
# dwi2mask creates a brain mask from the preprocessed DWI data, which is then applied to FA
DWI2MASK_INFO = {
    "description": "Brain mask extraction using MRtrix3's dwi2mask",
    "input": "Preprocessed diffusion data with bvecs/bvals",
    "output": "Binary brain mask",
    "note": "More reliable than BET2 for diffusion data",
}

# FLIRT options
FLIRT_OPTIONS = [
    ("-dof", "choice", "Degrees of freedom for transformation", "12"),
    ("-cost", "choice", "Cost function for registration", "corratio"),
    ("-searchrx", "string", "Search range in x-rotation (min max degrees)", "-30 30"),
    ("-searchry", "string", "Search range in y-rotation (min max degrees)", "-30 30"),
    ("-searchrz", "string", "Search range in z-rotation (min max degrees)", "-30 30"),
    ("-interp", "choice", "Interpolation method", None),
]

# Choices for FLIRT options
FLIRT_DOF_CHOICES = ["6", "7", "9", "12"]
FLIRT_COST_CHOICES = ["corratio", "mutualinfo", "normcorr", "normmi", "leastsq"]
FLIRT_INTERP_CHOICES = ["trilinear", "nearestneighbour", "sinc", "spline"]

# FNIRT options
FNIRT_OPTIONS = [
    ("--intmod", "choice", "Intensity modulation model", "none"),
    ("--jacrange", "string", "Jacobian range (min,max) to constrain warps", "0.2,5"),
    ("--lambda", "string", "Regularization weights (comma-separated)", "300,150,100,50"),
    ("--subsamp", "string", "Subsampling levels (comma-separated)", "4,2,2,1"),
    ("--miter", "string", "Max iterations per level (comma-separated)", "5,5,3,3"),
    ("--warpres", "string", "Warp resolution in mm (x,y,z)", "10,10,10"),
]

# Choices for FNIRT options
FNIRT_INTMOD_CHOICES = ["none", "global_linear", "local_linear"]

# synB0-DISCO eddy options (user runs synB0 externally, we run eddy with their topup outputs)
SYNB0_EDDY_OPTIONS = [
    ("repol", "flag", "Replace outlier slices (recommended)", True),
    ("cnr_maps", "flag", "Output CNR maps", False),
    ("residuals", "flag", "Output residuals", False),
    ("slm", "choice", "Second level model for eddy", None),
    ("niter", "int", "Number of iterations (default: 5)", None),
    ("fwhm", "string", "FWHM for conditioning (comma-separated)", None),
    ("s2v_niter", "int", "Slice-to-volume iterations (default: 5)", None),
    ("mporder", "int", "Motion model order (default: 0)", None),
    ("verbose", "flag", "Verbose output", False),
]

# synB0 eddy slm choices
SYNB0_EDDY_SLM_CHOICES = ["none", "linear", "quadratic"]

# Color scheme
COLORS = {
    "proj_left": "#0066CC",  # Blue
    "proj_right": "#00CCCC",  # Cyan
    "assoc_left": "#CC0000",  # Red
    "assoc_right": "#FF6600",  # Orange
    "background": "#F0F0F0",
    "sidebar": "#E0E0E0",
    "progress_bg": "#FFFFFF",
    "success": "#28A745",
    "error": "#DC3545",
    "warning": "#FFC107",
    "processing": "#5C4D9A",  # Purple for processing state
}
