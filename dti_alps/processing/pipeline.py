"""
Pipeline execution for DTI-ALPS processing.

This module contains the PipelineRunner class that orchestrates
the execution of individual pipeline stages.
"""

import os
from collections.abc import Callable

from . import commands, registration, results_layout
from .alps_calculation import run_alps_calculation

# Re-export classes for backward compatibility
from .batch import BatchRunner
from .constants import START_FROM_FITTED
from .messages import Log, Stage, WorkerMessage
from .state import BatchConfig, BatchState, OutputConfig, PipelineState, SubjectResult
from .tool_runner import SubprocessToolRunner, ToolRunner
from .workers import BatchWorker

__all__ = [
    "PipelineState",
    "BatchConfig",
    "OutputConfig",
    "SubjectResult",
    "BatchState",
    "PipelineRunner",
    "BatchRunner",
    "BatchWorker",
]


class PipelineRunner:
    """
    Orchestrates the execution of the DTI-ALPS processing pipeline.

    Stages:
    1. Denoising with dwidenoise (optional)
    2. Gibbs ringing removal with mrdegibbs (optional)
    3. Preprocessing with dwifslpreproc
    4. DTI tensor fitting with dwi2tensor + tensor2metric (FA, V1)
    5. Registration - FA to JHU template (BET2, FLIRT, FNIRT, INVWARP)
    6. ROI Placement - Transform templates to native space, create spherical ROIs
    7. ALPS index calculation
    """

    def __init__(
        self,
        state: PipelineState,
        progress_callback: Callable[[WorkerMessage], None] | None = None,
        runner: ToolRunner | None = None,
    ):
        """
        Initialize the pipeline runner.

        Parameters
        ----------
        state : PipelineState
            Pipeline configuration and state
        progress_callback : callable, optional
            Callback for progress updates, receiving a single ``WorkerMessage``.
            This runner only emits ``Log`` and ``Stage``.
        runner : ToolRunner, optional
            Seam for external command execution. Defaults to a real
            subprocess-backed runner; tests inject a fake so that every command
            this pipeline issues is captured without any toolchain installed.
        """
        self.state = state
        self.progress_callback = progress_callback or (lambda m: None)
        self.runner = runner or SubprocessToolRunner()
        self.cancelled = False

    def _log(self, message: str) -> None:
        """Send log message via callback."""
        self.progress_callback(Log(message))

    def _update_stage(self, stage: str, status: str) -> None:
        """Update stage status via callback."""
        self.progress_callback(Stage(stage, status))

    def _run_command(self, cmd: list[str], stage_name: str) -> bool:
        """
        Execute a command through the tool runner, streaming its output.

        Streaming, heartbeat, exit-code handling, and missing-binary handling all
        live in the runner now; this method only translates the runner's result
        into the pipeline's success/cancel/failure semantics.

        Parameters
        ----------
        cmd : list of str
            Command and arguments
        stage_name : str
            Name of the current stage for logging

        Returns
        -------
        bool
            True if command succeeded, False otherwise
        """
        self._log(f"Running: {' '.join(cmd)}")

        result = self.runner.run(
            cmd,
            on_line=self._log,
            cancel_check=lambda: self.cancelled,
        )

        # The runner terminates the process once cancel_check() turns true; our
        # own cancel flag (which fed cancel_check) distinguishes cancel from a
        # genuine failure, so the result needs no special cancelled field.
        if self.cancelled:
            self._log("Pipeline cancelled by user")
            return False

        if result.returncode != 0:
            self._log(f"ERROR: {stage_name} failed with exit code {result.returncode}")
            return False

        return True

    def run_denoising(self) -> bool:
        """
        Run dwidenoise for thermal noise removal.

        Returns
        -------
        bool
            True if successful
        """
        if not self.state.run_denoising:
            self._log("Denoising disabled, skipping...")
            return True

        self._update_stage("denoise", "running")
        self._log("Starting denoising with dwidenoise...")

        cmd = commands.build_dwidenoise_cmd(self.state)
        success = self._run_command(cmd, "dwidenoise")

        if success:
            self._log("Denoising completed successfully")
            self._update_stage("denoise", "complete")
        else:
            self._update_stage("denoise", "failed")

        return success

    def run_degibbs(self) -> bool:
        """
        Run mrdegibbs for Gibbs ringing removal.

        Returns
        -------
        bool
            True if successful
        """
        if not self.state.run_degibbs:
            self._log("Gibbs ringing removal disabled, skipping...")
            return True

        self._update_stage("degibbs", "running")
        self._log("Starting Gibbs ringing removal with mrdegibbs...")

        cmd = commands.build_mrdegibbs_cmd(self.state)
        success = self._run_command(cmd, "mrdegibbs")

        if success:
            self._log("Gibbs ringing removal completed successfully")
            self._update_stage("degibbs", "complete")
        else:
            self._update_stage("degibbs", "failed")

        return success

    def _remove_leftover_scratch(self) -> None:
        """
        Delete the scratch directory a failed or cancelled dwifslpreproc leaves.

        dwifslpreproc removes its scratch directory on success but keeps it on
        failure for debugging. It holds several uncompressed copies of the DWI
        series, and every retry would add another, so it is removed here; the
        tool's own error output is already in the run log.

        Left alone when the user asked for it to be kept (``-nocleanup``) or
        chose the location themselves (``-scratch``): only directories this
        pipeline placed in the subject's output folder are touched.
        """
        import glob
        import shutil

        options = self.state.dwifslpreproc_options or {}
        if options.get("-nocleanup") or options.get("-scratch"):
            return

        pattern = os.path.join(glob.escape(self.state.output_dir), "dwifslpreproc-tmp-*")
        for leftover in glob.glob(pattern):
            if os.path.isdir(leftover):
                shutil.rmtree(leftover, ignore_errors=True)
                self._log(f"  Removed dwifslpreproc scratch directory: {leftover}")

    def run_preprocessing(self) -> bool:
        """
        Run dwifslpreproc for DWI preprocessing.

        Returns
        -------
        bool
            True if successful
        """
        self._update_stage("preproc", "running")
        self._log("Starting preprocessing with dwifslpreproc...")

        try:
            se_epi_path = self._prepare_se_epi()
        except (OSError, ValueError) as e:
            self._log(f"ERROR: could not build the b=0 pair for topup: {e}")
            self._update_stage("preproc", "failed")
            return False

        cmd = commands.build_dwifslpreproc_cmd(self.state, se_epi_path)
        success = self._run_command(cmd, "dwifslpreproc")

        if success:
            self._log("Preprocessing completed successfully")
            self._update_stage("preproc", "complete")
        else:
            self._remove_leftover_scratch()
            self._update_stage("preproc", "failed")

        return success

    def _prepare_se_epi(self) -> str | None:
        """
        The SE-EPI series for topup under the ``pair`` scheme, built if need be.

        ``dwifslpreproc -rpe_pair`` needs both phase-encoding directions in one
        series. When the reverse-PE image is a single volume it is only the
        reversed half, so it is paired here with the DWI's first b=0 volume.
        A series of two or more volumes is taken to be a complete pair and is
        used as supplied.

        Returns
        -------
        str or None
            Path of the pair that was built, or ``None`` to use
            ``state.reverse_pe_path`` unchanged.
        """
        from . import b0_pair

        reverse_pe = self.state.reverse_pe_path
        if self.state.rpe_scheme != "pair" or not reverse_pe:
            return None
        if not b0_pair.is_single_volume(reverse_pe):
            return None

        pair_path = self.state.get_output_path("b0_pair.nii.gz")
        self._log(
            "  Reverse PE image is a single volume; pairing it with the first "
            f"b=0 volume of the diffusion data: {pair_path}"
        )
        b0_pair.build_b0_pair(
            commands.preprocessing_input_dwi(self.state),
            self.state.bvals_path,
            reverse_pe,
            pair_path,
        )
        return pair_path

    def run_eddy_with_synb0(self) -> bool:
        """
        Run FSL eddy using pre-computed synB0-DISCO topup outputs.

        The user runs synB0-DISCO externally and provides the output directory.
        This method uses those topup outputs to run eddy for distortion correction.

        Required files in synb0_output_dir:
        - topup_fieldcoef.nii.gz
        - topup_movpar.txt
        - acqparams.txt (from INPUTS, should be copied or referenced)

        Returns
        -------
        bool
            True if successful
        """
        self._update_stage("synb0", "running")
        self._log("Validating synB0-DISCO outputs...")

        synb0_dir = self.state.synb0_output_dir
        if not synb0_dir or not os.path.isdir(synb0_dir):
            self._log(f"ERROR: synB0-DISCO output directory not found: {synb0_dir}")
            self._update_stage("synb0", "failed")
            return False

        # Check for required topup outputs
        topup_prefix = os.path.join(synb0_dir, "topup")
        topup_fieldcoef = f"{topup_prefix}_fieldcoef.nii.gz"
        topup_movpar = f"{topup_prefix}_movpar.txt"

        if not os.path.exists(topup_fieldcoef):
            self._log(f"ERROR: topup_fieldcoef.nii.gz not found in {synb0_dir}")
            self._update_stage("synb0", "failed")
            return False

        if not os.path.exists(topup_movpar):
            self._log(f"ERROR: topup_movpar.txt not found in {synb0_dir}")
            self._update_stage("synb0", "failed")
            return False

        # Look for acqparams.txt - check both OUTPUTS and parent INPUTS directory
        acqparams_path = os.path.join(synb0_dir, "acqparams.txt")
        if not os.path.exists(acqparams_path):
            # Try INPUTS sibling directory
            parent_dir = os.path.dirname(synb0_dir)
            inputs_acqparams = os.path.join(parent_dir, "INPUTS", "acqparams.txt")
            if os.path.exists(inputs_acqparams):
                acqparams_path = inputs_acqparams
            else:
                self._log(f"ERROR: acqparams.txt not found in {synb0_dir} or INPUTS/")
                self._update_stage("synb0", "failed")
                return False

        self._log(f"  Found topup outputs in: {synb0_dir}")
        self._log(f"  Using acqparams: {acqparams_path}")
        self._update_stage("synb0", "complete")

        # Now run eddy
        self._update_stage("eddy", "running")
        self._log("Starting eddy distortion correction...")

        # Determine input DWI (use degibbs if available, else denoised, else original)
        if self.state.degibbs_dwi_path and os.path.exists(self.state.degibbs_dwi_path):
            dwi_input = self.state.degibbs_dwi_path
        elif self.state.denoised_dwi_path and os.path.exists(self.state.denoised_dwi_path):
            dwi_input = self.state.denoised_dwi_path
        else:
            dwi_input = self.state.dwi_path

        self._log(f"  Input diffusion data: {dwi_input}")

        # Create brain mask for eddy
        self._log("  Creating brain mask...")
        mask_path = self.state.get_output_path("brain_mask.nii.gz")
        mask_cmd = commands.build_dwi2mask_cmd(
            dwi_input, mask_path, self.state.bvecs_path, self.state.bvals_path
        )
        if not self._run_command(mask_cmd, "dwi2mask"):
            self._log("ERROR: Failed to create brain mask")
            self._update_stage("eddy", "failed")
            return False

        # Create index file (all 1s for number of volumes)
        self._log("  Creating index file...")
        import nibabel as nib

        dwi_img = nib.load(dwi_input)
        n_volumes = dwi_img.shape[3] if len(dwi_img.shape) > 3 else 1
        index_path = os.path.join(self.state.output_dir, "eddy_index.txt")
        with open(index_path, "w") as f:
            f.write(" ".join(["1"] * n_volumes))

        # Build and run eddy command. Which eddy build to run is our decision,
        # made the way dwifslpreproc makes it on the standard route: try the
        # CUDA build if one is installed, and fall back to the CPU build if it
        # fails. (FSL's own `eddy` wrapper decides by parsing nvidia-smi, and a
        # driver-side label change silently demotes it to CPU.)
        eddy_output = self.state.get_output_path("dwi_preproc").replace(".nii.gz", "")

        eddy_args = [
            f"--imain={dwi_input}",
            f"--mask={mask_path}",
            f"--acqp={acqparams_path}",
            f"--index={index_path}",
            f"--bvecs={self.state.bvecs_path}",
            f"--bvals={self.state.bvals_path}",
            f"--topup={topup_prefix}",
            f"--out={eddy_output}",
            "--repol",  # Replace outliers
        ]

        # Add user-specified eddy options
        eddy_options = self.state.synb0_eddy_options or {}
        for opt, val in eddy_options.items():
            if val is True:
                eddy_args.append(f"--{opt}")
            elif val is not False and val is not None:
                eddy_args.append(f"--{opt}={val}")

        cuda_eddy, cpu_eddy = commands.resolve_eddy_binaries()
        attempts = [binary for binary in (cuda_eddy, cpu_eddy) if binary is not None]
        if not attempts:
            self._log("ERROR: no eddy executable found on PATH")
            self._update_stage("eddy", "failed")
            return False
        if cuda_eddy is None:
            self._log(f"  No CUDA eddy build found; using {cpu_eddy}")

        for attempt, binary in enumerate(attempts):
            if self._run_command([binary, *eddy_args], "eddy"):
                break
            if self.cancelled:
                self._update_stage("eddy", "failed")
                return False
            if attempt + 1 < len(attempts):
                self._log(f"  {binary} failed; retrying with CPU build {attempts[attempt + 1]}")
        else:
            self._log("ERROR: eddy failed")
            self._update_stage("eddy", "failed")
            return False

        # Check outputs and set paths
        corrected_dwi = f"{eddy_output}.nii.gz"
        corrected_bvecs = f"{eddy_output}.eddy_rotated_bvecs"

        if not os.path.exists(corrected_dwi):
            self._log(f"ERROR: eddy did not create output: {corrected_dwi}")
            self._update_stage("eddy", "failed")
            return False

        # Copy/rename to expected output paths (if not already in place)
        import shutil

        final_dwi = self.state.preprocessed_dwi_path
        if os.path.abspath(corrected_dwi) != os.path.abspath(final_dwi):
            shutil.copy(corrected_dwi, final_dwi)
        self._log(f"  Corrected diffusion data saved to: {final_dwi}")

        if os.path.exists(corrected_bvecs):
            final_bvecs = self.state.get_output_path("bvecs_preproc")
            shutil.copy(corrected_bvecs, final_bvecs)
            # Also copy bvals (unchanged)
            shutil.copy(self.state.bvals_path, self.state.get_output_path("bvals_preproc"))

        self._log("eddy completed successfully")
        self._update_stage("eddy", "complete")
        return True

    def run_dti_fitting(self) -> bool:
        """
        Run DTI tensor fitting using dwi2tensor and tensor2metric.

        Returns
        -------
        bool
            True if successful
        """
        self._update_stage("dti", "running")

        # Step 1: Fit tensor
        self._log("Fitting diffusion tensor with dwi2tensor...")
        cmd = commands.build_dwi2tensor_cmd(self.state)
        if not self._run_command(cmd, "dwi2tensor"):
            self._update_stage("dti", "failed")
            return False

        if self.cancelled:
            return False

        # Step 2: Extract FA and V1
        self._log("Extracting FA and V1 with tensor2metric...")
        cmd = commands.build_tensor2metric_cmd(self.state)
        if not self._run_command(cmd, "tensor2metric"):
            self._update_stage("dti", "failed")
            return False

        if self.cancelled:
            return False

        # Step 3: If ALPS-PAS or Both method, extract L2, L3, V2, V3
        if self.state.alps_method in ("ALPS-PAS", "Both"):
            self._log("Extracting L2, L3, V2, V3 for ALPS-PAS method...")
            alps_pas_cmds = commands.build_tensor2metric_alps_pas_cmds(self.state)
            for cmd in alps_pas_cmds:
                if self.cancelled:
                    return False
                if not self._run_command(cmd, "tensor2metric (ALPS-PAS)"):
                    self._update_stage("dti", "failed")
                    return False

        self._log("DTI fitting completed successfully")
        self._update_stage("dti", "complete")
        return True

    def run_registration(self) -> bool:
        """
        Run FA-to-template registration to create inverse warp.

        Uses FSL (FLIRT/FNIRT). Creates the inverse warp needed for ROI placement.

        Returns
        -------
        bool
            True if successful
        """
        self._update_stage("registration", "running")

        self._log("Starting FA-to-template registration using FSL...")
        backend = registration.FSLRegistration(runner=self.runner)

        # Check if required tools are available
        available, missing = backend.check_available()
        if not available:
            self._log(f"ERROR: Missing FSL tools: {', '.join(missing)}")
            self._log("Please ensure FSL is installed and FSLDIR is set")
            self._update_stage("registration", "failed")
            return False

        # Run registration (creates inverse warp)
        result = backend.register(
            state=self.state,
            log_callback=self._log,
        )

        if result.success:
            self._update_stage("registration", "complete")
        else:
            self._log(f"ERROR: Registration failed: {result.error_message}")
            self._update_stage("registration", "failed")

        return result.success

    def run_roi_placement(self) -> bool:
        """
        Transform ROI templates to native space and create spherical ROIs.

        Requires that registration has been run first (inverse_warp_path must exist).

        Returns
        -------
        bool
            True if successful
        """
        self._update_stage("roi", "running")

        self._log("Starting ROI placement...")
        backend = registration.FSLRegistration(runner=self.runner)

        # Run ROI placement
        result = backend.place_rois(
            state=self.state,
            log_callback=self._log,
        )

        if result.success:
            # Update state with primary results (backward compatibility)
            self.state.roi_mask_paths = result.roi_mask_paths
            self.state.roi_centers = result.roi_centers
            # Store all ROI results indexed by shape name
            self.state.all_roi_results = result.all_roi_results
            self._update_stage("roi", "complete")
        else:
            self._log(f"ERROR: ROI placement failed: {result.error_message}")
            self._update_stage("roi", "failed")

        return result.success

    def run_alps_calculation(self) -> bool:
        """
        Calculate DTI-ALPS index from tensor and registered ROI masks.

        Calculates ALPS for each ROI shape that was created during ROI placement.

        Supports three options:
        - ALPS-LAB: Uses tensor diagonal components (Dxx, Dyy, Dzz)
        - ALPS-PAS: Uses eigenvalues (L2, L3) sorted by eigenvector X-alignment
        - Both: Calculates both ALPS-LAB and ALPS-PAS

        Returns
        -------
        bool
            True if successful
        """
        self._update_stage("results", "running")

        try:
            # Calculate ALPS for each shape
            alps_results_by_shape = {}

            if self.state.all_roi_results:
                # Process each shape
                for shape_dir_name, roi_info in self.state.all_roi_results.items():
                    # Recover the shape token (e.g. "rois_sphere3_adaptive" -> "sphere3_adaptive").
                    # The fallback is unreachable: the backend only writes rois_* dir names.
                    shape_name = results_layout.parse_roi_dir(shape_dir_name) or shape_dir_name

                    self._log(f"Calculating ALPS for {shape_name}...")

                    # Temporarily set roi_mask_paths to this shape's paths
                    original_paths = self.state.roi_mask_paths
                    self.state.roi_mask_paths = roi_info["roi_mask_paths"]

                    results = run_alps_calculation(
                        state=self.state,
                        log_callback=self._log,
                    )

                    # Restore original paths
                    self.state.roi_mask_paths = original_paths

                    if results is not None:
                        alps_results_by_shape[shape_name] = results
                    else:
                        self._log(f"  WARNING: ALPS calculation failed for {shape_name}")
            else:
                # Fallback: single shape using current roi_mask_paths
                self._log("Calculating ALPS (single shape)...")
                results = run_alps_calculation(
                    state=self.state,
                    log_callback=self._log,
                )
                if results is not None:
                    # Try to determine shape name from roi_mask_paths
                    if self.state.roi_mask_paths:
                        first_path = list(self.state.roi_mask_paths.values())[0]
                        # Extract from path like ".../rois_sphere3_adaptive/..."
                        import os

                        roi_dir = os.path.dirname(first_path)
                        dir_name = os.path.basename(roi_dir)
                        # Fallback unreachable: the backend only writes rois_* dir names.
                        shape_name = results_layout.parse_roi_dir(dir_name) or "default"
                    else:
                        shape_name = "default"
                    alps_results_by_shape[shape_name] = results

            if not alps_results_by_shape:
                self._log("ERROR: No ALPS results computed for any shape")
                self._update_stage("results", "failed")
                return False

            # Store per-shape results
            self.state.alps_results_by_shape = alps_results_by_shape

            # For backward compatibility, also store the first shape's results in alps_results
            first_shape = list(alps_results_by_shape.keys())[0]
            self.state.alps_results = alps_results_by_shape[first_shape]

            self._update_stage("results", "complete")
            return True

        except Exception as e:
            self._log(f"ERROR: ALPS calculation failed: {str(e)}")
            self._update_stage("results", "failed")
            return False

    def run_full_pipeline(self) -> bool:
        """
        Run the complete DTI-ALPS pipeline.

        Supports two preprocessing routes:
        - Standard: dwifslpreproc (default)
        - synB0-DISCO: synB0 + topup + eddy (requires T1 image)

        When staging is enabled, input files are copied to fast local storage
        before processing, and results are copied back afterward.

        Returns
        -------
        bool
            True if all stages completed successfully
        """
        self.cancelled = False

        # --- Staging setup ---
        staging_ctx = None
        staging_mgr = None
        # Staging moves raw inputs to fast storage for the early stages; an
        # ROI-only run has neither.
        if self.state.staging_enabled and self.state.start_from != START_FROM_FITTED:
            from .staging import StagingManager

            staging_mgr = StagingManager(log_callback=self._log)
            staging_ctx = staging_mgr.stage_in(self.state)

        try:
            return self._run_pipeline_stages()
        finally:
            if staging_ctx is not None:
                staging_mgr.stage_out(self.state, staging_ctx)
                staging_mgr.cleanup(staging_ctx)
                if staging_ctx.copy_back_failed:
                    self._log(f"WARNING: Results preserved at: {staging_ctx.output_dir}")

    def _run_pipeline_stages(self) -> bool:
        """Execute all pipeline stages sequentially.

        Returns
        -------
        bool
            True if all stages completed successfully
        """
        # Ensure output directory exists
        os.makedirs(self.state.output_dir, exist_ok=True)

        # Set up output paths
        self.state.setup_output_paths()

        if self.state.start_from == START_FROM_FITTED:
            return self._run_from_fitted_maps()

        # Denoising (optional)
        if self.state.run_denoising:
            if not self.run_denoising():
                return False
            if self.cancelled:
                return False

        # Gibbs ringing removal (optional)
        if self.state.run_degibbs:
            if not self.run_degibbs():
                return False
            if self.cancelled:
                return False

        # Preprocessing (branching based on mode)
        if self.state.use_synb0:
            # synB0-DISCO mode: use pre-computed synB0 outputs + eddy
            self._log("Using synB0-DISCO preprocessing route...")

            # Validate synB0 output directory
            if not self.state.synb0_output_dir:
                self._log("ERROR: synB0-DISCO output directory required")
                return False

            # Run eddy with synB0 topup outputs
            if not self.run_eddy_with_synb0():
                return False
            if self.cancelled:
                return False
        else:
            # Standard mode: dwifslpreproc
            if not self.run_preprocessing():
                return False
            if self.cancelled:
                return False

        # DTI fitting
        if not self.run_dti_fitting():
            return False
        if self.cancelled:
            return False

        # Registration (FA to JHU template)
        if not self.run_registration():
            return False
        if self.cancelled:
            return False

        # ROI placement (transform templates to native space)
        if not self.run_roi_placement():
            return False
        if self.cancelled:
            return False

        # ALPS calculation
        if not self.run_alps_calculation():
            return False

        # Cleanup unwanted output files based on output_config
        self._cleanup_unwanted_outputs()

        self._log("Pipeline completed successfully!")
        return True

    def _run_from_fitted_maps(self) -> bool:
        """
        Execute an ROI-only run: import the fitted maps, then place and calculate.

        Denoising, Gibbs ringing removal, preprocessing and DTI fitting never
        run. Registration runs only when the import brought no warp with it,
        building its brain mask from the preprocessed DWI where it lies among
        the fitted inputs. The tensor must then be in MRtrix component order
        (an FSL-ordered one, declared so, is rewritten into it on import);
        one that is not fails the subject before ROI placement. The check looks
        inside the brain mask -- imported with the warp, or made by
        registration -- so it waits for registration when there is one. The
        import is not a stage: it reports through ``Log`` alone, and so does
        the tensor-order check.

        Returns
        -------
        bool
            True if the import and every stage that ran completed successfully
        """
        from .fitted_maps import FittedMapsError, check_tensor_order, import_fitted_maps

        try:
            inspection = import_fitted_maps(self.state, self._log)
        except (FittedMapsError, OSError) as e:
            self._log(f"ERROR: could not import the fitted maps: {e}")
            return False

        if self.cancelled:
            return False

        if inspection.reuses_warp:
            self._log("Reusing the imported registration warp; registration skipped")
        else:
            self._log("The fitted inputs have no registration warp; registering")
            if not self.run_registration():
                return False
            if self.cancelled:
                return False

        mask_path = self.state.brain_mask_path
        if not (mask_path and os.path.isfile(mask_path)):
            mask_path = None
            self._log("The fitted inputs have no brain mask; tensor order checked inside FA alone")
        try:
            check_tensor_order(
                self.state.tensor_path, self.state.fa_path, mask_path, self.state.tensor_order
            )
        except (FittedMapsError, OSError) as e:
            self._log(f"ERROR: {e}")
            return False

        if not self.run_roi_placement():
            return False
        if self.cancelled:
            return False

        if not self.run_alps_calculation():
            return False

        self._cleanup_unwanted_outputs()

        self._log("Pipeline completed successfully!")
        return True

    def _cleanup_unwanted_outputs(self) -> None:
        """
        Remove output files that the user chose not to keep.

        Uses the output_config from state to determine which files to delete.
        """
        output_config = self.state.output_config
        files_to_delete: list[str] = []

        # Collect files to delete based on output_config settings
        # Preprocessing outputs
        if not output_config.denoised_dwi and self.state.denoised_dwi_path:
            files_to_delete.append(self.state.denoised_dwi_path)

        if not output_config.degibbs_dwi and self.state.degibbs_dwi_path:
            files_to_delete.append(self.state.degibbs_dwi_path)

        if not output_config.preprocessed_dwi and self.state.preprocessed_dwi_path:
            files_to_delete.append(self.state.preprocessed_dwi_path)

        if not output_config.preprocessed_bvecs:
            # Delete bvecs and bvals files
            bvecs_path = self.state.get_output_path("bvecs_preproc")
            bvals_path = self.state.get_output_path("bvals_preproc")
            files_to_delete.extend([bvecs_path, bvals_path])

        # DTI outputs
        if not output_config.tensor and self.state.tensor_path:
            files_to_delete.append(self.state.tensor_path)

        if not output_config.fa_map and self.state.fa_path:
            files_to_delete.append(self.state.fa_path)

        if not output_config.eigenvector_maps:
            # Delete V1, V2, V3, L1, L2, L3 eigenvector/eigenvalue maps
            if self.state.v1_path:
                files_to_delete.append(self.state.v1_path)
            if self.state.v2_path:
                files_to_delete.append(self.state.v2_path)
            if self.state.v3_path:
                files_to_delete.append(self.state.v3_path)
            if self.state.l1_path:
                files_to_delete.append(self.state.l1_path)
            if self.state.l2_path:
                files_to_delete.append(self.state.l2_path)
            if self.state.l3_path:
                files_to_delete.append(self.state.l3_path)

        # Registration outputs
        if not output_config.fa_brain and self.state.fa_brain_path:
            files_to_delete.append(self.state.fa_brain_path)

        if not output_config.affine_matrix and self.state.affine_mat_path:
            files_to_delete.append(self.state.affine_mat_path)

        if not output_config.warp_coefficients and self.state.warp_coef_path:
            files_to_delete.append(self.state.warp_coef_path)

        if not output_config.inverse_warp and self.state.inverse_warp_path:
            files_to_delete.append(self.state.inverse_warp_path)

        # ROI masks
        if not output_config.roi_masks and self.state.roi_mask_paths:
            for roi_path in self.state.roi_mask_paths.values():
                files_to_delete.append(roi_path)

        # Delete the files
        deleted_count = 0
        for file_path in files_to_delete:
            if file_path and os.path.exists(file_path):
                try:
                    os.remove(file_path)
                    deleted_count += 1
                except OSError as e:
                    self._log(f"Warning: Could not delete {file_path}: {e}")

        if deleted_count > 0:
            self._log(f"Cleaned up {deleted_count} unwanted output file(s)")

        # Try to remove empty registration directory if all registration files deleted
        reg_dir = os.path.join(self.state.output_dir, "registration")
        if os.path.exists(reg_dir):
            try:
                if not os.listdir(reg_dir):
                    os.rmdir(reg_dir)
            except OSError:
                pass  # Directory not empty or other error, ignore

    def cancel(self) -> None:
        """Request pipeline cancellation."""
        self.cancelled = True
