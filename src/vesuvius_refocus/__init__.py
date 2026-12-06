"""Pure-CT multiscale slab autofocus for unrolled Herculaneum papyrus surfaces.

Provides exact discrete Ishikawa s-t min-cut initialization, native-grid FP64
cubic B-spline and Charbonnier projected-gradient KKT polishing, finite-support
4-tap Catmull-Rom depth reslicing, and VC3D ``.tifxyz`` coordinate shifting.
"""

from __future__ import annotations

from vesuvius_refocus.ishikawa import (
    IshikawaSolveResult,
    evaluate_discrete_mrf_energy,
    solve_ishikawa_exact_2d,
)
from vesuvius_refocus.pyramid import (
    MultiscaleConfig,
    MultiscaleSolution,
    certify_delivered_kkt,
    evaluate_continuous_focal_energy,
    solve_multiscale_focal_field,
)
from vesuvius_refocus.refocus import (
    RefocusConfig,
    RefocusResult,
    refocus_slab,
    reslice_focused_slab_fp64,
)
from vesuvius_refocus.tifxyz_io import (
    TifxyzMesh,
    apply_depth_shift_to_tifxyz,
    compute_mesh_unit_normals_zyx,
    load_tifxyz_from_dir,
    save_tifxyz_to_dir,
)
from vesuvius_refocus.types import (
    FacePolarity,
    FocusedSlab,
    IshikawaCutCertificate,
    KktCertificate,
    SlabId,
    load_focused_slab,
    make_focused_slab,
    save_focused_slab,
    verify_focused_slab_integrity,
)
from vesuvius_refocus.unary import (
    CompiledUnary,
    UnaryConfig,
    compile_pure_ct_unary,
)

__all__ = [
    "CompiledUnary",
    "FacePolarity",
    "FocusedSlab",
    "IshikawaCutCertificate",
    "IshikawaSolveResult",
    "KktCertificate",
    "MultiscaleConfig",
    "MultiscaleSolution",
    "RefocusConfig",
    "RefocusResult",
    "SlabId",
    "TifxyzMesh",
    "UnaryConfig",
    "apply_depth_shift_to_tifxyz",
    "certify_delivered_kkt",
    "compile_pure_ct_unary",
    "compute_mesh_unit_normals_zyx",
    "evaluate_continuous_focal_energy",
    "evaluate_discrete_mrf_energy",
    "load_focused_slab",
    "load_tifxyz_from_dir",
    "make_focused_slab",
    "refocus_slab",
    "reslice_focused_slab_fp64",
    "save_focused_slab",
    "save_tifxyz_to_dir",
    "solve_ishikawa_exact_2d",
    "solve_multiscale_focal_field",
    "verify_focused_slab_integrity",
]
