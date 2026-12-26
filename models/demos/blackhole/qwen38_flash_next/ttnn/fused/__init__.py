# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Fused decode kernels over ``ttnn.generic_op``.

``program`` builds and runs one program from Python; ``registry`` names each fused kernel with the composed ttnn chain
it replaces. Each registered kernel is a sub-package ``<name>/`` with its ``kernels/*.cpp`` and registers itself on
import; ``gr_fold``, ``gdn_pre_rows``, ``gdn_post_rows`` and ``untilize_rows`` are programs the kernels use and register
nothing, as does ``qsa_select``, which has its own switch. Add new ones to the import list below.
"""

from . import program
from .registry import (
    ALL,
    BITWISE,
    COMPONENT,
    DEFAULT_ON,
    ENV,
    OFF_ENV,
    TOLERANCE_CLASSES,
    ULP,
    AdmittedStep,
    FusedKernel,
    GateSpec,
    default_names,
    enabled,
    enabled_names,
    kernel,
    kernels,
    register,
    resolve,
    resolve_admitted,
)
from . import (
    gdn_post_rows,
    gdn_pre_rows,
    gdn_rows_wrap,
    gdn_step,
    gr_read,
    gr_slab,
    gr_write,
    greedy_tail,
    host_routed_pack,
    moe_post,
    moe_slab_reduce,
    mtp_accept,
    mtp_mixer,
    mtp_spec_accept,
    ple,
    position_derive,
    qsa_block,
    router_tail,
    sampler_tail,
    shared_expert,
)
from . import gr_fold  # the line transports gr_recip_last runs on
from . import gr_recip_last  # after gr_fold: it composes gr_fold's transports over gr_read's programs
from . import moe_dense  # after router_tail, shared_expert and gr_read: it hosts their kernels and untilize_rows'
from . import qsa_rows  # after qsa_block: it composes its score merge over the verify tile's rows
from . import gdn_rows_scan  # after gdn_rows_wrap and gdn_step: the verify rows' fold composes both
from . import gdn_slab_rows  # after gdn_rows_wrap: the slab body composes gdn_pre_rows / gdn_post_rows
from . import gdn_body  # after gdn_slab_rows: the row-group body runs its pass programs at row offsets
from . import ple_slab
from . import qsa_slab
from . import qsa_select  # QWEN38_QSA_SELECT_ONE: after qsa_block, whose merge and selection it stands in for
from . import qsa_score_topk  # after qsa_slab: its composed form runs score_merge_slab
from . import line_gather  # after gr_fold: its transports use gr_fold's line geometry
from . import gr_rows  # after gr_slab: its composed references run gr_slab's programs
from . import qsa_prefill  # T9: the TP2 prefill QSA glue programs
from . import drafter_switches  # D37: the drafter's op-sequence kill switches
from . import draft_derive  # D44: after position_derive (its templates and staging helpers)
from . import lm_head_topk  # HT3: the fused LM head (greedy_tail's merges read its forms)

__all__ = [
    "ALL",
    "BITWISE",
    "COMPONENT",
    "DEFAULT_ON",
    "ENV",
    "OFF_ENV",
    "TOLERANCE_CLASSES",
    "ULP",
    "FusedKernel",
    "GateSpec",
    "default_names",
    "enabled",
    "enabled_names",
    "gdn_body",
    "gdn_post_rows",
    "gdn_pre_rows",
    "gdn_rows_scan",
    "gdn_rows_wrap",
    "gdn_slab_rows",
    "gdn_step",
    "gr_read",
    "gr_recip_last",
    "gr_rows",
    "gr_slab",
    "gr_write",
    "greedy_tail",
    "kernel",
    "kernels",
    "line_gather",
    "moe_dense",
    "moe_post",
    "ple",
    "ple_slab",
    "qsa_slab",
    "qsa_score_topk",
    "position_derive",
    "program",
    "qsa_block",
    "qsa_rows",
    "register",
    "resolve",
    "router_tail",
    "sampler_tail",
    "shared_expert",
    "AdmittedStep",
    "resolve_admitted",
]
