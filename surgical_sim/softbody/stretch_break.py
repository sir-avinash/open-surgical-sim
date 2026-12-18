# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stretch breaking: elements whose most-stretched edge exceeds a length ratio are deactivated.

Adapted from NVIDIA i4h-physics-simulation (Apache-2.0, tag v0.10.0, commit fbbf6cf),
numerical_sim/physics/src/i4h_physics/systems/mechanics/stretch_breaking.py (``measure_and_break``).
That file is itself ported from omnisurg/tet/kernels/tet.py: measure_tet_max_edge_stretch 822-853,
map_tet_stretch_to_tissue_visual 856-903, disable_stretched_target_springs 906-931 and
break_stretched_target_tets 934-961; omnisurg/tet/solver/breaking.py:64-259 ran them in substep_end.
The upstream file's omnisurg and omniendo source citations are retained here.

This file was changed from the upstream original: it is not tied to the upstream ``System``/``Surface``
framework, tetrahedra or per-environment batching, and works on plain arrays instead. One thread per
element takes the largest ratio ``|x_a - x_b| / rest`` over the element's edges and clears the element's
entry in ``active`` when that ratio is greater than the threshold. The coupling to the upstream surface
(``deactivate_tet``, per-particle stretch accumulation, visual damage and blood painting, and the separate
edge-breaking kernel) is not included.

Conventions:

* ``positions`` is an (N, 3) float32 array of node positions.
* ``edges`` is an (E, 2) int32 array of node index pairs and ``rest`` an (E,) float32 array of rest lengths.
* ``element_edges`` is a (T, K) int32 array of indices into ``edges`` for each element (a tetrahedron has six,
  a triangle three, a spring one); entries below zero are padding.
* ``active`` is a (T,) int32 array; 0 means broken. A broken element stays broken and reports stretch 0.
* Edges with ``rest <= REST_EPS`` are skipped. An edge whose length is NaN is skipped and its element is
  counted in ``counters[NAN_ELEMENTS]``; an element is never broken by an edge that cannot be measured.
  An infinite length is a valid, enormous stretch and breaks the element.
* The comparison is strict: a ratio equal to the threshold does not break.
"""

from __future__ import annotations

import numpy as np
import warp as wp

REST_EPS = 1.0e-8
BROKEN = 0  # counters index: elements broken by this call
NAN_ELEMENTS = 1  # counters index: active elements with an unmeasurable (NaN) edge


@wp.kernel
def _measure_and_break(
    positions: wp.array(dtype=wp.vec3),
    edges: wp.array(dtype=wp.vec2i),
    element_edges: wp.array2d(dtype=wp.int32),
    rest: wp.array(dtype=wp.float32),
    threshold: wp.float32,
    active: wp.array(dtype=wp.int32),
    stretch: wp.array(dtype=wp.float32),
    counters: wp.array(dtype=wp.int32),
):
    t = wp.tid()
    if active[t] == 0:
        stretch[t] = 0.0
        return
    worst = wp.float32(0.0)
    bad = int(0)
    for k in range(element_edges.shape[1]):
        s = element_edges[t, k]
        if s < 0:
            continue
        r = rest[s]
        if r <= 1.0e-8:
            continue
        ab = edges[s]
        length = wp.length(positions[ab[0]] - positions[ab[1]])
        if length != length:
            bad = 1
            continue
        worst = wp.max(worst, length / r)
    stretch[t] = worst
    if bad == 1:
        wp.atomic_add(counters, 1, 1)
    if worst > threshold:
        active[t] = 0
        wp.atomic_add(counters, 0, 1)


def measure_and_break(positions, edges, element_edges, rest, active, threshold, stretch=None, counters=None):
    """Launch the kernel on the device of ``positions``; ``active`` is updated in place.

    All array arguments are ``warp`` arrays with the dtypes given in the module docstring. Returns
    ``(stretch, counters)``: the per-element largest ratio measured in this call and the int32 counters
    ``[broken, nan_elements]`` for this call. Pass preallocated ``stretch`` and ``counters`` to avoid allocation;
    ``counters`` is zeroed first. Nothing is synchronised or copied to the host.
    """
    device = positions.device
    if stretch is None:
        stretch = wp.empty(active.shape[0], dtype=wp.float32, device=device)
    if counters is None:
        counters = wp.zeros(2, dtype=wp.int32, device=device)
    else:
        counters.zero_()
    if active.shape[0]:
        wp.launch(_measure_and_break, dim=active.shape[0],
                  inputs=[positions, edges, element_edges, rest, wp.float32(threshold), active],
                  outputs=[stretch, counters], device=device)
    return stretch, counters


def measure_and_break_numpy(positions, edges, element_edges, rest, active, threshold):
    """NumPy reference of ``measure_and_break`` in float32. Returns ``(stretch, active, broken, nan_elements)``.

    ``active`` is not modified; the updated mask is returned.
    """
    positions = np.asarray(positions, np.float32)
    edges = np.asarray(edges, np.int64).reshape(-1, 2)
    element_edges = np.asarray(element_edges, np.int64).reshape(len(active), -1)
    rest = np.asarray(rest, np.float32)
    was_active = np.asarray(active, np.int32) != 0
    delta = positions[edges[:, 0]] - positions[edges[:, 1]]
    with np.errstate(all='ignore'):
        length = np.sqrt((delta * delta).sum(axis=1, dtype=np.float32))
        ratio = length / np.where(rest > REST_EPS, rest, np.float32(1.0))
    measurable = rest > REST_EPS
    nan = np.isnan(length) & measurable
    ratio = np.where(measurable & ~nan, ratio, np.float32(0.0)).astype(np.float32)
    safe = np.where(element_edges >= 0, element_edges, 0)
    valid = element_edges >= 0
    per_edge = np.where(valid, ratio[safe], np.float32(0.0))
    stretch = per_edge.max(axis=1) if per_edge.shape[1] else np.zeros(len(active), np.float32)
    has_nan = (valid & nan[safe]).any(axis=1) & was_active
    stretch = np.where(was_active, stretch, np.float32(0.0)).astype(np.float32)
    broke = was_active & (stretch > np.float32(threshold))
    return stretch, (was_active & ~broke).astype(np.int32), int(broke.sum()), int(has_nan.sum())
