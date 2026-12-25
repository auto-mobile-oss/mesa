/*
 * Copyright 2026 The simee authors
 * SPDX-License-Identifier: MIT
 */

/*
 * How Android colors an icon: Skia's blend of one color with a texel t,
 *
 *    color * (f.x + f.z * t.a) + t * (f.y + f.w * color.a)
 *
 * where the factors f are those of the blend mode.
 */

#ifndef LP_FILTER_H
#define LP_FILTER_H

/* Where Skia puts the uniforms, in floats. */
enum lp_filter_uniform {
   LP_FILTER_COLOR = 4,
   LP_FILTER_FACTORS = 20,
   LP_FILTER_NUM_UNIFORMS = 24,
};

#endif
