/*
 * Copyright 2026 The simee authors
 * SPDX-License-Identifier: MIT
 */

/*
 * The two shaders of Android's background blur, both opaque.  Each pass of
 * the blur averages five reads of the pass before it, at
 *
 *    xy, xy + (o, o), xy + (o, -o), xy + (-o, -o), xy + (-o, o)
 *
 * taken to the texture by a 3x3 matrix.  The last draw mixes the blurred
 * texture with the sharp one: blurred * mix + sharp * (1 - mix).
 */

#ifndef LP_BLUR_H
#define LP_BLUR_H

#define LP_BLUR_TAPS 5

/* The offset of each read, in o. */
static const signed char lp_blur_taps[LP_BLUR_TAPS][2] = {
   { 0, 0 }, { 1, 1 }, { 1, -1 }, { -1, -1 }, { -1, 1 },
};

/* Where Skia puts the uniforms, in floats. */
enum lp_blur_uniform {
   LP_BLUR_MATRIX = 4,          /* three columns, four floats apart */
   LP_BLUR_OFFSET = 16,
   LP_BLUR_NUM_UNIFORMS = 17,

   LP_BLUR_MIX = 28,            /* the other shader's */
   LP_BLUR_MIX_NUM_UNIFORMS = 29,
};

#endif
