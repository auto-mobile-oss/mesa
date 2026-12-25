/*
 * Copyright 2026 The simee authors
 * SPDX-License-Identifier: MIT
 */

/*
 * The stretch effect that Android draws when a list is scrolled past its end:
 * a copy of the list's layer with a warped texcoord.  Each axis is warped by
 * itself (e is 1 - k + d * inverse_distance * k):
 *
 *    p = coord + scroll
 *    amount > 0:  d = distance - p
 *                 p <= distance ? stretched - d / (1 + amount * e)
 *                               : difference + p
 *    amount < 0:  d = p - (size - distance)
 *                 d >= 0 ? size - (stretched - d / (1 - amount * e))
 *                        : p - difference
 *    otherwise p
 *
 * and a 3x3 matrix takes the result to the texture.
 */

#ifndef LP_STRETCH_H
#define LP_STRETCH_H

/* Where Skia puts the uniforms, in floats.  Those of y follow those of x. */
enum lp_stretch_uniform {
   LP_STRETCH_MATRIX = 4,       /* three columns, four floats apart */
   LP_STRETCH_DISTANCE = 17,
   LP_STRETCH_STRETCHED = 19,
   LP_STRETCH_INVERSE_DISTANCE = 21,
   LP_STRETCH_DIFFERENCE = 23,
   LP_STRETCH_SCROLL = 25,
   LP_STRETCH_AMOUNT = 27,
   LP_STRETCH_SIZE = 29,
   LP_STRETCH_K = 31,           /* the same for both */
   LP_STRETCH_NUM_UNIFORMS = 32,
};

#endif
