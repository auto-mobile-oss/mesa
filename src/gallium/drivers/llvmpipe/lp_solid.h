/*
 * Copyright 2026 The simee authors
 * SPDX-License-Identifier: MIT
 */

/* Primitives that are one color: see lp_solid.c. */

#ifndef LP_SOLID_H
#define LP_SOLID_H

#include <stdbool.h>
#include <stdint.h>

struct lp_fragment_shader_variant_key;
struct lp_rast_shader_inputs;
struct lp_rasterizer_task;
struct lp_setup_context;
struct nir_shader;
struct u_rect;

bool
lp_solid_check_shader(struct nir_shader *nir);

int
lp_solid_find_core_input(struct nir_shader *nir);

bool
lp_solid_check_variant(const struct lp_fragment_shader_variant_key *key);

void
lp_setup_solid(const struct lp_setup_context *setup,
               struct lp_rast_shader_inputs *inputs,
               const struct u_rect *box);

void
lp_fill_rows(uint8_t *dst, unsigned stride,
             unsigned width, unsigned height, uint32_t pixel);

void
lp_rast_solid_rect(struct lp_rasterizer_task *task,
                   const struct lp_rast_shader_inputs *inputs,
                   unsigned x, unsigned y,
                   unsigned width, unsigned height);

void
lp_rast_solid_mask(struct lp_rasterizer_task *task,
                   const struct lp_rast_shader_inputs *inputs,
                   unsigned x, unsigned y, unsigned mask);

void
lp_rast_edge_mask(struct lp_rasterizer_task *task,
                  const struct lp_rast_shader_inputs *inputs,
                  unsigned x, unsigned y, unsigned mask);

bool
lp_rast_is_core(const struct lp_rast_shader_inputs *inputs,
                unsigned x, unsigned y,
                unsigned width, unsigned height);

void
lp_rast_core_rect(struct lp_rasterizer_task *task,
                  const struct lp_rast_shader_inputs *inputs,
                  unsigned x, unsigned y,
                  unsigned width, unsigned height);

#endif
