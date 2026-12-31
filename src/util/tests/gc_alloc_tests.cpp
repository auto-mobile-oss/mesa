/*
 * Copyright © 2023 Valve Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *
 */

#include <gtest/gtest.h>
#include "util/ralloc.h"

#if defined(__LP64__) || defined(_WIN64)
#define HEADER_ALIGN 16
#else
#define HEADER_ALIGN 8
#endif

TEST(gc_alloc, align)
{
   for (size_t size = 4; size <= 256; size += 4) {
      for (size_t align = 4; align <= HEADER_ALIGN; align *= 2) {
         gc_ctx *ctx = gc_context(NULL);

         for (unsigned i = 0; i < 16; i++) {
            uintptr_t ptr = (uintptr_t)gc_alloc_size(ctx, size, align);
            EXPECT_EQ(ptr % align, 0);
         }

         ralloc_free(ctx);
      }
   }
}

/* A context that holds one small shader has a few objects of many sizes. */
TEST(gc_alloc, few_objects_of_every_size_take_little)
{
   gc_ctx *ctx = gc_context(NULL);
   for (size_t size = 16; size <= 480; size += 32)
      gc_alloc_size(ctx, size, 8);
#ifndef NDEBUG
   EXPECT_LT(ralloc_total_size(ctx), 24 * 1024);
#endif
   ralloc_free(ctx);
}

/* Objects of slabs of every size stay apart, are found again when freed, and survive a sweep when marked. */
TEST(gc_alloc, objects_across_growing_slabs)
{
   const unsigned count = 4000;
   const size_t sizes[] = {8, 24, 100, 256, 480, 2000};
   for (size_t size : sizes) {
      gc_ctx *ctx = gc_context(NULL);
      unsigned char **objs = (unsigned char **)malloc(count * sizeof(*objs));
      for (unsigned i = 0; i < count; i++) {
         objs[i] = (unsigned char *)gc_zalloc_size(ctx, size, 8);
         memset(objs[i], i & 0xff, size);
         EXPECT_EQ(gc_get_context(objs[i]), ctx);
      }
      for (unsigned i = 0; i < count; i += 3) {
         gc_free(objs[i]);
         objs[i] = NULL;
      }
      for (unsigned i = 0; i < count; i += 3) {
         objs[i] = (unsigned char *)gc_alloc_size(ctx, size, 8);
         memset(objs[i], i & 0xff, size);
      }
      gc_sweep_start(ctx);
      for (unsigned i = 0; i < count; i += 2)
         gc_mark_live(ctx, objs[i]);
      gc_sweep_end(ctx);
      for (unsigned i = 0; i < count; i += 2) {
         for (size_t b = 0; b < size; b++)
            ASSERT_EQ(objs[i][b], i & 0xff) << "size " << size << ", object " << i;
      }
      ralloc_free(ctx);
      free(objs);
   }
}
