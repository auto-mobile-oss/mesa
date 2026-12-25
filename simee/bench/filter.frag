#version 450
// How Android colors an icon, as Skia compiles it: see src/gallium/drivers/llvmpipe/lp_filter.h. The uniforms
// are at the same offsets, and the arithmetic is in the same order, as llvmpipe looks for both.
layout(binding = 0) uniform sampler2D texSampler;
layout(push_constant) uniform Uniforms {
    layout(offset = 16) vec4 color;
    layout(offset = 80) vec4 factors;
} u;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outColor;
void main() {
    vec4 t = texture(texSampler, uv, -0.475);
    vec2 f = u.factors.xy + u.factors.zw * vec2(t.a, u.color.a);
    outColor = u.color * f.x + t * f.y;
}
