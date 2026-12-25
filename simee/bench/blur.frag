#version 450
// A pass of Android's background blur, as Skia compiles it: see src/gallium/drivers/llvmpipe/lp_blur.h. The
// uniforms are at the same offsets, and the arithmetic is in the same order, as llvmpipe looks for both.
layout(binding = 0) uniform sampler2D texSampler;
layout(push_constant) uniform Uniforms {
    layout(offset = 16) mat3 toTexture;
    layout(offset = 64) float o;
} u;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outColor;
vec3 read(vec2 p) { return texture(texSampler, (u.toTexture * vec3(p, 1.0)).xy, -0.475).rgb; }
void main() {
    vec3 c = read(uv);
    c += read(uv + vec2(u.o, u.o));
    c += read(uv + vec2(u.o, -u.o));
    c += read(uv + vec2(-u.o, -u.o));
    c += read(uv + vec2(-u.o, u.o));
    outColor = vec4(c * 0.2, 1.0);
}
