#version 450
// The end of Android's background blur, as Skia compiles it: see src/gallium/drivers/llvmpipe/lp_blur.h.
layout(binding = 0) uniform sampler2D blurred;
layout(binding = 2) uniform sampler2D sharp;
layout(push_constant) uniform Uniforms { layout(offset = 112) float mixed; } u;
layout(location = 0) in vec2 uv;
layout(location = 3) in vec2 sharpUv;
layout(location = 0) out vec4 outColor;
void main() {
    vec3 s = texture(sharp, sharpUv, -0.475).rgb;
    vec3 b = texture(blurred, uv, -0.475).rgb;
    outColor = vec4(s * (1.0 - u.mixed) + b * u.mixed, 1.0);
}
