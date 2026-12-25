#version 450
// What Skia's TextureOp draws an image with: a biased read, clamped to part of the texture, times a color.
layout(binding = 0) uniform sampler2D texSampler;
layout(location = 0) in vec2 uv;
layout(location = 1) flat in vec4 tint;
layout(location = 2) flat in vec4 subset;
layout(location = 0) out vec4 outColor;
void main() { outColor = texture(texSampler, clamp(uv, subset.xy, subset.zw), -0.475) * tint; }
