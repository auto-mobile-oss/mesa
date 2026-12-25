#version 450
// What Skia draws a cached shape or shadow with: as image.frag, but of an 8-bit mask.
layout(binding = 0) uniform sampler2D texSampler;
layout(location = 0) in vec2 uv;
layout(location = 1) flat in vec4 tint;
layout(location = 2) flat in vec4 subset;
layout(location = 0) out vec4 outColor;
void main() { outColor = texture(texSampler, clamp(uv, subset.xy, subset.zw), -0.475).r * tint; }
