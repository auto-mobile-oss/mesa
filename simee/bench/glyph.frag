#version 450
// What Skia draws text with: a color times a biased read of an 8-bit mask.
layout(binding = 0) uniform sampler2D texSampler;
layout(location = 0) in vec2 uv;
layout(location = 1) in vec4 color;
layout(location = 0) out vec4 outColor;
void main() { outColor = color * texture(texSampler, uv, -0.475).r; }
