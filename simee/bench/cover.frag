#version 450
// A texture times the coverage of an antialiased quad, as Skia draws a layer's edges and the part inside them.
layout(binding = 0) uniform sampler2D texSampler;
layout(location = 0) in vec2 uv;
layout(location = 1) in float coverage;
layout(location = 0) out vec4 outColor;
void main() { outColor = texture(texSampler, uv, -0.475) * coverage; }
