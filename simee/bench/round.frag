#version 450
// Skia's CircularRRectOp, filled: 1 inside, antialiased over the last pixel.
layout(location = 0) in vec4 circleEdge;
layout(location = 1) in vec4 color;
layout(location = 0) out vec4 outColor;
void main() {
    float d = length(circleEdge.xy);
    outColor = color * clamp(circleEdge.z * (1.0 - d), 0.0, 1.0);
}
