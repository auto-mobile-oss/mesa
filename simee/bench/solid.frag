#version 450
// The coverage of Skia's FillRRectOp: 1 inside, antialiased at the corners.
layout(location = 0) flat in vec4 color;
layout(location = 1) in vec2 arcCoord;
layout(location = 0) out vec4 outColor;
void main() {
    float coverage;
    if (arcCoord.x == 0.0) {
        coverage = arcCoord.y;
    } else {
        float fn = arcCoord.x * (arcCoord.x - 2.0) + arcCoord.y * arcCoord.y;
        coverage = clamp(0.5 - fn / fwidth(fn), 0.0, 1.0);
    }
    outColor = color * coverage;
}
