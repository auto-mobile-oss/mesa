#version 450
// One full-frame quad for image.frag that clamps a 2:1 read, on a 1000x1000 frame of a 730x730 layer.
// In the first column of 64-pixel tiles both ends of a row are clamped, 63 texels apart, so the ends
// alone look like a 1:1 copy.
layout(location = 0) in vec2 inPosition;
layout(location = 1) in vec2 texCoord;
layout(location = 0) out vec2 uv;
layout(location = 1) flat out vec4 tint;
layout(location = 2) flat out vec4 subset;
void main() {
    gl_Position = vec4(inPosition, 0, 1);
    uv = (texCoord * 1000.0 * vec2(2, 1) + vec2(68, 0)) / 730.0;
    subset = vec4(100.5, 0.5, 163.5, 729.5) / 730.0;
    tint = vec4(1);
}
