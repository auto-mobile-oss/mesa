#version 450
// Instances of a quad for image.frag that are only scaled from top to bottom, on a 1000x1000 frame of a
// 730x730 layer: every column is one whole texel, as in a list that scrolls. Some end at the texture's
// right edge.
layout(location = 0) in vec2 inPosition;
layout(location = 1) in vec2 texCoord;
layout(location = 0) out vec2 uv;
layout(location = 1) flat out vec4 tint;
layout(location = 2) flat out vec4 subset;
uint state;
float rnd() {
    state = (state ^ (state >> 15)) * 0x2c1b3c6du;
    state = (state ^ (state >> 12)) * 0x297a2d39u;
    state ^= state >> 15;
    return float(state & 0xffffu) / 65535.0;
}
void main() {
    int i = gl_InstanceIndex;
    state = uint(i + 1) * 0x85ebca77u;
    vec2 size = floor(vec2(rnd(), rnd()) * 400.0) + 5.0;
    vec2 pos = floor(vec2(rnd(), rnd()) * (1000.0 - size));
    vec2 from = vec2(i % 3 == 0 ? 730.0 - size.x : floor(rnd() * (730.0 - size.x)), rnd() * 300.0);
    gl_Position = vec4((pos + texCoord * size) / 500.0 - 1.0, 0, 1);
    uv = (from + texCoord * size * vec2(1, mix(0.7, 1.0, rnd()))) / 730.0;
    subset = vec4(0, 0, 1, 1);
    tint = vec4(1);
}
