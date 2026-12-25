#version 450
// Instances of a quad for cover.frag, on a 1000x1000 frame. Of eight, five have a coverage of one and two a
// lower one, both constant, which llvmpipe has a fast path for. The other's has a gradient.
layout(location = 0) in vec2 inPosition;
layout(location = 1) in vec2 texCoord;
layout(location = 0) out vec2 uv;
layout(location = 1) out float coverage;
uint state;
float rnd() {
    state = (state ^ (state >> 15)) * 0x2c1b3c6du;
    state = (state ^ (state >> 12)) * 0x297a2d39u;
    state ^= state >> 15;
    return float(state & 0xffffu) / 65535.0;
}
void main() {
    state = uint(gl_InstanceIndex + 1) * 0x85ebca77u;
    vec2 size = floor(vec2(rnd(), rnd()) * 400.0) + 5.0;
    vec2 pos = floor(vec2(rnd(), rnd()) * (1000.0 - size));
    gl_Position = vec4((pos + texCoord * size) / 500.0 - 1.0, 0, 1);
    uv = vec2(rnd(), rnd()) * 0.8 + texCoord * size / 1000.0 * mix(0.4, 2.0, rnd());
    int i = gl_InstanceIndex % 8;
    coverage = i < 5 ? 1.0 : i < 7 ? rnd() : texCoord.x;
}
