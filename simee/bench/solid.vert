#version 450
// Instances of a quad at hashed places and sizes, each one premultiplied color, for solid.frag. Most
// give arcCoord no gradient, as Skia does for the inside of a rounded rectangle, so every pixel is the
// same color (llvmpipe's lp_solid.c). One in four is rotated, so it is drawn as triangles, and one in
// four is a corner, whose coverage does vary.
layout(location = 0) in vec2 inPosition;
layout(location = 1) in vec2 texCoord;
layout(location = 0) flat out vec4 color;
layout(location = 1) out vec2 arcCoord;
uint state;
float rnd() {
    state = (state ^ (state >> 15)) * 0x2c1b3c6du;
    state = (state ^ (state >> 12)) * 0x297a2d39u;
    state ^= state >> 15;
    return float(state & 0xffffu) / 65535.0;
}
void main() {
    int i = gl_InstanceIndex;
    state = uint(i + 1) * 0x9e3779b1u;
    vec2 center = vec2(rnd(), rnd()) * 2.0 - 1.0;
    vec2 size = vec2(rnd(), rnd()) * 0.5 + 0.005;
    float angle = i % 4 == 1 ? rnd() * 3.0 : 0.0;
    vec2 p = inPosition * size;
    gl_Position = vec4(center + vec2(p.x * cos(angle) - p.y * sin(angle), p.x * sin(angle) + p.y * cos(angle)), 0, 1);
    float a = i % 5 == 0 ? 1.0 : rnd();
    color = vec4(vec3(rnd(), rnd(), rnd()) * a, a);
    arcCoord = i % 4 == 3 ? vec2(1.0 + texCoord.x, texCoord.y) : vec2(0, 1);
}
