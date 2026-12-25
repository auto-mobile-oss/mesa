#version 450
// Instances of the parts that Skia draws a rounded rectangle of, for round.frag, on a target of 1000
// pixels: corners, with the center of the circle at one of their own, and sides as deep as the radius,
// where the edge distance varies in one direction only. One in seven is rotated, and one in five is
// opaque.
layout(location = 0) in vec2 inPosition;
layout(location = 1) in vec2 texCoord;
layout(location = 0) out vec4 circleEdge;
layout(location = 1) out vec4 color;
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
    float radius = 3.0 + floor(rnd() * 70.0) + (i % 3 == 0 ? rnd() : 0.0);
    if (i % 10 == 3 || i % 10 == 5) radius += 250.0;  // deep enough to cover whole tiles
    float side = 20.0 + rnd() * 600.0;
    int kind = i % 6;
    vec2 size = (kind < 2 ? vec2(radius) : kind < 4 ? vec2(side, radius) : vec2(radius, side)) / 1000.0;
    float angle = i % 7 == 1 ? rnd() * 3.0 : 0.0;
    vec2 p = inPosition * size;
    gl_Position = vec4(center + vec2(p.x * cos(angle) - p.y * sin(angle), p.x * sin(angle) + p.y * cos(angle)), 0, 1);
    vec2 e = i % 2 == 0 ? texCoord : texCoord - 1.0;
    if (kind >= 2 && kind < 4) e.x = 0.0;
    if (kind >= 4) e.y = 0.0;
    circleEdge = vec4(e, radius, 0);
    float a = i % 5 == 0 ? 1.0 : rnd();
    color = vec4(vec3(rnd(), rnd(), rnd()) * a, a);
}
