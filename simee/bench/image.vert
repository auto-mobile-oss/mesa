#version 450
// Instances of a quad at hashed places, sizes and scales, each drawing part of the texture as Skia's
// TextureOp does, for image.frag: a flat tint, and a flat rectangle the texcoord is clamped to, which
// half of them reach. Of eight, one is rotated, so it is drawn as triangles, and one is a single
// triangle, with vertex 3 moved onto vertex 0.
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
    vec2 center = vec2(rnd(), rnd()) * 2.0 - 1.0;
    vec2 size = vec2(rnd(), rnd()) * 0.4 + 0.005;
    float angle = i % 8 == 1 ? rnd() * 3.0 : 0.0;
    bool collapse = i % 8 == 3 && gl_VertexIndex == 3;
    vec2 p = (collapse ? vec2(-1) : inPosition) * size;
    gl_Position = vec4(center + vec2(p.x * cos(angle) - p.y * sin(angle), p.x * sin(angle) + p.y * cos(angle)), 0, 1);
    vec2 uv0 = vec2(rnd(), rnd()) * 0.5;
    vec2 uv1 = uv0 + size * mix(0.3, 1.2, rnd());
    uv = mix(uv0, uv1, collapse ? vec2(0) : texCoord);
    float inset = i % 2 == 0 ? 0.01 : -0.01;
    subset = vec4(uv0 + inset * size, uv1 - inset * size);
    float a = rnd();
    tint = i % 3 == 0 ? vec4(1) : i % 3 == 1 ? vec4(a) : vec4(vec3(rnd(), rnd(), rnd()) * a, a);
}
