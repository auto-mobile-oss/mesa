#version 450
// Instances of a small quad at hashed whole pixels of a 1000x1000 target, each a 1:1 piece of the
// 730x730 texture, as Skia draws text for glyph.frag: the color is not flat, but the same at every
// vertex. Of 16, one has a color that varies, one is skewed, one is scaled so that samples fall on
// texel boundaries, one starts half a pixel off, so that they all do, and one has a w other than 1.
layout(location = 0) in vec2 inPosition;
layout(location = 1) in vec2 texCoord;
layout(location = 0) out vec2 uv;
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
    state = uint(i + 1) * 0x85ebca77u;
    vec2 size = floor(vec2(rnd(), rnd()) * 20.0) + 4.0;
    vec2 p = floor(vec2(rnd(), rnd()) * 1000.0) - 10.0 + texCoord * size;
    if (i % 16 == 1) p += vec2(texCoord.y, -texCoord.x) * size.x * 0.5;
    if (i % 16 == 2) p += texCoord * size * 0.5;
    if (i % 16 == 4) p += 0.5;
    gl_Position = vec4(p / 500.0 - 1.0, 0, 1) * (i % 16 == 5 ? 3.0 : 1.0);
    uv = (floor(vec2(rnd(), rnd()) * 700.0) + texCoord * size) / 730.0;
    float a = i % 2 == 0 ? 1.0 : rnd();
    color = i % 3 == 0 ? vec4(a) : vec4(vec3(rnd(), rnd(), rnd()) * a, a);
    if (i % 16 == 3) color *= 1.0 - 0.5 * texCoord.x;
}
