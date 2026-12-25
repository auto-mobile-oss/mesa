#version 450
// Android's stretch effect, as Skia compiles it: see src/gallium/drivers/llvmpipe/lp_stretch.h. The
// uniforms are at the same offsets, and the arithmetic is in the same order, as llvmpipe looks for both.
layout(binding = 0) uniform sampler2D texSampler;
layout(push_constant) uniform Uniforms {
    layout(offset = 16) mat3 toTexture;
    layout(offset = 68) float distanceX;
    layout(offset = 72) float distanceY;
    layout(offset = 76) float stretchedX;
    layout(offset = 80) float stretchedY;
    layout(offset = 84) float inverseX;
    layout(offset = 88) float inverseY;
    layout(offset = 92) float differenceX;
    layout(offset = 96) float differenceY;
    layout(offset = 100) float scrollX;
    layout(offset = 104) float scrollY;
    layout(offset = 108) float amountX;
    layout(offset = 112) float amountY;
    layout(offset = 116) float sizeX;
    layout(offset = 120) float sizeY;
    layout(offset = 124) float k;
} u;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outColor;
float ease(float d, float inverse) { return (1.0 - u.k) + d * inverse * u.k; }
float atStart(float p, float amount, float dist, float inverse, float stretched) {
    float d = dist - p;
    return stretched - d / (1.0 + amount * ease(d, inverse));
}
float atEnd(float p, float amount, float end, float inverse, float stretched, float size) {
    float d = p - end;
    return size - (stretched - d / (1.0 - amount * ease(d, inverse)));
}
float stretch(float p, float amount, float dist, float inverse, float stretched, float difference, float size) {
    if (amount > 0.0) {
        if (p <= dist) p = atStart(p, amount, dist, inverse, stretched);
        else p = difference + p;
    } else if (amount < 0.0) {
        float end = size - dist;
        if (p >= end) p = atEnd(p, amount, end, inverse, stretched, size);
        else p = -difference + p;
    }
    return p;
}
void main() {
    float x = uv.x + u.scrollX;
    float y = uv.y + u.scrollY;
    x = stretch(x, u.amountX, u.distanceX, u.inverseX, u.stretchedX, u.differenceX, u.sizeX);
    y = stretch(y, u.amountY, u.distanceY, u.inverseY, u.stretchedY, u.differenceY, u.sizeY);
    outColor = texture(texSampler, (u.toTexture * vec3(x, y, 1.0)).xy, -0.475);
}
