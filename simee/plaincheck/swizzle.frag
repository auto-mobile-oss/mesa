#version 450
layout(push_constant) uniform Push { vec4 a; vec4 b; };
layout(location = 0) out vec4 o;
void main() { o = a.bgra; }
