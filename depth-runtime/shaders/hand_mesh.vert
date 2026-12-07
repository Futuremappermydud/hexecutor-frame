#version 450
// Smooth translucent hand mesh with optional normal extrusion for the outer silhouette outline.
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inColor;

layout(push_constant) uniform MeshPush {
    mat4 viewProjection;
    vec4 eye;    // xyz: eye position in LOCAL space; w: outline extrusion metres (0 for depth/fill)
    vec4 style;  // x: fillAlpha, y: outlineAlpha, z: rimPower, w: passMode (0=surface+rim, 1=outline)
} push;

layout(location = 0) out vec3 normal;
layout(location = 1) out vec3 toEye;
layout(location = 2) out vec4 color;

invariant gl_Position;

void main() {
    const vec3 n = normalize(inNormal);
    vec3 pos = inPosition;
    if (push.eye.w > 0.0) {
        const float dist = length(push.eye.xyz - inPosition);
        // Scale modestly with viewing distance so the outline reads crisply across arm's reach.
        const float width = push.eye.w * clamp(dist / 0.45, 0.55, 1.85);
        pos += n * width;
    }
    gl_Position = push.viewProjection * vec4(pos, 1.0);
    normal = n;
    toEye = push.eye.xyz - pos;
    color = inColor;
}
