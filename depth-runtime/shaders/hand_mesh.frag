#version 450
layout(location = 0) in vec3 normal;
layout(location = 1) in vec3 toEye;
layout(location = 2) in vec4 color;

layout(push_constant) uniform MeshPush {
    mat4 viewProjection;
    vec4 eye;    // xyz: eye position in LOCAL space; w: outline extrusion metres
    vec4 style;  // x: fillAlpha, y: outlineAlpha, z: rimPower, w: passMode (0=surface+rim, 1=outline)
} push;

layout(location = 0) out vec4 outColor;

void main() {
    const float fillAlpha = clamp(push.style.x, 0.0, 1.0);
    const float outlineAlpha = clamp(push.style.y, 0.0, 1.0);
    const vec3 outlineRgb = mix(color.rgb, vec3(1.0), 0.50);

    if (push.style.w > 0.5) {
        // Inverted-hull outer silhouette outline: crisp and less translucent than the interior.
        outColor = vec4(outlineRgb * outlineAlpha, outlineAlpha);
        return;
    }

    // Translucent front surface with headlight shading and a less-translucent Fresnel silhouette rim.
    const vec3 n = normalize(normal);
    const vec3 v = normalize(toEye);
    const float facing = clamp(dot(n, v), 0.0, 1.0);
    const float grazing = max(1.0 - facing, 1e-4);
    const float rim = smoothstep(0.45, 0.90, pow(grazing, max(push.style.z, 0.1)));
    const vec3 lit = color.rgb * (0.42 + 0.58 * facing);
    const vec3 rgb = mix(lit, outlineRgb, rim * 0.85);
    const float alpha = mix(fillAlpha, outlineAlpha, rim);
    // Premultiplied alpha for the OpenXR alpha-blended passthrough projection layer.
    outColor = vec4(rgb * alpha, alpha);
}
