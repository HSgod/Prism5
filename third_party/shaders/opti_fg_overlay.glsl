// SPDX-License-Identifier: GPL-3.0-or-later
// Test a screen-space stroke, not a rectangular HUD mask. Preserve edges
// shared by both frames, or a changing glyph beside a stable background.
bool overlay_stroke(ivec2 q, vec3 a, vec3 b, float hs) {
    vec3 an = texelFetch(t_frame_a, q, 0).rgb;
    vec3 bn = texelFetch(t_frame_b, q, 0).rgb;
    vec3 ea = a - an;
    vec3 eb = b - bn;
    float lo = min(mx3_rgb(ea), mx3_rgb(eb));
    float hi = max(mx3_rgb(ea), mx3_rgb(eb));
    bool steady = all(bvec2(lo > 0.045 * hs, mx3_rgb(ea - eb) < 0.35 * lo));
    bool glyph = all(bvec3(hi > 0.18 * hs, lo < 0.035 * hs, mx3_rgb(an - bn) < 0.012 * hs));
    return any(bvec2(steady, glyph));
}

bool gta_overlay(vec2 uv, ivec2 o, ivec2 out_hi, vec3 px_a0, vec3 px_b0, float hs) {
    // Map/compass and money regions only limit texture reads.
    // Moving world pixels still use the same flow as the center.
    bool overlay_zone = any(bvec3(all(bvec2(uv.x < 0.27, uv.y > 0.64)),
                                  all(bvec2(uv.x > 0.73, uv.y < 0.24)),
                                  all(bvec2(abs(uv.x - 0.5) < 0.24, uv.y < 0.14))));
    // Optional reticle and subtitle search. Only matching strokes
    // qualify, never the entire region or its moving background.
    if ((pc.flags & 512u) != 0u) {
        vec2 center = abs(uv - vec2(0.5));
        overlay_zone = overlay_zone || all(lessThan(center, vec2(0.035, 0.06))) ||
            (center.x < 0.32 && uv.y > 0.76 && uv.y < 0.96);
    }
    if (overlay_zone) {
        ivec2 delta = ivec2(2, 0);
        return any(bvec4(
            overlay_stroke(max(o - delta, ivec2(0)), px_a0, px_b0, hs),
            overlay_stroke(min(o + delta, out_hi), px_a0, px_b0, hs),
            overlay_stroke(max(o - delta.yx, ivec2(0)), px_a0, px_b0, hs),
            overlay_stroke(min(o + delta.yx, out_hi), px_a0, px_b0, hs)));
    }
    return false;
}

// GTA VI Focus (L3 + R3). Keep the real pixel when interpolation imports
// a yellow highlight. A uniform grade cancels, including during fade-out.
vec3 gta_focus_guard(vec3 generated, vec3 real_pixel) {
    float imported = min(generated.r, generated.g) - generated.b;
    float original = max(0.0, min(real_pixel.r, real_pixel.g) - real_pixel.b);
    // A weak yellow trail can sit below the hard cutoff. Fade only the
    // excess chroma back to the real sample, preserving uniform grading.
    float excess = imported - original;
    float weight = clamp((excess - 0.035) * 16.0, 0.0, 1.0);
    return mix(generated, real_pixel, weight);
}
