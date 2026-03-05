#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring> // for memcpy
#include <iostream>
#include <random>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

// ------------------------- Small helpers -------------------------

static void glfw_error_callback(int code, const char* desc) {
    std::cerr << "GLFW error " << code << ": " << (desc ? desc : "") << "\n";
}

static GLuint compile_shader(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);

    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        GLint len = 0;
        glGetShaderiv(s, GL_INFO_LOG_LENGTH, &len);
        std::string log(len, '\0');
        glGetShaderInfoLog(s, len, nullptr, log.data());
        std::cerr << "Shader compile failed: " << log << "\n";
        glDeleteShader(s);
        return 0;
    }
    return s;
}

static GLuint link_program(GLuint vs, GLuint fs) {
    GLuint p = glCreateProgram();
    glAttachShader(p, vs);
    glAttachShader(p, fs);
    glLinkProgram(p);

    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        GLint len = 0;
        glGetProgramiv(p, GL_INFO_LOG_LENGTH, &len);
        std::string log(len, '\0');
        glGetProgramInfoLog(p, len, nullptr, log.data());
        std::cerr << "Program link failed: " << log << "\n";
        glDeleteProgram(p);
        return 0;
    }
    return p;
}

static float clampf(float v, float lo, float hi) {
    return std::max(lo, std::min(v, hi));
}

static float wrapf(float x, float range) {
    if (range <= 0.0f) return 0.0f;
    x = std::fmod(x, range);
    if (x < 0.0f) x += range;
    return x;
}

// ------------------------- Camera state -------------------------

struct Camera2D {
    float cx = 0.0f;  // map pixels
    float cy = 0.0f;

    float zoom = 1.0f;       // >1 zoom in
    float zoom_step = 1.12f;
    float pan_speed = 800.0f; // pixels/sec at zoom=1
};

static Camera2D g_cam;
static int g_img_w = 0;
static int g_img_h = 0;

static void clamp_camera_to_image(int win_w, int win_h) {
    float min_zoom_x = (g_img_w > 0) ? (static_cast<float>(win_w) / static_cast<float>(g_img_w)) : 1.0f;
    float min_zoom_y = (g_img_h > 0) ? (static_cast<float>(win_h) / static_cast<float>(g_img_h)) : 1.0f;

    float min_zoom = std::max(min_zoom_x, min_zoom_y);
    float max_zoom = 200.0f;
    g_cam.zoom = clampf(g_cam.zoom, min_zoom, max_zoom);

    float view_h = (win_h / g_cam.zoom);

    // Wrap X
    g_cam.cx = wrapf(g_cam.cx, static_cast<float>(g_img_w));

    // Clamp Y
    float half_h = view_h * 0.5f;
    if (view_h >= g_img_h) {
        g_cam.cy = g_img_h * 0.5f;
    } else {
        g_cam.cy = clampf(g_cam.cy, half_h, g_img_h - half_h);
    }
}

static void scroll_callback(GLFWwindow* window, double /*xoff*/, double yoff) {
    if (yoff > 0) g_cam.zoom *= g_cam.zoom_step;
    else if (yoff < 0) g_cam.zoom /= g_cam.zoom_step;

    int w, h;
    glfwGetFramebufferSize(window, &w, &h);
    clamp_camera_to_image(w, h);
}

static void framebuffer_size_callback(GLFWwindow* /*window*/, int w, int h) {
    glViewport(0, 0, w, h);
    clamp_camera_to_image(w, h);
}

static void screen_to_map(GLFWwindow* window, double mx, double my,
                          float& outMapX, float& outMapY)
{
    int fb_w, fb_h;
    glfwGetFramebufferSize(window, &fb_w, &fb_h);

    // Camera view in map pixels
    float view_w = fb_w / g_cam.zoom;
    float view_h = fb_h / g_cam.zoom;

    float left   = g_cam.cx - view_w * 0.5f;
    float bottom = g_cam.cy - view_h * 0.5f;

    // Screen -> NDC
    float x_ndc = (float)((mx / (double)fb_w) * 2.0 - 1.0);
    float y_ndc = (float)(1.0 - (my / (double)fb_h) * 2.0);

    // NDC -> map pixels
    outMapX = left   + (x_ndc + 1.0f) * 0.5f * view_w;
    outMapY = bottom + (y_ndc + 1.0f) * 0.5f * view_h;

    // Apply world rules
    outMapX = wrapf(outMapX, (float)g_img_w);                     // east/west wrap
    outMapY = clampf(outMapY, 0.0f, (float)(g_img_h - 1));        // north/south clamp
}

// ------------------------- Rendering backend -------------------------

struct MapRenderer {
    GLuint tex = 0;
    GLuint vao = 0, vbo = 0, ebo = 0;
    GLuint prog = 0;

    GLint loc_origin = -1;
    GLint loc_scale  = -1;

    bool init(int img_w, int img_h, int channels, unsigned char* data) {
        GLenum src_format = (channels == 4) ? GL_RGBA : GL_RGB;
        GLenum internal_format = (channels == 4) ? GL_RGBA8 : GL_RGB8;

        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, tex);

        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexImage2D(GL_TEXTURE_2D, 0, internal_format, img_w, img_h, 0, src_format, GL_UNSIGNED_BYTE, data);

        // Fullscreen quad
        float verts[] = {
            // pos      uv
            -1.f, -1.f, 0.f, 0.f,
             1.f, -1.f, 1.f, 0.f,
             1.f,  1.f, 1.f, 1.f,
            -1.f,  1.f, 0.f, 1.f
        };
        unsigned int idx[] = { 0,1,2, 0,2,3 };

        glGenVertexArrays(1, &vao);
        glGenBuffers(1, &vbo);
        glGenBuffers(1, &ebo);

        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, sizeof(verts), verts, GL_STATIC_DRAW);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(idx), idx, GL_STATIC_DRAW);

        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4*sizeof(float), (void*)0);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4*sizeof(float), (void*)(2*sizeof(float)));

        const char* vs_src = R"GLSL(
            #version 330 core
            layout(location=0) in vec2 aPos;
            layout(location=1) in vec2 aUV;
            out vec2 vUV;
            void main() {
                vUV = aUV;
                gl_Position = vec4(aPos, 0.0, 1.0);
            }
        )GLSL";

        const char* fs_src = R"GLSL(
            #version 330 core
            in vec2 vUV;
            out vec4 FragColor;

            uniform sampler2D uTex;
            uniform vec2 uUVOrigin;
            uniform vec2 uUVScale;

            void main() {
                vec2 uv = uUVOrigin + vUV * uUVScale;
                uv.x = fract(uv.x);
                uv.y = clamp(uv.y, 0.0, 1.0);
                FragColor = texture(uTex, uv);
            }
        )GLSL";

        GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
        GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
        if (!vs || !fs) return false;

        prog = link_program(vs, fs);
        glDeleteShader(vs);
        glDeleteShader(fs);
        if (!prog) return false;

        glUseProgram(prog);
        glUniform1i(glGetUniformLocation(prog, "uTex"), 0);

        loc_origin = glGetUniformLocation(prog, "uUVOrigin");
        loc_scale  = glGetUniformLocation(prog, "uUVScale");
        return true;
    }

    void draw(float origin_u, float origin_v, float scale_u, float scale_v) {
        glUseProgram(prog);
        glUniform2f(loc_origin, origin_u, origin_v);
        glUniform2f(loc_scale,  scale_u,  scale_v);

        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, tex);

        glBindVertexArray(vao);
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, 0);
    }

    void destroy() {
        glDeleteProgram(prog);
        glDeleteTextures(1, &tex);
        glDeleteBuffers(1, &ebo);
        glDeleteBuffers(1, &vbo);
        glDeleteVertexArrays(1, &vao);
    }
};

// ------------------------- Game-side: Units -------------------------

static constexpr float PI = 3.14159265358979323846f;

static float wrap_delta_x(float from, float to, float map_w) {
    // smallest signed delta considering wrap in X
    float d = to - from;
    if (d >  map_w * 0.5f) d -= map_w;
    if (d < -map_w * 0.5f) d += map_w;
    return d;
}

static float wrap_pos_x(float x, float map_w) {
    return wrapf(x, map_w);
}

static float angle_wrap_pi(float a) {
    while (a >  PI) a -= 2.0f * PI;
    while (a < -PI) a += 2.0f * PI;
    return a;
}

struct UnitType {
    float w;     // width in map pixels
    float h;     // height in map pixels
    uint32_t rgba8; // packed ABGR/RGBA (your choice)
    uint32_t flags; // e.g. bit0 = horse, bit1 = elite, etc.
};
static std::vector<UnitType> g_unitTypes;

struct GroupUnitSlot {
    uint32_t typeId;
    uint32_t count;
};

struct Group {
    float x=0, y=0;
    float radius=2.f;
    float speed=0.25f;

    bool  hasTarget=false;
    float targetX=0, targetY=0;

    // movement interpolation (so shader can compute marching)
    float startX=0, startY=0;
    float deltaX=0;              // signed shortest delta X (wrap aware)
    float deltaY=0;
    float moveStartTime=0;       // seconds (glfwGetTime())
    float moveDist=0;

    // “how many visual soldiers”
    int unitCount = 2000;        // crank this up for epic scenes
    uint32_t seed = 1;           // stable randomness per group

    // idle motion (GPU-only)
    float idleAmp = 0.35f;     // map pixels max drift from slot (tune)
    float idleHz  = 0.35f;     // cycles/sec (tune)
    float idleDuty = 0.35f;    // 0..1 fraction of time units "move" (rest idle)
    float idleTimeBias = 0.0f;   // NEW
    float idleFreezeTime = 0.0f;   // NEW: latched when movement begins
};

struct GroupManager {
    std::vector<Group> groups;
    int selected = -1; // index into groups, -1 = none

    bool hasSelection() const { return selected >= 0 && selected < (int)groups.size(); }
    Group* selectedGroup() { return hasSelection() ? &groups[selected] : nullptr; }
};

static GroupManager g_groups;

static bool point_in_group_circle(float px, float py, const Group& g) {
    float dx = wrap_delta_x(g.x, px, (float)g_img_w); // signed shortest delta in X
    float dy = py - g.y;
    return (dx*dx + dy*dy) <= (g.radius * g.radius);
}

static void select_group_at(float mx, float my, GLFWwindow* window) {
    float wx, wy;
    screen_to_map(window, mx, my, wx, wy);

    int best = -1;
    float bestD2 = 0.f;

    for (int i = 0; i < (int)g_groups.groups.size(); ++i) {
        const auto& g = g_groups.groups[i];
        float dx = wrap_delta_x(g.x, wx, (float)g_img_w);
        float dy = wy - g.y;
        float d2 = dx*dx + dy*dy;

        if (d2 <= g.radius * g.radius) {
            if (best < 0 || d2 < bestD2) {
                best = i;
                bestD2 = d2;
            }
        }
    }

    g_groups.selected = best; // -1 if none → deselect
}

static void set_target_for_selected(float mx, float my, GLFWwindow* window) {
    Group* g = g_groups.selectedGroup();
    if (!g) return;

    float wx, wy;
    screen_to_map(window, mx, my, wx, wy);

    float now = (float)glfwGetTime();

    // If we were idle, latch freeze time once.
    // If we are already moving, DO NOT change idleFreezeTime.
    if (!g->hasTarget) {
        g->idleFreezeTime = now;
    }

    g->hasTarget = true;
    g->targetX = wx;
    g->targetY = wy;

    // re-snap movement (ok to do for marching)
    g->startX = g->x;
    g->startY = g->y;

    g->deltaX = wrap_delta_x(g->startX, g->targetX, (float)g_img_w);
    g->deltaY = (g->targetY - g->startY);

    g->moveDist = std::sqrt(g->deltaX*g->deltaX + g->deltaY*g->deltaY);
    g->moveStartTime = now;   // can change on re-target
}

static void update_group_motion(Group& g, float nowTime) {
    if (!g.hasTarget) {
        // Mark idle for shader
        g.moveDist = 0.0f;
        g.deltaX = 0.0f;
        g.deltaY = 0.0f;
        // Optional: keep base anchored to current position
        g.startX = g.x;
        g.startY = g.y;
        g.moveStartTime = nowTime;
        return;
    }

    if (g.moveDist < 1e-6f) { g.hasTarget = false; return; }

    float t = (nowTime - g.moveStartTime) * g.speed / g.moveDist;
    if (t >= 1.0f) {
        g.x = g.targetX;
        g.y = g.targetY;

        g.startX = g.x;
        g.startY = g.y;

        g.idleTimeBias -= (nowTime - g.idleFreezeTime);

        g.hasTarget = false;
        g.moveDist = 0.0f;
        g.deltaX = 0.0f;
        g.deltaY = 0.0f;

        g.moveStartTime = nowTime;
        return;
    }
    // interpolate with wrap-aware deltaX
    g.x = wrapf(g.startX + g.deltaX * t, (float)g_img_w);
    g.y = clampf(g.startY + g.deltaY * t, 0.f, (float)(g_img_h - 1));
}

struct GroupRenderer {
    GLuint vao=0, vbo=0, ebo=0;
    GLuint instVbo=0;
    GLuint prog=0;

    // per-instance: center (ndc), radius (ndc), mode (0=fill,1=outline)
    struct Instance { float cx, cy, r, mode; };

    bool init() {
        // Quad in local space [-1..1]
        float verts[] = { -1.f,-1.f,  1.f,-1.f,  1.f, 1.f,  -1.f, 1.f };
        unsigned int idx[] = { 0,1,2, 0,2,3 };

        glGenVertexArrays(1, &vao);
        glGenBuffers(1, &vbo);
        glGenBuffers(1, &ebo);
        glGenBuffers(1, &instVbo);

        glBindVertexArray(vao);

        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, sizeof(verts), verts, GL_STATIC_DRAW);

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(idx), idx, GL_STATIC_DRAW);

        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2*sizeof(float), (void*)0);

        glBindBuffer(GL_ARRAY_BUFFER, instVbo);
        glBufferData(GL_ARRAY_BUFFER, 0, nullptr, GL_STREAM_DRAW);

        // loc1: center
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4*sizeof(float), (void*)0);
        glVertexAttribDivisor(1, 1);

        // loc2: radius
        glEnableVertexAttribArray(2);
        glVertexAttribPointer(2, 1, GL_FLOAT, GL_FALSE, 4*sizeof(float), (void*)(2*sizeof(float)));
        glVertexAttribDivisor(2, 1);

        // loc3: mode
        glEnableVertexAttribArray(3);
        glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, 4*sizeof(float), (void*)(3*sizeof(float)));
        glVertexAttribDivisor(3, 1);

        const char* vs_src = R"GLSL(
            #version 330 core
            layout(location=0) in vec2 aLocal;
            layout(location=1) in vec2 iCenter;
            layout(location=2) in float iRadius;
            layout(location=3) in float iMode;

            out vec2 vLocal;
            out float vMode;

            // 2D viewport in pixels
            uniform vec2 uViewport;
            // outline thickness in pixels
            uniform float uLinePx;

            void main() {
                vMode = iMode;

                // Convert line thickness to an NDC expansion so the quad covers the AA band.
                // NDC per pixel: 2/width, 2/height. We take the larger to be safe.
                float ndcPerPx = max(2.0 / uViewport.x, 2.0 / uViewport.y);
                float expandNdc = (uLinePx + 2.0) * ndcPerPx; // +2px for AA headroom

                // Inflate radius in NDC so the quad isn't clipping the ring edge.
                float inflatedR = iRadius + expandNdc;

                // Local coords should correspond to the *inflated* quad
                // vLocal is used for distance; normalize back to the true circle radius.
                // That is: distance is computed in "true radius units"
                vLocal = aLocal * (inflatedR / max(iRadius, 1e-6));

                vec2 p = iCenter + aLocal * inflatedR;
                gl_Position = vec4(p, 0.0, 1.0);
            }
        )GLSL";

        const char* fs_src = R"GLSL(
            #version 330 core
            in vec2 vLocal;
            in float vMode;
            out vec4 FragColor;

            uniform vec4 uFillColor;
            uniform vec4 uLineColor;
            uniform float uLinePx;   // outline thickness in pixels
            uniform vec2 uViewport;  // framebuffer (w,h) in pixels

            void main() {
                // Fix aspect ratio: make distance calculation isotropic in screen space.
                // NDC x is "wider" when viewport is wide; compensate.
                float aspect = uViewport.x / uViewport.y;
                vec2 p = vec2(vLocal.x * aspect, vLocal.y);

                float d = length(p); // d==1 at the true circle boundary

                // One-pixel-ish AA band in distance units
                float aa = fwidth(d);

                if (vMode < 0.5) {
                    // Filled circle with smooth edge
                    float alpha = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, d);
                    FragColor = vec4(uFillColor.rgb, uFillColor.a * alpha);
                } else {
                    // Outline: thickness in pixels mapped into distance-space using derivatives.
                    // Convert desired pixels into "distance units" roughly by multiplying aa.
                    // This makes line thickness consistent on-screen.
                    float halfT = max(uLinePx * 0.5, 0.5) * aa;

                    float band = 1.0 - smoothstep(halfT - aa, halfT + aa, abs(d - 1.0));
                    FragColor = vec4(uLineColor.rgb, uLineColor.a * band);
                }
            }
        )GLSL";

        GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
        GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
        if (!vs || !fs) return false;

        prog = link_program(vs, fs);
        glDeleteShader(vs);
        glDeleteShader(fs);
        return prog != 0;
    }

    void draw(const std::vector<Instance>& instances, int fb_w, int fb_h,
              float linePx,
              const float fillRGBA[4],
              const float lineRGBA[4]) {
        if (instances.empty()) return;

        glUseProgram(prog);

        glUniform1f(glGetUniformLocation(prog, "uLinePx"), linePx);
        glUniform2f(glGetUniformLocation(prog, "uViewport"), (float)fb_w, (float)fb_h);

        glUniform4f(glGetUniformLocation(prog, "uFillColor"),
                    fillRGBA[0], fillRGBA[1], fillRGBA[2], fillRGBA[3]);
        glUniform4f(glGetUniformLocation(prog, "uLineColor"),
                    lineRGBA[0], lineRGBA[1], lineRGBA[2], lineRGBA[3]);

        glBindVertexArray(vao);

        glBindBuffer(GL_ARRAY_BUFFER, instVbo);
        glBufferData(GL_ARRAY_BUFFER,
                     (GLsizeiptr)(instances.size() * sizeof(Instance)),
                     instances.data(),
                     GL_STREAM_DRAW);

        glDisable(GL_DEPTH_TEST);
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

        glDrawElementsInstanced(GL_TRIANGLES, 6, GL_UNSIGNED_INT, 0, (GLsizei)instances.size());
    }

    void destroy() {
        glDeleteProgram(prog);
        glDeleteBuffers(1, &instVbo);
        glDeleteBuffers(1, &ebo);
        glDeleteBuffers(1, &vbo);
        glDeleteVertexArrays(1, &vao);
    }
};

struct MassUnitRenderer {
    // Each instance is just (groupId, unitId)
    struct InstanceKey { uint32_t groupId; uint32_t unitId; };

    GLuint vao=0, vbo=0, ebo=0;
    GLuint instVbo=0;

    GLuint groupBuf=0;      // GL_TEXTURE_BUFFER backing storage
    GLuint groupTex=0;      // GL_TEXTURE_BUFFER object

    GLuint prog=0;

    // Uniform locations (cache)
    GLint loc_time=-1, loc_camLB=-1, loc_viewSize=-1, loc_mapW=-1, loc_groupBuf=-1;

    bool init() {
        // quad geometry
        float verts[] = {
            -1.f,-1.f,
             1.f,-1.f,
             1.f, 1.f,
            -1.f, 1.f
        };
        unsigned int idx[] = {0,1,2, 0,2,3};

        glGenVertexArrays(1, &vao);
        glGenBuffers(1, &vbo);
        glGenBuffers(1, &ebo);
        glGenBuffers(1, &instVbo);

        glBindVertexArray(vao);

        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, sizeof(verts), verts, GL_STATIC_DRAW);

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(idx), idx, GL_STATIC_DRAW);

        // aLocal at location=0
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2*sizeof(float), (void*)0);

        // instance keys at location=1 as uvec2
        glBindBuffer(GL_ARRAY_BUFFER, instVbo);
        glBufferData(GL_ARRAY_BUFFER, 0, nullptr, GL_STREAM_DRAW);

        glEnableVertexAttribArray(1);
        glVertexAttribIPointer(1, 2, GL_UNSIGNED_INT, sizeof(InstanceKey), (void*)0);
        glVertexAttribDivisor(1, 1);

        // Group TBO
        glGenBuffers(1, &groupBuf);
        glGenTextures(1, &groupTex);
        glBindTexture(GL_TEXTURE_BUFFER, groupTex);
        glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA32F, groupBuf);

        const char* vs_src = R"GLSL(
            #version 330 core
            layout(location=0) in vec2 aLocal;
            layout(location=1) in uvec2 iKey; // (groupId, unitId)

            uniform samplerBuffer uGroupBuf;
            uniform float uTime;
            uniform vec2  uCamLeftBottom; // (left,bottom) in map pixels
            uniform vec2  uViewSize;      // (view_w,view_h) in map pixels
            uniform float uMapW;

            uint hash_u32(uint x) {
                x ^= x >> 16;
                x *= 0x7feb352du;
                x ^= x >> 15;
                x *= 0x846ca68bu;
                x ^= x >> 16;
                return x;
            }
            float u01(uint x) { return float(x) / 4294967295.0; }

            vec4 G(int gid, int which) {
                return texelFetch(uGroupBuf, gid*5 + which); // was *4
            }

            vec2 rot2(vec2 p, float a) {
                float c = cos(a), s = sin(a);
                return vec2(c*p.x - s*p.y, s*p.x + c*p.y);
            }

            float angle_mix(float a, float b, float t)
            {
                // Blend in direction-vector space to avoid wrap issues at +/-PI
                vec2 va = vec2(cos(a), sin(a));
                vec2 vb = vec2(cos(b), sin(b));
                vec2 v  = mix(va, vb, t);

                // avoid NaN if v is ~0
                float l = length(v);
                if (l < 1e-6) return a;
                v /= l;

                return atan(v.y, v.x);
            }

            void main() {
                uint gid = iKey.x;
                uint uid = iKey.y;

                vec4 g0 = G(int(gid), 0); // startX,startY,targetX,targetY
                vec4 g1 = G(int(gid), 1); // deltaX,deltaY,moveStartTime,moveDist
                vec4 g2 = G(int(gid), 2); // radius,speed,unitCount,seedBits
                vec4 g3 = G(int(gid), 3); // idleAmp,idleHz,idleDuty,unused
                vec4 g4 = G(int(gid), 4);

                vec2 start = g0.xy;
                vec2 delta = g1.xy;
                float t0   = g1.z;
                float dist = max(g1.w, 1e-6);

                float radius = g2.x;
                float speed  = g2.y;
                float unitCount = max(g2.z, 1.0);
                uint seed = floatBitsToUint(g2.w);

                // marching 0..1

                float idleBias      = g4.x;
                float idleFreezeTime = g4.y;

                float distRaw = g1.w;
                float prog = clamp((uTime - t0) * speed / max(distRaw, 1e-6), 0.0, 1.0);
                vec2 base = start + delta * prog;
                float moving = (distRaw > 1e-5 && prog < 0.999) ? 1.0 : 0.0;

                float turnSeconds = 0.25;
                float tSinceStart = uTime - t0;

                // ramp in over turnSeconds
                float wIn = smoothstep(0.0, turnSeconds, tSinceStart);

                // ramp out over turnSeconds using time-to-arrival
                float moveTime = distRaw / speed;               // seconds for full move
                float tToEnd   = moveTime - tSinceStart;
                float wOut     = smoothstep(0.0, turnSeconds, tToEnd);

                // influence
                float moveInfluence = wIn * wOut * moving;

                float tIdle = mix(uTime + idleBias, idleFreezeTime + idleBias, moving);
                
                // ----------------------------------------------------
                // Roaming anywhere in disk (continuous, deterministic)
                // pos = f(seed, uid, time), no per-unit state needed.
                // ----------------------------------------------------
                uint hb = hash_u32(seed ^ (uid * 747796405u + 2891336453u));

                // 0..1 randoms
                float b0 = u01(hb);
                float b1 = u01(hash_u32(hb ^ 0xA511E9B3u));
                float b2 = u01(hash_u32(hb ^ 0xB3D5A3F3u));
                float b3 = u01(hash_u32(hb ^ 0x68bc21ebu));
                float b4 = u01(hash_u32(hb ^ 0x9e3779b9u));
                float b5 = u01(hash_u32(hb ^ 0x7f4a7c15u));

                // Idle controls
                float idleAmp  = g3.x;                 // interpreted as "roam radius" in map px
                float idleHz   = max(g3.y, 0.001);     // base frequency scale
                float idleDuty = clamp(g3.z, 0.0, 1.0);// how often "active"

                // Smooth activity gate (0..1). When low, unit nearly stops.
                float gateHz    = idleHz * (0.10 + 0.30 * b0);
                float gatePhase = 6.2831853 * b1;
                float gateSig   = 0.5 + 0.5 * sin(6.2831853 * gateHz * tIdle + gatePhase);
                float thresh    = 1.0 - idleDuty;
                float gate      = smoothstep(thresh - 0.12, thresh + 0.12, gateSig);

                float holdHz = idleHz * (0.25 + 0.75 * b0);
                float segF   = tIdle * holdHz;
                float seg    = floor(segF);
                float segT   = fract(segF);

                uint hSeg = hash_u32(hb ^ uint(seg) ^ 0xC001D00Du);
                float segRand = u01(hSeg);
                float acti = step(segRand, idleDuty); // 1 active, 0 idle

                // Smoothly blend active/idle around segment boundary
                float edge = 0.10;
                float fade = min(smoothstep(0.0, edge, segT), 1.0 - smoothstep(1.0 - edge, 1.0, segT));

                // If acti, fade=1 most of the segment; if idle, fade=0 most of the segment
                float act = mix(0.0, 1.0, acti) * fade + mix(0.0, 1.0, acti) * (1.0 - fade);
                
                // Roam radius: allow roaming up to min(idleAmp, radius) but keep inside bubble.
                float roamR = min(idleAmp, radius * 0.95);

                // “Ergodic-ish” trajectory in polar form:
                // angle(t) and radius(t) are independent mixtures of sinusoids with per-unit frequencies/phases.
                // This makes units explore the whole disk rather than orbit a fixed home.
                float wA = 6.2831853 * idleHz * (0.35 + 1.20 * b2);
                float wB = 6.2831853 * idleHz * (0.60 + 1.80 * b3);
                float wC = 6.2831853 * idleHz * (0.25 + 1.40 * b4);
                float wD = 6.2831853 * idleHz * (0.45 + 2.10 * b5);

                float pA = 6.2831853 * u01(hash_u32(hb ^ 0x13579bdu));
                float pB = 6.2831853 * u01(hash_u32(hb ^ 0x2468aceu));
                float pC = 6.2831853 * u01(hash_u32(hb ^ 0x1234567u));
                float pD = 6.2831853 * u01(hash_u32(hb ^ 0x89abcdefu));

                // If idle this segment, freeze time at the start of the segment.
                // If active, use current time.
                float tFreeze = seg / holdHz;          // segment start time in seconds
                float tUse    = mix(tFreeze, tIdle, acti);

                // Small dt for finite difference (seconds). Tune if jittery.
                float dt = 0.04;

                // When idle (acti==0), don't rotate (keep last angle stable or random).
                // Easiest: if idle, set velocity to 0 so angle doesn't update.
                float tPrev = tUse - dt;

                // Evaluate at tUse
                float angNow = (wA * tUse + pA) + 0.65 * sin(wB * tUse + pB);

                float radSigNow = 0.5
                            + 0.35 * sin(wC * tUse + pC)
                            + 0.25 * sin(wD * tUse + pD);
                radSigNow = clamp(radSigNow, 0.0, 1.0);
                float rrNow = sqrt(radSigNow) * roamR;

                vec2 offsetNow = vec2(cos(angNow), sin(angNow)) * rrNow;

                // Evaluate at tPrev
                float angPrev = (wA * tPrev + pA) + 0.65 * sin(wB * tPrev + pB);

                float radSigPrev = 0.5
                                + 0.35 * sin(wC * tPrev + pC)
                                + 0.25 * sin(wD * tPrev + pD);
                radSigPrev = clamp(radSigPrev, 0.0, 1.0);
                float rrPrev = sqrt(radSigPrev) * roamR;

                vec2 offsetPrev = vec2(cos(angPrev), sin(angPrev)) * rrPrev;

                // Velocity in "group local" space
                vec2 vel = offsetNow - offsetPrev;

                // If idle, kill vel so orientation doesn't twitch while frozen
                vel *= acti;

                // Evaluate the roaming trajectory at tUse
                float ang = (wA * tUse + pA) + 0.65 * sin(wB * tUse + pB);

                float radSig = 0.5
                            + 0.35 * sin(wC * tUse + pC)
                            + 0.25 * sin(wD * tUse + pD);
                radSig = clamp(radSig, 0.0, 1.0);
                float rr = sqrt(radSig) * roamR;

                vec2 offset = offsetNow;

                // Final clamp inside group circle (safety)
                float L = length(offset);
                if (L > radius) offset *= (radius / L);

                vec2 world = base + offset;

                // choose wrapped X near camera center
                float camX = uCamLeftBottom.x + uViewSize.x * 0.5;
                float x0 = world.x;
                float x1 = world.x + uMapW;
                float x2 = world.x - uMapW;

                float bestX = x0;
                float bd = abs(x0 - camX);
                float dx1 = abs(x1 - camX);
                float dx2 = abs(x2 - camX);
                if (dx1 < bd) { bd = dx1; bestX = x1; }
                if (dx2 < bd) { bestX = x2; }

                // map->NDC
                float ndc_x = ((bestX - uCamLeftBottom.x) / uViewSize.x) * 2.0 - 1.0;
                float ndc_y = ((world.y - uCamLeftBottom.y) / uViewSize.y) * 2.0 - 1.0;

                // unit half size in map pixels
                float halfSizeMap = 0.05;
                float halfSizeNDC = halfSizeMap * (2.0 / uViewSize.x);

                // Compute facing angle from velocity
                float eps = 1e-5;
                float idleFace;
                if (dot(vel, vel) > eps) {
                    idleFace = atan(vel.y, vel.x);
                } else {
                    idleFace = (u01(hash_u32(hb ^ 0xDEADBEEFu)) * 6.2831853);
                }

                float marchFace = atan(delta.y, delta.x);

                // Smoothly rotate from wander to march and back
                float face = angle_mix(idleFace, marchFace, moveInfluence);

                // Rotate local quad, then scale
                vec2 local = rot2(aLocal, face) * halfSizeNDC;

                vec2 p = local + vec2(ndc_x, ndc_y);
                gl_Position = vec4(p, 0.0, 1.0);
            }
        )GLSL";

        const char* fs_src = R"GLSL(
            #version 330 core
            out vec4 FragColor;
            uniform vec4 uColor;
            void main() { FragColor = uColor; }
        )GLSL";

        GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
        GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
        if (!vs || !fs) return false;

        prog = link_program(vs, fs);
        glDeleteShader(vs);
        glDeleteShader(fs);
        if (!prog) return false;

        glUseProgram(prog);

        // bind samplerBuffer to texture unit 1 (avoid clobbering map's unit 0)
        loc_groupBuf = glGetUniformLocation(prog, "uGroupBuf");
        glUniform1i(loc_groupBuf, 1);

        loc_time     = glGetUniformLocation(prog, "uTime");
        loc_camLB    = glGetUniformLocation(prog, "uCamLeftBottom");
        loc_viewSize = glGetUniformLocation(prog, "uViewSize");
        loc_mapW     = glGetUniformLocation(prog, "uMapW");

        return true;
    }

    // packs groups into 3 vec4 per group (GL_RGBA32F)
    void upload_groups(const std::vector<Group>& groups) {
        std::vector<float> buf;
        buf.reserve(groups.size() * 5 * 4);

        for (const auto& g : groups) {
            // g0
            buf.insert(buf.end(), { g.startX, g.startY, g.targetX, g.targetY });
            // g1
            buf.insert(buf.end(), { g.deltaX, g.deltaY, g.moveStartTime, g.moveDist });
            // g2 (seed as float bits)
            uint32_t seedU = g.seed;
            float seedBits;
            static_assert(sizeof(seedBits) == sizeof(seedU), "seedBits size mismatch");
            std::memcpy(&seedBits, &seedU, sizeof(seedBits));

            buf.insert(buf.end(), { g.radius, g.speed, (float)g.unitCount, seedBits });
            // g3 (idle params)
            buf.insert(buf.end(), { g.idleAmp, g.idleHz, g.idleDuty, 0.0f });
            // g4 (NEW)
            buf.insert(buf.end(), { g.idleTimeBias, g.idleFreezeTime, 0.0f, 0.0f });
        }

        glBindBuffer(GL_TEXTURE_BUFFER, groupBuf);
        glBufferData(GL_TEXTURE_BUFFER, buf.size()*sizeof(float), buf.data(), GL_STREAM_DRAW);

        glBindTexture(GL_TEXTURE_BUFFER, groupTex);
        glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA32F, groupBuf);
    }

    // builds instance keys for ALL groups (you can cull groups later)
    void upload_instances(const std::vector<Group>& groups) {
        std::vector<InstanceKey> keys;
        size_t total = 0;
        for (auto& g : groups) total += (size_t)std::max(0, g.unitCount);
        keys.reserve(total);

        for (uint32_t gi = 0; gi < (uint32_t)groups.size(); ++gi) {
            const Group& g = groups[gi];
            for (uint32_t ui = 0; ui < (uint32_t)g.unitCount; ++ui) {
                keys.push_back({ gi, ui });
            }
        }

        glBindBuffer(GL_ARRAY_BUFFER, instVbo);
        glBufferData(GL_ARRAY_BUFFER, keys.size()*sizeof(InstanceKey), keys.data(), GL_STREAM_DRAW);

        // store count for draw call
        instanceCount = (GLsizei)keys.size();
    }

    void draw(float nowTime, float left, float bottom, float view_w, float view_h, float mapW) {
        if (instanceCount <= 0) return;

        glUseProgram(prog);
        glUniform1f(loc_time, nowTime);
        glUniform2f(loc_camLB, left, bottom);
        glUniform2f(loc_viewSize, view_w, view_h);
        glUniform1f(loc_mapW, mapW);

        glUniform4f(glGetUniformLocation(prog, "uColor"), 1.f, 0.f, 0.f, 1.f);

        // bind group TBO to unit 1
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_BUFFER, groupTex);

        glBindVertexArray(vao);

        glDisable(GL_DEPTH_TEST);
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

        glDrawElementsInstanced(GL_TRIANGLES, 6, GL_UNSIGNED_INT, 0, instanceCount);

        glDisable(GL_BLEND);
    }

    void destroy() {
        glDeleteProgram(prog);
        glDeleteTextures(1, &groupTex);
        glDeleteBuffers(1, &groupBuf);
        glDeleteBuffers(1, &instVbo);
        glDeleteBuffers(1, &ebo);
        glDeleteBuffers(1, &vbo);
        glDeleteVertexArrays(1, &vao);
    }

private:
    GLsizei instanceCount = 0;
};

static void mouse_button_callback(GLFWwindow* window, int button, int action, int /*mods*/) {
    if (action != GLFW_PRESS) return;

    double mx, my;
    glfwGetCursorPos(window, &mx, &my);

    if (button == GLFW_MOUSE_BUTTON_LEFT) {
        select_group_at((float)mx, (float)my, window);
    } else if (button == GLFW_MOUSE_BUTTON_RIGHT) {
        set_target_for_selected((float)mx, (float)my, window);
    }
}

struct HexCoord { int q=0, r=0; };

struct HexCell {
    HexCoord c;
    // your payload:
    int terrain = 0;
    float value = 0.0f;
    // etc...
};

struct HexGrid {
    // Pixel-aligned pointy-top-ish hex dimensions (map pixels)
    // w = half-width (edge x positions are multiples of w)
    // h = half-height to vertex
    float w = 5.0f;  // <-- this makes vertical edges align to every 10px
    float h = 6.0f;  // even so h/2 is integer (9)

    // Axial step sizes in pixels (integer-friendly)
    // x = (2w)*q + (w)*r
    // y = (3h/2)*r
    float stepX_q = 10.0f; // 2*w
    float stepX_r = 5.0f; // w
    float stepY_r = 9.0f; // 3*h/2  (for h=18)

    std::vector<HexCell> cells;

    int qMin=0, qMax=0, rMin=0, rMax=0;

    int index(int q, int r) const {
        if (q < qMin || q > qMax || r < rMin || r > rMax) return -1;
        int W = (qMax - qMin + 1);
        return (r - rMin) * W + (q - qMin);
    }

    HexCell* get(int q, int r) {
        int i = index(q,r);
        return (i >= 0) ? &cells[i] : nullptr;
    }
};

static inline void hex_axial_to_world(const HexGrid& grid, int q, int r, float& x, float& y) {
    // Pixel-aligned axial mapping:
    // x = (2w)*q + (w)*r
    // y = (3h/2)*r
    x = grid.stepX_q * (float)q + grid.stepX_r * (float)r;
    y = grid.stepY_r * (float)r;
}

static inline HexCoord hex_world_to_axial(const HexGrid& grid, float x, float y) {
    // Inverse:
    // r = y / stepY_r
    // q = (x - stepX_r*r) / stepX_q
    float rf = y / grid.stepY_r;
    float qf = (x - grid.stepX_r * rf) / grid.stepX_q;

    // cube rounding (axial q,r with s = -q-r)
    float xf = qf;
    float zf = rf;
    float yf = -xf - zf;

    int rx = (int)std::round(xf);
    int ry = (int)std::round(yf);
    int rz = (int)std::round(zf);

    float dx = std::fabs((float)rx - xf);
    float dy = std::fabs((float)ry - yf);
    float dz = std::fabs((float)rz - zf);

    if (dx > dy && dx > dz) rx = -ry - rz;
    else if (dy > dz)       ry = -rx - rz;
    else                    rz = -rx - ry;

    return { rx, rz };
}

static HexGrid build_hex_grid(int mapW, int mapH) {
    HexGrid grid;

    // compute bounds from pixel steps
    int rMax = (int)std::ceil(mapH / grid.stepY_r) + 2;
    int qMax = (int)std::ceil(mapW / grid.stepX_q) + 2;

    grid.qMin = -2;
    grid.rMin = -2;
    grid.qMax = qMax;
    grid.rMax = rMax;

    int W = (grid.qMax - grid.qMin + 1);
    int H = (grid.rMax - grid.rMin + 1);
    grid.cells.resize((size_t)W * (size_t)H);

    for (int r = grid.rMin; r <= grid.rMax; ++r) {
        for (int q = grid.qMin; q <= grid.qMax; ++q) {
            int idx = grid.index(q,r);
            grid.cells[idx].c = {q,r};
        }
    }
    return grid;
}

struct HexGridRenderer {
    // instance = world center in map pixels
    struct Instance { float cx, cy; };

    GLuint vao=0, cornerVbo=0, ebo=0, instVbo=0;
    GLuint prog=0;

    // cached uniforms
    GLint loc_camLB=-1, loc_viewSize=-1, loc_mapW=-1, loc_color=-1, loc_hexW=-1, loc_hexH=-1;

    bool init() {
        // 6 corner ids (0..5) stored as a float attribute
        float cornerIds[6] = { 0,1,2,3,4,5 };

        // 6 edges (12 indices) for GL_LINES: (0-1)(1-2)(2-3)(3-4)(4-5)(5-0)
        unsigned int idx[12] = { 0,1, 1,2, 2,3, 3,4, 4,5, 5,0 };

        glGenVertexArrays(1, &vao);
        glGenBuffers(1, &cornerVbo);
        glGenBuffers(1, &ebo);
        glGenBuffers(1, &instVbo);

        glBindVertexArray(vao);

        // aCornerId @ location 0
        glBindBuffer(GL_ARRAY_BUFFER, cornerVbo);
        glBufferData(GL_ARRAY_BUFFER, sizeof(cornerIds), cornerIds, GL_STATIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 1, GL_FLOAT, GL_FALSE, sizeof(float), (void*)0);

        // EBO for edges
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(idx), idx, GL_STATIC_DRAW);

        // Instance buffer: iCenter @ location 1
        glBindBuffer(GL_ARRAY_BUFFER, instVbo);
        glBufferData(GL_ARRAY_BUFFER, 0, nullptr, GL_STREAM_DRAW);

        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(Instance), (void*)0);
        glVertexAttribDivisor(1, 1);

        const char* vs_src = R"GLSL(
            #version 330 core
            layout(location=0) in float aCornerId; // 0..5
            layout(location=1) in vec2  iCenter;   // map pixels

            uniform vec2  uCamLeftBottom; // map pixels
            uniform vec2  uViewSize;      // map pixels
            uniform float uMapW;          // map pixels (for wrap)
            uniform float uHexW;          // half-width in pixels (e.g., 10)
            uniform float uHexH;          // half-height to vertex in pixels (e.g., 18)

            vec2 map_to_ndc(vec2 mp) {
                float ndc_x = ((mp.x - uCamLeftBottom.x) / uViewSize.x) * 2.0 - 1.0;
                float ndc_y = ((mp.y - uCamLeftBottom.y) / uViewSize.y) * 2.0 - 1.0;
                return vec2(ndc_x, ndc_y);
            }

            vec2 corner_offset(float id) {
                float hh = uHexH * 0.5; // requires even uHexH for integer half (18 -> 9)
                // pointy-top-ish pixel hex:
                // (0,-H), (W,-H/2), (W,H/2), (0,H), (-W,H/2), (-W,-H/2)
                if (id < 0.5) return vec2( 0.0, -uHexH);
                if (id < 1.5) return vec2( uHexW, -hh);
                if (id < 2.5) return vec2( uHexW,  hh);
                if (id < 3.5) return vec2( 0.0,  uHexH);
                if (id < 4.5) return vec2(-uHexW,  hh);
                return            vec2(-uHexW, -hh);
            }

            void main() {
                vec2 cornerOffset = corner_offset(aCornerId);

                float camX = uCamLeftBottom.x + uViewSize.x * 0.5;
                float x0 = iCenter.x;
                float x1 = iCenter.x + uMapW;
                float x2 = iCenter.x - uMapW;

                float bestX = x0;
                float bd = abs(x0 - camX);
                float d1 = abs(x1 - camX);
                float d2 = abs(x2 - camX);
                if (d1 < bd) { bd = d1; bestX = x1; }
                if (d2 < bd) { bestX = x2; }

                vec2 world = vec2(bestX, iCenter.y) + cornerOffset;
                gl_Position = vec4(map_to_ndc(world), 0.0, 1.0);
            }
        )GLSL";

        const char* fs_src = R"GLSL(
            #version 330 core
            out vec4 FragColor;
            uniform vec4 uColor;
            void main() { FragColor = uColor; }
        )GLSL";

        GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
        GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
        if (!vs || !fs) return false;

        prog = link_program(vs, fs);
        glDeleteShader(vs);
        glDeleteShader(fs);
        if (!prog) return false;

        glUseProgram(prog);
        loc_camLB    = glGetUniformLocation(prog, "uCamLeftBottom");
        loc_viewSize = glGetUniformLocation(prog, "uViewSize");
        loc_mapW     = glGetUniformLocation(prog, "uMapW");
        loc_hexW = glGetUniformLocation(prog, "uHexW");
        loc_hexH = glGetUniformLocation(prog, "uHexH");
        loc_color    = glGetUniformLocation(prog, "uColor");

        return true;
    }

    void upload_instances(const std::vector<Instance>& instances) {
        glBindBuffer(GL_ARRAY_BUFFER, instVbo);
        glBufferData(GL_ARRAY_BUFFER,
                     (GLsizeiptr)(instances.size() * sizeof(Instance)),
                     instances.data(),
                     GL_STREAM_DRAW);
        instanceCount = (GLsizei)instances.size();
    }

    void draw(float left, float bottom, float view_w, float view_h, float mapW,
              float hexW, float hexH, const float rgba[4]) {
        if (instanceCount <= 0) return;

        glUseProgram(prog);
        glUniform2f(loc_camLB, left, bottom);
        glUniform2f(loc_viewSize, view_w, view_h);
        glUniform1f(loc_mapW, mapW);
        glUniform1f(loc_hexW, hexW);
        glUniform1f(loc_hexH, hexH);
        glUniform4f(loc_color, rgba[0], rgba[1], rgba[2], rgba[3]);

        glBindVertexArray(vao);

        glDisable(GL_DEPTH_TEST);
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

        // Thin outlines: most drivers only guarantee width==1 in core profile
        glLineWidth(1.0f);

        // 12 indices, 6 vertices, instanced
        glDrawElementsInstanced(GL_LINES, 12, GL_UNSIGNED_INT, 0, instanceCount);

        glDisable(GL_BLEND);
    }

    void destroy() {
        glDeleteProgram(prog);
        glDeleteBuffers(1, &instVbo);
        glDeleteBuffers(1, &ebo);
        glDeleteBuffers(1, &cornerVbo);
        glDeleteVertexArrays(1, &vao);
    }

private:
    GLsizei instanceCount = 0;
};

static HexGrid g_hex;
static HexGridRenderer g_hexR;

// ------------------------- Main -------------------------

int main() {
    glfwSetErrorCallback(glfw_error_callback);

    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW\n";
        return -1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window = glfwCreateWindow(800, 600, "Map Explorer", nullptr, nullptr);
    if (!window) {
        std::cerr << "Failed to create window\n";
        glfwTerminate();
        return -1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        std::cerr << "Failed to initialize GLAD\n";
        glfwTerminate();
        return -1;
    }

    glfwSetScrollCallback(window, scroll_callback);
    glfwSetFramebufferSizeCallback(window, framebuffer_size_callback);
    glfwSetMouseButtonCallback(window, mouse_button_callback);

    // Load map image
    int channels = 0;
    stbi_set_flip_vertically_on_load(1);
    unsigned char* data = stbi_load("map.png", &g_img_w, &g_img_h, &channels, 0);
    if (!data) {
        std::cerr << "Failed to load map.png (place it next to the .exe in Debug)\n";
        glfwTerminate();
        return -1;
    }
    std::cout << "Loaded map.png: " << g_img_w << "x" << g_img_h << " channels=" << channels << "\n";

    g_hex = build_hex_grid(g_img_w, g_img_h);

    MapRenderer mapR;
    if (!mapR.init(g_img_w, g_img_h, channels, data)) {
        std::cerr << "Failed to init MapRenderer\n";
        stbi_image_free(data);
        glfwTerminate();
        return -1;
    }
    stbi_image_free(data);

    GroupRenderer groupR;
    if (!groupR.init()) {
        std::cerr << "Failed to init GroupRenderer\n";
        mapR.destroy();
        glfwTerminate();
        return -1;
    }

    MassUnitRenderer massR;
    if (!massR.init()) {
        std::cerr << "Failed to init MassUnitRenderer\n";
        groupR.destroy();
        mapR.destroy();
        glfwTerminate();
        return -1;
    }

    if (!g_hexR.init()) {
        std::cerr << "Failed to init HexGridRenderer\n";
        massR.destroy();
        groupR.destroy();
        mapR.destroy();
        glfwTerminate();
        return -1;
    }

    // Create one group in the center
    g_groups.groups.clear();
    g_groups.groups.push_back(Group{});
    {
        Group& g = g_groups.groups.back();
        g.x = g_img_w * 0.5f;
        g.y = g_img_h * 0.5f;
        g.startX = g.x;
        g.startY = g.y;
        g.targetX = g.x;
        g.targetY = g.y;
        g.deltaX = 0.0f;
        g.deltaY = 0.0f;
        g.moveDist = 0.0f;
        g.moveStartTime = (float)glfwGetTime();
        g.radius = 1.0f;
        g.speed  = 0.25f;
        g.unitCount = 20;
        g.idleAmp = g.radius * 0.95f;
        g.idleHz = 0.01f;
        g.idleDuty = 0.3;
    }
    g_groups.groups.push_back(Group{});
    {
        Group& g = g_groups.groups.back();
        g.x = g_img_w * 0.5f + 50.0f;
        g.y = g_img_h * 0.5f;
        g.startX = g.x;
        g.startY = g.y;
        g.targetX = g.x;
        g.targetY = g.y;
        g.deltaX = 0.0f;
        g.deltaY = 0.0f;
        g.moveDist = 1.0f;                 // avoid divide-by-zero in shader
        g.moveStartTime = (float)glfwGetTime();
        g.radius = 2.0f;
        g.speed  = 0.25f;
        g.unitCount = 10;
    }
    // optional: start selected
    // g_groups.selected = 0;

    // Camera init
    g_cam.cx = g_img_w * 0.5f;
    g_cam.cy = g_img_h * 0.5f;

    int fb_w, fb_h;
    glfwGetFramebufferSize(window, &fb_w, &fb_h);
    glViewport(0, 0, fb_w, fb_h);
    clamp_camera_to_image(fb_w, fb_h);

    double last = glfwGetTime();

    while (!glfwWindowShouldClose(window)) {
        double now = glfwGetTime();
        float dt = static_cast<float>(now - last);
        last = now;

        glfwGetFramebufferSize(window, &fb_w, &fb_h);

        // -------- Camera input --------
        float speed = g_cam.pan_speed * (dt / g_cam.zoom);
        if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) g_cam.cy += speed;
        if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) g_cam.cy -= speed;
        if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) g_cam.cx -= speed;
        if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) g_cam.cx += speed;

        clamp_camera_to_image(fb_w, fb_h);

        // -------- Compute camera window (map pixels) --------
        float view_w = fb_w / g_cam.zoom;
        float view_h = fb_h / g_cam.zoom;

        float left   = g_cam.cx - view_w * 0.5f;
        float bottom = g_cam.cy - view_h * 0.5f;

        // -------- Visibility thresholds --------
        static constexpr float UNIT_ZOOM_THRESHOLD = 40.0f;
        static constexpr float HEX_ZOOM_THRESHOLD  = 2.0f; // show hexes only when very zoomed in

        bool showUnits = (g_cam.zoom >= UNIT_ZOOM_THRESHOLD);
        bool showHex   = (g_cam.zoom >= HEX_ZOOM_THRESHOLD);

        // -------- Hex grid instances (culled to view) --------
        std::vector<HexGridRenderer::Instance> hexInst;

        if (showHex) {
            hexInst.reserve(4096);

            float margin = std::max(g_hex.w, g_hex.h) * 2.2f;

            float minX = left - margin;
            float maxX = left + view_w + margin;
            float minY = bottom - margin;
            float maxY = bottom + view_h + margin;

            for (const auto& cell : g_hex.cells) {
                float cx, cy;
                hex_axial_to_world(g_hex, cell.c.q, cell.c.r, cx, cy);

                if (cy < minY || cy > maxY) continue;

                float x0 = cx;
                float x1 = cx + (float)g_img_w;
                float x2 = cx - (float)g_img_w;

                bool in =
                    (x0 >= minX && x0 <= maxX) ||
                    (x1 >= minX && x1 <= maxX) ||
                    (x2 >= minX && x2 <= maxX);

                if (!in) continue;

                hexInst.push_back({ cx, cy });
            }
        }

        // upload once per frame (empty when zoomed out)
        g_hexR.upload_instances(hexInst);

        // Map UV window uniforms
        float scale_u  = view_w / g_img_w;
        float scale_v  = view_h / g_img_h;
        float origin_u = left   / g_img_w; // wraps in shader via fract
        float origin_v = bottom / g_img_h; // clamped by camera

        for (auto& g : g_groups.groups) {
            update_group_motion(g, (float)now); // <-- IMPORTANT: now, not dt
        }

        if (showUnits) {
            // send current group data to GPU (small)
            massR.upload_groups(g_groups.groups);

            // build (groupId, unitId) instance list (big)
            // NOTE: This is O(total units). Fine for thousands; for 100k+ you’ll want group culling first.
            massR.upload_instances(g_groups.groups);
        }

        // // -------- Compute group position in NDC (wrap-aware X) --------
        // float gx0 = group.x, gx1 = group.x + g_img_w, gx2 = group.x - g_img_w;
        // float bestGX = gx0;
        // float bestDist = std::abs(gx0 - g_cam.cx);
        // float d1 = std::abs(gx1 - g_cam.cx), d2 = std::abs(gx2 - g_cam.cx);
        // if (d1 < bestDist) { bestDist = d1; bestGX = gx1; }
        // if (d2 < bestDist) { bestDist = d2; bestGX = gx2; }

        // float groupNdcX = ((bestGX - left) / view_w) * 2.0f - 1.0f;
        // float groupNdcY = ((group.y - bottom) / view_h) * 2.0f - 1.0f;

        // float radiusNDC = group.radius * (2.0f / view_w);
        // float mode = showUnits ? 1.0f : 0.0f; // 0=filled when zoomed out, 1=outline when zoomed in

        // -------- Render (correct order) --------
        glClearColor(0.f, 0.f, 0.f, 1.f);
        glClear(GL_COLOR_BUFFER_BIT);

        // 1) Map pass
        mapR.draw(origin_u, origin_v, scale_u, scale_v);

        // 1.5) Hex grid overlay (thin white outlines)
        if (showHex) {
            const float white[4] = { 1.f, 1.f, 1.f, 0.5f };
            g_hexR.draw(left, bottom, view_w, view_h, (float)g_img_w, g_hex.w, g_hex.h, white);
        }

        std::vector<GroupRenderer::Instance> normalInst;
        std::vector<GroupRenderer::Instance> selectedInst;
        normalInst.reserve(g_groups.groups.size());
        selectedInst.reserve(1);

        for (int i = 0; i < (int)g_groups.groups.size(); ++i) {
            const Group& g = g_groups.groups[i];

            // wrap-aware X for drawing near camera
            float gx0 = g.x, gx1 = g.x + g_img_w, gx2 = g.x - g_img_w;
            float bestGX = gx0;
            float bestDist = std::abs(gx0 - g_cam.cx);
            float d1 = std::abs(gx1 - g_cam.cx), d2 = std::abs(gx2 - g_cam.cx);
            if (d1 < bestDist) { bestDist = d1; bestGX = gx1; }
            if (d2 < bestDist) { bestDist = d2; bestGX = gx2; }

            float ndcX = ((bestGX - left) / view_w) * 2.0f - 1.0f;
            float ndcY = ((g.y   - bottom) / view_h) * 2.0f - 1.0f;

            float radiusNDC = g.radius * (2.0f / view_w);
            float mode = showUnits ? 1.0f : 0.0f;

            GroupRenderer::Instance inst{ ndcX, ndcY, radiusNDC, mode };

            if (i == g_groups.selected) selectedInst.push_back(inst);
            else normalInst.push_back(inst);
        }

        // draw normal groups
        {
            const float fill[4] = { 0.9f, 0.2f, 0.2f, 0.45f };
            const float line[4] = { 1.0f, 0.2f, 0.2f, 0.70f };
            groupR.draw(normalInst, fb_w, fb_h, 1.0f, fill, line);
        }

        // draw selected group brighter + slightly thicker outline
        {
            const float fillSel[4] = { 0.15f, 0.75f, 1.0f, 0.20f };
            const float lineSel[4] = { 0.15f, 0.75f, 1.0f, 1.0f };
            groupR.draw(selectedInst, fb_w, fb_h, 2.0f, fillSel, lineSel);
        }

        // 3) Units pass (ONLY when zoomed in AND unitsActive)
        if (showUnits) {
            massR.draw((float)now, left, bottom, view_w, view_h, (float)g_img_w);
        }

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    massR.destroy();
    g_hexR.destroy();
    groupR.destroy();
    mapR.destroy();
    glfwTerminate();
    return 0;
}