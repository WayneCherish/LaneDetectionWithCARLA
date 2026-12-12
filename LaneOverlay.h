#pragma once
// SurroundView3D 前视 AR 车道线叠加层（OpenGL 3.3 core）
// 放到 include/Render/LaneOverlay.h，在 Renderer 完成相机画面 blit 之后调用：
//
//   laneOverlay_.Update(frameId, laneRoot);   // 读取 <laneRoot>/%06d.json
//   laneOverlay_.Render(windowWidth, windowHeight);
//
// 关键点：UFLD-v2 输出的 (x,y) 已经是“原图像素坐标”，直接映射到 NDC 即可：
//   nx = 2*x/W - 1 ;  ny = 1 - 2*y/H
// 这里【不做】任何 homography / 3D 投影，避免重复变换导致错位。

#include <glad/glad.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace sv
{

class LaneOverlay
{
public:
    LaneOverlay() = default;
    ~LaneOverlay()
    {
        if (vao_) glDeleteVertexArrays(1, &vao_);
        if (vbo_) glDeleteBuffers(1, &vbo_);
        if (program_) glDeleteProgram(program_);
    }

    bool Initialize()
    {
        const char* vs =
            "#version 330 core\n"
            "layout(location=0) in vec2 aPos;\n"
            "void main(){ gl_Position = vec4(aPos, 0.0, 1.0); }\n";
        const char* fs =
            "#version 330 core\n"
            "out vec4 FragColor;\n"
            "void main(){ FragColor = vec4(0.10, 1.0, 0.25, 0.92); }\n"; // AR 绿
        program_ = MakeProgram(vs, fs);
        if (!program_) return false;

        glGenVertexArrays(1, &vao_);
        glGenBuffers(1, &vbo_);
        glBindVertexArray(vao_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), nullptr);
        glBindVertexArray(0);
        return true;
    }

    // 读取 WSL 检测器写出的 JSON；只取 lanes[].points，忽略其他字段
    void Update(int frameId, const std::string& laneRoot)
    {
        vertices_.clear();
        char name[64];
        std::snprintf(name, sizeof(name), "%06d.json", frameId);
        std::ifstream in(std::filesystem::path(laneRoot) / name);
        if (!in.is_open()) return;

        std::string text((std::istreambuf_iterator<char>(in)),
                         std::istreambuf_iterator<char>());
        int W = 1280, H = 720;
        auto number = [&](const std::string& key, int def) {
            auto p = text.find("\"" + key + "\"");
            if (p == std::string::npos) return def;
            p = text.find(':', p);
            if (p == std::string::npos) return def;
            return std::atoi(text.c_str() + p + 1);
        };
        W = number("width", W);
        H = number("height", H);

        // points: [[x,y],[x,y],...] —— 轻量扫描，避免引入 JSON 依赖
        size_t pos = 0;
        while ((pos = text.find("\"points\"", pos)) != std::string::npos)
        {
            auto lb = text.find('[', pos);
            auto rb = text.find(']', lb);
            if (lb == std::string::npos || rb == std::string::npos) break;
            std::string block = text.substr(lb, rb - lb);
            std::vector<std::pair<float, float>> poly;
            size_t q = 0;
            while ((q = block.find('[', q)) != std::string::npos)
            {
                auto e = block.find(']', q);
                if (e == std::string::npos) break;
                std::string pair = block.substr(q + 1, e - q - 1);
                auto comma = pair.find(',');
                if (comma != std::string::npos)
                {
                    float x = std::strtof(pair.substr(0, comma).c_str(), nullptr);
                    float y = std::strtof(pair.substr(comma + 1).c_str(), nullptr);
                    poly.emplace_back(x, y);
                }
                q = e + 1;
            }
            for (size_t i = 1; i < poly.size(); ++i)
            {
                // 像素 -> NDC；注意 Y 翻转
                vertices_.emplace_back(2.0f * poly[i - 1].first / W - 1.0f,
                                       1.0f - 2.0f * poly[i - 1].second / H);
                vertices_.emplace_back(2.0f * poly[i].first / W - 1.0f,
                                       1.0f - 2.0f * poly[i].second / H);
            }
            pos = rb + 1;
        }
    }

    void Render()
    {
        if (vertices_.empty()) return;
        glDisable(GL_DEPTH_TEST);
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glUseProgram(program_);
        glBindVertexArray(vao_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        glBufferData(GL_ARRAY_BUFFER,
                     vertices_.size() * 2 * sizeof(float),
                     vertices_.data(), GL_DYNAMIC_DRAW);
        glLineWidth(3.0f);
        glDrawArrays(GL_LINES, 0, static_cast<GLsizei>(vertices_.size()));
        glBindVertexArray(0);
        glUseProgram(0);
        glDisable(GL_BLEND);
        glEnable(GL_DEPTH_TEST);
    }

private:
    static GLuint MakeProgram(const char* vs, const char* fs)
    {
        auto compile = [](GLenum type, const char* src) {
            GLuint s = glCreateShader(type);
            glShaderSource(s, 1, &src, nullptr);
            glCompileShader(s);
            GLint ok = 0;
            glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
            if (!ok) { glDeleteShader(s); return GLuint(0); }
            return s;
        };
        GLuint v = compile(GL_VERTEX_SHADER, vs);
        GLuint f = compile(GL_FRAGMENT_SHADER, fs);
        if (!v || !f) return 0;
        GLuint p = glCreateProgram();
        glAttachShader(p, v);
        glAttachShader(p, f);
        glLinkProgram(p);
        glDeleteShader(v);
        glDeleteShader(f);
        GLint ok = 0;
        glGetProgramiv(p, GL_LINK_STATUS, &ok);
        if (!ok) { glDeleteProgram(p); return 0; }
        return p;
    }

    GLuint program_ = 0;
    GLuint vao_ = 0;
    GLuint vbo_ = 0;
    std::vector<std::pair<float, float>> vertices_; // NDC line segments
};

} // namespace sv
