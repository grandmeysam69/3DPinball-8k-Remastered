#include "pch.h"
#include "hd_renderer.h"

#include "excite_fx.h"
#include "fullscrn.h"
#include "GroupData.h"
#include "loader.h"
#include "options.h"
#include "pb.h"
#include "render.h"
#include "score.h"
#include "TPinballTable.h"
#include "winmain.h"
#include "imgui_impl_opengl3_loader.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include "stb_image.h"

#include <atomic>
#include <fstream>
#include <future>

namespace
{
	constexpr GLenum kGL_DEPTH_BUFFER_BIT = 0x00000100;
	constexpr GLenum kGL_LEQUAL = 0x0203;
	constexpr GLenum kGL_ALWAYS = 0x0207;
	constexpr GLenum kGL_LINEAR_MIPMAP_LINEAR = 0x2703;
	constexpr GLenum kGL_NEAREST = 0x2600;
	constexpr GLenum kGL_CLAMP_TO_EDGE = 0x812F;
	constexpr GLenum kGL_TEXTURE_WRAP_S = 0x2802;
	constexpr GLenum kGL_TEXTURE_WRAP_T = 0x2803;
	constexpr GLenum kGL_RGBA8 = 0x8058;
	constexpr GLenum kGL_BGRA = 0x80E1;
	constexpr GLenum kGL_R16 = 0x822A;
	constexpr GLenum kGL_RED = 0x1903;
	constexpr GLenum kGL_TEXTURE1 = 0x84C1;
	constexpr GLenum kGL_TEXTURE2 = 0x84C2;
	constexpr GLenum kGL_STATIC_DRAW = 0x88E4;
	constexpr GLenum kGL_DYNAMIC_DRAW = 0x88E8;
	constexpr GLenum kGL_UNPACK_ALIGNMENT = 0x0CF5;
	constexpr GLenum kGL_TEXTURE_MAX_ANISOTROPY_EXT = 0x84FE;
	constexpr GLenum kGL_MAX_TEXTURE_MAX_ANISOTROPY_EXT = 0x84FF;

	using PFN_glGenerateMipmap = void (APIENTRY*)(GLenum target);
	using PFN_glDepthFunc = void (APIENTRY*)(GLenum func);
	using PFN_glDepthMask = void (APIENTRY*)(GLboolean flag);
	using PFN_glClearDepth = void (APIENTRY*)(double depth);
	using PFN_glBlendFunc = void (APIENTRY*)(GLenum sfactor, GLenum dfactor);
	using PFN_glUniform1f = void (APIENTRY*)(GLint location, GLfloat v0);
	using PFN_glUniform2f = void (APIENTRY*)(GLint location, GLfloat v0, GLfloat v1);
	using PFN_glUniform4f = void (APIENTRY*)(GLint location, GLfloat v0, GLfloat v1, GLfloat v2, GLfloat v3);
	using PFN_glTexParameterf = void (APIENTRY*)(GLenum target, GLenum pname, GLfloat param);
	using PFN_glDrawArrays = void (APIENTRY*)(GLenum mode, GLint first, GLsizei count);
	using PFN_glGetFloatv = void (APIENTRY*)(GLenum pname, GLfloat* data);

	PFN_glGenerateMipmap p_glGenerateMipmap = nullptr;
	PFN_glDepthFunc p_glDepthFunc = nullptr;
	PFN_glDepthMask p_glDepthMask = nullptr;
	PFN_glClearDepth p_glClearDepth = nullptr;
	PFN_glBlendFunc p_glBlendFunc = nullptr;
	PFN_glUniform1f p_glUniform1f = nullptr;
	PFN_glUniform2f p_glUniform2f = nullptr;
	PFN_glUniform4f p_glUniform4f = nullptr;
	PFN_glTexParameterf p_glTexParameterf = nullptr;
	PFN_glDrawArrays p_glDrawArrays = nullptr;
	PFN_glGetFloatv p_glGetFloatv = nullptr;
	float g_maxAniso = 1.0f;

	template <typename T>
	bool LoadGlProc(T& fn, const char* name)
	{
		fn = reinterpret_cast<T>(SDL_GL_GetProcAddress(name));
		return fn != nullptr;
	}

	bool EnsureGlExtensionsLoaded()
	{
		if (p_glDrawArrays)
			return true;
		bool ok = true;
		ok &= LoadGlProc(p_glGenerateMipmap, "glGenerateMipmap");
		ok &= LoadGlProc(p_glDepthFunc, "glDepthFunc");
		ok &= LoadGlProc(p_glDepthMask, "glDepthMask");
		ok &= LoadGlProc(p_glClearDepth, "glClearDepth");
		ok &= LoadGlProc(p_glBlendFunc, "glBlendFunc");
		ok &= LoadGlProc(p_glUniform1f, "glUniform1f");
		ok &= LoadGlProc(p_glUniform2f, "glUniform2f");
		ok &= LoadGlProc(p_glUniform4f, "glUniform4f");
		ok &= LoadGlProc(p_glTexParameterf, "glTexParameterf");
		ok &= LoadGlProc(p_glDrawArrays, "glDrawArrays");
		LoadGlProc(p_glGetFloatv, "glGetFloatv");
		if (p_glGetFloatv)
		{
			GLfloat maxA = 1.0f;
			p_glGetFloatv(kGL_MAX_TEXTURE_MAX_ANISOTROPY_EXT, &maxA);
			if (maxA >= 1.0f && maxA <= 64.0f)
				g_maxAniso = std::min(maxA, 8.0f);
		}
		return ok;
	}

	struct HdSpriteAsset
	{
		int GroupId = -1;
		std::string Name;
		int RelX12x = 0;
		int RelY12x = 0;
		int W12x = 0;
		int H12x = 0;
		int PadL12x = 0;
		int PadT12x = 0;
		bool IsFlatLight = false;
		GLuint ColorTex = 0;
		GLuint ZTex = 0;
		int ZW = 0;
		int ZH = 0;
		std::string PngPath;
	};

	struct DecodedImage
	{
		int GroupId = -1;
		int Width = 0;
		int Height = 0;
		unsigned char* Pixels = nullptr; // Premultiplied RGBA8 allocated by stbi
	};

	std::unordered_map<int, HdSpriteAsset> g_assets;
	GLuint g_tableColorTex = 0;
	int g_tableTexW = 0, g_tableTexH = 0;
	GLuint g_bgColorTex = 0;
	int g_bgTexW = 0, g_bgTexH = 0;
	GLuint g_tableZTex = 0;
	int g_tableZW = 0, g_tableZH = 0;

	GLuint g_program = 0;
	GLuint g_bgProgram = 0;
	GLuint g_fxProgram = 0;
	GLuint g_vao = 0;
	GLuint g_vbo = 0;
	GLuint g_fxVao = 0;
	GLuint g_fxVbo = 0;

	GLint u_rectPx = -1;
	GLint u_destViewport = -1;
	GLint u_screenSize = -1;
	GLint u_tableZUvMin = -1;
	GLint u_tableZUvSize = -1;
	GLint u_tex = -1;
	GLint u_zTex = -1;
	GLint u_tableZTex = -1;
	GLint u_mode = -1;
	GLint u_hasZMap = -1;
	GLint u_padScale = -1;
	GLint u_ballDepth = -1;

	GLint u_bgScreenSize = -1;
	GLint u_bgDestViewport = -1;
	GLint u_bgTime = -1;
	GLint u_bgMode = -1;
	GLint u_bgExciteLevel = -1;
	GLint u_bgBallEnergy = -1;
	GLint u_bgEventTintPulse = -1;

	GLint u_fxScreenSize = -1;
	GLint u_fxDestViewport = -1;

	struct FxVertex
	{
		float X12, Y12;
		float U, V;
		float R, G, B, A;
		float P0, P1, P2, P3;
		float Depth;
	};
	std::vector<FxVertex> g_fxPreBallVerts;
	std::vector<FxVertex> g_fxTrailVerts;
	std::vector<FxVertex> g_fxPostBallVerts;

	void PushFxQuad(std::vector<FxVertex>& out,
	                float x0, float y0, float x1, float y1,
	                float u0, float v0, float u1, float v1,
	                float r, float g, float b, float a,
	                float p0, float p1, float p2, float p3,
	                float depth)
	{
		out.push_back({x0, y0, u0, v0, r, g, b, a, p0, p1, p2, p3, depth});
		out.push_back({x1, y0, u1, v0, r, g, b, a, p0, p1, p2, p3, depth});
		out.push_back({x1, y1, u1, v1, r, g, b, a, p0, p1, p2, p3, depth});
		out.push_back({x0, y0, u0, v0, r, g, b, a, p0, p1, p2, p3, depth});
		out.push_back({x1, y1, u1, v1, r, g, b, a, p0, p1, p2, p3, depth});
		out.push_back({x0, y1, u0, v1, r, g, b, a, p0, p1, p2, p3, depth});
	}

	void PushFxOrientedQuad(std::vector<FxVertex>& out,
	                        float x1, float y1, float x2, float y2,
	                        float halfWidth12, float padEnds12,
	                        float u0, float v0, float u1, float v1,
	                        float r, float g, float b, float a,
	                        float p0, float p1, float p2, float p3,
	                        float depth)
	{
		float dx = x2 - x1;
		float dy = y2 - y1;
		float len = std::hypot(dx, dy);
		if (len < 1e-3f) return;
		float tx = dx / len;
		float ty = dy / len;
		float nx = -ty * halfWidth12;
		float ny = tx * halfWidth12;
		float ax = x1 - tx * padEnds12;
		float ay = y1 - ty * padEnds12;
		float bx = x2 + tx * padEnds12;
		float by = y2 + ty * padEnds12;

		out.push_back({ax + nx, ay + ny, u0, v0, r, g, b, a, p0, p1, p2, p3, depth});
		out.push_back({bx + nx, by + ny, u1, v0, r, g, b, a, p0, p1, p2, p3, depth});
		out.push_back({bx - nx, by - ny, u1, v1, r, g, b, a, p0, p1, p2, p3, depth});
		out.push_back({ax + nx, ay + ny, u0, v0, r, g, b, a, p0, p1, p2, p3, depth});
		out.push_back({bx - nx, by - ny, u1, v1, r, g, b, a, p0, p1, p2, p3, depth});
		out.push_back({ax - nx, ay - ny, u0, v1, r, g, b, a, p0, p1, p2, p3, depth});
	}

	double g_bgPhase = 0.0;
	std::chrono::steady_clock::time_point g_bgLastTick{};
	bool g_bgTickInit = false;

	bool FileExists(const std::string& path)
	{
		FILE* f = fopenu(path.c_str(), "rb");
		if (f)
		{
			fclose(f);
			return true;
		}
		return false;
	}

	std::string JoinPath(const std::string& a, const std::string& b)
	{
		if (a.empty()) return b;
		char back = a.back();
		if (back == '/' || back == '\\') return a + b;
		return a + "/" + b;
	}

	std::string ResolveAssetDir(const char* basePath)
	{
		std::vector<std::string> candidates = {
			"assets/remaster_8k",
			"./assets/remaster_8k",
			"../assets/remaster_8k",
			"../../assets/remaster_8k",
		};
		if (basePath && basePath[0])
		{
			std::string bp(basePath);
			candidates.push_back(JoinPath(bp, "assets/remaster_8k"));
			candidates.push_back(JoinPath(bp, "../assets/remaster_8k"));
			candidates.push_back(JoinPath(bp, "../../assets/remaster_8k"));
		}
		for (const auto& c : candidates)
		{
			if (FileExists(JoinPath(c, "sprites_8k_meta.json")) &&
				FileExists(JoinPath(c, "table_visible_12x.png")) &&
				FileExists(JoinPath(c, "background_12x.png")))
			{
				return c;
			}
		}
		return {};
	}

	bool ParseMetaJson(const std::string& jsonPath, const std::string& assetDir)
	{
		FILE* f = fopenu(jsonPath.c_str(), "rb");
		if (!f) return false;
		fseek(f, 0, SEEK_END);
		long sz = ftell(f);
		fseek(f, 0, SEEK_SET);
		if (sz <= 0) { fclose(f); return false; }
		std::string buf(static_cast<size_t>(sz), '\0');
		fread(&buf[0], 1, static_cast<size_t>(sz), f);
		fclose(f);

		size_t pos = 0;
		auto skipWs = [&]() {
			while (pos < buf.size() && (buf[pos] == ' ' || buf[pos] == '\t' || buf[pos] == '\n' || buf[pos] == '\r'))
				pos++;
		};
		auto parseQuoted = [&](std::string& out) -> bool {
			skipWs();
			if (pos >= buf.size() || buf[pos] != '"') return false;
			pos++;
			size_t start = pos;
			while (pos < buf.size() && buf[pos] != '"') pos++;
			if (pos >= buf.size()) return false;
			out.assign(buf, start, pos - start);
			pos++;
			return true;
		};
		auto parseIntVal = [&](int& out) -> bool {
			skipWs();
			bool neg = false;
			if (pos < buf.size() && buf[pos] == '-') { neg = true; pos++; }
			if (pos >= buf.size() || buf[pos] < '0' || buf[pos] > '9') return false;
			int v = 0;
			while (pos < buf.size() && buf[pos] >= '0' && buf[pos] <= '9')
			{
				v = v * 10 + (buf[pos] - '0');
				pos++;
			}
			out = neg ? -v : v;
			return true;
		};

		while (true)
		{
			size_t nextQuote = buf.find('"', pos);
			if (nextQuote == std::string::npos) break;
			pos = nextQuote;
			std::string key;
			if (!parseQuoted(key)) break;
			skipWs();
			if (pos >= buf.size() || buf[pos] != ':') continue;
			pos++;
			skipWs();
			if (pos >= buf.size() || buf[pos] != '{') continue;
			pos++;

			HdSpriteAsset asset;
			size_t us1 = key.find('_');
			size_t fPos = key.rfind("_f");
			if (us1 == std::string::npos) continue;
			asset.GroupId = std::atoi(key.substr(0, us1).c_str());
			if (fPos != std::string::npos && fPos > us1 + 1)
				asset.Name = key.substr(us1 + 1, fPos - (us1 + 1));
			else
				asset.Name = key.substr(us1 + 1);
			asset.IsFlatLight = (asset.Name.rfind("lite", 0) == 0 || asset.Name.rfind("v_rebo", 0) == 0);
			asset.PngPath = JoinPath(assetDir, "sprites/" + key + ".png");

			while (pos < buf.size())
			{
				skipWs();
				if (buf[pos] == '}') { pos++; break; }
				if (buf[pos] == ',') { pos++; continue; }
				std::string field;
				if (!parseQuoted(field)) break;
				skipWs();
				if (pos < buf.size() && buf[pos] == ':') pos++;
				int val = 0;
				parseIntVal(val);
				if (field == "rel_x_12x") asset.RelX12x = val;
				else if (field == "rel_y_12x") asset.RelY12x = val;
				else if (field == "w_12x") asset.W12x = val;
				else if (field == "h_12x") asset.H12x = val;
			}
			if (asset.GroupId >= 0)
				g_assets[asset.GroupId] = std::move(asset);
		}
		return !g_assets.empty();
	}

	DecodedImage DecodePngPremultiplied(int gid, const std::string& path, bool premultiply)
	{
		DecodedImage res;
		res.GroupId = gid;
		int comp = 0;
		unsigned char* px = stbi_load(path.c_str(), &res.Width, &res.Height, &comp, 4);
		if (!px) return res;
		if (premultiply)
		{
			const size_t n = static_cast<size_t>(res.Width) * static_cast<size_t>(res.Height);
			for (size_t i = 0; i < n; i++)
			{
				unsigned char* p = px + i * 4;
				unsigned int a = p[3];
				if (a == 0)
				{
					p[0] = p[1] = p[2] = 0;
				}
				else if (a < 255)
				{
					p[0] = static_cast<unsigned char>((static_cast<unsigned int>(p[0]) * a + 127u) / 255u);
					p[1] = static_cast<unsigned char>((static_cast<unsigned int>(p[1]) * a + 127u) / 255u);
					p[2] = static_cast<unsigned char>((static_cast<unsigned int>(p[2]) * a + 127u) / 255u);
				}
			}
		}
		res.Pixels = px;
		return res;
	}

	GLuint UploadRgbaMipTexture(int w, int h, const unsigned char* pixels)
	{
		GLuint tex = 0;
		glGenTextures(1, &tex);
		glBindTexture(GL_TEXTURE_2D, tex);
		glPixelStorei(kGL_UNPACK_ALIGNMENT, 1);
		glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
		glTexImage2D(GL_TEXTURE_2D, 0, kGL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
		p_glGenerateMipmap(GL_TEXTURE_2D);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, kGL_LINEAR_MIPMAP_LINEAR);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_2D, kGL_TEXTURE_WRAP_S, kGL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, kGL_TEXTURE_WRAP_T, kGL_CLAMP_TO_EDGE);
		if (g_maxAniso > 1.0f && p_glTexParameterf)
			p_glTexParameterf(GL_TEXTURE_2D, kGL_TEXTURE_MAX_ANISOTROPY_EXT, g_maxAniso);
		return tex;
	}

	GLuint UploadZMapR16(const zmap_header_type* zMap)
	{
		if (!zMap || !zMap->ZPtr1 || zMap->Width <= 0 || zMap->Height <= 0)
			return 0;
		std::vector<uint16_t> tight(static_cast<size_t>(zMap->Width) * static_cast<size_t>(zMap->Height));
		for (int y = 0; y < zMap->Height; y++)
		{
			std::memcpy(&tight[static_cast<size_t>(y) * zMap->Width],
			            &zMap->ZPtr1[static_cast<size_t>(y) * zMap->Stride],
			            static_cast<size_t>(zMap->Width) * sizeof(uint16_t));
		}
		GLuint tex = 0;
		glGenTextures(1, &tex);
		glBindTexture(GL_TEXTURE_2D, tex);
		glPixelStorei(kGL_UNPACK_ALIGNMENT, 2);
		glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
		glTexImage2D(GL_TEXTURE_2D, 0, kGL_R16, zMap->Width, zMap->Height, 0, kGL_RED, GL_UNSIGNED_SHORT, tight.data());
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_2D, kGL_TEXTURE_WRAP_S, kGL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, kGL_TEXTURE_WRAP_T, kGL_CLAMP_TO_EDGE);
		glPixelStorei(kGL_UNPACK_ALIGNMENT, 1);
		return tex;
	}

	bool CompileShaderProgram()
	{
		const char* vsSrc = R"GLSL(
#version 330 core
layout(location = 0) in vec2 aPos;
uniform vec4 uRectPx;
uniform vec4 uDestViewport;
uniform vec2 uScreenSize;
uniform vec2 uTableZUvMin;
uniform vec2 uTableZUvSize;
out vec2 vUv;
out vec2 vTableZUv;
void main() {
    vec2 virt = uRectPx.xy + aPos * uRectPx.zw;
    vec2 normVirt = virt / vec2(7200.0, 4992.0);
    vec2 px = uDestViewport.xy + normVirt * uDestViewport.zw;
    vec2 ndc = vec2(px.x / uScreenSize.x * 2.0 - 1.0, 1.0 - px.y / uScreenSize.y * 2.0);
    gl_Position = vec4(ndc, 0.0, 1.0);
    vUv = aPos;
    vTableZUv = (uTableZUvMin + aPos * uTableZUvSize) * vec2(1.0, 416.0 / 470.0);
}
)GLSL";

		const char* fsSrc = R"GLSL(
#version 330 core
in vec2 vUv;
in vec2 vTableZUv;
uniform sampler2D uTex;
uniform sampler2D uZTex;
uniform sampler2D uTableZTex;
uniform int uMode;
uniform int uHasZMap;
uniform vec4 uPadScale;
uniform float uBallDepth;
out vec4 fragColor;
void main() {
    vec4 c = texture(uTex, vUv);
    if (uMode == 0) {
        if (c.a <= 0.002) discard;
        fragColor = vec4(c.rgb * c.a, c.a);
        gl_FragDepth = texture(uTableZTex, vTableZUv).r;
        return;
    }
    if (uMode == 4) {
        if (c.a <= 0.002) discard;
        fragColor = c;
        gl_FragDepth = 0.0;
        return;
    }
    if (c.a <= 0.002) discard;
    if (uMode == 1) {
        fragColor = c;
        gl_FragDepth = 1.0;
        return;
    }
    if (uMode == 2) {
        fragColor = c;
        float tz = texture(uTableZTex, vTableZUv).r;
        float outZ = tz;
        if (uHasZMap != 0 && c.a > 0.55) {
            vec2 zUv = (vUv - uPadScale.xy) * uPadScale.zw;
            if (zUv.x >= 0.0 && zUv.x <= 1.0 && zUv.y >= 0.0 && zUv.y <= 1.0) {
                float sz = texture(uZTex, zUv).r;
                if (sz < 0.999 && sz < tz) {
                    outZ = sz;
                }
            }
        }
        gl_FragDepth = outZ;
        return;
    }
    // uMode == 3: TBall
    if (c.a < 0.05) discard;
    fragColor = c;
    gl_FragDepth = uBallDepth;
}
)GLSL";

		auto compile = [](GLenum type, const char* src) -> GLuint {
			GLuint s = glCreateShader(type);
			glShaderSource(s, 1, &src, nullptr);
			glCompileShader(s);
			GLint ok = 0;
			glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
			if (!ok)
			{
				char log[1024]{};
				glGetShaderInfoLog(s, sizeof(log), nullptr, log);
				printf("HD shader compile error: %s\n", log);
				glDeleteShader(s);
				return 0;
			}
			return s;
		};

		GLuint vs = compile(GL_VERTEX_SHADER, vsSrc);
		GLuint fs = compile(GL_FRAGMENT_SHADER, fsSrc);
		if (!vs || !fs) return false;

		g_program = glCreateProgram();
		glAttachShader(g_program, vs);
		glAttachShader(g_program, fs);
		glLinkProgram(g_program);
		glDeleteShader(vs);
		glDeleteShader(fs);

		GLint ok = 0;
		glGetProgramiv(g_program, GL_LINK_STATUS, &ok);
		if (!ok)
		{
			char log[1024]{};
			glGetProgramInfoLog(g_program, sizeof(log), nullptr, log);
			printf("HD program link error: %s\n", log);
			glDeleteProgram(g_program);
			g_program = 0;
			return false;
		}

		u_rectPx = glGetUniformLocation(g_program, "uRectPx");
		u_destViewport = glGetUniformLocation(g_program, "uDestViewport");
		u_screenSize = glGetUniformLocation(g_program, "uScreenSize");
		u_tableZUvMin = glGetUniformLocation(g_program, "uTableZUvMin");
		u_tableZUvSize = glGetUniformLocation(g_program, "uTableZUvSize");
		u_tex = glGetUniformLocation(g_program, "uTex");
		u_zTex = glGetUniformLocation(g_program, "uZTex");
		u_tableZTex = glGetUniformLocation(g_program, "uTableZTex");
		u_mode = glGetUniformLocation(g_program, "uMode");
		u_hasZMap = glGetUniformLocation(g_program, "uHasZMap");
		u_padScale = glGetUniformLocation(g_program, "uPadScale");
		u_ballDepth = glGetUniformLocation(g_program, "uBallDepth");

		const char* bgVsSrc = R"GLSL(
#version 330 core
layout(location = 0) in vec2 aPos;
void main() {
    gl_Position = vec4(aPos * 2.0 - 1.0, 0.999, 1.0);
}
)GLSL";

		const char* bgFsSrc = R"GLSL(
#version 330 core
uniform vec2 uScreenSize;
uniform vec4 uDestViewport;
uniform float uTime;
uniform int uBgMode;
uniform int uExciteLevel;
uniform float uBallEnergy;
uniform vec4 uEventTintPulse;
out vec4 fragColor;

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vec3 hash23(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yzz) * p3.zyx);
}

float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
        mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
        u.y
    );
}

float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 5; ++i) {
        v += a * vnoise(p);
        p = rot * p * 2.03 + vec2(13.7, 7.3);
        a *= 0.5;
    }
    return v;
}

float hash31(vec3 p) {
    vec3 p3 = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vec3 hash33(vec3 p) {
    vec3 p3 = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yxx) * p3.zyx);
}

float vnoise3(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    vec3 u = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i + vec3(0,0,0));
    float n100 = hash31(i + vec3(1,0,0));
    float n010 = hash31(i + vec3(0,1,0));
    float n110 = hash31(i + vec3(1,1,0));
    float n001 = hash31(i + vec3(0,0,1));
    float n101 = hash31(i + vec3(1,0,1));
    float n011 = hash31(i + vec3(0,1,1));
    float n111 = hash31(i + vec3(1,1,1));
    return mix(
        mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
        mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y),
        u.z
    );
}

float fbm3(vec3 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 5; ++i) {
        v += a * vnoise3(p);
        p = p * 2.04 + vec3(17.1, 31.7, 11.3);
        a *= 0.5;
    }
    return v;
}

float craterLayer3D(vec3 p, float scale) {
    vec3 sp = p * scale;
    vec3 ip = floor(sp);
    vec3 fp = fract(sp);
    float height = 0.0;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                vec3 off = vec3(float(dx), float(dy), float(dz));
                vec3 cell = ip + off;
                vec3 rnd = hash33(cell);
                if (rnd.z > 0.52) continue;
                vec3 ctr = off + 0.18 + 0.64 * rnd;
                float d = length(fp - ctr);
                float r = mix(0.28, 0.56, fract(rnd.x * 13.7));
                float u = d / r;
                if (u < 1.35) {
                    float bowl = -0.75 * max(0.0, 1.0 - u * u);
                    float rim = 0.42 * exp(-pow((u - 0.96) / 0.16, 2.0));
                    height += (bowl + rim) * smoothstep(1.35, 1.05, u);
                }
            }
        }
    }
    return height;
}

vec3 rotY3(vec3 v, float a) {
    float c = cos(a), s = sin(a);
    return vec3(c * v.x + s * v.z, v.y, -s * v.x + c * v.z);
}

vec3 rotZ3(vec3 v, float a) {
    float c = cos(a), s = sin(a);
    return vec3(c * v.x - s * v.y, s * v.x + c * v.y, v.z);
}

vec3 starColorFromTemp(float t) {
    // Natural blackbody stellar palette: warm amber-orange -> pure white -> blue-white
    vec3 coolAmber = vec3(1.00, 0.68, 0.42);
    vec3 warmWhite = vec3(1.00, 0.94, 0.86);
    vec3 hotBlue   = vec3(0.68, 0.84, 1.00);
    return t < 0.55
        ? mix(coolAmber, warmWhite, t / 0.55)
        : mix(warmWhite, hotBlue, (t - 0.55) / 0.45);
}

vec3 renderStarField(vec2 p, float tDrift, float densityBoost, float flareStrength) {
    vec3 col = vec3(0.0);
    for (int layer = 0; layer < 4; ++layer) {
        float fl = float(layer);
        float scale = 18.0 + fl * 19.0;
        float speed = (0.008 + 0.014 * fl) * tDrift;
        vec2 uv = p * scale + vec2(speed * 0.72, -speed * 0.45) + fl * 31.7;
        vec2 gv = fract(uv) - 0.5;
        vec2 id = floor(uv);

        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                vec2 offs = vec2(float(dx), float(dy));
                vec2 cid = id + offs;
                vec3 rnd = hash23(cid + fl * 17.3);
                if (rnd.z > (0.42 - 0.06 * fl) * densityBoost) continue;

                vec2 pos = offs + (rnd.xy - 0.5) * 0.78 - gv;
                float d = length(pos);
                float lumSeed = fract(rnd.x * 37.9 + rnd.y * 19.3);
                float size = mix(0.009, 0.032, pow(lumSeed, 4.2));
                float core = exp(-(d * d) / max(1e-5, size * size * 0.35));
                float glow = smoothstep(0.45, 0.0, d) * (0.0022 / (d * d + 0.0018));

                float twinkle = 0.84 + 0.16 * sin(uTime * (1.2 + rnd.x * 2.8) + rnd.y * 25.0);
                float brightness = mix(0.18, 1.35, pow(lumSeed, 3.0)) * twinkle * (0.68 + 0.14 * fl);

                vec3 sCol = starColorFromTemp(fract(rnd.z * 91.7));
                float rays = 0.0;
                if (lumSeed > 0.88 && flareStrength > 0.01) {
                    float rx = max(0.0, 1.0 - abs(pos.y) * 95.0) * exp(-abs(pos.x) * 8.0);
                    float ry = max(0.0, 1.0 - abs(pos.x) * 95.0) * exp(-abs(pos.y) * 8.0);
                    rays = (rx + ry) * 0.55 * flareStrength * (lumSeed - 0.88) * 8.3;
                }
                col += sCol * ((core * 1.1 + glow * 0.35 + rays) * brightness);
            }
        }
    }
    return col;
}

vec3 renderNebulaClouds(vec2 p, float tDrift, int style) {
    vec2 q = vec2(
        fbm(p * 1.55 + vec2(tDrift * 0.018, -tDrift * 0.012)),
        fbm(p * 1.55 + vec2(5.2 - tDrift * 0.014, 1.3 + tDrift * 0.015))
    );
    float n1 = fbm(p * 1.75 + 1.65 * q + vec2(tDrift * 0.01, 0.0));
    float n2 = fbm(p * 3.10 - 1.25 * q + vec2(-tDrift * 0.015, 2.4));
    float dust = fbm(p * 2.6 + 2.1 * q + vec2(9.1, -3.4));

    if (style == 0) {
        // Subtle Milky Way galactic band (Mode 1)
        float bandAxis = dot(p, normalize(vec2(0.65, 0.76)));
        float band = exp(-(bandAxis * bandAxis) / 0.16);
        vec3 mwCol = mix(vec3(0.010, 0.016, 0.036), vec3(0.055, 0.068, 0.115), smoothstep(0.32, 0.78, n1));
        float darkLane = smoothstep(0.38, 0.68, dust);
        return mwCol * band * (0.45 + 0.55 * (1.0 - 0.68 * darkLane));
    }

    // Mode 2: Rich Orion / Carina Filamentary Cosmic Nebula (high contrast, zero round hotspot blobs)
    float skyCorr = clamp(0.68 + 0.42 * smoothstep(0.18, 0.54, abs(p.x + 0.16)) + 0.35 * smoothstep(0.18, 0.02, length(p - vec2(0.09, 0.22))), 0.68, 1.18);
    float fineFil = fbm(p * 5.6 + 1.85 * q + vec2(-tDrift * 0.012, tDrift * 0.010));
    float wisp = pow(clamp(n1 * 0.50 + n2 * 0.32 + fineFil * 0.28, 0.0, 1.0), 1.35);

    vec3 deepVoid  = vec3(0.006, 0.008, 0.020);
    vec3 indigoGas = vec3(0.045, 0.115, 0.320);
    vec3 tealOxy   = vec3(0.065, 0.340, 0.460);
    vec3 magentaH  = vec3(0.560, 0.110, 0.360);
    vec3 warmGold  = vec3(0.880, 0.480, 0.160);

    // Backlit ionization edge along dark dust fronts
    float n1Off = fbm((p + vec2(0.022, 0.018)) * 1.75 + 1.65 * q + vec2(tDrift * 0.01, 0.0));
    float ridge = clamp((n1 - n1Off) * 6.5, 0.0, 1.0) * smoothstep(0.35, 0.72, fineFil);

    vec3 neb = deepVoid;
    neb = mix(neb, indigoGas, smoothstep(0.24, 0.74, wisp) * 0.92);
    neb = mix(neb, tealOxy, smoothstep(0.42, 0.84, n2) * smoothstep(0.32, 0.78, fineFil) * 0.78);
    neb += magentaH * pow(smoothstep(0.38, 0.84, n1 * 0.55 + fineFil * 0.45), 1.65) * 0.78;
    neb += warmGold * (pow(ridge, 1.3) * 0.58 + pow(smoothstep(0.56, 0.90, n2 * 0.6 + fineFil * 0.4), 2.0) * 0.35);

    // Carve sharp cosmic dark absorption dust pillars against bright gas background
    float dustDense = fbm(p * 3.4 - 1.5 * q + vec2(tDrift * 0.008, -2.1));
    float rifts = smoothstep(0.44, 0.78, dust * 0.62 + dustDense * 0.38);
    neb *= (1.0 - 0.76 * pow(rifts, 1.35)) * skyCorr;
    return clamp(neb, vec3(0.0), vec3(0.74));
}

vec4 shadePlanet(vec2 p, vec2 center, float radius, vec3 sunDir, int style, float rotSpeed) {
    vec2 dp = (p - center) / radius;
    float r2 = dot(dp, dp);
    if (r2 > 1.38) return vec4(0.0);

    float r = sqrt(r2);
    vec3 atmoCol = (style == 0) ? vec3(0.24, 0.56, 1.00)
                 : (style == 1) ? vec3(0.55, 0.58, 0.64)
                 : (style == 2) ? vec3(0.76, 0.68, 0.52)
                 : vec3(0.28, 0.65, 1.00);

    float ndlOuter = clamp(dot(normalize(vec3(dp, 0.22)), sunDir) * 0.62 + 0.38, 0.0, 1.0);
    if (r2 >= 1.0) {
        float haloDecay = (style == 1) ? 24.0 : 12.0;
        float haloAmp = (style == 1) ? 0.14 : (style == 0 ? 0.52 : 0.34);
        float atmoGlow = exp(-(r - 1.0) * haloDecay) * haloAmp * smoothstep(1.18, 1.0, r);
        return vec4(atmoCol * atmoGlow * ndlOuter, 0.0);
    }

    float nz = sqrt(max(0.0, 1.0 - r2));
    vec3 n = vec3(dp, nz);
    float edgeAA = smoothstep(1.0, 0.982, r);
    vec3 sPos = rotY3(rotZ3(n, 0.32), uTime * rotSpeed);
    vec3 shadN = n;
    vec3 surf = vec3(0.5);
    float cloudShadow = 1.0;
    float specBoost = 0.0;

    if (style == 0) {
        // Photoreal Living Exo-Earth (PICS/1 & PICS/2 inspiration)
        vec3 warp = vec3(fbm3(sPos * 2.2), fbm3(sPos * 2.2 + 5.7), fbm3(sPos * 2.2 + 11.3));
        float cont = fbm3(sPos * 1.9 + 0.75 * warp);
        float detail = fbm3(sPos * 7.5 + warp);
        float land = smoothstep(0.47, 0.505, cont);
        float shallow = smoothstep(0.40, 0.47, cont) * (1.0 - land);

        vec3 oceanDeep = vec3(0.015, 0.075, 0.250);
        vec3 oceanShelf = vec3(0.045, 0.290, 0.460);
        vec3 ocean = mix(oceanDeep, oceanShelf, shallow * 0.85);

        float arid = smoothstep(0.35, 0.68, fbm3(sPos * 3.1 + vec3(4.2, 0.0, 1.8))) * smoothstep(0.75, 0.15, abs(sPos.y));
        vec3 forest = mix(vec3(0.06, 0.22, 0.09), vec3(0.14, 0.30, 0.12), detail);
        vec3 desert = mix(vec3(0.46, 0.37, 0.22), vec3(0.62, 0.52, 0.36), detail);
        vec3 landCol = mix(forest, desert, arid);
        float alpine = smoothstep(0.64, 0.78, cont + abs(sPos.y) * 0.25);
        landCol = mix(landCol, vec3(0.86, 0.90, 0.94), alpine);
        float polarIce = smoothstep(0.74, 0.84, abs(sPos.y) + (detail - 0.5) * 0.16);
        surf = mix(mix(ocean, landCol, land), vec3(0.90, 0.94, 0.98), polarIce);

        // Specular sunlight ocean glint
        vec3 halfV = normalize(sunDir + vec3(0.0, 0.0, 1.0));
        specBoost = pow(max(dot(n, halfV), 0.0), 48.0) * (1.0 - land) * (1.0 - polarIce) * 0.55;

        // Swirling cyclone cloud layer
        vec3 cPos = rotY3(sPos, uTime * 0.015);
        float cWarp = fbm3(cPos * 2.4 + vec3(1.9, 6.2, 3.1));
        float clouds = smoothstep(0.46, 0.72, fbm3(cPos * 4.2 + 1.3 * cWarp));
        float cShadowSample = smoothstep(0.48, 0.74, fbm3((cPos + sunDir * 0.03) * 4.2 + 1.3 * cWarp));
        cloudShadow = 1.0 - 0.35 * cShadowSample * (1.0 - clouds);
        surf = mix(surf * cloudShadow, vec3(0.94, 0.96, 1.00), clouds * 0.88);
    } else if (style == 1) {
        // Crystal-sharp 3D Voronoi Cratered Lunar Moon
        float maria = fbm3(sPos * 2.1 + 0.5 * fbm3(sPos * 1.4));
        float regolith = fbm3(sPos * 10.5);
        float cBase = craterLayer3D(sPos, 4.2) * 0.75 + craterLayer3D(sPos, 9.0) * 0.40;
        const float eps = 0.015;
        float cx = craterLayer3D(normalize(sPos + vec3(eps, 0.0, 0.0)), 4.2) * 0.75 + craterLayer3D(normalize(sPos + vec3(eps, 0.0, 0.0)), 9.0) * 0.40;
        float cy = craterLayer3D(normalize(sPos + vec3(0.0, eps, 0.0)), 4.2) * 0.75 + craterLayer3D(normalize(sPos + vec3(0.0, eps, 0.0)), 9.0) * 0.40;
        float cz = craterLayer3D(normalize(sPos + vec3(0.0, 0.0, eps)), 4.2) * 0.75 + craterLayer3D(normalize(sPos + vec3(0.0, 0.0, eps)), 9.0) * 0.40;
        vec3 grad = vec3(cx - cBase, cy - cBase, cz - cBase) / eps;
        shadN = normalize(n - grad * 0.32);

        vec3 mareCol = vec3(0.16, 0.17, 0.19);
        vec3 highCol = vec3(0.56, 0.55, 0.53);
        float mareMask = smoothstep(0.38, 0.62, maria);
        surf = mix(mareCol, highCol, mareMask) * (0.78 + 0.32 * regolith) * (1.0 + clamp(cBase * 0.35, -0.25, 0.28));
    } else if (style == 2) {
        // Creamy Saturnian Gas Giant bands with swirling Coriolis turbulence
        float turb = fbm3(sPos * 4.2);
        float bandCoord = sPos.y * 5.2 + turb * 0.85;
        float bands = fbm3(vec3(sPos.x * 0.6 + turb * 0.4, bandCoord * 2.2, sPos.z * 0.6));
        float fine = fbm3(vec3(sPos.x * 1.4, bandCoord * 6.5, sPos.z * 1.4));
        vec3 cCream = vec3(0.84, 0.76, 0.60);
        vec3 cAmber = vec3(0.60, 0.48, 0.34);
        vec3 cSlate = vec3(0.32, 0.34, 0.40);
        surf = mix(cAmber, cCream, smoothstep(0.32, 0.72, bands));
        surf = mix(surf, cSlate, smoothstep(0.52, 0.78, fine) * smoothstep(0.45, 0.88, abs(sPos.y)));
    } else {
        // Deep-Space Azurite Ice Giant
        float turb = fbm3(sPos * 3.8);
        float bands = fbm3(vec3(sPos.x * 0.7, sPos.y * 5.5 + turb * 0.7, sPos.z * 0.7));
        surf = mix(vec3(0.10, 0.28, 0.54), vec3(0.42, 0.74, 0.92), smoothstep(0.32, 0.74, bands));
        surf = mix(surf, vec3(0.82, 0.94, 1.00), pow(smoothstep(0.62, 0.86, fbm3(sPos * 5.5)), 1.6) * 0.55);
    }

    float rawDot = dot(shadN, sunDir);
    float diff = clamp(rawDot, 0.0, 1.0);
    float terminator = smoothstep(-0.08, 0.22, dot(n, sunDir));
    float fresnel = pow(1.0 - nz, 3.0);
    vec3 col = surf * (0.012 + 0.988 * pow(diff, 0.85) * terminator) + vec3(1.0, 0.96, 0.88) * specBoost * terminator;

    if (style != 1) {
        // Warm Rayleigh twilight scatter along terminator + crisp blue atmospheric limb
        float twi = exp(-pow((dot(n, sunDir) - 0.02) * 5.5, 2.0)) * fresnel;
        col += vec3(0.95, 0.42, 0.16) * twi * 0.48;
        col += atmoCol * fresnel * (0.08 + 0.92 * smoothstep(-0.18, 0.42, dot(n, sunDir))) * 0.88;
    } else {
        col += vec3(0.75, 0.78, 0.84) * fresnel * diff * 0.18;
    }
    return vec4(col, edgeAA);
}

vec4 shadeRingedGasGiant(vec2 p, vec2 center, float radius, vec3 sunDir) {
    // Tilted 3D planetary ring plane gracefully framed in upper-center wedge
    vec3 ro = vec3(p - center, 3.2);
    vec3 rd = vec3(0.0, 0.0, -1.0);
    vec3 ringN = normalize(vec3(-0.32, 0.86, 0.39));

    float denom = dot(rd, ringN);
    float ringT = -dot(ro, ringN) / (abs(denom) > 1e-4 ? denom : 1e-4);
    vec3 hitR = ro + rd * ringT;
    float rDist = length(hitR) / radius;

    vec4 ringPx = vec4(0.0);
    if (ringT > 0.0 && rDist > 1.24 && rDist < 2.28) {
        float g1 = fbm(vec2(rDist * 14.0, 1.7));
        float g2 = fbm(vec2(rDist * 42.0, 4.3));
        float cassini = smoothstep(1.76, 1.80, rDist) * (1.0 - smoothstep(1.86, 1.90, rDist));
        float encke   = smoothstep(2.08, 2.10, rDist) * (1.0 - smoothstep(2.12, 2.14, rDist));
        float radialFade = smoothstep(1.24, 1.38, rDist) * smoothstep(2.28, 2.10, rDist);
        float density = clamp((0.28 + 0.42 * g1 + 0.25 * g2) * radialFade * (1.0 - 0.86 * cassini) * (1.0 - 0.65 * encke), 0.0, 0.76);

        float b = dot(hitR, sunDir);
        vec3 perp = hitR - sunDir * b;
        float shadowDist = length(perp) / radius;
        float inShadow = (b < 0.0) ? smoothstep(0.92, 1.12, shadowDist) : 1.0;

        vec3 rCol = mix(vec3(0.56, 0.51, 0.44), vec3(0.86, 0.82, 0.74), g1 * 0.65 + g2 * 0.35) * (0.04 + 0.96 * inShadow);
        ringPx = vec4(rCol, density);
    }

    vec4 planet = shadePlanet(p, center, radius, sunDir, 2, 0.035);
    bool ringInFront = (hitR.z > 0.0);
    if (ringInFront) {
        vec3 base = planet.a > 0.0 ? planet.rgb : planet.rgb;
        vec3 outCol = mix(base, ringPx.rgb, ringPx.a);
        return vec4(outCol, max(planet.a, ringPx.a));
    } else {
        vec3 outCol = mix(ringPx.rgb, planet.rgb, planet.a);
        float outA = max(planet.a, ringPx.a * (1.0 - planet.a));
        if (planet.a <= 0.001) outCol = ringPx.rgb * ringPx.a + planet.rgb * (1.0 - ringPx.a);
        return vec4(outCol, outA);
    }
}

vec3 renderInterstellarBlackHole(vec2 p, vec2 bhCenter, float rs, float time) {
    // Tilt black hole coordinate frame cleanly matching Gargantua framing
    float tilt = -0.34;
    float cs = cos(tilt), sn = sin(tilt);
    vec2 q = p - bhCenter;
    vec2 lp = vec2(cs * q.x + sn * q.y, -sn * q.x + cs * q.y);

    float r = length(lp);
    // Smooth gravitational lensing deflection bending background starfield around event horizon
    float lensStr = (rs * rs * 1.65) / max(r * r, rs * rs * 0.45);
    vec2 lensedP = p - (q / max(r, 1e-4)) * lensStr * smoothstep(rs * 0.95, rs * 1.4, r);
    vec3 bg = vec3(0.006, 0.007, 0.015) + renderStarField(lensedP, time, 1.05, 1.0);

    // Subtle Einstein-ring background glow
    float photonRing = exp(-pow((r - rs * 1.04) / (rs * 0.055), 2.0));
    float shadowMask = smoothstep(rs * 0.96, rs * 1.03, r);

    // Continuous 360-deg orbital noise coordinates (ZERO atan +-pi branch cut seam!)
    float rDisk = length(vec2(lp.x, lp.y * 5.2));
    float diskBand = smoothstep(rs * 1.14, rs * 1.55, rDisk) * exp(-max(0.0, rDisk - rs * 1.48) / (rs * 1.72));
    float diskPhi = time * 0.55 + (1.25 * rs / max(rDisk, 0.04));
    float cd = cos(diskPhi), sd = sin(diskPhi);
    vec2 diskOrb = vec2(lp.x, lp.y * 5.2);
    vec2 diskRot = vec2(cd * diskOrb.x - sd * diskOrb.y, sd * diskOrb.x + cd * diskOrb.y);
    float swirl = fbm(diskRot * 14.0 + vec2(rDisk * 18.0));
    float streaks = fbm(diskRot * 28.0 - vec2(rDisk * 30.0));
    float diskTex = (0.45 + 0.55 * streaks) * (0.45 + 0.55 * swirl);

    // Relativistic Doppler beaming: left approaching side blazes white-gold, right side shifts deeper molten amber
    float doppler = clamp(0.70 - 0.50 * (lp.x / max(rDisk, rs * 1.1)), 0.20, 1.25);

    // Gravitationally lensed halo arches wrapping smoothly above & below event horizon (C-infinity around lp.y==0)
    float rArch = r;
    float archMask = smoothstep(rs * 0.99, rs * 1.10, rArch) * exp(-pow(max(0.0, rArch - rs * 1.14) / (rs * 0.34), 2.0));
    float ySmooth = sqrt(lp.y * lp.y + 0.05 * rs * rs) / max(rArch, 1e-4);
    archMask *= (0.42 + 0.58 * ySmooth);
    float archPhi = time * 0.40 + (0.65 * rs / max(rArch, 0.05));
    float ca = cos(archPhi), sa = sin(archPhi);
    vec2 archRot = vec2(ca * lp.x - sa * lp.y, sa * lp.x + ca * lp.y);
    float archSwirl = fbm(archRot * 22.0 + vec2(rArch * 15.0));
    float archIntensity = archMask * (0.45 + 0.55 * archSwirl) * (0.65 + 0.45 * doppler);

    vec3 hotCore   = vec3(1.00, 0.95, 0.84);
    vec3 goldMid   = vec3(1.00, 0.64, 0.24);
    vec3 emberEdge = vec3(0.82, 0.24, 0.07);

    float diskPower = clamp(diskBand * diskTex * 2.15 * doppler, 0.0, 2.5);
    vec3 diskCol = mix(emberEdge, goldMid, clamp(diskPower * 0.75, 0.0, 1.0));
    diskCol = mix(diskCol, hotCore, smoothstep(0.75, 1.65, diskPower));

    float archPower = clamp(archIntensity * 1.45, 0.0, 1.8);
    vec3 archCol = mix(emberEdge, goldMid, clamp(archPower * 0.8, 0.0, 1.0));
    archCol = mix(archCol, hotCore, smoothstep(0.65, 1.4, archPower));

    // Smooth continuous front/back occlusion over sphere (ZERO discontinuity at lp.y==0 or on disk wings!)
    float frontPass = smoothstep(0.06 * rs, -0.10 * rs, lp.y);
    float diskVis = mix(shadowMask, 1.0, frontPass);
    float diskAlpha = clamp(diskBand * (0.52 + 0.48 * streaks) * 1.05, 0.0, 0.96) * diskVis;

    vec3 scene = bg * shadowMask;
    scene += archCol * archPower * 0.92;
    scene += hotCore * photonRing * 0.85 * shadowMask;
    // Unified smooth alpha-absorption + emission across BOTH disk wings and front crossing
    scene = mix(scene, diskCol * (0.82 + 0.58 * diskPower), diskAlpha * 0.78) + diskCol * diskPower * (0.28 * diskVis);

    float aura = exp(-pow(r / (rs * 2.35), 2.0)) * 0.16;
    scene += vec3(0.95, 0.52, 0.18) * aura;
    return clamp(scene, 0.0, 1.0);
}

vec3 renderGalaxyAndAsteroids(vec2 p, float time) {
    vec3 col = vec3(0.005, 0.007, 0.015) + renderStarField(p, time, 1.0, 1.0);

    // Oblique distant barred spiral galaxy framed cleanly in upper-left vista
    vec2 gCenter = vec2(-0.64, 0.24);
    float gt = 0.44;
    vec2 d = p - gCenter;
    vec2 gp = vec2(cos(gt) * d.x + sin(gt) * d.y, (-sin(gt) * d.x + cos(gt) * d.y) * 2.05);
    float gr = length(gp);
    float gang = atan(gp.y, gp.x);
    float arms = 0.5 + 0.5 * cos(gang * 2.0 - log(max(gr, 0.012)) * 4.8 + fbm(gp * 14.0) * 1.4 - time * 0.08);
    float gEnvelope = exp(-gr * 5.6);
    float gCore = exp(-(gr * gr) / 0.0036);
    vec3 galCol = mix(vec3(0.32, 0.54, 0.96), vec3(1.00, 0.88, 0.72), smoothstep(0.18, 0.02, gr));
    col += galCol * (gEnvelope * (0.20 + 0.85 * pow(arms, 1.35)) * 0.58 + gCore * 0.95);

    // 3 slow tumbling procedural metallic-silicate asteroids along cosmic drift tracks
    vec3 sunDir = normalize(vec3(0.65, 0.55, 0.52));
    for (int a = 0; a < 3; ++a) {
        float fa = float(a);
        vec2 aCenter = a == 0
            ? vec2(-0.65 + 0.02 * sin(time * 0.14), -0.16 + 0.03 * cos(time * 0.11))
            : (a == 1 ? vec2(0.095, 0.29 + 0.03 * sin(time * 0.18 + 1.4))
                      : vec2(0.77, 0.16 - 0.04 * cos(time * 0.12 + 2.1)));
        float aRad = (a == 0) ? 0.044 : (a == 1 ? 0.030 : 0.042);
        vec2 dp = p - aCenter;
        float ang = atan(dp.y, dp.x) + time * (0.14 - 0.04 * fa);
        float shape = aRad * (0.82 + 0.14 * sin(ang * 3.0 + fa) + 0.08 * cos(ang * 5.0 - fa * 2.0));
        float rr = length(dp) / shape;
        if (rr < 1.02) {
            float m = smoothstep(1.01, 0.96, rr);
            float nz = sqrt(max(0.0, 1.0 - rr * rr * 0.88));
            float bump = fbm(dp * 48.0 + vec2(time * 0.03, fa * 5.1));
            vec3 n = normalize(vec3(dp / max(shape, 1e-4) + (bump - 0.5) * 0.55, nz));
            float rim = pow(1.0 - nz, 2.2) * clamp(dot(n, sunDir) * 0.7 + 0.3, 0.0, 1.0);
            float dif = clamp(dot(n, sunDir), 0.0, 1.0);
            vec3 rock = mix(vec3(0.18, 0.17, 0.19), vec3(0.56, 0.53, 0.49), bump) * (0.14 + 0.95 * dif)
                      + vec3(0.84, 0.80, 0.76) * rim * 0.52;
            col = mix(col, rock, m);
        }
    }
    return col;
}

float cabinetShadowFactor() {
    vec2 fragTop = vec2(gl_FragCoord.x, uScreenSize.y - gl_FragCoord.y);
    vec2 vn = (fragTop - uDestViewport.xy) / max(uDestViewport.zw, vec2(1.0));
    if (vn.x < -0.05 || vn.x > 1.05 || vn.y < -0.05 || vn.y > 1.05) return 1.0;

    // Trapezoid playfield outer rail edges + sidebar steel rectangle
    float xL = mix(0.120, 0.004, clamp(vn.y, 0.0, 1.0));
    float xR = mix(0.490, 0.608, clamp(vn.y, 0.0, 1.0));
    vec2 dTrap = vec2(max(xL - vn.x, vn.x - xR), max(0.0 - vn.y, vn.y - 1.0));
    float sdTrap = length(max(dTrap, 0.0)) + min(max(dTrap.x, dTrap.y), 0.0);

    vec2 sbMin = vec2(4632.0 / 7200.0, 144.0 / 4992.0);
    vec2 sbMax = vec2(7068.0 / 7200.0, 4872.0 / 4992.0);
    vec2 dSb = max(sbMin - vn, vn - sbMax);
    float sdSb = length(max(dSb, 0.0)) + min(max(dSb.x, dSb.y), 0.0);

    float minDistPx = min(sdTrap, sdSb) * min(uDestViewport.z, uDestViewport.w);
    return mix(0.32, 1.0, smoothstep(0.0, 24.0, max(0.0, minDistPx)));
}

void main() {
    float minDim = max(1.0, min(uScreenSize.x, uScreenSize.y));
    vec2 p = (gl_FragCoord.xy - 0.5 * uScreenSize) / minDim;

    if (uBgMode == 0 && uExciteLevel <= 0) {
        fragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    vec3 col = vec3(0.0);
    if (uBgMode == 0) {
        col = vec3(0.0);
    } else if (uBgMode == 1) {
        // Deep Space Stars + faint Milky Way dust band
        col = vec3(0.004, 0.005, 0.011)
            + renderNebulaClouds(p, uTime, 0)
            + renderStarField(p, uTime, 1.15, 1.05);
    } else if (uBgMode == 2) {
        // Volumetric Orion / Carina Cosmic Nebula visibly illuminating open sky corridors
        col = renderNebulaClouds(p, uTime, 1) * 1.05
            + renderStarField(p, uTime, 1.15, 0.95);
    } else if (uBgMode == 3) {
        // Realistic Planets & Moons + Starfield
        col = vec3(0.004, 0.006, 0.015)
            + renderNebulaClouds(p, uTime, 0) * 0.85
            + renderStarField(p, uTime, 1.05, 0.9);
        vec3 sunDir = normalize(vec3(0.72, 0.50, 0.48));

        // Hero Living Exo-Earth framed cleanly beside top-left rail (PICS/1 & PICS/2 inspired)
        vec4 earth = shadePlanet(p, vec2(-0.618, 0.215 + 0.012 * sin(uTime * 0.12)), 0.090, sunDir, 0, 0.025);
        col = mix(col, earth.rgb, earth.a) + earth.rgb * (1.0 - earth.a);

        // Crystal-sharp 3D Voronoi Cratered Moon in upper center wedge
        vec4 moon = shadePlanet(p, vec2(0.088, 0.345 + 0.010 * cos(uTime * 0.16)), 0.036, sunDir, 1, 0.018);
        col = mix(col, moon.rgb, moon.a) + moon.rgb * (1.0 - moon.a);

        // Tilted Ringed Saturnian Giant framed completely in center wedge below Moon
        vec4 giant = shadeRingedGasGiant(p, vec2(0.094, 0.185 - 0.010 * sin(uTime * 0.14)), 0.030, sunDir);
        col = mix(col, giant.rgb, giant.a) + giant.rgb * (1.0 - giant.a);

        // Distant Azurite Ice Giant on wide right sky
        vec4 iceWorld = shadePlanet(p, vec2(0.79, -0.10 - 0.015 * sin(uTime * 0.10)), 0.088, sunDir, 3, 0.038);
        col = mix(col, iceWorld.rgb, iceWorld.a) + iceWorld.rgb * (1.0 - iceWorld.a);
    } else if (uBgMode == 4) {
        // Interstellar Gargantua Black Hole framed cleanly beside top-left rail
        vec2 bhC = vec2(-0.625, 0.215 + 0.012 * sin(uTime * 0.15));
        col = renderInterstellarBlackHole(p, bhC, 0.084, uTime);
    } else {
        // Galactic Void & Asteroids
        col = renderGalaxyAndAsteroids(p, uTime);
    }

    // Excite Levels 1-4: progressive cosmic nebula energy, cabinet underglow & asteroid/meteor flair
    if (uExciteLevel > 0) {
        float lvlF = float(uExciteLevel);
        float energyBoost = uBallEnergy * (0.14 + 0.10 * lvlF) + uEventTintPulse.a * (0.35 + 0.15 * lvlF);
        if (uBgMode > 0) {
            col *= 1.0 + 0.06 * lvlF + 0.22 * energyBoost;
        }
        // Crisp razor-tight cyber cabinet underglow hugging outer steel rails (PICS/1.png & PICS/2.png)
        float cab = cabinetShadowFactor();
        float railHalo = pow(clamp((1.0 - cab) * 1.45, 0.0, 1.0), 2.5);
        float breath = 0.70 + 0.30 * sin(uTime * 2.2 + p.y * 4.0);
        vec3 rimHue = mix(vec3(0.18, 0.62, 1.0), vec3(0.65, 0.28, 1.0), 0.5 + 0.5 * sin(p.y * 3.0 - uTime * 0.6));
        rimHue = mix(rimHue, uEventTintPulse.rgb, clamp(uEventTintPulse.a * 0.75, 0.0, 0.85));
        col += rimHue * railHalo * (0.032 * lvlF * breath + 0.16 * uEventTintPulse.a);

        // Level 3-4: volumetric cosmic aurora & deep-space comet streaks in outer margins
        if (uExciteLevel >= 3) {
            float aurN = fbm(p * 2.6 + vec2(uTime * 0.08, -uTime * 0.05));
            float aur = smoothstep(0.48, 0.90, aurN) * (0.085 * (lvlF - 2.0) + 0.28 * uEventTintPulse.a);
            col += mix(vec3(0.14, 0.42, 0.95), vec3(0.68, 0.24, 0.96), fbm(p * 4.1 - vec2(uTime * 0.06))) * aur * (uBgMode > 0 ? 0.50 : 0.24);
        }
        if (uExciteLevel >= 4 && uBgMode > 0) {
            // Crisp diagonal shooting-star comets across outer space void (PICS/2.png sparkle)
            for (int m = 0; m < 3; ++m) {
                float fm = float(m);
                float cyc = fract(uTime * (0.14 + 0.03 * fm) + fm * 0.37);
                vec2 head = vec2(-0.95 + cyc * 2.1, 0.42 - cyc * 0.68 - 0.26 * fm);
                vec2 dir = normalize(vec2(1.0, -0.32));
                vec2 dp = p - head;
                float proj = dot(dp, dir);
                float perp = abs(dot(dp, vec2(-dir.y, dir.x)));
                float seg = smoothstep(-0.18, 0.0, proj) * smoothstep(0.015, 0.0, proj);
                float streak = exp(-perp * perp * 60000.0) * seg;
                col += mix(vec3(0.45, 0.85, 1.0), vec3(1.0), 0.5) * streak * sin(cyc * 3.14159) * 0.85;
            }
        }
    }

    // Gentle vignette & soft drop-shadow behind the floating pinball steel cabinet
    float vig = 1.0 - 0.22 * dot(p, p);
    col *= clamp(vig, 0.55, 1.0) * (uExciteLevel > 0 ? mix(cabinetShadowFactor(), 1.0, 0.35) : cabinetShadowFactor());
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
)GLSL";

		GLuint bgVs = compile(GL_VERTEX_SHADER, bgVsSrc);
		GLuint bgFs = compile(GL_FRAGMENT_SHADER, bgFsSrc);
		if (!bgVs || !bgFs) return false;
		g_bgProgram = glCreateProgram();
		glAttachShader(g_bgProgram, bgVs);
		glAttachShader(g_bgProgram, bgFs);
		glLinkProgram(g_bgProgram);
		glDeleteShader(bgVs);
		glDeleteShader(bgFs);
		GLint bgOk = 0;
		glGetProgramiv(g_bgProgram, GL_LINK_STATUS, &bgOk);
		if (!bgOk)
		{
			char log[1024]{};
			glGetProgramInfoLog(g_bgProgram, sizeof(log), nullptr, log);
			printf("HD BG program link error: %s\n", log);
			glDeleteProgram(g_bgProgram);
			g_bgProgram = 0;
			return false;
		}
		u_bgScreenSize = glGetUniformLocation(g_bgProgram, "uScreenSize");
		u_bgDestViewport = glGetUniformLocation(g_bgProgram, "uDestViewport");
		u_bgTime = glGetUniformLocation(g_bgProgram, "uTime");
		u_bgMode = glGetUniformLocation(g_bgProgram, "uBgMode");
		u_bgExciteLevel = glGetUniformLocation(g_bgProgram, "uExciteLevel");
		u_bgBallEnergy = glGetUniformLocation(g_bgProgram, "uBallEnergy");
		u_bgEventTintPulse = glGetUniformLocation(g_bgProgram, "uEventTintPulse");

		const char* fxVsSrc = R"GLSL(
#version 330 core
layout(location = 0) in vec2 aPos12;
layout(location = 1) in vec2 aUv;
layout(location = 2) in vec4 aColor;
layout(location = 3) in vec4 aParams;
layout(location = 4) in float aDepth;
uniform vec4 uDestViewport;
uniform vec2 uScreenSize;
out vec2 vUv;
out vec4 vColor;
out vec4 vParams;
out float vDepth;
void main() {
    vec2 normVirt = aPos12 / vec2(7200.0, 4992.0);
    vec2 px = uDestViewport.xy + normVirt * uDestViewport.zw;
    vec2 ndc = vec2(px.x / uScreenSize.x * 2.0 - 1.0, 1.0 - px.y / uScreenSize.y * 2.0);
    gl_Position = vec4(ndc, 0.0, 1.0);
    vUv = aUv;
    vColor = aColor;
    vParams = aParams;
    vDepth = aDepth;
}
)GLSL";

		const char* fxFsSrc = R"GLSL(
#version 330 core
in vec2 vUv;
in vec4 vColor;
in vec4 vParams;
in float vDepth;
out vec4 fragColor;

void main() {
    int kind = int(vParams.x + 0.5);
    vec3 outRgb = vec3(0.0);

    if (kind == 0) {
        // Gaussian plasma glow / thruster plume
        float r2 = dot(vUv, vUv);
        if (r2 >= 1.0) discard;
        float w = smoothstep(1.0, 0.25, sqrt(r2));
        float halo = exp(-r2 * 4.2) * w;
        float core = exp(-r2 * 17.5) * w;
        outRgb = (vColor.rgb * halo + mix(vColor.rgb, vec3(1.0), 0.76) * core * 0.90) * vColor.a;
    } else if (kind == 1) {
        // Tapered kinetic ball velocity trail (vUv.x: 0 tail .. 1 head, vUv.y: -1..+1)
        float t = clamp(vUv.x, 0.0, 1.0);
        float edgeMask = smoothstep(1.0, 0.15, abs(vUv.y));
        float wake = exp(-vUv.y * vUv.y * mix(9.0, 4.2, t)) * edgeMask;
        float core = exp(-vUv.y * vUv.y * 24.0) * edgeMask;
        float waves = 0.78 + 0.22 * sin(t * 28.0 - vParams.w * 20.0 + abs(vUv.y) * 4.5);
        float envelope = smoothstep(0.0, 0.45, t) * (0.28 + 0.72 * t);
        vec3 tailHue = mix(vec3(0.18, 0.36, 1.0), vColor.rgb, t);
        vec3 c = tailHue * wake * 0.82 * waves + mix(vColor.rgb, vec3(0.95, 0.99, 1.0), 0.80) * core * 1.15;
        outRgb = c * envelope * vColor.a;
    } else if (kind == 2) {
        // Expanding shockwave ring
        float r = length(vUv);
        if (r >= 1.0) discard;
        float targetR = vParams.y;
        float thick = max(0.015, vParams.z);
        float d = (r - targetR) / thick;
        float band = exp(-d * d * 2.5) * smoothstep(1.0, 0.86, r);
        vec3 c = mix(vColor.rgb, vec3(1.0), exp(-d * d * 8.0) * 0.65);
        outRgb = c * band * vColor.a;
    } else if (kind == 3) {
        // Crackling lightning arc (vUv.x: 0..1 along arc, vUv.y: -1..+1)
        float x = clamp(vUv.x, 0.0, 1.0);
        float pinch = sin(x * 3.14159265);
        float stepT = floor(vParams.z * 26.0) * 3.7 + vParams.y;
        float n = sin(x * 23.0 + stepT * 1.7) * 0.52
                + sin(x * 57.0 - stepT * 2.9) * 0.31
                + sin(x * 119.0 + stepT * 4.8) * 0.17;
        float boltY = n * vParams.w * pinch;
        float dist = abs(vUv.y - boltY);
        float halo = exp(-dist * dist * 16.0);
        float core = exp(-dist * dist * 155.0);
        float endFade = smoothstep(0.0, 0.06, x) * smoothstep(1.0, 0.94, x);
        outRgb = (vColor.rgb * halo * 0.85 + mix(vColor.rgb, vec3(1.0), 0.90) * core * 1.45) * endFade * vColor.a;
    } else if (kind == 4) {
        // Holographic center reactor / swirling cosmic vortex
        float r = length(vUv);
        if (r >= 1.0) discard;
        int ex = int(vParams.y + 0.5);
        float t = vParams.z;
        float pulse = vParams.w;
        float ang = atan(vUv.y, vUv.x);

        // Soft reactor base glow present on Levels 1-4
        float coreGlow = exp(-r * r * mix(6.5, 4.0, clamp((float(ex) - 1.0) / 3.0, 0.0, 1.0)));
        vec3 res = vColor.rgb * coreGlow * (0.24 + 0.06 * sin(t * 2.4));

        if (ex >= 2) {
            // 6 subtle orbital energy spokes (integer 6*ang -> 0 seam!)
            float spokes = pow(0.5 + 0.5 * cos(6.0 * ang - t * 0.85), 7.0);
            res += vec3(0.26, 0.80, 1.0) * spokes * exp(-r * r * 3.2) * 0.24;
        }
        if (ex >= 3) {
            // Holographic mission segmented dial (PICS/3.jpg inspired)
            float ringA = exp(-pow((r - 0.56) / 0.052, 2.0));
            float seg = smoothstep(-0.12, 0.22, cos(12.0 * ang + t * 0.55));
            float triBand = 0.5 + 0.5 * cos(3.0 * ang - t * 0.35);
            vec3 holoCol = mix(vec3(0.25, 0.92, 1.0), vec3(1.0, 0.72, 0.22), triBand);
            res += holoCol * ringA * (0.40 + 0.60 * seg) * 0.56;

            float ringB = exp(-pow((r - 0.31) / 0.025, 2.0));
            res += vec3(0.45, 0.90, 1.0) * ringB * 0.42;
        }
        if (ex >= 4) {
            // Swirling cosmic black-hole spiral arms (PICS/2.png inspired; integer 3*ang -> 0 seam!)
            float twist = 10.5 * log(max(r, 0.045));
            float arms = pow(0.5 + 0.5 * cos(3.0 * ang + twist - t * (2.6 + pulse * 1.4)), 2.2);
            float armMask = smoothstep(0.92, 0.24, r) * smoothstep(0.03, 0.16, r);
            vec3 spiralHue = mix(vec3(0.18, 0.55, 1.0), vec3(0.75, 0.32, 1.0), 0.5 + 0.5 * sin(2.0 * ang + r * 5.0 - t));
            res += spiralHue * arms * armMask * (0.36 + 0.30 * pulse);
            res += vec3(0.72, 0.95, 1.0) * exp(-r * r * 36.0) * (0.42 + 0.40 * pulse);
        }
        outRgb = min(res, vec3(0.68)) * smoothstep(1.0, 0.78, r) * vColor.a;
    } else if (kind == 5) {
        // Directional spark streak
        float d = (vUv.x * vUv.x) * 2.2 + (vUv.y * vUv.y) * 26.0;
        float w = exp(-d) * smoothstep(1.0, 0.72, length(vUv));
        vec3 c = mix(vColor.rgb, vec3(1.0), exp(-d * 3.5) * 0.80);
        outRgb = c * w * vColor.a;
    } else if (kind == 6) {
        // Portal / tractor laser beam
        float ends = smoothstep(0.0, 0.16, vUv.x) * smoothstep(1.0, 0.84, vUv.x);
        float sh = 0.82 + 0.18 * sin(vUv.x * 28.0 - vParams.w * 24.0);
        float core = exp(-vUv.y * vUv.y * 34.0);
        float halo = exp(-vUv.y * vUv.y * 4.8);
        vec3 c = vColor.rgb * halo * 0.65 + mix(vColor.rgb, vec3(1.0), 0.85) * core * 1.25;
        outRgb = c * ends * sh * vColor.a;
    } else if (kind == 7) {
        // Sharp anodized chrome rail rim glint & subtle celebration aurora wave (PICS/1.png)
        float yNorm = clamp(vUv.y, 0.0, 1.0);
        float xL = mix(0.197, 0.007, yNorm);
        float xR = mix(0.805, 0.999, yNorm);
        float dRail = min(abs(vUv.x - xL), abs(vUv.x - xR));
        float railGlow = exp(-dRail * dRail * 4200.0);
        float flow = 0.72 + 0.28 * sin(yNorm * 10.0 - vParams.z * 1.8);
        float pulse = vParams.w;
        float edgeWash = exp(-dRail * dRail * 48.0) * pulse * 0.32;
        outRgb = vColor.rgb * (railGlow * flow * vColor.a + edgeWash);
    }

    if (max(outRgb.r, max(outRgb.g, outRgb.b)) <= 0.001) discard;
    fragColor = vec4(outRgb, 0.0);
    gl_FragDepth = vDepth;
}
)GLSL";

		GLuint fxVs = compile(GL_VERTEX_SHADER, fxVsSrc);
		GLuint fxFs = compile(GL_FRAGMENT_SHADER, fxFsSrc);
		if (!fxVs || !fxFs) return false;
		g_fxProgram = glCreateProgram();
		glAttachShader(g_fxProgram, fxVs);
		glAttachShader(g_fxProgram, fxFs);
		glLinkProgram(g_fxProgram);
		glDeleteShader(fxVs);
		glDeleteShader(fxFs);
		GLint fxOk = 0;
		glGetProgramiv(g_fxProgram, GL_LINK_STATUS, &fxOk);
		if (!fxOk)
		{
			char log[1024]{};
			glGetProgramInfoLog(g_fxProgram, sizeof(log), nullptr, log);
			printf("HD FX program link error: %s\n", log);
			glDeleteProgram(g_fxProgram);
			g_fxProgram = 0;
			return false;
		}
		u_fxScreenSize = glGetUniformLocation(g_fxProgram, "uScreenSize");
		u_fxDestViewport = glGetUniformLocation(g_fxProgram, "uDestViewport");

		glGenVertexArrays(1, &g_fxVao);
		glGenBuffers(1, &g_fxVbo);
		glBindVertexArray(g_fxVao);
		glBindBuffer(GL_ARRAY_BUFFER, g_fxVbo);
		glBufferData(GL_ARRAY_BUFFER, 0, nullptr, kGL_DYNAMIC_DRAW);
		const GLsizei fxStride = static_cast<GLsizei>(sizeof(FxVertex));
		glEnableVertexAttribArray(0);
		glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, fxStride, reinterpret_cast<void*>(offsetof(FxVertex, X12)));
		glEnableVertexAttribArray(1);
		glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, fxStride, reinterpret_cast<void*>(offsetof(FxVertex, U)));
		glEnableVertexAttribArray(2);
		glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, fxStride, reinterpret_cast<void*>(offsetof(FxVertex, R)));
		glEnableVertexAttribArray(3);
		glVertexAttribPointer(3, 4, GL_FLOAT, GL_FALSE, fxStride, reinterpret_cast<void*>(offsetof(FxVertex, P0)));
		glEnableVertexAttribArray(4);
		glVertexAttribPointer(4, 1, GL_FLOAT, GL_FALSE, fxStride, reinterpret_cast<void*>(offsetof(FxVertex, Depth)));
		glBindVertexArray(0);

		const float quadVerts[12] = {
			0.0f, 0.0f,
			1.0f, 0.0f,
			1.0f, 1.0f,
			0.0f, 0.0f,
			1.0f, 1.0f,
			0.0f, 1.0f
		};
		glGenVertexArrays(1, &g_vao);
		glGenBuffers(1, &g_vbo);
		glBindVertexArray(g_vao);
		glBindBuffer(GL_ARRAY_BUFFER, g_vbo);
		glBufferData(GL_ARRAY_BUFFER, sizeof(quadVerts), quadVerts, kGL_STATIC_DRAW);
		glEnableVertexAttribArray(0);
		glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), nullptr);
		glBindVertexArray(0);
		return true;
	}

	void DrawQuad(float x12, float y12, float w12, float h12,
	              float tx12, float ty12, float tw12, float th12,
	              GLuint colorTex, GLuint zTex, int mode,
	              float padLNorm, float padTNorm, float scaleXNorm, float scaleYNorm,
	              float ballDepth)
	{
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, colorTex);

		glActiveTexture(kGL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, zTex ? zTex : g_tableZTex);

		p_glUniform4f(u_rectPx, x12, y12, w12, h12);
		p_glUniform2f(u_tableZUvMin, tx12 / 4380.0f, ty12 / 4992.0f);
		p_glUniform2f(u_tableZUvSize, tw12 / 4380.0f, th12 / 4992.0f);
		glUniform1i(u_mode, mode);
		glUniform1i(u_hasZMap, zTex ? 1 : 0);
		p_glUniform4f(u_padScale, padLNorm, padTNorm, scaleXNorm, scaleYNorm);
		p_glUniform1f(u_ballDepth, ballDepth);

		p_glDrawArrays(GL_TRIANGLES, 0, 6);
	}
	void AppendCenterAndRimFxQuads(std::vector<FxVertex>& out, int exciteLvl, float offX12, float offY12)
	{
		if (exciteLvl <= 0)
			return;
		const float t = excite_fx::GetTime();
		const float pulse = excite_fx::GetEventPulse();
		float er = 0.30f, eg = 0.85f, eb = 1.00f;
		excite_fx::GetEventTint(er, eg, eb);

		// Center Reactor / Holographic Dial / Swirling Vortex (PICS/1, 2, 3)
		float cx = 2190.0f, cy = 3230.0f, cr = 540.0f;
		excite_fx::GetCenterCore12(cx, cy, cr);
		const float quadR = cr * (exciteLvl >= 4 ? 1.08f : 0.96f);
		const float rankNorm = static_cast<float>(excite_fx::GetActiveRankLevel()) / 9.0f;
		const float baseAlpha = (exciteLvl == 1) ? 0.38f : (exciteLvl == 2 ? 0.56f : (exciteLvl == 3 ? 0.72f : 0.88f));
		PushFxQuad(out,
		           cx - quadR + offX12, cy - quadR + offY12,
		           cx + quadR + offX12, cy + quadR + offY12,
		           -1.0f, -1.0f, 1.0f, 1.0f,
		           0.26f, 0.82f, 1.00f, baseAlpha + std::min(0.45f, pulse * 0.35f),
		           4.0f, static_cast<float>(exciteLvl), t, rankNorm + pulse * 1.4f, 1.0f);

		// Cabinet side-rail crisp metallic rim sheen & celebration pulse (PICS/1.png & PICS/2.png)
		const float rimAlpha = (exciteLvl == 1) ? 0.12f : (exciteLvl == 2 ? 0.20f : (exciteLvl == 3 ? 0.26f : 0.34f));
		const float rimR = 0.25f + (er - 0.25f) * std::min(1.0f, pulse);
		const float rimG = 0.78f + (eg - 0.78f) * std::min(1.0f, pulse);
		const float rimB = 1.00f + (eb - 1.00f) * std::min(1.0f, pulse);
		PushFxQuad(out,
		           offX12, offY12, 4380.0f + offX12, 4992.0f + offY12,
		           0.0f, 0.0f, 1.0f, 1.0f,
		           rimR, rimG, rimB, rimAlpha,
		           7.0f, static_cast<float>(exciteLvl), t, pulse, 1.0f);
	}

	void AppendBallTrailFxQuads(std::vector<FxVertex>& out, int exciteLvl, float offX12, float offY12)
	{
		if (exciteLvl <= 0)
			return;
		const float t = excite_fx::GetTime();
		const float baseWidth = (exciteLvl == 1) ? 68.0f : (exciteLvl == 2 ? 78.0f : (exciteLvl == 3 ? 88.0f : 96.0f));
		const float alphaMult = (exciteLvl == 1) ? 0.65f : (exciteLvl == 2 ? 0.80f : (exciteLvl == 3 ? 0.92f : 1.08f));

		for (int bi = 0; bi < excite_fx::MaxBalls; ++bi)
		{
			const int n = excite_fx::GetBallTrailCount(bi);
			const ExciteTrailSample* pts = excite_fx::GetBallTrailPoints(bi);
			if (n < 2 || !pts)
				continue;

			const float headSpeed = pts[n - 1].Speed;
			const float speedNorm = std::clamp((headSpeed - 2.5f) / 22.0f, 0.0f, 1.25f);
			if (speedNorm <= 0.02f)
				continue;

			float cumDist[excite_fx::TrailCapacity]{};
			float totalDist = 0.0f;
			for (int k = 1; k < n; ++k)
			{
				totalDist += std::hypot(pts[k].X12 - pts[k - 1].X12, pts[k].Y12 - pts[k - 1].Y12);
				cumDist[k] = totalDist;
			}
			if (totalDist < 6.0f)
				continue;

			// Compute smoothed miter normals & linear spatial arc parameters along contiguous curve
			float nx[excite_fx::TrailCapacity]{};
			float ny[excite_fx::TrailCapacity]{};
			float hw[excite_fx::TrailCapacity]{};
			float uu[excite_fx::TrailCapacity]{};
			for (int k = 0; k < n; ++k)
			{
				int kPrev = (k > 0 && !pts[k].BreakSegment) ? (k - 1) : k;
				int kNext = (k + 1 < n && !pts[k + 1].BreakSegment) ? (k + 1) : k;
				float dx = pts[kNext].X12 - pts[kPrev].X12;
				float dy = pts[kNext].Y12 - pts[kPrev].Y12;
				float len = std::hypot(dx, dy);
				if (len < 1e-3f) { dx = 0.0f; dy = -1.0f; len = 1.0f; }
				nx[k] = -dy / len;
				ny[k] = dx / len;
				uu[k] = cumDist[k] / totalDist;
				hw[k] = baseWidth * std::min(1.05f, 0.42f + 0.62f * speedNorm) * (0.10f + 0.90f * std::pow(uu[k], 0.85f));
			}

			const float colR = (exciteLvl >= 3) ? 0.42f : 0.28f;
			const float colG = (exciteLvl >= 3) ? 0.90f : 0.82f;
			const float colB = 1.00f;
			const float trailAlpha = std::min(1.15f, speedNorm * alphaMult);

			for (int k = 1; k < n; ++k)
			{
				if (pts[k].BreakSegment)
					continue;
				// Prevent twisted quad flips by flipping normal sign only if needed (should never happen on dot>=0.30 curves)
				float nx1 = nx[k], ny1 = ny[k];
				if (nx[k - 1] * nx1 + ny[k - 1] * ny1 < 0.0f)
				{
					nx1 = -nx1;
					ny1 = -ny1;
				}
				const float p0x = pts[k - 1].X12 + offX12, p0y = pts[k - 1].Y12 + offY12;
				const float p1x = pts[k].X12 + offX12,     p1y = pts[k].Y12 + offY12;
				const float dSeg = 0.5f * (pts[k - 1].Depth + pts[k].Depth);

				const FxVertex vA = {p0x + nx[k - 1] * hw[k - 1], p0y + ny[k - 1] * hw[k - 1], uu[k - 1], -1.0f, colR, colG, colB, trailAlpha, 1.0f, 0.0f, 0.0f, t, dSeg};
				const FxVertex vB = {p1x + nx1 * hw[k],           p1y + ny1 * hw[k],           uu[k],     -1.0f, colR, colG, colB, trailAlpha, 1.0f, 0.0f, 0.0f, t, dSeg};
				const FxVertex vC = {p1x - nx1 * hw[k],           p1y - ny1 * hw[k],           uu[k],      1.0f, colR, colG, colB, trailAlpha, 1.0f, 0.0f, 0.0f, t, dSeg};
				const FxVertex vD = {p0x - nx[k - 1] * hw[k - 1], p0y - ny[k - 1] * hw[k - 1], uu[k - 1],  1.0f, colR, colG, colB, trailAlpha, 1.0f, 0.0f, 0.0f, t, dSeg};
				out.push_back(vA); out.push_back(vB); out.push_back(vC);
				out.push_back(vA); out.push_back(vC); out.push_back(vD);
			}

			// Kinetic orb halo underneath the chrome ball sphere
			const auto& head = pts[n - 1];
			const float orbR = (120.0f + 16.0f * exciteLvl) * (0.65f + 0.45f * speedNorm);
			PushFxQuad(out,
			           head.X12 - orbR + offX12, head.Y12 - orbR + offY12,
			           head.X12 + orbR + offX12, head.Y12 + orbR + offY12,
			           -1.0f, -1.0f, 1.0f, 1.0f,
			           colR, colG, colB, std::min(0.75f, (0.26f + 0.10f * exciteLvl) * speedNorm),
			           0.0f, 0.0f, 0.0f, 0.0f, head.Depth);
		}
	}

	void AppendUnder3DFxQuads(std::vector<FxVertex>& out, int exciteLvl, float offX12, float offY12)
	{
		if (exciteLvl <= 0)
			return;

		// Flash glows & shockwave rings radiate underneath 3D bumper caps & flippers so bumper artwork stays crisp
		int glowCount = 0;
		const ExciteGlow* glows = excite_fx::GetGlows(glowCount);
		for (int i = 0; i < glowCount; ++i)
		{
			const auto& g = glows[i];
			const float u = g.Age / std::max(0.001f, g.MaxLife);
			const float env = std::sin(std::min(1.0f, u) * 3.14159265f);
			const float rx = g.RadiusX12 * (0.85f + 0.30f * u);
			const float ry = g.RadiusY12 * (0.85f + 0.30f * u);
			PushFxQuad(out,
			           g.X12 - rx + offX12, g.Y12 - ry + offY12,
			           g.X12 + rx + offX12, g.Y12 + ry + offY12,
			           -1.0f, -1.0f, 1.0f, 1.0f,
			           g.R, g.G, g.B, g.Intensity * env,
			           0.0f, 0.0f, 0.0f, 0.0f, 1.0f);
		}

		int ringCount = 0;
		const ExciteRing* rings = excite_fx::GetRings(ringCount);
		for (int i = 0; i < ringCount; ++i)
		{
			const auto& r = rings[i];
			const float u = std::clamp(r.Age / std::max(0.001f, r.MaxLife), 0.0f, 1.0f);
			const float easeOut = 1.0f - (1.0f - u) * (1.0f - u);
			const float curR = r.StartR12 + (r.EndR12 - r.StartR12) * easeOut;
			const float quadHalf = std::max(curR, r.EndR12) + r.Thickness12 * 1.5f;
			const float targetNorm = curR / quadHalf;
			const float thickNorm = (r.Thickness12 * (1.0f - 0.35f * u)) / quadHalf;
			const float alpha = r.Intensity * (1.0f - u) * (1.0f - u * 0.4f);
			PushFxQuad(out,
			           r.X12 - quadHalf + offX12, r.Y12 - quadHalf + offY12,
			           r.X12 + quadHalf + offX12, r.Y12 + quadHalf + offY12,
			           -1.0f, -1.0f, 1.0f, 1.0f,
			           r.R, r.G, r.B, alpha,
			           2.0f, targetNorm, thickNorm, 0.0f, 1.0f);
		}
	}

	void AppendOverBallFxQuads(std::vector<FxVertex>& out, int exciteLvl, float offX12, float offY12)
	{
		if (exciteLvl <= 0)
			return;
		const float t = excite_fx::GetTime();

		int arcCount = 0;
		const ExciteArc* arcs = excite_fx::GetArcs(arcCount);
		for (int i = 0; i < arcCount; ++i)
		{
			const auto& a = arcs[i];
			const float u = std::clamp(a.Age / std::max(0.001f, a.MaxLife), 0.0f, 1.0f);
			const float alpha = a.Intensity * (1.0f - u * u);
			PushFxOrientedQuad(out,
			                   a.X1_12 + offX12, a.Y1_12 + offY12,
			                   a.X2_12 + offX12, a.Y2_12 + offY12,
			                   a.Width12, 12.0f,
			                   0.0f, -1.0f, 1.0f, 1.0f,
			                   a.R, a.G, a.B, alpha,
			                   3.0f, a.Seed, a.Age, 0.46f, 0.0f);
		}

		int beamCount = 0;
		const ExciteBeam* beams = excite_fx::GetBeams(beamCount);
		for (int i = 0; i < beamCount; ++i)
		{
			const auto& b = beams[i];
			const float u = std::clamp(b.Age / std::max(0.001f, b.MaxLife), 0.0f, 1.0f);
			const float env = std::sin(u * 3.14159265f);
			PushFxOrientedQuad(out,
			                   b.X1_12 + offX12, b.Y1_12 + offY12,
			                   b.X2_12 + offX12, b.Y2_12 + offY12,
			                   b.Width12, 20.0f,
			                   0.0f, -1.0f, 1.0f, 1.0f,
			                   b.R, b.G, b.B, b.Intensity * env,
			                   6.0f, 0.0f, 0.0f, t, 0.0f);
		}

		int sparkCount = 0;
		const ExciteSpark* sparks = excite_fx::GetSparks(sparkCount);
		for (int i = 0; i < sparkCount; ++i)
		{
			const auto& s = sparks[i];
			const float u = std::clamp(s.Age / std::max(0.001f, s.MaxLife), 0.0f, 1.0f);
			const float spLen = std::hypot(s.Vx12, s.Vy12);
			float dx = (spLen > 1.0f) ? (s.Vx12 / spLen) : 0.0f;
			float dy = (spLen > 1.0f) ? (s.Vy12 / spLen) : -1.0f;
			const float stretch = std::clamp(spLen * 0.028f, s.Size12 * 1.1f, s.Size12 * 4.2f);
			const float halfW = s.Size12 * (0.75f - 0.35f * u);
			const float alpha = (1.0f - u * u) * 1.15f;
			PushFxOrientedQuad(out,
			                   s.X12 - dx * stretch + offX12, s.Y12 - dy * stretch + offY12,
			                   s.X12 + dx * stretch + offX12, s.Y12 + dy * stretch + offY12,
			                   halfW, 0.0f,
			                   -1.0f, -1.0f, 1.0f, 1.0f,
			                   s.R, s.G, s.B, alpha,
			                   5.0f, 0.0f, 0.0f, 0.0f, 0.0f);
		}
	}

	void DrawFxBatch(const std::vector<FxVertex>& verts, int drawableW, int drawableH, const SDL_Rect& dst, bool depthTest)
	{
		if (verts.empty() || !g_fxProgram)
			return;
		if (depthTest)
		{
			glEnable(GL_DEPTH_TEST);
			p_glDepthFunc(kGL_LEQUAL);
		}
		else
		{
			glDisable(GL_DEPTH_TEST);
		}
		p_glDepthMask(GL_FALSE);
		glEnable(GL_BLEND);
		p_glBlendFunc(GL_ONE, GL_ONE);

		glUseProgram(g_fxProgram);
		p_glUniform2f(u_fxScreenSize, static_cast<float>(drawableW), static_cast<float>(drawableH));
		p_glUniform4f(u_fxDestViewport, static_cast<float>(dst.x), static_cast<float>(dst.y),
		              static_cast<float>(dst.w), static_cast<float>(dst.h));

		glBindVertexArray(g_fxVao);
		glBindBuffer(GL_ARRAY_BUFFER, g_fxVbo);
		glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(verts.size() * sizeof(FxVertex)), verts.data(), kGL_DYNAMIC_DRAW);
		p_glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(verts.size()));
	}
}

bool hd_renderer::Active = false;
bool hd_renderer::VerifyCaptureDone = false;

bool hd_renderer::Init(SDL_Window* window, const char* basePath)
{
	(void)window;
	Shutdown();

	if (!EnsureGlExtensionsLoaded())
	{
		printf("HD Renderer: Could not resolve required OpenGL 3.3 functions.\n");
		return false;
	}

	const std::string assetDir = ResolveAssetDir(basePath);
	if (assetDir.empty())
	{
		printf("HD Renderer: assets/remaster_8k not found; falling back to classic rendering.\n");
		return false;
	}

	if (!ParseMetaJson(JoinPath(assetDir, "sprites_8k_meta.json"), assetDir))
	{
		printf("HD Renderer: Failed to parse sprites_8k_meta.json\n");
		return false;
	}

	if (!CompileShaderProgram())
		return false;

	auto t0 = std::chrono::steady_clock::now();

	// Parallel decode of table master, sidebar master, and all sprite PNGs
	struct LoadJob
	{
		int Gid;
		std::string Path;
		bool Premultiply;
	};
	std::vector<LoadJob> jobs;
	jobs.reserve(g_assets.size() + 2);
	jobs.push_back({-100, JoinPath(assetDir, "table_visible_12x.png"), false});
	jobs.push_back({-101, JoinPath(assetDir, "background_12x.png"), false});
	for (const auto& kv : g_assets)
	{
		if (kv.first == 107 || kv.first == 2) // table / background masters loaded above
			continue;
		jobs.push_back({kv.first, kv.second.PngPath, true});
	}

	const unsigned numThreads = std::max(2u, std::min(8u, std::thread::hardware_concurrency()));
	std::atomic<size_t> nextJob{0};
	std::vector<DecodedImage> decoded(jobs.size());
	std::vector<std::thread> workers;
	workers.reserve(numThreads);
	for (unsigned t = 0; t < numThreads; t++)
	{
		workers.emplace_back([&]() {
			while (true)
			{
				size_t idx = nextJob.fetch_add(1);
				if (idx >= jobs.size()) break;
				decoded[idx] = DecodePngPremultiplied(jobs[idx].Gid, jobs[idx].Path, jobs[idx].Premultiply);
			}
		});
	}
	for (auto& w : workers)
		w.join();

	int loadedSprites = 0;
	for (auto& img : decoded)
	{
		if (!img.Pixels)
			continue;
		GLuint tex = UploadRgbaMipTexture(img.Width, img.Height, img.Pixels);
		stbi_image_free(img.Pixels);
		img.Pixels = nullptr;

		if (img.GroupId == -100)
		{
			g_tableColorTex = tex;
			g_tableTexW = img.Width;
			g_tableTexH = img.Height;
		}
		else if (img.GroupId == -101)
		{
			g_bgColorTex = tex;
			g_bgTexW = img.Width;
			g_bgTexH = img.Height;
		}
		else
		{
			auto it = g_assets.find(img.GroupId);
			if (it != g_assets.end())
			{
				it->second.ColorTex = tex;
				loadedSprites++;
			}
			else
			{
				glDeleteTextures(1, &tex);
			}
		}
	}

	glActiveTexture(GL_TEXTURE0);
	EnsureGroupZMaps();
	if (render::background_zmap)
		OnBackgroundZMapSet(render::background_zmap);

	Active = (g_tableColorTex != 0 && g_bgColorTex != 0 && loadedSprites > 0);
	auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
		std::chrono::steady_clock::now() - t0).count();
	printf("HD Renderer initialized (%s): %d sprites, table %dx%d, bg %dx%d in %lld ms\n",
	       Active ? "ACTIVE 8K" : "FAILED", loadedSprites, g_tableTexW, g_tableTexH, g_bgTexW, g_bgTexH,
	       static_cast<long long>(elapsedMs));
	return Active;
}

void hd_renderer::EnsureGroupZMaps()
{
	if (!pb::record_table)
		return;

	int tableXOff = pb::MainTable ? pb::MainTable->XOffset : 137;
	int tableYOff = pb::MainTable ? pb::MainTable->YOffset : 2;

	for (const auto group : pb::record_table->Groups)
	{
		if (!group) continue;
		auto it = g_assets.find(group->GroupId);
		if (it == g_assets.end()) continue;

		auto bmp = group->GetBitmap(0);
		if (bmp && bmp->GroupId < 0)
			bmp->GroupId = group->GroupId;

		if (bmp && it->second.GroupId != 2 && it->second.GroupId != 107)
		{
			// Exact runtime padding offset (e.g. a_flip1/2 = 72px, a_bump1..7 = 24px, lite169/170/198 & a_roll110 = 48px)
			int expected1xRelX = bmp->XPosition - tableXOff;
			int expected1xRelY = bmp->YPosition - tableYOff;
			// Non-ball sprites have stationary XPosition/YPosition inside table; ball has 0 padding
			if (it->second.Name != "ball" && it->second.Name != "font1")
			{
				it->second.PadL12x = expected1xRelX * 12 - it->second.RelX12x;
				it->second.PadT12x = expected1xRelY * 12 - it->second.RelY12x;
			}
			else
			{
				it->second.PadL12x = 0;
				it->second.PadT12x = 0;
			}
		}

		if (it->second.ZTex == 0)
		{
			auto zMap = group->GetZMap(0);
			if (zMap)
			{
				it->second.ZTex = UploadZMapR16(zMap);
				it->second.ZW = zMap->Width;
				it->second.ZH = zMap->Height;
			}
		}
	}
}

void hd_renderer::OnBackgroundZMapSet(const zmap_header_type* zMap)
{
	if (!zMap) return;
	if (g_tableZTex)
	{
		glDeleteTextures(1, &g_tableZTex);
		g_tableZTex = 0;
	}
	g_tableZTex = UploadZMapR16(zMap);
	g_tableZW = zMap->Width;
	g_tableZH = zMap->Height;
}

void hd_renderer::Shutdown()
{
	for (auto& kv : g_assets)
	{
		if (kv.second.ColorTex) glDeleteTextures(1, &kv.second.ColorTex);
		if (kv.second.ZTex) glDeleteTextures(1, &kv.second.ZTex);
	}
	g_assets.clear();
	if (g_tableColorTex) { glDeleteTextures(1, &g_tableColorTex); g_tableColorTex = 0; }
	if (g_bgColorTex) { glDeleteTextures(1, &g_bgColorTex); g_bgColorTex = 0; }
	if (g_tableZTex) { glDeleteTextures(1, &g_tableZTex); g_tableZTex = 0; }
	if (g_vbo) { glDeleteBuffers(1, &g_vbo); g_vbo = 0; }
	if (g_vao) { glDeleteVertexArrays(1, &g_vao); g_vao = 0; }
	if (g_fxVbo) { glDeleteBuffers(1, &g_fxVbo); g_fxVbo = 0; }
	if (g_fxVao) { glDeleteVertexArrays(1, &g_fxVao); g_fxVao = 0; }
	if (g_bgProgram) { glDeleteProgram(g_bgProgram); g_bgProgram = 0; }
	if (g_fxProgram) { glDeleteProgram(g_fxProgram); g_fxProgram = 0; }
	if (g_program) { glDeleteProgram(g_program); g_program = 0; }
	g_bgTickInit = false;
	Active = false;
}

void hd_renderer::RenderFrame(int drawableW, int drawableH)
{
	if (!Active || drawableW <= 0 || drawableH <= 0)
		return;

	EnsureGroupZMaps();

	auto now = std::chrono::steady_clock::now();
	double dtSec = 0.0;
	if (!g_bgTickInit)
	{
		g_bgLastTick = now;
		g_bgTickInit = true;
	}
	else
	{
		dtSec = std::chrono::duration<double>(now - g_bgLastTick).count();
		g_bgLastTick = now;
		dtSec = std::clamp(dtSec, 0.0, 0.1);
		g_bgPhase += dtSec * static_cast<double>(options::Options.BackgroundSpeed.V);
	}
	const double fxDt = pb::quickFlag
		? std::max(dtSec, 1.0 / std::max(30, options::Options.FramesPerSecond.V))
		: dtSec;
	excite_fx::Update(fxDt);

	const int exciteLvl = options::Options.ExciteLevel.V;
	float shakeX12 = 0.0f, shakeY12 = 0.0f;
	excite_fx::GetCameraShake12(shakeX12, shakeY12);

	glViewport(0, 0, drawableW, drawableH);
	glDisable(GL_SCISSOR_TEST);
	p_glDepthMask(GL_TRUE);
	p_glClearDepth(1.0);
	glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
	glClear(GL_COLOR_BUFFER_BIT | kGL_DEPTH_BUFFER_BIT);

	const auto& dst = render::DestinationRect;
	glBindVertexArray(g_vao);

	// Pass 0: Animated procedural 8K space backdrop behind cabinet margins
	const int bgMode = options::Options.BackgroundMode.V;
	if ((bgMode > 0 || exciteLvl > 0) && g_bgProgram)
	{
		float er = 0.30f, eg = 0.85f, eb = 1.00f;
		excite_fx::GetEventTint(er, eg, eb);
		glDisable(GL_DEPTH_TEST);
		p_glDepthMask(GL_FALSE);
		glDisable(GL_BLEND);
		glUseProgram(g_bgProgram);
		p_glUniform2f(u_bgScreenSize, static_cast<float>(drawableW), static_cast<float>(drawableH));
		p_glUniform4f(u_bgDestViewport, static_cast<float>(dst.x), static_cast<float>(dst.y),
		              static_cast<float>(dst.w), static_cast<float>(dst.h));
		p_glUniform1f(u_bgTime, static_cast<float>(g_bgPhase));
		glUniform1i(u_bgMode, bgMode);
		glUniform1i(u_bgExciteLevel, exciteLvl);
		p_glUniform1f(u_bgBallEnergy, excite_fx::GetBallEnergy());
		p_glUniform4f(u_bgEventTintPulse, er, eg, eb, excite_fx::GetEventPulse());
		p_glDrawArrays(GL_TRIANGLES, 0, 6);
		p_glDepthMask(GL_TRUE);
	}

	glUseProgram(g_program);

	glEnable(GL_BLEND);
	p_glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);

	p_glUniform2f(u_screenSize, static_cast<float>(drawableW), static_cast<float>(drawableH));
	p_glUniform4f(u_destViewport, static_cast<float>(dst.x), static_cast<float>(dst.y),
	              static_cast<float>(dst.w), static_cast<float>(dst.h));

	glUniform1i(u_tex, 0);
	glUniform1i(u_zTex, 1);
	glUniform1i(u_tableZTex, 2);

	glActiveTexture(kGL_TEXTURE2);
	glBindTexture(GL_TEXTURE_2D, g_tableZTex);

	// Scissor playfield region so table nudge stays crisp inside playfield column (0..4380 of 7200)
	const float playfieldFrac = 4380.0f / 7200.0f;
	const int scissorX = dst.x;
	const int scissorW = static_cast<int>(std::round(dst.w * playfieldFrac));
	const int scissorY = std::max(0, drawableH - (dst.y + dst.h));
	const int scissorH = dst.h;
	if (scissorW > 0 && scissorH > 0)
	{
		glEnable(GL_SCISSOR_TEST);
		glScissor(scissorX, scissorY, scissorW, scissorH);
	}

	const float nudgeX12 = render::GetOffsetX() * 12.0f + shakeX12;
	const float nudgeY12 = render::GetOffsetY() * 12.0f + shakeY12;

	// Pass 1: Playfield 8K master + write table depth buffer
	glEnable(GL_DEPTH_TEST);
	p_glDepthFunc(kGL_ALWAYS);
	p_glDepthMask(GL_TRUE);
	DrawQuad(nudgeX12, nudgeY12, 4380.0f, 4992.0f,
	         0.0f, 0.0f, 4380.0f, 4992.0f,
	         g_tableColorTex, 0, 0,
	         0.0f, 0.0f, 1.0f, 1.0f, 1.0f);

	// Excite Pass 1B: Ambient center reactor / vortex + cabinet metallic rim glow + impact rings/halos (under 3D parts & balls)
	if (exciteLvl > 0)
	{
		g_fxPreBallVerts.clear();
		AppendCenterAndRimFxQuads(g_fxPreBallVerts, exciteLvl, nudgeX12, nudgeY12);
		AppendUnder3DFxQuads(g_fxPreBallVerts, exciteLvl, nudgeX12, nudgeY12);
		DrawFxBatch(g_fxPreBallVerts, drawableW, drawableH, dst, false);
		glUseProgram(g_program);
		glBindVertexArray(g_vao);
		p_glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
	}

	// Split table sprites into flat lights (pass 2A) and 3D mechanical components (pass 2B)
	const auto& sprites = render::GetSpriteList();

	// Pass 2A: Flat lights & rebounds (already smoothly Z-occluded in PNG alpha)
	glDisable(GL_DEPTH_TEST);
	p_glDepthMask(GL_FALSE);
	for (const auto* s : sprites)
	{
		if (!s || s->DeleteFlag || s->VisualType != VisualTypes::Sprite || !s->Bmp)
			continue;
		if (s->BmpRect.Width <= 0 || s->BmpRect.Height <= 0)
			continue;
		auto it = g_assets.find(s->Bmp->GroupId);
		if (it == g_assets.end() || !it->second.ColorTex || !it->second.IsFlatLight)
			continue;

		const auto& a = it->second;
		float sx12 = static_cast<float>(s->BmpRect.XPosition) * 12.0f - static_cast<float>(a.PadL12x);
		float sy12 = static_cast<float>(s->BmpRect.YPosition) * 12.0f - static_cast<float>(a.PadT12x);
		float w12 = static_cast<float>(a.W12x);
		float h12 = static_cast<float>(a.H12x);
		DrawQuad(sx12 + nudgeX12, sy12 + nudgeY12, w12, h12,
		         sx12, sy12, w12, h12,
		         a.ColorTex, 0, 1,
		         0.0f, 0.0f, 1.0f, 1.0f, 1.0f);
	}

	// Pass 2B: 3D mechanical sprites (bumpers, flippers, targets, flags, plunger, kickbacks)
	// Update depth buffer on opaque core pixels so ball can pass cleanly behind bumper caps!
	glEnable(GL_DEPTH_TEST);
	p_glDepthFunc(kGL_LEQUAL);
	p_glDepthMask(GL_TRUE);
	for (const auto* s : sprites)
	{
		if (!s || s->DeleteFlag || s->VisualType != VisualTypes::Sprite || !s->Bmp)
			continue;
		if (s->BmpRect.Width <= 0 || s->BmpRect.Height <= 0)
			continue;
		auto it = g_assets.find(s->Bmp->GroupId);
		if (it == g_assets.end() || !it->second.ColorTex || it->second.IsFlatLight)
			continue;

		const auto& a = it->second;
		float sx12 = static_cast<float>(s->BmpRect.XPosition) * 12.0f - static_cast<float>(a.PadL12x);
		float sy12 = static_cast<float>(s->BmpRect.YPosition) * 12.0f - static_cast<float>(a.PadT12x);
		float w12 = static_cast<float>(a.W12x);
		float h12 = static_cast<float>(a.H12x);
		float padLNorm = (a.W12x > 0) ? static_cast<float>(a.PadL12x) / static_cast<float>(a.W12x) : 0.0f;
		float padTNorm = (a.H12x > 0) ? static_cast<float>(a.PadT12x) / static_cast<float>(a.H12x) : 0.0f;
		float scaleX = (a.ZW > 0) ? static_cast<float>(a.W12x) / static_cast<float>(a.ZW * 12) : 1.0f;
		float scaleY = (a.ZH > 0) ? static_cast<float>(a.H12x) / static_cast<float>(a.ZH * 12) : 1.0f;

		DrawQuad(sx12 + nudgeX12, sy12 + nudgeY12, w12, h12,
		         sx12, sy12, w12, h12,
		         a.ColorTex, a.ZTex, 2,
		         padLNorm, padTNorm, scaleX, scaleY, 1.0f);
	}

	// Excite Pass 2C: Velocity-tapered ball plasma trails & kinetic aura (depth-occluded behind ramps/bridges, drawn under ball)
	if (exciteLvl > 0)
	{
		g_fxTrailVerts.clear();
		AppendBallTrailFxQuads(g_fxTrailVerts, exciteLvl, nudgeX12, nudgeY12);
		DrawFxBatch(g_fxTrailVerts, drawableW, drawableH, dst, true);
		glUseProgram(g_program);
		glBindVertexArray(g_vao);
		p_glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
	}

	// Pass 3: Pinball sphere(s) depth-tested cleanly against ramps & bumper caps!
	std::vector<render_sprite*> balls = render::GetBallList();
	std::sort(balls.begin(), balls.end(), [](const render_sprite* a, const render_sprite* b) {
		return a->Depth > b->Depth; // Farthest first -> closest last
	});
	glEnable(GL_DEPTH_TEST);
	p_glDepthFunc(kGL_LEQUAL);
	p_glDepthMask(GL_TRUE);
	for (const auto* b : balls)
	{
		if (!b || b->DeleteFlag || !b->Bmp) continue;
		auto it = g_assets.find(b->Bmp->GroupId);
		if (it == g_assets.end() || !it->second.ColorTex) continue;
		const auto& a = it->second;
		float bx12 = static_cast<float>(b->BmpRect.XPosition) * 12.0f;
		float by12 = static_cast<float>(b->BmpRect.YPosition) * 12.0f;
		float w12 = static_cast<float>(a.W12x);
		float h12 = static_cast<float>(a.H12x);
		float dNorm = static_cast<float>(b->Depth) / 65535.0f;
		DrawQuad(bx12 + nudgeX12, by12 + nudgeY12, w12, h12,
		         bx12, by12, w12, h12,
		         a.ColorTex, 0, 3,
		         0.0f, 0.0f, 1.0f, 1.0f, dNorm);
	}

	// Excite Pass 3B: Additive sparks, bumper lightning arcs & portal laser beams
	if (exciteLvl > 0)
	{
		g_fxPostBallVerts.clear();
		AppendOverBallFxQuads(g_fxPostBallVerts, exciteLvl, nudgeX12, nudgeY12);
		DrawFxBatch(g_fxPostBallVerts, drawableW, drawableH, dst, false);
		glUseProgram(g_program);
		glBindVertexArray(g_vao);
		p_glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
	}

	glDisable(GL_SCISSOR_TEST);

	// Pass 4: 8K Right Sidebar + 8K LED Score & Ball Digits (no depth test)
	glDisable(GL_DEPTH_TEST);
	p_glDepthMask(GL_FALSE);
	DrawQuad(4632.0f, 144.0f, 2436.0f, 4728.0f,
	         0.0f, 0.0f, 4380.0f, 4992.0f,
	         g_bgColorTex, 0, 4,
	         0.0f, 0.0f, 1.0f, 1.0f, 0.0f);

	if (pb::MainTable)
	{
		const scoreStruct* widgets[3] = {
			pb::MainTable->CurScoreStruct,
			pb::MainTable->ScoreBallcount,
			pb::MainTable->ScorePlayerNumber1,
		};
		for (const auto* sc : widgets)
		{
			if (!sc || sc->Score < 0 || sc->Score > 1000000000)
				continue;
			char scoreBuf[16]{};
			snprintf(scoreBuf, sizeof(scoreBuf), "%d", sc->Score);
			int x1x = sc->OffsetX + sc->Width;
			const int y1x = sc->OffsetY;
			for (ptrdiff_t idx = static_cast<ptrdiff_t>(std::strlen(scoreBuf)) - 1; idx >= 0; idx--)
			{
				unsigned char ch = static_cast<unsigned char>(scoreBuf[idx] - '0');
				gdrv_bitmap8* digitBmp = sc->CharBmp[ch % 10u];
				if (!digitBmp) continue;
				x1x -= digitBmp->Width;
				auto it = g_assets.find(digitBmp->GroupId);
				if (it == g_assets.end() || !it->second.ColorTex) continue;
				const auto& a = it->second;
				DrawQuad(static_cast<float>(x1x) * 12.0f, static_cast<float>(y1x) * 12.0f,
				         static_cast<float>(a.W12x), static_cast<float>(a.H12x),
				         0.0f, 0.0f, 1.0f, 1.0f,
				         a.ColorTex, 0, 4,
				         0.0f, 0.0f, 1.0f, 1.0f, 0.0f);
			}
		}
	}

	glActiveTexture(GL_TEXTURE0);
	glBindVertexArray(0);
	glUseProgram(0);
	glDisable(GL_DEPTH_TEST);
	p_glDepthMask(GL_TRUE);
}

bool hd_renderer::SaveScreenshotBmp(const char* filePath, int drawableW, int drawableH)
{
	if (!filePath || drawableW <= 0 || drawableH <= 0) return false;
	std::vector<uint8_t> rgba(static_cast<size_t>(drawableW) * static_cast<size_t>(drawableH) * 4);
	glPixelStorei(GL_PACK_ALIGNMENT, 1);
	glReadPixels(0, 0, drawableW, drawableH, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());

	const int rowBytes = drawableW * 3;
	const int rowPad = (4 - (rowBytes % 4)) % 4;
	const int stride = rowBytes + rowPad;
	const uint32_t imgSize = static_cast<uint32_t>(stride) * static_cast<uint32_t>(drawableH);
	const uint32_t fileSize = 54u + imgSize;

	FILE* f = fopenu(filePath, "wb");
	if (!f) return false;

	uint8_t hdr[54]{};
	hdr[0] = 'B'; hdr[1] = 'M';
	std::memcpy(&hdr[2], &fileSize, 4);
	uint32_t off = 54;
	std::memcpy(&hdr[10], &off, 4);
	uint32_t dib = 40;
	std::memcpy(&hdr[14], &dib, 4);
	std::memcpy(&hdr[18], &drawableW, 4);
	std::memcpy(&hdr[22], &drawableH, 4);
	uint16_t planes = 1, bpp = 24;
	std::memcpy(&hdr[26], &planes, 2);
	std::memcpy(&hdr[28], &bpp, 2);
	std::memcpy(&hdr[34], &imgSize, 4);
	fwrite(hdr, 1, 54, f);

	std::vector<uint8_t> rowBuf(stride, 0);
	// GL bottom-up matches BMP bottom-up row order directly!
	for (int y = 0; y < drawableH; y++)
	{
		const uint8_t* src = &rgba[static_cast<size_t>(y) * drawableW * 4];
		for (int x = 0; x < drawableW; x++)
		{
			rowBuf[x * 3 + 0] = src[x * 4 + 2]; // B
			rowBuf[x * 3 + 1] = src[x * 4 + 1]; // G
			rowBuf[x * 3 + 2] = src[x * 4 + 0]; // R
		}
		fwrite(rowBuf.data(), 1, stride, f);
	}
	fclose(f);
	return true;
}

SDL_Texture* hd_renderer::CreateGlPreviewTexture(int width, int height, const ColorRgba* bgra, int stride, bool nearest, bool opaqueAlpha)
{
	GLuint tex = 0;
	glGenTextures(1, &tex);
	glBindTexture(GL_TEXTURE_2D, tex);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, nearest ? kGL_NEAREST : GL_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, nearest ? kGL_NEAREST : GL_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, kGL_TEXTURE_WRAP_S, kGL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, kGL_TEXTURE_WRAP_T, kGL_CLAMP_TO_EDGE);

	auto* out = reinterpret_cast<SDL_Texture*>(static_cast<uintptr_t>(tex));
	if (bgra && width > 0 && height > 0)
		UpdateGlTexture(out, width, height, bgra, stride, opaqueAlpha);
	return out;
}

void hd_renderer::UpdateGlTexture(SDL_Texture* tex, int width, int height, const ColorRgba* bgra, int stride, bool opaqueAlpha)
{
	if (!tex || !bgra || width <= 0 || height <= 0) return;
	GLuint glTex = static_cast<GLuint>(reinterpret_cast<uintptr_t>(tex));
	std::vector<uint32_t> tmp(static_cast<size_t>(width) * static_cast<size_t>(height));
	const uint32_t* src = reinterpret_cast<const uint32_t*>(bgra);
	const uint32_t alphaMask = opaqueAlpha ? 0xFF000000u : 0u;
	for (int y = 0; y < height; y++)
	{
		for (int x = 0; x < width; x++)
			tmp[static_cast<size_t>(y) * width + x] = src[static_cast<size_t>(y) * stride + x] | alphaMask;
	}
	glBindTexture(GL_TEXTURE_2D, glTex);
	glPixelStorei(kGL_UNPACK_ALIGNMENT, 4);
	glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
	glTexImage2D(GL_TEXTURE_2D, 0, kGL_RGBA8, width, height, 0, kGL_BGRA, GL_UNSIGNED_BYTE, tmp.data());
}

void hd_renderer::DestroyGlTexture(SDL_Texture* tex)
{
	if (!tex) return;
	GLuint glTex = static_cast<GLuint>(reinterpret_cast<uintptr_t>(tex));
	if (glTex)
		glDeleteTextures(1, &glTex);
}
