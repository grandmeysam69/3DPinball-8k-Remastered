#pragma once

struct zmap_header_type;
struct ColorRgba;
struct SDL_Window;
struct SDL_Texture;

class hd_renderer
{
public:
	static bool Active;
	static bool VerifyCaptureDone;

	static bool Init(SDL_Window* window, const char* basePath);
	static void Shutdown();
	static void OnBackgroundZMapSet(const zmap_header_type* zMap);
	static void EnsureGroupZMaps();
	static void RenderFrame(int drawableW, int drawableH);
	static bool SaveScreenshotBmp(const char* filePath, int drawableW, int drawableH);

	// OpenGL texture utilities replacing SDL_Renderer textures for previews & fallback
	static SDL_Texture* CreateGlPreviewTexture(int width, int height, const ColorRgba* bgra, int stride, bool nearest, bool opaqueAlpha);
	static void UpdateGlTexture(SDL_Texture* tex, int width, int height, const ColorRgba* bgra, int stride, bool opaqueAlpha);
	static void DestroyGlTexture(SDL_Texture* tex);
};
