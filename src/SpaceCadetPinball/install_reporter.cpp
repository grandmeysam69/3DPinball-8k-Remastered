#include "pch.h"
#include "install_reporter.h"

#include "options.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winhttp.h>
#include <objbase.h>
#include <atomic>
#include <cstdlib>
#include <ctime>

namespace
{
	std::thread g_worker;
	HANDLE g_stopEvent = nullptr;
	std::atomic<bool> g_pending{false};
	std::atomic<bool> g_succeeded{false};

	class ScopedInternet
	{
	public:
		explicit ScopedInternet(HINTERNET h = nullptr) : handle_(h) {}
		~ScopedInternet()
		{
			if (handle_)
				WinHttpCloseHandle(handle_);
		}
		ScopedInternet(const ScopedInternet&) = delete;
		ScopedInternet& operator=(const ScopedInternet&) = delete;
		operator HINTERNET() const { return handle_; }
		explicit operator bool() const { return handle_ != nullptr; }

	private:
		HINTERNET handle_;
	};

	std::string GetEnvVar(const char* name)
	{
		char buf[2048]{};
		DWORD len = GetEnvironmentVariableA(name, buf, static_cast<DWORD>(sizeof(buf)));
		if (len == 0 || len >= sizeof(buf))
			return {};
		return std::string(buf, len);
	}

	std::string ResolvePingUrl()
	{
		std::string overrideUrl = GetEnvVar("PINBALL8K_PING_URL");
		if (!overrideUrl.empty())
			return overrideUrl;
		return install_reporter::InstallPingUrl ? install_reporter::InstallPingUrl : "";
	}

	std::string GenerateInstallId()
	{
		GUID guid{};
		if (SUCCEEDED(CoCreateGuid(&guid)))
		{
			char buf[64]{};
			snprintf(buf, sizeof(buf),
			         "%08x-%04x-%04x-%02x%02x-%02x%02x%02x%02x%02x%02x",
			         static_cast<unsigned int>(guid.Data1),
			         static_cast<unsigned int>(guid.Data2),
			         static_cast<unsigned int>(guid.Data3),
			         guid.Data4[0], guid.Data4[1],
			         guid.Data4[2], guid.Data4[3], guid.Data4[4],
			         guid.Data4[5], guid.Data4[6], guid.Data4[7]);
			return buf;
		}
		uint64_t seed = static_cast<uint64_t>(std::time(nullptr)) ^ SDL_GetPerformanceCounter();
		char fallback[64]{};
		snprintf(fallback, sizeof(fallback), "pb8k-%016llx", static_cast<unsigned long long>(seed));
		return fallback;
	}

	std::string DetectOsName()
	{
		struct RtlOsVersionInfoW
		{
			ULONG dwOSVersionInfoSize;
			ULONG dwMajorVersion;
			ULONG dwMinorVersion;
			ULONG dwBuildNumber;
			ULONG dwPlatformId;
			WCHAR szCSDVersion[128];
		};
		using RtlGetVersionFn = LONG(WINAPI*)(RtlOsVersionInfoW*);

		std::string base = "Windows";
		if (HMODULE ntdll = GetModuleHandleW(L"ntdll.dll"))
		{
			auto rtlGetVersion = reinterpret_cast<RtlGetVersionFn>(GetProcAddress(ntdll, "RtlGetVersion"));
			if (rtlGetVersion)
			{
				RtlOsVersionInfoW vi{};
				vi.dwOSVersionInfoSize = sizeof(vi);
				if (rtlGetVersion(&vi) == 0)
				{
					if (vi.dwMajorVersion == 10 && vi.dwBuildNumber >= 22000)
						base = "Windows 11";
					else if (vi.dwMajorVersion == 10)
						base = "Windows 10";
					else
					{
						char verBuf[64]{};
						snprintf(verBuf, sizeof(verBuf), "Windows %lu.%lu.%lu",
						         vi.dwMajorVersion, vi.dwMinorVersion, vi.dwBuildNumber);
						base = verBuf;
					}
				}
			}
		}

		SYSTEM_INFO si{};
		GetNativeSystemInfo(&si);
		const char* arch = "x86";
		if (si.wProcessorArchitecture == PROCESSOR_ARCHITECTURE_AMD64)
			arch = "x64";
		else if (si.wProcessorArchitecture == PROCESSOR_ARCHITECTURE_ARM64)
			arch = "arm64";
		return base + " (" + arch + ")";
	}

	std::string EscapeJson(const std::string& input)
	{
		std::string out;
		out.reserve(input.size() + 8);
		for (unsigned char c : input)
		{
			switch (c)
			{
			case '"': out += "\\\""; break;
			case '\\': out += "\\\\"; break;
			case '\b': out += "\\b"; break;
			case '\f': out += "\\f"; break;
			case '\n': out += "\\n"; break;
			case '\r': out += "\\r"; break;
			case '\t': out += "\\t"; break;
			default:
				if (c < 0x20)
				{
					char hex[8]{};
					snprintf(hex, sizeof(hex), "\\u%04x", static_cast<unsigned int>(c));
					out += hex;
				}
				else
				{
					out.push_back(static_cast<char>(c));
				}
				break;
			}
		}
		return out;
	}

	std::wstring ToWide(const std::string& utf8)
	{
		if (utf8.empty())
			return {};
		int needed = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
		if (needed <= 0)
			return {};
		std::wstring wide(static_cast<size_t>(needed), L'\0');
		MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), &wide[0], needed);
		return wide;
	}

	std::string TrimWhitespace(const std::string& s)
	{
		const size_t first = s.find_first_not_of(" \t\r\n");
		if (first == std::string::npos)
			return {};
		const size_t last = s.find_last_not_of(" \t\r\n");
		return s.substr(first, last - first + 1);
	}

	bool SendInstallPing(const std::string& url, const std::string& installId)
	{
		std::wstring wideUrl = ToWide(url);
		if (wideUrl.empty())
			return false;

		URL_COMPONENTS uc{};
		uc.dwStructSize = sizeof(uc);
		uc.dwSchemeLength = static_cast<DWORD>(-1);
		uc.dwHostNameLength = static_cast<DWORD>(-1);
		uc.dwUrlPathLength = static_cast<DWORD>(-1);
		uc.dwExtraInfoLength = static_cast<DWORD>(-1);
		if (!WinHttpCrackUrl(wideUrl.c_str(), static_cast<DWORD>(wideUrl.size()), 0, &uc) ||
		    uc.dwHostNameLength == 0 ||
		    (uc.nScheme != INTERNET_SCHEME_HTTPS && uc.nScheme != INTERNET_SCHEME_HTTP))
		{
			return false;
		}

		const std::wstring host(uc.lpszHostName, uc.dwHostNameLength);
		std::wstring path;
		if (uc.dwUrlPathLength > 0)
			path.assign(uc.lpszUrlPath, uc.dwUrlPathLength);
		if (uc.dwExtraInfoLength > 0)
			path.append(uc.lpszExtraInfo, uc.dwExtraInfoLength);
		if (path.empty())
			path = L"/";

#ifdef WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY
		const DWORD accessType = WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY;
#else
		const DWORD accessType = WINHTTP_ACCESS_TYPE_DEFAULT_PROXY;
#endif
		ScopedInternet session(WinHttpOpen(L"SpaceCadetPinballHD/1.0", accessType,
		                                   WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0));
		if (!session)
			return false;

		WinHttpSetTimeouts(session, 15000, 15000, 15000, 15000);

		ScopedInternet connect(WinHttpConnect(session, host.c_str(), uc.nPort, 0));
		if (!connect)
			return false;

		const DWORD reqFlags = (uc.nScheme == INTERNET_SCHEME_HTTPS) ? WINHTTP_FLAG_SECURE : 0;
		ScopedInternet request(WinHttpOpenRequest(connect, L"POST", path.c_str(), nullptr,
		                                          WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, reqFlags));
		if (!request)
			return false;

		DWORD redirectPolicy = WINHTTP_OPTION_REDIRECT_POLICY_DISALLOW_HTTPS_TO_HTTP;
		WinHttpSetOption(request, WINHTTP_OPTION_REDIRECT_POLICY, &redirectPolicy, sizeof(redirectPolicy));

		const std::string payload =
			std::string("{\"install_id\":\"") + EscapeJson(installId) +
			"\",\"version\":\"" + EscapeJson(install_reporter::AppVersion) +
			"\",\"os\":\"" + EscapeJson(DetectOsName()) + "\"}";

		static constexpr wchar_t Headers[] = L"Content-Type: application/json; charset=utf-8\r\n";
		if (!WinHttpSendRequest(request, Headers, static_cast<DWORD>(-1),
		                        const_cast<char*>(payload.data()),
		                        static_cast<DWORD>(payload.size()),
		                        static_cast<DWORD>(payload.size()), 0))
		{
			return false;
		}

		if (!WinHttpReceiveResponse(request, nullptr))
			return false;

		DWORD statusCode = 0;
		DWORD statusSize = sizeof(statusCode);
		if (!WinHttpQueryHeaders(request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
		                         WINHTTP_HEADER_NAME_BY_INDEX, &statusCode, &statusSize,
		                         WINHTTP_NO_HEADER_INDEX))
		{
			return false;
		}
		if (statusCode < 200 || statusCode >= 300)
			return false;

		std::string body;
		while (body.size() < 4096)
		{
			DWORD avail = 0;
			if (!WinHttpQueryDataAvailable(request, &avail) || avail == 0)
				break;
			const size_t toRead = std::min<size_t>(avail, 4096 - body.size());
			const size_t prev = body.size();
			body.resize(prev + toRead);
			DWORD readBytes = 0;
			if (!WinHttpReadData(request, &body[prev], static_cast<DWORD>(toRead), &readBytes))
			{
				body.resize(prev);
				break;
			}
			body.resize(prev + readBytes);
			if (readBytes == 0)
				break;
		}

		return TrimWhitespace(body) == "ok";
	}
}

void install_reporter::StartAsync()
{
	if (g_worker.joinable())
		return;

	if (options::Options.InstallReported)
		return;

	if (GetEnvVar("PINBALL8K_NO_TELEMETRY") == "1")
		return;

	const std::string url = ResolvePingUrl();
	if (url.empty())
		return;

	if (options::Options.InstallId.V.empty())
	{
		options::Options.InstallId.V = GenerateInstallId();
		options::Options.InstallId.Save();
		if (ImGui::GetCurrentContext() && ImGui::GetIO().IniFilename)
			ImGui::SaveIniSettingsToDisk(ImGui::GetIO().IniFilename);
	}

	const std::string installId = options::Options.InstallId.V;
	if (!g_stopEvent)
		g_stopEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
	else
		ResetEvent(g_stopEvent);

	g_succeeded.store(false, std::memory_order_relaxed);
	g_pending.store(true, std::memory_order_release);

	HANDLE stopEvt = g_stopEvent;
	g_worker = std::thread([url, installId, stopEvt]()
	{
		try
		{
			if (stopEvt && WaitForSingleObject(stopEvt, 2500) == WAIT_OBJECT_0)
				return;

			if (SendInstallPing(url, installId))
				g_succeeded.store(true, std::memory_order_release);
		}
		catch (...)
		{
		}
	});
}

void install_reporter::Poll()
{
	if (!g_pending.load(std::memory_order_relaxed))
		return;

	if (g_succeeded.exchange(false, std::memory_order_acq_rel))
	{
		g_pending.store(false, std::memory_order_release);
		options::Options.InstallReported.V = true;
		options::Options.InstallId.Save();
		options::Options.InstallReported.Save();
		if (ImGui::GetCurrentContext() && ImGui::GetIO().IniFilename)
			ImGui::SaveIniSettingsToDisk(ImGui::GetIO().IniFilename);
	}
}

void install_reporter::Shutdown()
{
	if (g_stopEvent)
		SetEvent(g_stopEvent);

	if (g_worker.joinable())
		g_worker.join();

	Poll();
	g_pending.store(false, std::memory_order_release);

	if (g_stopEvent)
	{
		CloseHandle(g_stopEvent);
		g_stopEvent = nullptr;
	}
}

#else
void install_reporter::StartAsync() {}
void install_reporter::Poll() {}
void install_reporter::Shutdown() {}
#endif
