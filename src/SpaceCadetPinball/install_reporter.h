#pragma once

namespace install_reporter
{
	constexpr const char* AppVersion = "1.0.0";
	// Populated after deploying the dedicated Google Apps Script Web App.
	constexpr const char* InstallPingUrl = "https://script.google.com/macros/s/AKfycbxhmmsuTnnQl0HL1O5ONiRvbxbIzSGRE_2VnppnQcH8CViXJwlBIF-7bsBmMXP4eKC65w/exec";

	void StartAsync();
	void Poll();
	void Shutdown();
}
