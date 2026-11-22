// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>

namespace veyra {

void openMacLogFile(const std::string& path);

namespace log {

void trace(const char* component, const std::string& message);
void info(const char* component, const std::string& message);
void warn(const char* component, const std::string& message);
void error(const char* component, const std::string& message);
bool verboseFrameLogs();

inline std::string kv(const char* key, uint64_t value) {
    return std::string(key) + "=" + std::to_string(value);
}

inline std::string kvHex(const char* key, uint64_t value) {
    char buffer[32]{};
    std::snprintf(buffer, sizeof(buffer), "0x%llX", static_cast<unsigned long long>(value));
    return std::string(key) + "=" + buffer;
}

inline std::string kv(const char* key, const std::string& value) {
    return std::string(key) + "=" + value;
}

} // namespace log
} // namespace veyra
