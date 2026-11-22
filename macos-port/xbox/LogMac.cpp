// SPDX-License-Identifier: GPL-3.0-or-later
#include "veyra/Log.h"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <mutex>

namespace veyra {
namespace {

std::mutex g_logMutex;
std::FILE* g_logFile = nullptr;
bool g_consoleEnabled = true;

void writeLine(const char* level, const char* component, const std::string& message) {
    const auto now = std::chrono::system_clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
    localtime_r(&tt, &tm);
    char ts[32];
    std::snprintf(ts, sizeof(ts), "%02d:%02d:%02d.%03d", tm.tm_hour, tm.tm_min, tm.tm_sec, int(ms.count()));

    std::lock_guard lock(g_logMutex);
    if (g_consoleEnabled) {
        std::fprintf(stderr, "%s [%s] [%s] %s\n", ts, level, component ? component : "", message.c_str());
        std::fflush(stderr);
    }
    if (g_logFile) {
        std::fprintf(g_logFile, "%s [%s] [%s] %s\n", ts, level, component ? component : "", message.c_str());
        std::fflush(g_logFile);
    }
}

} // namespace

void openMacLogFile(const std::string& path) {
    std::lock_guard lock(g_logMutex);
    if (g_logFile) {
        std::fclose(g_logFile);
        g_logFile = nullptr;
    }
    if (!path.empty()) {
        g_logFile = std::fopen(path.c_str(), "w");
    }
}

namespace log {

void trace(const char* component, const std::string& message) { writeLine("TRACE", component, message); }
void info(const char* component, const std::string& message) { writeLine("INFO", component, message); }
void warn(const char* component, const std::string& message) { writeLine("WARN", component, message); }
void error(const char* component, const std::string& message) { writeLine("ERROR", component, message); }
bool verboseFrameLogs() { return false; }

} // namespace log
} // namespace veyra
