// SPDX-License-Identifier: GPL-3.0-only
// Native macOS NSURLSession implementation of veyra::xbox::HttpsTransport.
#import <Foundation/Foundation.h>

#include "veyra/xbox/Https.h"

#include <chrono>
#include <thread>

namespace veyra::xbox {
namespace {

class MacHttpsTransport final : public HttpsTransport {
public:
    explicit MacHttpsTransport(const std::atomic<bool>* cancel) : cancel_(cancel) {
        @autoreleasepool {
            NSURLSessionConfiguration* cfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
            cfg.requestCachePolicy = NSURLRequestReloadIgnoringLocalAndRemoteCacheData;
            cfg.URLCache = nil;
            cfg.HTTPCookieStorage = nil;
            cfg.HTTPShouldSetCookies = NO;
            cfg.TLSMinimumSupportedProtocolVersion = tls_protocol_version_TLSv12;
            session_ = [NSURLSession sessionWithConfiguration:cfg];
        }
    }

    ~MacHttpsTransport() override {
        @autoreleasepool {
            [session_ finishTasksAndInvalidate];
            session_ = nil;
        }
    }

    HttpsResponse send(const HttpsRequest& request) override {
        checkCancel();
        @autoreleasepool {
            std::string urlStr = "https://" + request.host + request.path;
            NSURL* url = [NSURL URLWithString:[NSString stringWithUTF8String:urlStr.c_str()]];
            if (!url) throw NetworkError("invalid URL: " + urlStr);

            NSMutableURLRequest* req = [NSMutableURLRequest requestWithURL:url];
            req.HTTPMethod = [NSString stringWithUTF8String:request.method.c_str()];
            req.timeoutInterval = std::max(1.0, double(request.timeoutMs) / 1000.0);
            [req setValue:@"PushFPS-macOS/4.2" forHTTPHeaderField:@"User-Agent"];
            for (const auto& [k, v] : request.headers) {
                [req setValue:[NSString stringWithUTF8String:v.c_str()]
                    forHTTPHeaderField:[NSString stringWithUTF8String:k.c_str()]];
            }
            if (!request.body.empty()) {
                req.HTTPBody = [NSData dataWithBytes:request.body.data() length:request.body.size()];
            }

            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            __block NSData* respData = nil;
            __block NSURLResponse* respObj = nil;
            __block NSError* respErr = nil;

            NSURLSessionDataTask* task = [session_ dataTaskWithRequest:req
                                                    completionHandler:^(NSData* data, NSURLResponse* response, NSError* error) {
                respData = data;
                respObj = response;
                respErr = error;
                dispatch_semaphore_signal(sem);
            }];
            [task resume];

            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(request.timeoutMs + 2000);
            for (;;) {
                if (dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 50 * NSEC_PER_MSEC)) == 0) {
                    break;
                }
                if (cancel_ && cancel_->load()) {
                    [task cancel];
                    dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 500 * NSEC_PER_MSEC));
                    throw NetworkError("cancelled");
                }
                if (std::chrono::steady_clock::now() > deadline) {
                    [task cancel];
                    dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 500 * NSEC_PER_MSEC));
                    throw NetworkError("HTTPS request timed out");
                }
            }

            checkCancel();
            if (respErr) {
                std::string desc = respErr.localizedDescription ? std::string(respErr.localizedDescription.UTF8String) : "NSURLSession error";
                throw NetworkError(desc);
            }
            NSHTTPURLResponse* httpResp = [respObj isKindOfClass:[NSHTTPURLResponse class]] ? (NSHTTPURLResponse*)respObj : nil;
            if (!httpResp) throw NetworkError("non-HTTP response");

            HttpsResponse out;
            out.status = int(httpResp.statusCode);
            if (respData && respData.length > 0) {
                if (respData.length > (16u << 20)) throw NetworkError("response larger than 16 MB");
                out.body.assign(reinterpret_cast<const char*>(respData.bytes), size_t(respData.length));
            }
            return out;
        }
    }

private:
    void checkCancel() const {
        if (cancel_ && cancel_->load()) throw NetworkError("cancelled");
    }
    NSURLSession* session_ = nil;
    const std::atomic<bool>* cancel_ = nullptr;
};

} // namespace

std::shared_ptr<HttpsTransport> makeWinHttpTransport(const std::atomic<bool>* cancel) {
    return std::make_shared<MacHttpsTransport>(cancel);
}

std::string urlEncode(const std::string& text) {
    static const char* hex = "0123456789ABCDEF";
    std::string out;
    for (const unsigned char c : text) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '~') {
            out += char(c);
        } else {
            out += '%';
            out += hex[c >> 4];
            out += hex[c & 15];
        }
    }
    return out;
}

} // namespace veyra::xbox
