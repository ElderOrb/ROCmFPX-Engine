#pragma once

#include "engine.hpp"

#include <string>

namespace rocmfpx {

struct ServerOptions {
    std::string host        = "127.0.0.1";
    int         port        = 8095;
    std::string model_alias = "qwen4-35b-a3b-rocmfpx";
    std::string api_key; // optional bearer token; empty = allow any
};

// Blocking OpenAI-compatible HTTP/1.1 + SSE streaming server (handles SIGINT/SIGTERM cleanly).
bool run_openai_server(InferenceEngine & engine, const ServerOptions & opts);

} // namespace rocmfpx
