#pragma once
#include "mbedtls/sha256.h"
#include <array>
#include <cstdio>
#include <cstring>

namespace EsMx::Pilot {

inline bool verifyModelFile(const char* path, const char* expected) {
    auto* file = std::fopen(path, "rb");
    if (!file) {
        return false;
    }
    mbedtls_sha256_context state;
    mbedtls_sha256_init(&state);
    std::array<unsigned char, 384> block;
    int result = mbedtls_sha256_starts(&state, 0);
    while (result == 0) {
        const auto bytes = std::fread(block.data(), 1, block.size(), file);
        if (!bytes) {
            break;
        }
        result = mbedtls_sha256_update(&state, block.data(), bytes);
    }
    const bool readable = !std::ferror(file);
    std::fclose(file);
    std::array<unsigned char, 32> digest;
    const bool done = result == 0 && mbedtls_sha256_finish(&state, digest.data()) == 0;
    mbedtls_sha256_free(&state);
    if (!done || !readable) {
        return false;
    }
    char hex[65]{};
    for (size_t i = 0; i < digest.size(); ++i) {
        std::snprintf(hex + 2 * i, 3, "%02x", static_cast<unsigned>(digest[i]));
    }
    return std::strcmp(hex, expected) == 0;
}

}
