#pragma once

#include <cstdint>
#include <pocketsphinx.h>
#include <span>

namespace EsMx::Pilot {

// Construct before decoding an FSG and consume its hypothesis within this scope.
class AcousticFsgResult {
public:
    explicit AcousticFsgResult(ps_decoder_t* decoder) : decoder_(decoder) {}
    ~AcousticFsgResult();
    AcousticFsgResult(const AcousticFsgResult&) = delete;
    AcousticFsgResult& operator=(const AcousticFsgResult&) = delete;

private:
    [[maybe_unused]] ps_decoder_t* decoder_;
};

// Both searches run only on the same recognition worker.
ps_decoder_t* sharedAcousticDecoder();
bool decodeAcoustic(ps_decoder_t* decoder, const char* search, std::span<const int16_t> pcm);

}
