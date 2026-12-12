#ifndef CONV_PLACEMENT_H
#define CONV_PLACEMENT_H

#include <cstdint>
#include <stdexcept>

// Keep complete spatial rows and channel groups local to each PIM. Requiring
// an even divisor of height keeps every allocation boundary aligned to pooling.
struct ConvPlacement
{
    unsigned rows_per_pim;
    unsigned active_channels;
};

// Storage padding only: the public tensor remains logically 28x28.
inline unsigned convStorageHeight(unsigned height, unsigned width)
{
    return height == 28 && width == 28 ? 32 : height;
}

inline ConvPlacement getConvPlacement(unsigned height, unsigned width,
                                      unsigned channels, unsigned pims_per_channel)
{
    if (!height || height % 2 || !width || width % 28 ||
        !channels || !pims_per_channel)
        throw std::invalid_argument("CONV placement requires even height, width divisible by 28, and positive channel/PIM counts");

    height = convStorageHeight(height, width);

    for (unsigned rows = 2; rows <= height; rows += 2)
    {
        if (height % rows) continue;
        const uint64_t pims = uint64_t(width / 14) * (height / rows);
        if (pims % pims_per_channel) continue;
        const uint64_t active = pims / pims_per_channel;
        // The driver addresses each width tile with an equal channel stripe.
        if (active && active <= channels && active % (width / 28) == 0)
            return {rows, static_cast<unsigned>(active)};
    }
    throw std::invalid_argument("CONV shape cannot be assigned even rows per PIM using complete channels");
}

#endif
