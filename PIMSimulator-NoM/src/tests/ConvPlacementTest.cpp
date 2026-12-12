#include "tests/ConvPlacement.h"
#include "gtest/gtest.h"

TEST(ConvPlacementTest, PoolAlignedSweepShapes)
{
    struct Case { unsigned height, width, channels, rows, active; };
    const Case cases[] = {
        {448, 448, 64, 28, 64},
        {224, 224, 64, 8, 56},
        {112, 112, 16, 14, 8},
        {56, 56, 4, 14, 2},
        {112, 112, 8, 14, 8},
        {56, 56, 2, 14, 2},
        {28, 28, 1, 8, 1},
    };
    for (const auto& c : cases)
    {
        const auto p = getConvPlacement(c.height, c.width, c.channels, 8);
        EXPECT_EQ(p.rows_per_pim, c.rows);
        EXPECT_EQ(p.active_channels, c.active);
        EXPECT_EQ(p.rows_per_pim % 2, 0u);
        EXPECT_EQ(convStorageHeight(c.height, c.width) % p.rows_per_pim, 0u);
        EXPECT_EQ(p.active_channels % (c.width / 28), 0u);
        EXPECT_EQ(p.active_channels * 8 * p.rows_per_pim,
                  (c.width / 14) * convStorageHeight(c.height, c.width));
    }
}

TEST(ConvPlacementTest, RejectsUnsupportedShapes)
{
    EXPECT_THROW(getConvPlacement(7, 28, 64, 8), std::invalid_argument);
    EXPECT_THROW(getConvPlacement(224, 225, 64, 8), std::invalid_argument);
    EXPECT_THROW(getConvPlacement(224, 224, 0, 8), std::invalid_argument);
    EXPECT_THROW(getConvPlacement(2, 28, 1, 8), std::invalid_argument);
}
