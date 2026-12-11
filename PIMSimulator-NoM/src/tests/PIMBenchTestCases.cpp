/***************************************************************************************************
 * Copyright (C) 2021 Samsung Electronics Co. LTD
 *
 * This software is a property of Samsung Electronics.
 * No part of this software, either material or conceptual may be copied or distributed,
 * transmitted, transcribed, stored in a retrieval system, or translated into any human
 * or computer language in any form by any means,electronic, mechanical, manual or otherwise,
 * or disclosed to third parties without the express written permission of Samsung Electronics.
 * (Use of the Software is restricted to non-commercial, personal or academic, research purpose
 * only)
 **************************************************************************************************/

#include "tests/PIMBenchTestCases.h"

#include <cstdlib>

#include "gtest/gtest.h"

/*
 * PIMBenchTest:
 * micro benchmark for performance comparison between w/ PIM and w/o PIM
 */

using namespace DRAMSim;

static unsigned getEnvUnsigned(const char* name, unsigned default_value)
{
    const char* value = std::getenv(name);
    if (value == nullptr)
        return default_value;
    return static_cast<unsigned>(std::strtoul(value, nullptr, 10));
}

TEST_F(PIMBenchFixture, conv)
{
    unsigned input_height = getEnvUnsigned("PIM_CONV_H", 224);
    unsigned input_width = getEnvUnsigned("PIM_CONV_W", 224);
    unsigned input_depth = getEnvUnsigned("PIM_CONV_D", 64);
    unsigned kernel_size = getEnvUnsigned("PIM_CONV_K", 3);
    unsigned kernel_count = getEnvUnsigned("PIM_CONV_COUT", input_depth);

    setPIMBenchTestCase(KernelType::CONV, input_height, input_width, input_depth,
                        kernel_size, kernel_count);
                    // (KernelType, in_h, in_w, in_d, ker_s, ker_c)
    executeKernel();                                    // execute w/o PIM
    executePIMKernel();                                 // execute w/ PIM
    expectPIMBench(2.0);
}

// Project timing path: reuse validated PIM execution without the unfinished
// non-PIM baseline or its speedup assertion. Input placement/readback excluded.
TEST(PIMProjectBench, conv)
{
#ifndef NO_STORAGE
    FAIL() << "Project performance simulation requires NO_STORAGE=1";
    return;
#endif
    ASSERT_EQ(std::getenv("PIM_CONV_NOM"), nullptr) << "Project benchmark must run without NoM";
    const auto height = getEnvUnsigned("PIM_CONV_H", 224);
    const auto width = getEnvUnsigned("PIM_CONV_W", 224);
    const auto depth = getEnvUnsigned("PIM_CONV_D", 64);
    const auto outputs = getEnvUnsigned("PIM_CONV_COUT", depth);
    ASSERT_EQ(getEnvUnsigned("PIM_CONV_K", 3), 3u);
    auto kernel = makeTestKernel(makeTestMemory());
    DataDim data(KernelType::CONV, height, width, depth, 3, outputs, false);
    const auto input = kernel->loadConvTensor(data.input_npbst_, 0, true);
    kernel->executeConvLayer(data.weight_npbst_, input, false);
    kernel->runPIM();
    const auto cycles = kernel->getCycle();
    ASSERT_GT(cycles, 0u);
    RecordProperty("pim_cycles", std::to_string(cycles));
    std::cout << "PIM_PROJECT_CONV_CYCLES=" << cycles << std::endl;
}

TEST(PIMProjectBench, maxpool)
{
#ifndef NO_STORAGE
    FAIL() << "Project pooling performance simulation requires NO_STORAGE=1";
    return;
#endif
    ASSERT_EQ(std::getenv("PIM_CONV_NOM"), nullptr) << "Project benchmark must run without NoM";
    const auto depth = getEnvUnsigned("PIM_POOL_D", 64);
    const auto height = getEnvUnsigned("PIM_POOL_H", 224);
    const auto width = getEnvUnsigned("PIM_POOL_W", 224);
    const auto base = getEnvUnsigned("PIM_POOL_INPUT_ROW", 7);
    auto kernel = makeTestKernel(makeTestMemory());
    const auto input = kernel->describeConvTensor(depth, height, width, base);
    const auto output = kernel->executeMaxPool(input);
    kernel->runPIM();
    const auto cycles = kernel->getCycle();
    ASSERT_GT(cycles, 0u);
    RecordProperty("pim_cycles", std::to_string(cycles));
    RecordProperty("input_vector_reads_derived", std::to_string(input.burstCount()));
    RecordProperty("output_vector_writes_derived", std::to_string(output.burstCount()));
    RecordProperty("max_vector_ops_derived", std::to_string(3 * output.burstCount()));
    std::cout << "PIM_PROJECT_MAXPOOL_CYCLES=" << cycles << std::endl;
}

TEST(PIMProjectBench, vgg_block)
{
#ifndef NO_STORAGE
    FAIL() << "Project VGG block timing requires NO_STORAGE=1";
    return;
#endif
    ASSERT_EQ(std::getenv("PIM_CONV_NOM"), nullptr) << "Project benchmark must run without NoM";
    const auto config = vggBenchmarkConfig();
    auto weights = vggWeightMetadata(config);
    auto kernel = makeTestKernel(makeTestMemory());
    const auto input = kernel->describeConvTensor(config.channels.front(), config.height, config.width,
                                                  getEnvUnsigned("PIM_VGG_INPUT_ROW", 0));
    const auto block = kernel->executeVggBlock(weights, input);
    kernel->runPIM();
    const auto cycles = kernel->getCycle();
    ASSERT_GT(cycles, 0u);
    RecordProperty("pim_cycles", std::to_string(cycles));
    RecordProperty("convolutions", std::to_string(weights.size()));
    RecordProperty("input_depth", std::to_string(input.depth));
    RecordProperty("input_height", std::to_string(input.height));
    RecordProperty("input_width", std::to_string(input.width));
    RecordProperty("output_depth", std::to_string(block.output.depth()));
    RecordProperty("workspace_end_row", std::to_string(block.workspace_end_row));
    std::cout << "VGG_BLOCK_CONVOLUTIONS=" << weights.size()
              << " OUTPUT=" << block.output.depth() << "x" << block.output.height() << "x" << block.output.width()
              << " PIM_PROJECT_VGG_CYCLES=" << cycles << std::endl;
}

TEST_F(PIMBenchFixture, gemv)
{
    setPIMBenchTestCase(KernelType::GEMV, 4096, 4096);  // (KernelType, out_vec, in_vec)
    executeKernel();                                    // execute w/o PIM
    executePIMKernel();                                 // execute w/ PIM
    expectPIMBench(2.0);
}

TEST_F(PIMBenchFixture, mul)
{
    setPIMBenchTestCase(KernelType::MUL, 2 * 1024 * 1024, 2 * 1024 * 1024);
    executeKernel();
    executePIMKernel();
    expectPIMBench(2.0);
}

TEST_F(PIMBenchFixture, add)
{
    setPIMBenchTestCase(KernelType::ADD, 1024 * 1024, 1024 * 1024);
    executeKernel();
    executePIMKernel();
    expectPIMBench(2.0);
}

TEST_F(PIMBenchFixture, relu)
{
    setPIMBenchTestCase(KernelType::RELU, 4 * 1024 * 1024, 4 * 1024 * 1024);
    executeKernel();
    executePIMKernel();
    expectPIMBench(2.0);
}