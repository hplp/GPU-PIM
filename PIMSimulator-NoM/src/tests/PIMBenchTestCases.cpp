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
    RecordProperty("input_vector_reads_derived", std::to_string(input.storageBurstCount()));
    RecordProperty("output_vector_writes_derived", std::to_string(output.storageBurstCount()));
    RecordProperty("max_vector_ops_derived", std::to_string(3 * output.storageBurstCount()));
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
    auto memory = makeTestMemory();
    memory->enableRequestCounting();
    auto kernel = makeTestKernel(memory);
    const auto input = kernel->describeConvTensor(config.channels.front(), config.height, config.width,
                                                  getEnvUnsigned("PIM_VGG_INPUT_ROW", 0));
    kernel->describeVggBlock(weights, input); // Preflight before uploading anything.
    using Counts = MultiChannelMemorySystem::RequestCounts;
    using Traffic = std::map<std::string, Counts>;
    const Traffic empty;
    auto recordTraffic = [&](const string& phase, const Traffic& before, const Traffic& after) {
        uint64_t reads = 0, writes = 0, data_reads = 0, data_writes = 0;
        for (const auto& entry : after)
        {
            const auto previous = before.find(entry.first);
            const Counts old = previous == before.end() ? Counts{} : previous->second;
            const uint64_t r = entry.second.reads - old.reads, w = entry.second.writes - old.writes;
            if (!r && !w) continue;
            reads += r; writes += w;
            // Actual host data transfers, separated from control and PIM triggers.
            const auto& tag = entry.first;
            if (tag == "CONV_INPUT" || tag == "CONV_PADDING_ZERO" || tag == "POOL_OUTPUT" || tag == "WRIO_TO_GRF_" ||
                tag.find("HALO_FILL_") == 0 || tag.find("ALIGN_PARTIAL_RESULTS_") == 0)
            { data_reads += r; data_writes += w; }
            RecordProperty(phase + "_tag_" + tag + "_read_count", std::to_string(r));
            RecordProperty(phase + "_tag_" + tag + "_write_count", std::to_string(w));
        }
        RecordProperty(phase + "_host_request_read_count", std::to_string(reads));
        RecordProperty(phase + "_host_request_write_count", std::to_string(writes));
        RecordProperty(phase + "_host_data_read_count", std::to_string(data_reads));
        RecordProperty(phase + "_host_data_write_count", std::to_string(data_writes));
        std::cout << phase << ": host requests R=" << reads << " W=" << writes
                  << "; host data R=" << data_reads << " W=" << data_writes << std::endl;
    };
    kernel->writeConvTensor(input, nullptr);
    kernel->runPIM();
    const auto input_done = kernel->getCycle();
    const Traffic input_traffic = memory->getRequestCounts();
    const auto block = kernel->executeVggBlock(weights, input);
    kernel->runPIM();
    const auto block_done = kernel->getCycle();
    const Traffic block_traffic = memory->getRequestCounts();
    kernel->readMaxPool(block.output, nullptr);
    kernel->runPIM();
    const auto total = kernel->getCycle();
    const Traffic total_traffic = memory->getRequestCounts();
    const auto cycles = block_done - input_done;
    ASSERT_GT(input_done, 0u);
    ASSERT_GT(cycles, 0u);
    ASSERT_GT(total - block_done, 0u);
    RecordProperty("input_write_cycles", std::to_string(input_done));
    RecordProperty("block_execution_cycles", std::to_string(cycles));
    RecordProperty("output_read_cycles", std::to_string(total - block_done));
    RecordProperty("total_cycles", std::to_string(total));
    // Preserve pim_cycles as the block-execution metric for existing consumers.
    RecordProperty("pim_cycles", std::to_string(cycles));
    RecordProperty("timing_schema_version", "2");
    RecordProperty("transaction_bytes", std::to_string(kernel->transaction_size_));
    recordTraffic("input", empty, input_traffic);
    recordTraffic("block", input_traffic, block_traffic);
    recordTraffic("output", block_traffic, total_traffic);
    recordTraffic("total", empty, total_traffic);
    ASSERT_EQ(input_traffic.at("CONV_INPUT").writes, input.burstCount());
    ASSERT_EQ(total_traffic.at("POOL_OUTPUT").reads, block.output.burstCount());
    std::cout << "INPUT_WRITE_CYCLES=" << input_done << " BLOCK_EXECUTION_CYCLES=" << cycles
              << " OUTPUT_READ_CYCLES=" << total - block_done << " TOTAL_CYCLES=" << total << std::endl;
    RecordProperty("convolutions", std::to_string(weights.size()));
    RecordProperty("input_depth", std::to_string(input.depth));
    RecordProperty("input_height", std::to_string(input.height));
    RecordProperty("input_width", std::to_string(input.width));
    RecordProperty("storage_height", std::to_string(input.storage_height));
    RecordProperty("padding_rows", std::to_string(input.storage_height - input.height));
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
