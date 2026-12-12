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

#include "tests/KernelTestCases.h"

#include <cstdlib>
#include <fstream>

#include "gtest/gtest.h"
#include "tests/PIMKernel.h"
#include "tests/PIMCmdGen.h"
#include "PIMRank.h"

/*
 * PIMKernelTest:
 * functionality test for PIM Kernel function
 */

using namespace DRAMSim;

TEST_F(PIMKernelFixture, gemv_tree)
{
    shared_ptr<PIMKernel> kernel = make_pim_kernel();

    uint32_t batch_size = 1;
    uint32_t output_dim = 4096;
    uint32_t input_dim = 1024;

    DataDim *dim_data = new DataDim(KernelType::GEMVTREE, batch_size, output_dim, input_dim, true);
    dim_data->printDim(KernelType::GEMVTREE);

    int numInputTile = ceil((double)dim_data->weight_npbst_.bShape[1] / (double)8);

    result_ = new BurstType[output_dim * numInputTile];
    reduced_result_ = new BurstType[output_dim / 16];

    kernel->preloadGemv(&dim_data->weight_npbst_);
    kernel->executeGemv(&dim_data->weight_npbst_, &dim_data->input_npbst_, true);
    unsigned end_col = kernel->getResultColGemv(dim_data->dimTobShape(input_dim), output_dim);
    kernel->readResult(result_, pimBankType::ODD_BANK, output_dim * numInputTile, 0, 0, end_col);
    kernel->runPIM();

    fp16 *temp_fp16 = new fp16[numInputTile];

    for (int i = 0; i < output_dim; i++)
    {
        kernel->adderTree(&result_[i], output_dim, numInputTile, 0, temp_fp16);
        EXPECT_FP16_EQ(temp_fp16[0], dim_data->output_npbst_.getBurst(0).fp16Data_[i]);
        reduced_result_[i / 16].fp16Data_[i % 16] = temp_fp16[0];
    }

    delete[] result_;
    delete[] reduced_result_;
    delete[] temp_fp16;
    delete dim_data;
}

TEST_F(PIMKernelFixture, conv)
{
#ifdef NO_STORAGE
    FAIL() << "Functional convolution requires a storage-enabled build (NO_STORAGE=0)";
    return;
#endif
    shared_ptr<PIMKernel> kernel = make_pim_kernel();
    auto dimension = [](const char* name, uint32_t fallback) -> uint32_t {
        const char* value = std::getenv(name);
        if (!value) return fallback;
        size_t consumed = 0;
        const auto parsed = std::stoul(value, &consumed);
        if (consumed != std::string(value).size() || !parsed || parsed > UINT32_MAX)
            throw std::invalid_argument(std::string("Invalid convolution dimension: ") + name);
        return static_cast<uint32_t>(parsed);
    };
    uint32_t input_height = dimension("PIM_CONV_H", 224);
    uint32_t input_width = dimension("PIM_CONV_W", 224);
    uint32_t input_depth = dimension("PIM_CONV_D", 64);
    uint32_t kernel_size = dimension("PIM_CONV_K", 3);
    uint32_t kernel_count = dimension("PIM_CONV_COUT", input_depth);
    // Check mapping before loading potentially large reference arrays.
    kernel->describeConvTensor(input_depth, input_height, input_width);
    kernel->describeConvTensor(kernel_count, input_height, input_width);
    if (kernel_size != 3)
        throw std::invalid_argument("Functional convolution supports only 3x3 kernels");

    DataDim *dim_data = new DataDim(KernelType::CONV, input_height, input_width, input_depth, 
                                        kernel_size, kernel_count, true);
    dim_data->printDim(KernelType::CONV);

    uint32_t output_dim = input_height * input_width * kernel_count / dim_data->getNumElementsPerBlocks();

    result_ = getResultPIM(KernelType::CONV, dim_data, kernel, result_);

    if (std::getenv("DUMP_CONV_RESULT"))
    {
        std::ofstream out("/tmp/conv_result_u16.bin", std::ios::binary);
        out.write(reinterpret_cast<const char*>(result_),
                  output_dim * sizeof(BurstType));
    }

    if (output_dim != dim_data->output_npbst_.bData.size())
    {
        std::cerr << "Dimension mismatch; "
                    << "output_dim=" << output_dim
                    << " dim_data->output_npbst_.bData.size()=" << dim_data->output_npbst_.bData.size()
                    << std::endl;
            exit(-1);
    }

    testStatsClear();
    expectAccuracy(KernelType::CONV, output_dim, dim_data->output_npbst_);

    delete[] result_;
    delete dim_data;
}

TEST_F(PIMKernelFixture, gemv)
{
    shared_ptr<PIMKernel> kernel = make_pim_kernel();

    uint32_t batch_size = 1;
    uint32_t output_dim = 4096;
    uint32_t input_dim = 1024;

    DataDim *dim_data = new DataDim(KernelType::GEMV, batch_size, output_dim, input_dim, true);
    dim_data->printDim(KernelType::GEMV);

    reduced_result_ = new BurstType[dim_data->dimTobShape(output_dim)];
    result_ = getResultPIM(KernelType::GEMV, dim_data, kernel, result_);

    testStatsClear();
    expectAccuracy(KernelType::GEMV, output_dim, dim_data->output_npbst_,
                   dim_data->getNumElementsPerBlocks());

    delete[] result_;
    delete[] reduced_result_;
    delete dim_data;
}

TEST_F(PIMKernelFixture, mul)
{
    shared_ptr<PIMKernel> kernel = make_pim_kernel();

    uint32_t batch_size = 1;
    uint32_t output_dim = 1024 * 1024;
    uint32_t input_dim = output_dim;

    DataDim *dim_data = new DataDim(KernelType::MUL, batch_size, output_dim, input_dim, true);
    dim_data->printDim(KernelType::MUL);

    result_ = getResultPIM(KernelType::MUL, dim_data, kernel, result_);
    kernel->runPIM();

    testStatsClear();
    expectAccuracy(KernelType::MUL, dim_data->dimTobShape(output_dim), dim_data->output_npbst_);

    delete[] result_;
    delete dim_data;
}

TEST_F(PIMKernelFixture, add)
{
    shared_ptr<PIMKernel> kernel = make_pim_kernel();

    uint32_t batch_size = 1;
    uint32_t output_dim = 1024 * 1024;
    uint32_t input_dim = output_dim;

    DataDim *dim_data = new DataDim(KernelType::ADD, batch_size, output_dim, input_dim, true);
    dim_data->printDim(KernelType::ADD);

    result_ = getResultPIM(KernelType::ADD, dim_data, kernel, result_);
    kernel->runPIM();

    testStatsClear();
    expectAccuracy(KernelType::ADD, dim_data->dimTobShape(output_dim), dim_data->output_npbst_);

    delete[] result_;
    delete dim_data;
}

TEST_F(PIMKernelFixture, relu)
{
    shared_ptr<PIMKernel> kernel = make_pim_kernel();
    uint32_t output_dim = 1024 * 1024;
    uint32_t input_dim = output_dim;

    DataDim *dim_data = new DataDim(KernelType::RELU, 1, output_dim, input_dim, true);
    dim_data->printDim(KernelType::RELU);

    result_ = getResultPIM(KernelType::RELU, dim_data, kernel, result_);
    kernel->runPIM();

    testStatsClear();
    expectAccuracy(KernelType::RELU, dim_data->dimTobShape(output_dim), dim_data->output_npbst_);

    delete[] result_;
    delete dim_data;
}
#ifndef NO_STORAGE
namespace
{
NumpyBurstType makeBlockTestActivation(unsigned depth, unsigned height, unsigned width)
{
    NumpyBurstType data;
    data.shape = {depth, height, width};
    data.bShape = {depth / 16, height, width};
    data.bData.resize(size_t(depth / 16) * height * width);
    for (unsigned c = 0; c < depth; ++c)
        for (unsigned y = 0; y < height; ++y)
            for (unsigned x = 0; x < width; ++x)
                data.getBurst(c / 16, y, x).fp16Data_[c % 16] =
                    fp16((int((c + 3 * y + x) % 9) - 4) * 0.125f);
    return data;
}

NumpyBurstType makeBlockTestWeights(unsigned input_depth, unsigned output_depth, bool center_only = false)
{
    NumpyBurstType weights;
    weights.shape = {output_depth, input_depth, 3, 3};
    weights.bShape = {output_depth, input_depth / 16, 3, 3};
    weights.bData.resize(size_t(output_depth) * (input_depth / 16) * 9);
    // Sparse channel permutation plus a spatial stencil exercises halos,
    // alignment, and output-channel groups while keeping sums exactly FP16.
    for (unsigned c = 0; c < output_depth; ++c)
        for (unsigned ky = 0; ky < 3; ++ky)
            for (unsigned kx = 0; kx < 3; ++kx)
            {
                if (center_only && (ky != 1 || kx != 1)) continue;
                unsigned ic = (c + 17) % input_depth;
                weights.getBurst(c, ic / 16, ky, kx).fp16Data_[ic % 16] = fp16(1);
            }
    return weights;
}

NumpyBurstType referenceBlockTestLayer(NumpyBurstType& input, unsigned output_depth, bool center_only = false)
{
    const unsigned height = input.bShape[1], width = input.bShape[2];
    const unsigned input_depth = input.bShape[0] * 16;
    auto output = makeBlockTestActivation(output_depth, height, width);
    for (unsigned c = 0; c < output_depth; ++c)
        for (unsigned y = 0; y < height; ++y)
            for (unsigned x = 0; x < width; ++x)
            {
                float sum = 0;
                unsigned ic = (c + 17) % input_depth;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx)
                    {
                        if (center_only && (dy || dx)) continue;
                        int yy = int(y) + dy, xx = int(x) + dx;
                        if (yy >= 0 && yy < int(height) && xx >= 0 && xx < int(width))
                            sum += float(input.getBurst(ic / 16, yy, xx).fp16Data_[ic % 16]);
                    }
                output.getBurst(c / 16, y, x).fp16Data_[c % 16] = fp16(std::max(0.0f, sum));
            }
    return output;
}
}

TEST(PIMConvComposition, ResidentLayersAndNonzeroBase)
{
    auto kernel = makeTestKernel(makeTestMemory());
    auto input_data = makeBlockTestActivation(64, 8, 56);
    auto weights1 = makeBlockTestWeights(64, 128);
    auto weights2 = makeBlockTestWeights(128, 64);
    auto reference1 = referenceBlockTestLayer(input_data, 128);
    auto reference2 = referenceBlockTestLayer(reference1, 64);

    const auto input = kernel->loadConvTensor(input_data, 11);
    const auto first = kernel->executeConvLayer(weights1, input, false);
    vector<BurstType> actual1(first.output.burstCount());
    // No intermediate read/reload: the next layer consumes the resident descriptor.
    const auto second = kernel->executeConvLayer(weights2, first.output, false);
    vector<BurstType> actual2(second.output.burstCount());
    kernel->readConvTensor(first.output, actual1.data());
    kernel->readConvTensor(second.output, actual2.data());
    kernel->runPIM();

    EXPECT_EQ(first.output.begin_row, input.end_row);
    EXPECT_EQ(second.output.begin_row, first.output.end_row);
    for (size_t i = 0; i < actual1.size(); ++i)
        for (unsigned lane = 0; lane < 16; ++lane)
            ASSERT_EQ(actual1[i].u16Data_[lane], reference1.bData[i].u16Data_[lane])
                << "first layer burst=" << i << " lane=" << lane;
    for (size_t i = 0; i < actual2.size(); ++i)
        for (unsigned lane = 0; lane < 16; ++lane)
            ASSERT_EQ(actual2[i].u16Data_[lane], reference2.bData[i].u16Data_[lane])
                << "second layer burst=" << i << " lane=" << lane;

    auto invalid = first.output;
    ++invalid.end_row;
    EXPECT_THROW(kernel->executeConvLayer(weights2, invalid), std::invalid_argument);
}
#endif

#ifndef NO_STORAGE
namespace
{
NumpyBurstType makePoolTestActivation(unsigned depth, unsigned height, unsigned width)
{
    auto input = makeBlockTestActivation(depth, height, width);
    for (unsigned c = 0; c < depth; ++c)
        for (unsigned y = 0; y < height; ++y)
            for (unsigned x = 0; x < width; ++x)
            {
                const unsigned winner = (c + y / 2 + 3 * (x / 2)) % 5;
                const unsigned corner = 2 * (y % 2) + x % 2;
                const float base = (int((c * 17 + (y / 2) * 13 + (x / 2) * 7) % 97) - 64) * 0.25f;
                const float value = winner == 4 ? base :
                                    (corner == winner ? base + 4 : base - (corner + 1) * 0.25f);
                input.getBurst(c / 16, y, x).fp16Data_[c % 16] = fp16(value);
            }
    return input;
}

vector<BurstType> referencePool(NumpyBurstType& input)
{
    const unsigned height = input.bShape[1], width = input.bShape[2];
    vector<BurstType> result(input.bData.size() / 4);
    for (unsigned chunk = 0; chunk < input.bShape[0]; ++chunk)
        for (unsigned y = 0; y < height; y += 2)
            for (unsigned x = 0; x < width; x += 2)
                for (unsigned lane = 0; lane < 16; ++lane)
                {
                    fp16 maximum = input.getBurst(chunk, y, x).fp16Data_[lane];
                    for (unsigned dy = 0; dy < 2; ++dy)
                        for (unsigned dx = 0; dx < 2; ++dx)
                            maximum = std::max(maximum, input.getBurst(chunk, y + dy, x + dx).fp16Data_[lane]);
                    result[size_t(chunk) * (height / 2) * (width / 2) +
                           (y / 2) * (width / 2) + x / 2].fp16Data_[lane] = maximum;
                }
    return result;
}

void checkPoolData(NumpyBurstType& data, const vector<BurstType>& reference,
                   unsigned base, unsigned destination_row = UINT32_MAX)
{
    ASSERT_EQ(data.shape.size(), 3u);
    const unsigned depth = data.shape[0], height = data.shape[1], width = data.shape[2];
    auto kernel = makeTestKernel(makeTestMemory());
    // Validate the actual channel count, rather than a padded burst count.
    kernel->describeConvTensor(depth, height, width, base);
    ASSERT_EQ(reference.size(), data.bData.size() / 4);
    const auto input = kernel->loadConvTensor(data, base);
    BurstType poison;
    poison.set(fp16(1000));
    for (unsigned row = input.begin_row; row < input.end_row; ++row)
        for (int parity = 0; parity < 2; ++parity)
            for (unsigned col : {0u, 15u, 16u, 31u})
                kernel->addTransactionAll(true, parity, 0, row, col, "TEST_POISON_HALOS",
                                           &poison, false, 1, input.active_channels);
    const auto output = kernel->executeMaxPool(input, destination_row);
    vector<BurstType> actual(output.burstCount());
    vector<BurstType> unchanged(data.bData.size());
    kernel->readMaxPool(output, actual.data());
    kernel->readConvTensor(input, unchanged.data());
    kernel->runPIM();
    ASSERT_EQ(output.height(), height / 2);
    ASSERT_EQ(output.width(), width / 2);
    ASSERT_EQ(output.end_row - output.begin_row, (input.end_row - input.begin_row) / 2);
    for (size_t i = 0; i < actual.size(); ++i)
        for (unsigned lane = 0; lane < 16; ++lane)
            ASSERT_EQ(actual[i].u16Data_[lane], reference[i].u16Data_[lane])
                << "pool burst=" << i << " lane=" << lane;
    for (size_t i = 0; i < unchanged.size(); ++i)
        for (unsigned lane = 0; lane < 16; ++lane)
            ASSERT_EQ(unchanged[i].u16Data_[lane], data.bData[i].u16Data_[lane])
                << "pool overwrote input burst=" << i << " lane=" << lane;
    testStats.IncNumPassed(actual.size() * 16);
    EXPECT_THROW(kernel->describeMaxPool(input, input.begin_row), std::invalid_argument);
    EXPECT_THROW(kernel->describeMaxPool(input, UINT32_MAX - 1), std::invalid_argument);
    EXPECT_THROW(kernel->describeMaxPool(input, 1u << 13), std::invalid_argument);
}

void checkStandalonePool(unsigned depth, unsigned height, unsigned width, unsigned base,
                         unsigned destination_row = UINT32_MAX)
{
    auto data = makePoolTestActivation(depth, height, width);
    auto reference = referencePool(data);
    checkPoolData(data, reference, base, destination_row);
}
}
#endif

TEST_F(PIMKernelFixture, maxpool)
{
    testStatsClear();
#ifdef NO_STORAGE
    FAIL() << "Functional max pooling requires NO_STORAGE=0";
#else
    const char* override_dir = std::getenv("PIM_POOL_DATA_DIR");
    const string directory = override_dir ? override_dir : "data/maxpool";
    NumpyBurstType input, expected;
    for (const auto& name : {"input.npy", "output.npy"})
    {
        std::ifstream file(directory + "/" + name, std::ios::binary);
        ASSERT_TRUE(file.good()) << "Missing " << directory << "/" << name
            << "; generate data with: python3 data/maxpool/gen_maxpool.py";
    }
    input.loadFp16Act(directory + "/input.npy");
    expected.loadFp16Act(directory + "/output.npy");
    ASSERT_EQ(expected.shape, (vector<unsigned long>{input.shape[0], input.shape[1] / 2, input.shape[2] / 2}))
        << "Pooling reference must have shape C x H/2 x W/2";
    std::cout << "MaxPool input: " << input.shape[0] << "x" << input.shape[1] << "x" << input.shape[2]
              << "; reference directory: " << directory << std::endl;
    checkPoolData(input, expected.bData, 7);
#endif
}

#ifndef NO_STORAGE
TEST(PIMMaxPool, ChannelGroupsAndBoundaries)
{
    for (unsigned depth : {64u, 128u, 256u, 512u})
    {
        SCOPED_TRACE(depth);
        checkStandalonePool(depth, 8, 56, 11);
    }
    checkStandalonePool(128, 8, 28, 19, 3); // Explicit disjoint destination before input.
}

TEST(PIMMaxPool, ConsumesResidentConvolutionOutput)
{
    auto kernel = makeTestKernel(makeTestMemory());
    auto input_data = makeBlockTestActivation(64, 8, 56);
    auto weights = makeBlockTestWeights(64, 128);
    auto conv_reference = referenceBlockTestLayer(input_data, 128);
    auto reference = referencePool(conv_reference);
    const auto input = kernel->loadConvTensor(input_data, 13);
    const auto conv = kernel->executeConvLayer(weights, input, false);
    const auto output = kernel->executeMaxPool(conv.output);
    vector<BurstType> actual(output.burstCount());
    kernel->readMaxPool(output, actual.data());
    kernel->runPIM();
    for (size_t i = 0; i < actual.size(); ++i)
        for (unsigned lane = 0; lane < 16; ++lane)
            ASSERT_EQ(actual[i].u16Data_[lane], reference[i].u16Data_[lane])
                << "conv->pool burst=" << i << " lane=" << lane;
}
#endif

TEST(MaxPoolInstructionTest, EncodingAndColumnModes)
{
    EXPECT_EQ(static_cast<unsigned>(PIMCmdType::MAX), 7u);
    EXPECT_EQ(static_cast<unsigned>(PIMCmdType::MOV), 8u);
    EXPECT_EQ(static_cast<unsigned>(PIMCmdType::JUMP), 14u);
    auto program = getMaxPoolCmds(8);
    ASSERT_EQ(program.size(), 18u);
    for (const auto& command : program)
    {
        PIMCmd decoded;
        decoded.fromInt(command.toInt());
        EXPECT_EQ(decoded.toInt(), command.toInt());
        EXPECT_EQ(decoded.indexMode_, command.indexMode_);
    }
    for (unsigned segment = 0; segment < 2; ++segment)
    {
        for (unsigned pair = 0; pair < 8; ++pair)
            for (unsigned dx = 0; dx < 2; ++dx)
                EXPECT_EQ(PIMCmd::columnGrfIndex(16 * segment + 2 * pair + dx,
                                                  PIMIndexMode::PAIR_EVEN), 8 * segment + pair);
        for (unsigned pair = 0; pair < 7; ++pair)
            for (unsigned dx = 0; dx < 2; ++dx)
                EXPECT_EQ(PIMCmd::columnGrfIndex(1 + 16 * segment + 2 * pair + dx,
                                                  PIMIndexMode::PAIR_ODD), 8 * segment + pair + 1);
        for (unsigned slot = 0; slot < 8; ++slot)
            EXPECT_EQ(PIMCmd::columnGrfIndex(16 * segment + slot, PIMIndexMode::SEGMENTED),
                      8 * segment + slot);
    }
    for (unsigned boundary : {0u, 15u, 16u, 31u, 32u})
        EXPECT_THROW(PIMCmd::columnGrfIndex(boundary, PIMIndexMode::PAIR_ODD), std::invalid_argument);
    for (unsigned column : {8u, 15u, 24u, 31u, 32u})
        EXPECT_THROW(PIMCmd::columnGrfIndex(column, PIMIndexMode::SEGMENTED), std::invalid_argument);
    EXPECT_THROW(PIMCmd::columnGrfIndex(32, PIMIndexMode::PAIR_EVEN), std::invalid_argument);
    PIMCmd reused;
    reused.fromInt(program[0].toInt());
    reused.fromInt(PIMCmd(PIMCmdType::NOP, 0).toInt());
    EXPECT_EQ(reused.indexMode_, PIMIndexMode::LEGACY);
    for (auto mode : {PIMIndexMode::PAIR_EVEN, PIMIndexMode::PAIR_ODD, PIMIndexMode::SEGMENTED})
    {
        vector<PIMCmd> commands{
            PIMCmd(PIMCmdType::MOV, PIMOpdType::GRF_B, PIMOpdType::GRF_A, 0, 0),
            PIMCmd(PIMCmdType::FILL, PIMOpdType::GRF_A, PIMOpdType::EVEN_BANK, 13, 1),
            PIMCmd(PIMCmdType::ADD, PIMOpdType::GRF_A, PIMOpdType::GRF_A, PIMOpdType::EVEN_BANK),
            PIMCmd(PIMCmdType::MUL, PIMOpdType::GRF_A, PIMOpdType::GRF_A, PIMOpdType::EVEN_BANK),
            PIMCmd(PIMCmdType::MAX, PIMOpdType::GRF_A, PIMOpdType::GRF_A, PIMOpdType::EVEN_BANK),
            PIMCmd(PIMCmdType::FILL, PIMOpdType::EVEN_BANK, PIMOpdType::GRF_A, 13, 1)};
        for (auto& command : commands)
        {
            command.indexMode_ = mode;
            PIMCmd decoded;
            decoded.fromInt(command.toInt());
            EXPECT_EQ(decoded.indexMode_, mode);
            EXPECT_EQ((command.toInt() >> 17) & 3u, static_cast<unsigned>(mode));
            EXPECT_EQ(decoded.toInt(), command.toInt());
            if (command.type_ == PIMCmdType::MOV || command.type_ == PIMCmdType::FILL)
            {
                command.isRelu_ = 1;
                decoded.fromInt(command.toInt());
                EXPECT_EQ((command.toInt() >> 20) & 1u, 1u);
                EXPECT_EQ(decoded.isRelu_, 1);
                EXPECT_EQ(decoded.indexMode_, mode);
                EXPECT_EQ(decoded.loopCount_, command.loopCount_);
            }
        }
    }
    PIMCmd nop(PIMCmdType::NOP, 32767, 1);
    PIMCmd decoded_nop;
    decoded_nop.fromInt(nop.toInt());
    EXPECT_EQ(nop.toInt(), (32767u << 13) | (1u << 12));
    EXPECT_EQ(decoded_nop.loopCount_, 32767);
    EXPECT_EQ(decoded_nop.indexMode_, PIMIndexMode::LEGACY);
    nop.indexMode_ = PIMIndexMode::SEGMENTED;
    EXPECT_THROW(nop.toInt(), std::invalid_argument);
    PIMCmd mad(PIMCmdType::MAD, PIMOpdType::GRF_A, PIMOpdType::GRF_B,
               PIMOpdType::EVEN_BANK, PIMOpdType::GRF_C);
    PIMCmd decoded_mad;
    decoded_mad.fromInt(mad.toInt());
    EXPECT_EQ(decoded_mad.src2_, PIMOpdType::GRF_C);
    EXPECT_EQ(decoded_mad.indexMode_, PIMIndexMode::LEGACY);
    EXPECT_THROW(getMaxPoolCmds(0), std::invalid_argument);
    PIMCmd invalid(PIMCmdType::MAX, PIMOpdType::GRF_A, PIMOpdType::EVEN_BANK, PIMOpdType::ODD_BANK);
    EXPECT_THROW(invalid.toInt(), std::invalid_argument);
}

#ifndef NO_STORAGE
TEST(MaxPoolInstructionTest, ExecutionUsesSegmentedRegisterRanges)
{
    auto memory = makeTestMemory();
    auto& rank = *memory->channels[0]->ranks->at(0);
    auto& pim = *rank.pimRank;
    BurstType data;
    BusPacket packet(READ, 0, 0, 9, 0, 0, &data, std::cout);
    for (unsigned i = 0; i < 16; ++i)
        for (unsigned lane = 0; lane < 16; ++lane)
            pim.pimBlocks[0].grfA[i].fp16Data_[lane] = fp16(16 * i + lane);
    for (auto mode : {PIMIndexMode::PAIR_EVEN, PIMIndexMode::PAIR_ODD, PIMIndexMode::SEGMENTED})
        for (unsigned column = 0; column < 32; ++column)
        {
            unsigned local = column % 16;
            if (mode == PIMIndexMode::PAIR_ODD && (local == 0 || local == 15)) continue;
            if (mode == PIMIndexMode::SEGMENTED && local >= 8) continue;
            const unsigned expected = 8 * (column / 16) +
                (mode == PIMIndexMode::PAIR_EVEN ? local / 2 :
                 mode == PIMIndexMode::PAIR_ODD ? (local + 1) / 2 : local);
            for (auto& reg : pim.pimBlocks[0].grfB) reg.set(fp16(-128));
            PIMCmd move(PIMCmdType::MOV, PIMOpdType::GRF_B, PIMOpdType::GRF_A, 0, 0);
            move.indexMode_ = mode;
            PIMCmd decoded;
            decoded.fromInt(move.toInt());
            packet.column = column;
            pim.doPIMBlock(&packet, decoded, 0);
            for (unsigned reg = 0; reg < 16; ++reg)
                for (unsigned lane = 0; lane < 16; ++lane)
                    ASSERT_EQ(float(pim.pimBlocks[0].grfB[reg].fp16Data_[lane]),
                              reg == expected ? float(16 * reg + lane) : -128.0f)
                        << "mode=" << int(mode) << " column=" << column;
        }
    PIMCmd store(PIMCmdType::FILL, PIMOpdType::EVEN_BANK, PIMOpdType::GRF_A,
                 0, 1, 0, 0, 0, 0, 1);
    store.indexMode_ = PIMIndexMode::SEGMENTED;
    PIMCmd decoded;
    decoded.fromInt(store.toInt());
    for (unsigned segment = 0; segment < 2; ++segment)
        for (unsigned slot = 1; slot <= 7; ++slot)
        {
            packet.column = 16 * segment + slot;
            packet.busPacketType = WRITE;
            pim.doPIMBlock(&packet, decoded, 0);
            packet.busPacketType = READ;
            rank.banks[0].read(&packet);
            for (unsigned lane = 0; lane < 16; ++lane)
                ASSERT_EQ(data.u16Data_[lane], pim.pimBlocks[0].grfA[8 * segment + slot].u16Data_[lane]);
        }
}
TEST(MaxPoolInstructionTest, FillStoresRequireWriteAndRespectRelu)
{
    auto memory = makeTestMemory();
    auto& rank = *memory->channels[0]->ranks->at(0);
    auto& pim = *rank.pimRank;
    pim.pimBlocks[0].grfA[9].set(fp16(-3));
    BurstType data;
    BusPacket packet(READ, 0, 17, 11, 0, 0, &data, std::cout);
    PIMCmd store(PIMCmdType::FILL, PIMOpdType::EVEN_BANK, PIMOpdType::GRF_A,
                 0, 1, 0, 0, 0, 1, 1);
    store.indexMode_ = PIMIndexMode::SEGMENTED;
    PIMCmd decoded;
    decoded.fromInt(store.toInt());
    EXPECT_THROW(pim.doPIMBlock(&packet, decoded, 0), std::invalid_argument);
    packet.busPacketType = WRITE;
    pim.doPIMBlock(&packet, decoded, 0);
    packet.busPacketType = READ;
    rank.banks[0].read(&packet);
    for (unsigned lane = 0; lane < 16; ++lane)
    {
        EXPECT_EQ(data.u16Data_[lane], 0);
        EXPECT_EQ(float(pim.pimBlocks[0].grfA[9].fp16Data_[lane]), -3);
    }
    data.set(fp16(-4));
    rank.banks[0].write(&packet);
    PIMCmd load(PIMCmdType::FILL, PIMOpdType::GRF_B, PIMOpdType::EVEN_BANK,
                0, 1, 0, 0, 0, 1, 1);
    load.indexMode_ = PIMIndexMode::SEGMENTED;
    decoded.fromInt(load.toInt());
    pim.doPIMBlock(&packet, decoded, 0);
    for (unsigned lane = 0; lane < 16; ++lane)
        EXPECT_EQ(pim.pimBlocks[0].grfB[9].u16Data_[lane], 0);
    PIMCmd invalid(PIMCmdType::FILL, PIMOpdType::EVEN_BANK, PIMOpdType::ODD_BANK, 0, 1);
    EXPECT_THROW(invalid.toInt(), std::invalid_argument);
}

#endif

TEST(MaxPoolInstructionTest, LaneWiseMaximumNumberSemantics)
{
    PIMBlock block(FP16);
    BurstType a, b, result;
    for (unsigned i = 0; i < 16; ++i)
    {
        a.fp16Data_[i] = fp16(int(i) - 12);
        b.fp16Data_[i] = fp16(5 - int(i));
    }
    block.maximum(result, a, b);
    for (unsigned i = 0; i < 16; ++i)
        EXPECT_EQ(float(result.fp16Data_[i]), std::max(float(a.fp16Data_[i]), float(b.fp16Data_[i])));
    a.u16Data_[0] = 0x8000; b.u16Data_[0] = 0x0000;
    a.u16Data_[1] = 0x0000; b.u16Data_[1] = 0x8000;
    a.u16Data_[2] = 0x8000; b.u16Data_[2] = 0x8000;
    a.u16Data_[3] = 0x7e01; b.fp16Data_[3] = fp16(-3);
    a.fp16Data_[4] = fp16(4); b.u16Data_[4] = 0xfe01;
    a.u16Data_[5] = 0x7e01; b.u16Data_[5] = 0xfe02;
    a.u16Data_[6] = 0xfc00; b.u16Data_[6] = 0x7c00;
    block.maximum(a, a, b); // In-place accumulation must preserve operand bits.
    EXPECT_EQ(a.u16Data_[0], 0x0000);
    EXPECT_EQ(a.u16Data_[1], 0x0000);
    EXPECT_EQ(a.u16Data_[2], 0x8000);
    EXPECT_EQ(float(a.fp16Data_[3]), -3);
    EXPECT_EQ(float(a.fp16Data_[4]), 4);
    EXPECT_EQ(a.u16Data_[5], 0x7e00);
    EXPECT_EQ(a.u16Data_[6], 0x7c00);
}

TEST_F(PIMKernelFixture, vgg_block)
{
    testStatsClear();
#ifdef NO_STORAGE
    FAIL() << "Functional VGG blocks require NO_STORAGE=0";
#else
    const char* override_dir = std::getenv("PIM_VGG_DATA_DIR");
    const string directory = override_dir ? override_dir : "data/vgg";
    const auto config = readVggBlockConfig(directory);
    auto weights = vggWeightMetadata(config);
    vector<NumpyBurstType> references(weights.size());
    NumpyBurstType data, expected;
    data.loadFp16Act(directory + "/input.npy");
    ASSERT_EQ(data.shape, (vector<unsigned long>{config.channels.front(), config.height, config.width}));
    for (size_t i = 0; i < weights.size(); ++i)
    {
        const auto expected_shape = weights[i].shape;
        weights[i] = NumpyBurstType();
        weights[i].loadFp16Ker(directory + "/weight_" + std::to_string(i) + ".npy");
        ASSERT_EQ(weights[i].shape, expected_shape);
        references[i].loadFp16Act(directory + "/conv_" + std::to_string(i) + "_output.npy");
        ASSERT_EQ(references[i].shape, (vector<unsigned long>{config.channels[i+1], config.height, config.width}));
    }
    expected.loadFp16Act(directory + "/output.npy");
    ASSERT_EQ(expected.shape, (vector<unsigned long>{config.channels.back(), config.height / 2, config.width / 2}));
    auto kernel = make_pim_kernel();
    const auto input = kernel->loadConvTensor(data);
    const auto block = kernel->executeVggBlock(weights, input);
    vector<BurstType> actual(block.output.burstCount());
    kernel->readMaxPool(block.output, actual.data());
    // Checkpoints are read only after the entire block has been scheduled.
    // No intermediate readback/reload participates in block execution.
    vector<vector<BurstType>> checkpoints(weights.size());
    for (size_t i = 0; i < checkpoints.size(); ++i)
    {
        checkpoints[i].resize(block.conv_outputs[i].burstCount());
        kernel->readConvTensor(block.conv_outputs[i], checkpoints[i].data());
    }
    kernel->runPIM();
    auto compare = [&](const vector<BurstType>& values, const NumpyBurstType& reference, const string& stage) {
        SCOPED_TRACE(stage);
        expectBurstAccuracy(values.data(), values.size(), reference);
        double squared_error = 0, max_error = 0;
        for (size_t i = 0; i < values.size(); ++i)
            for (unsigned lane = 0; lane < 16; ++lane)
            {
                double error = std::abs(double(float(values[i].fp16Data_[lane])) -
                                        double(float(reference.bData[i].fp16Data_[lane])));
                ASSERT_TRUE(std::isfinite(error));
                ASSERT_LE(error, 0.005 + 0.02 * std::abs(double(float(reference.bData[i].fp16Data_[lane]))))
                    << "burst=" << i << " lane=" << lane;
                squared_error += error * error;
                max_error = std::max(max_error, error);
            }
        std::cout << stage << ": max_abs_error=" << max_error
                  << " rmse=" << std::sqrt(squared_error / (values.size() * 16)) << std::endl;
    };
    for (size_t i = 0; i < checkpoints.size(); ++i)
        compare(checkpoints[i], references[i], "conv_relu_" + std::to_string(i));
    compare(actual, expected, "block_output");
    // Isolate exact pooling correctness from convolution's FP16 accumulation error.
    NumpyBurstType last_actual;
    last_actual.bShape = {config.channels.back() / 16, config.height, config.width};
    last_actual.bData = std::move(checkpoints.back());
    const auto exact_pool = referencePool(last_actual);
    for (size_t i = 0; i < actual.size(); ++i)
        for (unsigned lane = 0; lane < 16; ++lane)
            ASSERT_EQ(actual[i].u16Data_[lane], exact_pool[i].u16Data_[lane]) << "pool burst=" << i;
    std::cout << "VGG_BLOCK_CONVOLUTIONS=" << weights.size()
              << " OUTPUT=" << block.output.depth() << "x" << block.output.height() << "x" << block.output.width()
              << " WORKSPACE_END_ROW=" << block.workspace_end_row << std::endl;
#endif
}

#ifndef NO_STORAGE
TEST(PIMVggBlock, PreflightRejectsInvalidStagesBeforeExecution)
{
    PIMTestConfig memory_config;
    memory_config.system_file = "system_hbm_1ch.ini";
    memory_config.memory_mb = 512;
    auto memory = makeTestMemory(memory_config);
    auto kernel = makeTestKernel(memory);
    const auto input = kernel->describeConvTensor(64, 8, 28, 11);
    vector<NumpyBurstType> empty;
    EXPECT_THROW(kernel->executeVggBlock(empty, input), std::invalid_argument);
    VGGBlockConfig shape;
    shape.height = 8; shape.width = 28; shape.channels = {64, 128, 64};
    auto weights = vggWeightMetadata(shape);
    weights[1].bShape[1] = 4; // Second layer incorrectly expects 64 rather than 128 channels.
    EXPECT_THROW(kernel->executeVggBlock(weights, input), std::invalid_argument);
    weights = vggWeightMetadata(shape);
    const auto near_reserved = kernel->describeConvTensor(64, 8, 28, 8180);
    EXPECT_THROW(kernel->executeVggBlock(weights, near_reserved), std::invalid_argument);
    EXPECT_EQ(kernel->getCycle(), 0u);
    EXPECT_FALSE(memory->hasPendingTransactions());
}
#endif

#ifndef NO_STORAGE
TEST(PIMVggBlock, ThreeAndFourConvolutionsWithChannelChanges)
{
    for (const auto& channels : {vector<unsigned>{64, 128, 64, 128}, vector<unsigned>{64, 128, 64, 128, 64}})
    {
        SCOPED_TRACE(channels.size() - 1);
        PIMTestConfig config;
        config.system_file = "system_hbm_1ch.ini";
        config.memory_mb = 512;
        auto kernel = makeTestKernel(makeTestMemory(config));
        auto data = makeBlockTestActivation(channels.front(), 8, 28);
        vector<NumpyBurstType> weights, references;
        auto current_reference = data;
        for (size_t i = 1; i < channels.size(); ++i)
        {
            weights.push_back(makeBlockTestWeights(channels[i-1], channels[i], true));
            current_reference = referenceBlockTestLayer(current_reference, channels[i], true);
            references.push_back(current_reference);
        }
        const auto expected = referencePool(current_reference);
        const auto input = kernel->loadConvTensor(data, 11);
        const auto block = kernel->executeVggBlock(weights, input);
        ASSERT_EQ(block.conv_outputs.size(), weights.size());
        vector<BurstType> actual(block.output.burstCount());
        kernel->readMaxPool(block.output, actual.data());
        vector<vector<BurstType>> checkpoints(weights.size());
        for (size_t i = 0; i < checkpoints.size(); ++i)
        {
            checkpoints[i].resize(block.conv_outputs[i].burstCount());
            kernel->readConvTensor(block.conv_outputs[i], checkpoints[i].data());
            EXPECT_EQ(block.conv_outputs[i].begin_row, i ? block.conv_outputs[i-1].end_row : input.end_row);
        }
        kernel->runPIM();
        for (size_t stage = 0; stage < checkpoints.size(); ++stage)
            for (size_t i = 0; i < checkpoints[stage].size(); ++i)
                for (unsigned lane = 0; lane < 16; ++lane)
                    ASSERT_EQ(checkpoints[stage][i].u16Data_[lane], references[stage].bData[i].u16Data_[lane])
                        << "stage=" << stage << " burst=" << i;
        for (size_t i = 0; i < actual.size(); ++i)
            for (unsigned lane = 0; lane < 16; ++lane)
                ASSERT_EQ(actual[i].u16Data_[lane], expected[i].u16Data_[lane]);
    }
}
#endif

#ifndef NO_STORAGE
TEST(PIMVggBlock, Padded28BoundaryIsolationAcrossDepths)
{
    for (unsigned layers : {2u, 3u, 4u})
    {
        PIMTestConfig config;
        config.system_file = "system_hbm_1ch.ini";
        config.memory_mb = 512;
        auto memory = makeTestMemory(config);
        memory->enableRequestCounting();
        auto kernel = makeTestKernel(memory);
        auto data = makeBlockTestActivation(64, 28, 28);
        auto poison = makeBlockTestActivation(64, 32, 28);
        for (auto& burst : poison.bData) burst.set(fp16(31));
        kernel->loadConvTensor(poison, 11);
        kernel->runPIM();
        const auto input = kernel->loadConvTensor(data, 11);
        EXPECT_EQ(input.height, 28u);
        EXPECT_EQ(input.storage_height, 32u);
        EXPECT_EQ(input.end_row - input.begin_row, 8u);
        vector<NumpyBurstType> weights, references;
        auto reference = data;
        uint64_t zero_writes = 0;
        unsigned depth = 64;
        for (unsigned stage = 0; stage < layers; ++stage)
        {
            const unsigned outputs = stage % 2 ? 64 : 128;
            auto weight = makeBlockTestWeights(depth, outputs, true);
            for (auto& burst : weight.bData) burst.set(fp16(0));
            auto next = makeBlockTestActivation(outputs, 28, 28);
            const int offset = stage % 2 ? 1 : -1;
            for (unsigned c = 0; c < outputs; ++c)
            {
                const unsigned ic = (c + 17) % depth;
                weight.getBurst(c, ic / 16, offset + 1, offset + 1).fp16Data_[ic % 16] = fp16(1);
                for (unsigned y = 0; y < 28; ++y)
                    for (unsigned x = 0; x < 28; ++x)
                    {
                        const int yy = int(y) + offset, xx = int(x) + offset;
                        const float value = yy >= 0 && yy < 28 && xx >= 0 && xx < 28 ?
                            float(reference.getBurst(ic / 16, yy, xx).fp16Data_[ic % 16]) : 0;
                        next.getBurst(c / 16, y, x).fp16Data_[c % 16] = fp16(std::max(0.0f, value));
                    }
            }
            zero_writes += size_t(depth / 16) * 4 * 28;
            depth = outputs;
            weights.push_back(std::move(weight));
            references.push_back(next);
            reference = std::move(next);
        }
        const auto pooled = referencePool(reference);
        const auto block = kernel->executeVggBlock(weights, input);
        vector<BurstType> actual(block.output.burstCount());
        kernel->readMaxPool(block.output, actual.data());
        vector<vector<BurstType>> checkpoints(layers);
        for (unsigned stage = 0; stage < layers; ++stage)
        {
            checkpoints[stage].resize(block.conv_outputs[stage].burstCount());
            kernel->readConvTensor(block.conv_outputs[stage], checkpoints[stage].data());
        }
        kernel->runPIM();
        EXPECT_EQ(block.output.height(), 14u);
        EXPECT_EQ(block.output.width(), 14u);
        EXPECT_EQ(memory->getRequestCounts().at("CONV_PADDING_ZERO").writes, zero_writes);
        for (unsigned stage = 0; stage < layers; ++stage)
            for (size_t i = 0; i < checkpoints[stage].size(); ++i)
                for (unsigned lane = 0; lane < 16; ++lane)
                    ASSERT_EQ(checkpoints[stage][i].u16Data_[lane], references[stage].bData[i].u16Data_[lane])
                        << "layers=" << layers << " stage=" << stage << " burst=" << i;
        for (size_t i = 0; i < actual.size(); ++i)
            for (unsigned lane = 0; lane < 16; ++lane)
                ASSERT_EQ(actual[i].u16Data_[lane], pooled[i].u16Data_[lane]);
    }
}
#endif

TEST(PIMVggBlock, CanonicalBlock4Plans)
{
    PIMTestConfig config;
    config.system_file = "system_hbm_1ch.ini";
    config.memory_mb = 512;
    auto memory = makeTestMemory(config);
    auto kernel = makeTestKernel(memory);
    for (unsigned layers : {2u, 3u, 4u})
    {
        VGGBlockConfig shape;
        shape.height = shape.width = 28;
        shape.channels = vector<unsigned>(layers + 1, 512);
        shape.channels[0] = 256;
        const auto weights = vggWeightMetadata(shape);
        const auto input = kernel->describeConvTensor(256, 28, 28);
        const auto block = kernel->describeVggBlock(weights, input);
        EXPECT_EQ(block.conv_outputs.size(), layers);
        EXPECT_EQ(input.storage_height, 32u);
        EXPECT_EQ(input.active_channels, 1u);
        EXPECT_EQ(block.output.depth(), 512u);
        EXPECT_EQ(block.output.height(), 14u);
        EXPECT_EQ(block.output.width(), 14u);
        EXPECT_EQ(block.workspace_end_row, 352u + 64u * (layers - 2));
    }
    EXPECT_EQ(kernel->getCycle(), 0u);
    EXPECT_EQ(memory->hasPendingTransactions(), 0);
}

TEST(PIMTraffic, CountsAcceptedRequestsAcrossAllOverloads)
{
    PIMTestConfig config;
    config.system_file = "system_hbm_1ch.ini";
    config.memory_mb = 512;
    auto memory = makeTestMemory(config);
    memory->enableRequestCounting();
    BurstType data;
    EXPECT_TRUE(memory->addTransaction(true, 0, &data));
    EXPECT_TRUE(memory->addTransaction(false, 32, "tagged", &data));
    auto* request = new Transaction(DATA_WRITE, 64, "pointer", &data);
    EXPECT_TRUE(memory->addTransaction(request));
    auto before = memory->getRequestCounts();
    EXPECT_EQ(before.at("").writes, 1u);
    EXPECT_EQ(before.at("tagged").reads, 1u);
    EXPECT_EQ(before.at("pointer").writes, 1u);
    auto kernel = makeTestKernel(memory);
    kernel->runPIM();
    const auto& after = memory->getRequestCounts();
    // Draining/retries inside MemorySystem must not count requests again.
    EXPECT_EQ(after.at("").writes, 1u);
    EXPECT_EQ(after.at("tagged").reads, 1u);
    EXPECT_EQ(after.at("pointer").writes, 1u);
}
