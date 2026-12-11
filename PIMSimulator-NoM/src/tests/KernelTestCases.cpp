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

NumpyBurstType makeBlockTestWeights(unsigned input_depth, unsigned output_depth)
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
                unsigned ic = (c + 17) % input_depth;
                weights.getBurst(c, ic / 16, ky, kx).fp16Data_[ic % 16] = fp16(1);
            }
    return weights;
}

NumpyBurstType referenceBlockTestLayer(NumpyBurstType& input, unsigned output_depth)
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
