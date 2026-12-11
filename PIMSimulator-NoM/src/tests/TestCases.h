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

#ifndef __TEST_CASES_H__
#define __TEST_CASES_H__

#include <stdio.h>
#include <cstdlib>
#include <stdexcept>

#include <iostream>
#include <fstream>
#include <sstream>
#include <memory>
#include <string>

#include "Burst.h"
#include "FP16.h"
#include "gtest/gtest.h"
#include "tests/PIMKernel.h"

using namespace DRAMSim;

// Shared simulator configuration for functional tests and performance fixtures.
struct PIMTestConfig
{
    string device_file = "ini/HBM2_samsung_2M_16B_x64.ini";
    string system_file = "system_hbm_64ch.ini";
    unsigned memory_mb = 256 * 64 * 2;
};

inline shared_ptr<MultiChannelMemorySystem> makeTestMemory(const PIMTestConfig& config = {})
{
    const char* system_override = std::getenv("PIM_SYSTEM_CONFIG");
    return make_shared<MultiChannelMemorySystem>(config.device_file,
                                                 system_override ? system_override : config.system_file,
                                                 ".", "example_app", config.memory_mb);
}

inline shared_ptr<PIMKernel> makeTestKernel(shared_ptr<MultiChannelMemorySystem> memory)
{
    return make_shared<PIMKernel>(memory, getConfigParam(UINT, "NUM_CHANS"), 1);
}

struct VGGBlockConfig
{
    unsigned height = 224, width = 224;
    vector<unsigned> channels{64, 64, 64}; // input, then each convolution output
};

inline VGGBlockConfig readVggBlockConfig(const string& directory)
{
    std::ifstream stream(directory + "/block.txt");
    VGGBlockConfig config;
    unsigned input, layers;
    if (!(stream >> input >> config.height >> config.width >> layers) ||
        !input || !config.height || !config.width || !layers || layers > 8192)
        throw std::invalid_argument("Invalid or missing VGG block.txt; run data/vgg/gen_vgg_block.py");
    config.channels = {input};
    for (unsigned i = 0; i < layers; ++i)
    {
        unsigned output;
        if (!(stream >> output) || !output) throw std::invalid_argument("Invalid VGG channel sequence");
        config.channels.push_back(output);
    }
    string extra;
    if (stream >> extra) throw std::invalid_argument("Unexpected fields in VGG block.txt");
    return config;
}

inline VGGBlockConfig vggBenchmarkConfig()
{
    if (const char* directory = std::getenv("PIM_VGG_DATA_DIR")) return readVggBlockConfig(directory);
    VGGBlockConfig config;
    auto positive = [](const string& text) -> unsigned {
        size_t consumed = 0;
        auto value = std::stoul(text, &consumed);
        if (!value || value > UINT32_MAX || consumed != text.size())
            throw std::invalid_argument("Invalid VGG dimension/channel count");
        return static_cast<unsigned>(value);
    };
    if (const char* value = std::getenv("PIM_VGG_H")) config.height = positive(value);
    if (const char* value = std::getenv("PIM_VGG_W")) config.width = positive(value);
    if (const char* value = std::getenv("PIM_VGG_CHANNELS"))
    {
        string sequence(value), token;
        if (sequence.empty() || sequence.back() == ',') throw std::invalid_argument("Invalid VGG channel list");
        std::istringstream stream(sequence);
        config.channels.clear();
        while (std::getline(stream, token, ',')) config.channels.push_back(positive(token));
    }
    if (config.channels.size() < 2) throw std::invalid_argument("VGG block needs at least one convolution");
    return config;
}

inline vector<NumpyBurstType> vggWeightMetadata(const VGGBlockConfig& config)
{
    if (config.channels.size() < 2) throw std::invalid_argument("VGG block needs at least one convolution");
    vector<NumpyBurstType> weights(config.channels.size() - 1);
    for (size_t i = 0; i < weights.size(); ++i)
    {
        if (!config.channels[i] || config.channels[i] % 64 ||
            !config.channels[i+1] || config.channels[i+1] % 64)
            throw std::invalid_argument("VGG channels must be positive multiples of 64");
        weights[i].shape = {config.channels[i+1], config.channels[i], 3, 3};
        weights[i].bShape = {config.channels[i+1], config.channels[i] / 16, 3, 3};
    }
    return weights;
}

class basicFixture : public testing::Test
{
  public:
    basicFixture() {}
    ~basicFixture() {}
    virtual void SetUp() {}
    virtual void TearDown() {}
};

class MemBandwidthFixture : public testing::Test
{
  public:
    MemBandwidthFixture() {}
    ~MemBandwidthFixture() {}
    virtual void SetUp()
    {
        cur_cycle = 0;
        mem = make_shared<MultiChannelMemorySystem>("ini/HBM2_samsung_2M_16B_x64.ini",
                                                    "system_hbm.ini", ".", "example_app", 256 * 16);
        mem_size = (uint64_t)getConfigParam(UINT, "NUM_CHANS") * getConfigParam(UINT, "NUM_RANKS") *
                   getConfigParam(UINT, "NUM_BANK_GROUPS") * getConfigParam(UINT, "NUM_BANKS") *
                   getConfigParam(UINT, "NUM_ROWS") * getConfigParam(UINT, "NUM_COLS");
        basic_stride =
            (getConfigParam(UINT, "JEDEC_DATA_BUS_BITS") * getConfigParam(UINT, "BL") / 8);
    }
    virtual void TearDown()
    {
        printResult(cur_cycle);
    }

    uint64_t measureCycle(bool is_write)
    {
        printTestMessage();
        write_ = is_write;
        generateMemTraffic(is_write);

        while (mem->hasPendingTransactions())
        {
            cur_cycle++;
            mem->update();
        }

        return cur_cycle;
    }

    void printTestMessage()
    {
        cout << ">> Bandwidth Test" << endl;
        cout << "  Num. channels: " << getConfigParam(UINT, "NUM_CHANS") << endl;
        cout << "  Num. ranks: " << getConfigParam(UINT, "NUM_RANKS") << endl;
        cout << "  Num. banks: " << getConfigParam(UINT, "NUM_BANKS") << endl;
        cout << "  Data size (byte): " << data_size_in_byte << endl;
    }

    void printResult(uint64_t cycle)
    {
        uint64_t totalReads = 0;
        uint64_t totalWrites = 0;

        for (size_t i = 0; i < getConfigParam(UINT, "NUM_CHANS"); i++)
        {
            MemoryController* mem_ctrl = mem->channels[i]->memoryController;
            totalReads += mem_ctrl->totalReads;
            totalWrites += mem_ctrl->totalWrites;
        }
        uint32_t bw = (totalReads + totalWrites) * getConfigParam(UINT, "JEDEC_DATA_BUS_BITS") *
                      getConfigParam(UINT, "BL") / 8 / (cycle * getConfigParam(FLOAT, "tCK"));
        cout << endl;
        cout << "> Test Result " << endl;
        cout << "> BW (GB/s): " << bw << endl;
    }

    void setDataSize(unsigned size)
    {
        data_size_in_byte = size;
    }

    void generateMemTraffic(bool is_write)
    {
        int num_trans = 0;
        BurstType nullBst;

        for (uint64_t i = 0; i < mem_size; ++i)
        {
            if (num_trans >= (data_size_in_byte / basic_stride))
            {
                break;
            }
            uint64_t addr = i * basic_stride;
            mem->addTransaction(is_write, addr, &nullBst);
            num_trans++;
        }
    }

  private:
    bool write_;
    uint64_t cur_cycle = 0;
    uint64_t mem_size;
    uint64_t data_size_in_byte;
    uint64_t basic_stride;
    shared_ptr<MultiChannelMemorySystem> mem;
};

class DataDim
{
  private:
    unsigned getPrecisionToByte()
    {
        switch (PIMConfiguration::getPIMPrecision())
        {
            case INT8:
                return 1;
            case FP16:
                return 2;
            case FP32:
                return 4;
            default:
                return 0;
        }
    }

    void loadData(KernelType kn_type)
    {
        string input_dim_str = to_string(input_dim_);

        switch (kn_type)
        {
            case KernelType::CONV:
            {
                const char* data_override = std::getenv("PIM_CONV_DATA_DIR");
                string base_dir = data_override ? data_override : "data/conv";
                base_dir += "/";

                input_npbst_.loadFp16Act(base_dir + "input.npy");
                weight_npbst_.loadFp16Ker(base_dir + "weight.npy");
                output_npbst_.loadFp16Act(base_dir + "output.npy");

                if (input_npbst_.shape != vector<unsigned long>{
                        static_cast<unsigned long>(input_depth_), static_cast<unsigned long>(input_height_),
                        static_cast<unsigned long>(input_width_)} ||
                    weight_npbst_.shape != vector<unsigned long>{
                        static_cast<unsigned long>(kernel_count_), static_cast<unsigned long>(input_depth_),
                        static_cast<unsigned long>(kernel_size_), static_cast<unsigned long>(kernel_size_)} ||
                    output_npbst_.shape != vector<unsigned long>{
                        static_cast<unsigned long>(kernel_count_), static_cast<unsigned long>(input_height_),
                        static_cast<unsigned long>(input_width_)})
                    throw std::invalid_argument("CONV reference file shapes disagree with requested workload");

                return;
            }
            case KernelType::GEMV:
            case KernelType::GEMVTREE:
            {
                string output_dim_str = to_string(output_dim_);

                string in_out_dim_str = output_dim_str + "x" + input_dim_str;

                if (batch_size_ > 1)
                {
                    string batch_size_str = to_string(batch_size_);
                    string batch_in_out_dim_str = batch_size_str + "_" + in_out_dim_str;
                    input_npbst_.loadFp16("data/gemv/gemv_input_batch_" + batch_in_out_dim_str +
                                          ".npy");
                    weight_npbst_.loadFp16("data/gemv/gemv_weight_batch_" + batch_in_out_dim_str +
                                           ".npy");
                    output_npbst_.loadFp16("data/gemv/gemv_output_batch_" + batch_in_out_dim_str +
                                           ".npy");
                }
                else
                {
                    input_npbst_.loadFp16("data/gemv/gemv_input_" + in_out_dim_str + ".npy");
                    weight_npbst_.loadFp16("data/gemv/gemv_weight_" + in_out_dim_str + ".npy");
                    output_npbst_.loadFp16("data/gemv/gemv_output_" + in_out_dim_str + ".npy");
                }

                // output_dim_ = weight_npbst_.bShape[0];
                output_dim_ = bShape1ToDim(output_npbst_.bShape[1]);
                input_dim_ = bShape1ToDim(input_npbst_.bShape[1]);
                batch_size_ = input_npbst_.bShape[0];
                return;
            }
            case KernelType::ADD:
            {
                input_npbst_.loadFp16("data/add/resadd_input0_" + input_dim_str + ".npy");
                input1_npbst_.loadFp16("data/add/resadd_input1_" + input_dim_str + ".npy");
                output_npbst_.loadFp16("data/add/resadd_output_" + input_dim_str + ".npy");

                output_dim_ = bShape1ToDim(output_npbst_.getTotalDim());
                input_dim_ = bShape1ToDim(input_npbst_.getTotalDim());
                input1_dim_ = bShape1ToDim(input1_npbst_.getTotalDim());

                return;
            }
            case KernelType::MUL:
            {
                input_npbst_.loadFp16("data/mul/eltmul_input0_" + input_dim_str + ".npy");
                input1_npbst_.loadFp16("data/mul/eltmul_input1_" + input_dim_str + ".npy");
                output_npbst_.loadFp16("data/mul/eltmul_output_" + input_dim_str + ".npy");

                output_dim_ = bShape1ToDim(output_npbst_.getTotalDim());
                input_dim_ = bShape1ToDim(input_npbst_.getTotalDim());
                input1_dim_ = bShape1ToDim(input1_npbst_.getTotalDim());

                return;
            }
            case KernelType::RELU:
            {
                input_npbst_.loadFp16("data/relu/relu_input_" + input_dim_str + ".npy");
                output_npbst_.loadFp16("data/relu/relu_output_" + input_dim_str + ".npy");

                output_dim_ = bShape1ToDim(output_npbst_.getTotalDim());
                input_dim_ = bShape1ToDim(input_npbst_.getTotalDim());

                return;
            }
            default:
            {
                ERROR("== Error - Unknown KernelType trying to load data");
                exit(-1);
                return;
            }
        }
    }

    void loadDummyData(KernelType kn_type)
    {
        switch (kn_type)
        {
            case KernelType::CONV:
            {
                input_npbst_.shape.push_back(input_depth_);
                input_npbst_.shape.push_back(input_height_);
                input_npbst_.shape.push_back(input_width_);
                input_npbst_.loadTobShapeCustom(0, 16); // Cin, H, W

                weight_npbst_.shape.push_back(kernel_count_);
                weight_npbst_.shape.push_back(input_depth_);
                weight_npbst_.shape.push_back(kernel_size_);
                weight_npbst_.shape.push_back(kernel_size_);
                weight_npbst_.loadTobShapeCustom(1, 16); // Cout, Cin, Kh, Kw

                output_npbst_.shape.push_back(output_depth_);
                output_npbst_.shape.push_back(output_height_);
                output_npbst_.shape.push_back(output_width_);
                output_npbst_.loadTobShapeCustom(0, 16); // Cout, H, W

                return;
            }
            case KernelType::GEMV:
            case KernelType::GEMVTREE:
            {
                weight_npbst_.shape.push_back(output_dim_);
                weight_npbst_.shape.push_back(input_dim_);
                weight_npbst_.loadTobShape(16);

                input_npbst_.shape.push_back(batch_size_);
                input_npbst_.shape.push_back(input_dim_);
                input_npbst_.loadTobShape(16);

                for (int i = 0; i < input_npbst_.bShape[1]; i++)
                {
                    BurstType null_bst;
                    null_bst.set((float)0);
                    input_npbst_.bData.push_back(null_bst);
                }

                return;
            }
            case KernelType::ADD:
            case KernelType::MUL:
            case KernelType::RELU:
            {
                input_npbst_.shape.push_back(batch_size_);
                input_npbst_.shape.push_back(input_dim_);
                input_npbst_.loadTobShape(16);

                output_npbst_.shape.push_back(batch_size_);
                output_npbst_.shape.push_back(output_dim_);
                output_npbst_.loadTobShape(16);

                return;
            }
            default:
            {
                return;
            }
        }
    }

  public:
    /* data */
    NumpyBurstType input_npbst_;
    NumpyBurstType input1_npbst_;
    NumpyBurstType weight_npbst_;
    NumpyBurstType output_npbst_;

    /* dump */
    NumpyBurstType preloaded_npbst_;
    NumpyBurstType result_npbst_;
    NumpyBurstType reduced_result_npbst_;

    size_t burst_cnt_;
    BurstType* preloaded_bst_;
    BurstType* result_;
    BurstType* reduced_result_;

    /* dim */
    unsigned long output_dim_;
    int input_dim_;
    int input1_dim_;
    int batch_size_;
    bool used_data_;

    int input_height_;
    int input_width_;
    int input_depth_;
    int kernel_size_;
    int kernel_count_;
    int output_height_;
    int output_width_;
    int output_depth_;

    DataDim(KernelType kn_type, uint32_t batch_size, uint32_t output_dim, uint32_t input_dim,
            bool used_data)
    {
        batch_size_ = batch_size;
        output_dim_ = output_dim;
        input_dim_ = input_dim;
        used_data_ = used_data;

        switch (kn_type)
        {
            case KernelType::CONV:
            {
                ERROR("== Error - Using wrong function");
                exit(-1);
            }
            case KernelType::MUL:
            case KernelType::ADD:
            {
                input1_dim_ = input_dim;
                break;
            }
            default:
            {
                break;
            }
        }

        // load data from files
        if (used_data_)
            loadData(kn_type);
        else
            loadDummyData(kn_type);
    }

    DataDim(KernelType kn_type, uint32_t input_height, uint32_t input_width, uint32_t input_depth,
            uint32_t kernel_size, uint32_t kernel_count, bool used_data)
    {
        input_height_  = input_height;
        input_width_   = input_width ;
        input_depth_   = input_depth ;
        kernel_size_  = kernel_size;
        kernel_count_ = kernel_count;
        output_height_  = input_height;
        output_width_   = input_width ;
        output_depth_   = kernel_count;
        used_data_ = used_data;

        if (kn_type != KernelType::CONV) {
            ERROR("== Error - Using wrong function");
            exit(-1);
        }

        // load data from files
        if (used_data_)
            loadData(kn_type);
        else
            loadDummyData(kn_type);
    }

    uint32_t getDataSize(uint32_t dim1, uint32_t dim2 = 1, uint32_t dim3 = 1)
    {
        return dim1 * dim2 * dim3 * getPrecisionToByte();
    }

    void printDim(KernelType kn_type)
    {
        switch (kn_type)
        {
            case KernelType::CONV:
            {
                cout << "  Input dimension: " << input_height_ << "x" << input_width_ << "x" << input_depth_ << endl;
                cout << "  Kernel quantity: " << kernel_count_ << ", dimension: " << kernel_size_ << "x" << kernel_size_ << endl;
                cout << "  Output dimension: " << output_height_ << "x" << output_width_ << "x" << output_depth_ << endl;
                break;
            }
            case KernelType::GEMV:
            case KernelType::GEMVTREE:
            {
                cout << "  Weight data dimension : " << output_dim_ << "x" << input_dim_ << endl;
                if (batch_size_ > 1)
                {
                    cout << "  Input data dimension : " << input_dim_ << "x" << batch_size_ << endl;
                    cout << "  Output data dimension : " << output_dim_ << "x" << batch_size_
                         << endl;
                }
                else
                {
                    cout << "  Input data dimension : " << input_dim_ << endl;
                    cout << "  Output data dimension : " << output_dim_ << endl;
                }
                break;
            }
            case KernelType::MUL:
            case KernelType::ADD:
            case KernelType::RELU:
            {
                cout << "  Input/output data dimension : " << output_dim_ << endl;
                break;
            }
            default:
            {
                ERROR("== Error - Unknown KernelType trying to load data");
                exit(-1);
                break;
            }
        }
    }
    uint32_t getNumElementsPerBlocks()
    {
        return ((getConfigParam(UINT, "JEDEC_DATA_BUS_BITS") * getConfigParam(UINT, "BL") / 8) /
                getPrecisionToByte());
    }

    uint32_t dimTobShape(int in_dim)
    {
        return ceil(in_dim / getNumElementsPerBlocks());
    }

    uint32_t bShape1ToDim(int bSahpe1)
    {
        return bSahpe1 * getNumElementsPerBlocks();
    }
};

#endif