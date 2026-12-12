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

#include "tests/PIMKernel.h"

#include <iomanip>
#include <string>

#include "AddressMapping.h"
#include "tests/PIMCmdGen.h"
#include "tests/ConvPlacement.h"

void PIMKernel::runPIM()
{
    while (mem_->hasPendingTransactions())
    {
        cycle_++;
        mem_->update();
    }
}

uint64_t PIMKernel::getCycle()
{
    return cycle_;
}

void PIMKernel::parkIn()
{
    addBarrier();
    for (int& ch_idx : pim_chans_)
    {
        for (int& ra_idx : pim_ranks_)
        {
            for (int bank_idx = 0; bank_idx < num_banks_per_bg_; bank_idx++)
            {
                for (int bg_idx = 0; bg_idx < num_bank_groups_; bg_idx++)
                {
                    string str = "PARK_IN_";
                    if (bg_idx == 0 && bank_idx == 0)
                        str = "START_" + str;
                    else if (bg_idx == 3 && bank_idx == 3)
                        str = "END_" + str;
                    mem_->addTransaction(
                        false,
                        pim_addr_mgr_->addrGen(ch_idx, ra_idx, bg_idx, bank_idx, (1 << 13), 0), str,
                        &null_bst_);
                }
            }
        }
    }
    addBarrier();
}

void PIMKernel::parkOut()
{
    for (int& ch_idx : pim_chans_)
    {
        for (int& ra_idx : pim_ranks_)
        {
            for (int bank_idx = 0; bank_idx < num_banks_per_bg_; bank_idx++)
            {
                for (int bg_idx = 0; bg_idx < num_bank_groups_; bg_idx++)
                {
                    string str = "PARK_OUT_";
                    if (bg_idx == 0 && bank_idx == 0)
                        str = "START_" + str;
                    else if (bg_idx == 3 && bank_idx == 3)
                        str = "END_" + str;
                    mem_->addTransaction(
                        false,
                        pim_addr_mgr_->addrGen(ch_idx, ra_idx, bg_idx, bank_idx, (1 << 13), 0), str,
                        &null_bst_);
                }
            }
        }
    }
    addBarrier();
}

void PIMKernel::addTransactionAll(bool is_write, int bg_idx, int bank_idx, int row, int col,
                                  const string tag, BurstType* bst, bool use_barrier, int num_loop, int active_channels)
{
    int channel_num = (active_channels == 0) ? num_pim_chans_ : active_channels;

    for (int ch_idx = 0; ch_idx < channel_num; ch_idx++)
        for (int& ra_idx : pim_ranks_)
        {
            unsigned local_row = row;
            unsigned local_col = col;
            for (int i = 0; i < num_loop; i++)
            {
                uint64_t addr = pim_addr_mgr_->addrGenSafe(ch_idx, ra_idx, bg_idx, bank_idx,
                                                           local_row, local_col);
                (tag != "") ? mem_->addTransaction(is_write, addr, tag, bst)
                            : mem_->addTransaction(is_write, addr, bst);
                local_col++;
            }
        }

    if (use_barrier)
        addBarrier(active_channels);
}

void PIMKernel::addTransactionAll(bool is_write, int bg_idx, int bank_idx, int row, int col,
                                  BurstType* bst, bool use_barrier, int num_loop, int active_channels)
{
    addTransactionAll(is_write, bg_idx, bank_idx, row, col, "", bst, use_barrier, num_loop, active_channels);
}

void PIMKernel::addBarrier(int active_channels)
{
    int channel_num = (active_channels == 0) ? num_pim_chans_ : active_channels;
    for (int ch_idx = 0; ch_idx < channel_num; ch_idx++) mem_->addBarrier(ch_idx);
}

void PIMKernel::changePIMMode(dramMode curMode, dramMode nextMode, int active_channels)
{
    if (curMode == dramMode::SB && nextMode == dramMode::HAB)
    {
        addTransactionAll(true, 0, 0, pim_abmr_ra_, 0x1f, "START_SB_TO_HAB_", &null_bst_, false, 1, active_channels);
        // use BG1 for BG pairing
        addTransactionAll(true, 1, 0, pim_abmr_ra_, 0x1f, &null_bst_, false, 1, active_channels);
        if (num_bank_groups_ >= 2)
        {
            addTransactionAll(true, 2, 0, pim_abmr_ra_, 0x1f, &null_bst_, false, 1, active_channels);
            addTransactionAll(true, 3, 0, pim_abmr_ra_, 0x1f, "END_SB_TO_HAB_", &null_bst_, false, 1, active_channels);
        }
    }
    else if (curMode == dramMode::HAB)
    {
        if (nextMode == dramMode::SB)
        {
            addTransactionAll(true, 0, 0, pim_sbmr_ra_, 0x1f, "START_HAB_TO_SB", &null_bst_, false, 1, active_channels);
            addTransactionAll(true, 1, 0, pim_sbmr_ra_, 0x1f, "END_HAB_TO_SB", &null_bst_, false, 1, active_channels);
        }
        else if (nextMode == dramMode::HAB_PIM)
        {
            addTransactionAll(true, 0, 0, pim_reg1_ra_, 0x0, "PIM", &bst_hab_pim_, false, 1, active_channels);
        }
        else if (nextMode == dramMode::HAB_NOM)
        {
            addTransactionAll(true, 0, 0, pim_reg1_ra_, 0x0, "NOM", &bst_hab_nom_, false, 1, active_channels);
        }
    }
    else if (curMode == dramMode::HAB_PIM && nextMode == dramMode::HAB)
        addTransactionAll(true, 0, 0, pim_reg1_ra_, 0x0, "PIM", &bst_hab_, false, 1, active_channels);
    else if (curMode == dramMode::HAB_NOM && nextMode == dramMode::HAB)
        addTransactionAll(true, 0, 0, pim_reg1_ra_, 0x0, "NOM", &bst_hab_, false, 1, active_channels);

    addBarrier(active_channels);
}

/*
void PIMKernel::preprocessBn(NumpyBurstType* mean_npbst, NumpyBurstType* var_npbst,
                             NumpyBurstType* gamma_npbst, NumpyBurstType* beta_npbst,
                             NumpyBurstType* input_npbst, fp16** params, float eps)
{
    for (int i = 0; i < input_npbst->bShape[0]; i++)
    {
        params[i][0] = 1 / sqrt((float)var_npbst->getBurst(i / 16).fp16Data_[i % 16] + eps);
        params[i][1] = gamma_npbst->getBurst(i / 16).fp16Data_[i % 16];
        params[i][2] = -mean_npbst->getBurst(i / 16).fp16Data_[i % 16] /
                       sqrt((float)var_npbst->getBurst(i / 16).fp16Data_[i % 16] + eps);
        params[i][3] = beta_npbst->getBurst(i / 16).fp16Data_[i % 16];
    }
}

// FIXME : FIX size of srf_bst_. if ch_model is bigger than memory channel, it is not defined.
void PIMKernel::preprocessSrf(NumpyBurstType* input_npbst, fp16** params, int burst_offset,
                              int num_srf_usage)
{
    int ch_idx = 0;
    int ra_idx = 0;
    int burst_idx = 0;
    int num_stride_reg = 2;
    srf_bst_ = new BurstType[num_pim_chans_ * num_pim_ranks_];

    for (int ch_model = 0; ch_model < input_npbst->bShape[0]; ch_model++)
    {
        srf_bst_[ch_idx * num_pim_ranks_ + ra_idx].fp16Data_[burst_idx] =
            params[ch_model][0]; // scale
        srf_bst_[ch_idx * num_pim_ranks_ + ra_idx].fp16Data_[burst_idx + 1] =
            params[ch_model][1]; // gamma
        srf_bst_[ch_idx * num_pim_ranks_ + ra_idx].fp16Data_[burst_idx + 8] =
            params[ch_model][2]; // shift
        srf_bst_[ch_idx * num_pim_ranks_ + ra_idx].fp16Data_[burst_idx + 9] =
            params[ch_model][3]; // beta

        ra_idx++;
        if (ra_idx >= num_pim_ranks_)
        {
            ra_idx = 0;
            ch_idx++;
        }
        if (ch_idx >= num_pim_chans_)
        {
            ch_idx = 0;
            burst_idx += num_stride_reg;
        }
        if (burst_idx >= 8)
        {
            cout << "error: this is not defined" <<endl;
        }
    }
}

void PIMKernel::programSrf()
{
    for (int ch_idx = 0; ch_idx < num_pim_chans_; ch_idx++)
    {
        for (int ra_idx = 0; ra_idx < num_pim_ranks_; ra_idx++)
        {
            mem_->addTransaction(true,
                                 pim_addr_mgr_->addrGen(ch_idx, ra_idx, 0, 0, pim_reg1_ra_, 0x1),
                                 &srf_bst_[ch_idx * num_pim_ranks_ + ra_idx]);
        }
    }
    addBarrier();
}
*/

void PIMKernel::programCrf(vector<PIMCmd>& cmds, int crf_idx, int active_channels)
{
    PIMCmd nop_cmd(PIMCmdType::NOP, 0);
    for (int i = 0; i < 4; i++)
    {
        if (i * 8 >= cmds.size())
            break;
        crf_bst_[crf_idx][i].set(nop_cmd.toInt(), nop_cmd.toInt(), nop_cmd.toInt(), nop_cmd.toInt(),
                        nop_cmd.toInt(), nop_cmd.toInt(), nop_cmd.toInt(), nop_cmd.toInt());
        for (int j = 0; j < 8; j++)
        {
            if (i * 8 + j >= cmds.size())
                break;
            crf_bst_[crf_idx][i].u32Data_[j] = cmds[i * 8 + j].toInt();
        }
        addTransactionAll(true, 0, 1, pim_reg1_ra_, 0x4 + i, "PROGRAM_CRF", &(crf_bst_[crf_idx][i]), false, 1, active_channels);
    }
    addBarrier(active_channels);
}

void PIMKernel::setControl(BurstType* bst, bool pim_op, int crf_toggle_cond, bool grfA_zero,
                           bool grfB_zero, bool grfC_zero, bool change_mode, bool is_nom)
{
    bst->u8Data_[0] = change_mode | (pim_op << 1) | (is_nom << 2);
    bst->u8Data_[16] = crf_toggle_cond;
    bst->u8Data_[20] = grfA_zero;
    bst->u8Data_[21] = grfB_zero;
    bst->u8Data_[22] = grfC_zero;
}

unsigned PIMKernel::getResultColGemv(int input_dim, int output_dim)
{
    int num_output_tiles = ceil(((double)output_dim / (num_total_pim_blocks_)) / num_grfB_);
    int num_input_tiles = ceil((double)input_dim / (double)num_grfA_);

    return num_output_tiles * num_input_tiles / 2 * num_grfA_ * num_grfB_;
}

void PIMKernel::changeBank(pimBankType pb_type, int& ch_idx, int& ra_idx, int& bg_idx,
                           int& bank_idx, unsigned& starting_row, unsigned& starting_col,
                           unsigned& row, unsigned& col)
{
    bank_idx += 1;

    if (bank_idx >= (num_banks_per_bg_))
    {
        bank_idx = 0;
        bg_idx += (pb_type == pimBankType::ALL_BANK) ? 1 : (num_banks_ / num_pim_blocks_);
        if (bg_idx >= num_bank_groups_)
        {
            bg_idx = 0;
            if (++ra_idx >= num_pim_ranks_)
            {
                ra_idx = 0;
                if (++ch_idx >= num_pim_chans_)
                {
                    ch_idx = 0;
                    starting_row = row;
                    starting_col = col;
                }
            }
        }
    }
}

ConvTensor PIMKernel::describeConvTensor(unsigned depth, unsigned height, unsigned width,
                                         unsigned begin_row) const
{
    if (!depth || depth % 64)
        throw std::invalid_argument("CONV requires depth divisible by 64");
    const auto p = getConvPlacement(height, width, num_pim_chans_,
                                     num_pim_blocks_ * num_pim_ranks_);
    const unsigned end_row = begin_row + (depth / 64) * p.rows_per_pim;
    if (end_row < begin_row || end_row > data_row_limit_)
        throw std::invalid_argument("CONV tensor overlaps reserved DRAM rows");
    return {depth, height, width, begin_row, end_row, p.active_channels, convStorageHeight(height, width)};
}

ConvTensor PIMKernel::loadConvTensor(NumpyBurstType& data, unsigned begin_row,
                                     bool skip_allocation)
{
    if (data.bShape.size() != 3)
        throw std::invalid_argument("CONV activation must have three packed dimensions");
    const auto tensor = describeConvTensor(data.bShape[0] * 16, data.bShape[1],
                                            data.bShape[2], begin_row);
    if (!skip_allocation)
    {
        if (data.bData.size() != tensor.burstCount())
            throw std::invalid_argument("CONV activation data size disagrees with shape");
        writeConvTensor(tensor, data.bData.data());
    }
    return tensor;
}

void PIMKernel::writeConvTensor(const ConvTensor& tensor, BurstType* source)
{
    const auto expected = describeConvTensor(tensor.depth, tensor.height, tensor.width, tensor.begin_row);
    if (tensor.end_row != expected.end_row || tensor.active_channels != expected.active_channels ||
        tensor.storage_height != expected.storage_height)
        throw std::invalid_argument("Invalid convolution upload descriptor");
#ifndef NO_STORAGE
    if (!source) throw std::invalid_argument("Functional upload needs source data");
#endif
    visitConvLayout(tensor, [&](uint64_t address, size_t index) {
        if (index != SIZE_MAX)
            mem_->addTransaction(true, address, "CONV_INPUT", source ? &source[index] : &null_bst_);
    });
}

ConvLayerResult PIMKernel::describeConvLayer(const NumpyBurstType& weights, const ConvTensor& input) const
{
    const auto expected = describeConvTensor(input.depth, input.height, input.width, input.begin_row);
    if (input.end_row != expected.end_row || input.active_channels != expected.active_channels ||
        input.storage_height != expected.storage_height)
        throw std::invalid_argument("CONV input descriptor disagrees with physical placement");
    if (weights.bShape.size() != 4 || weights.bShape[1] * 16 != input.depth ||
        weights.bShape[2] != 3 || weights.bShape[3] != 3)
        throw std::invalid_argument("CONV requires matching input depth and 3x3 weights");
    const auto output = describeConvTensor(weights.bShape[0], input.height, input.width, input.end_row);
    const unsigned scratch_end = output.end_row + 3 * (output.end_row - output.begin_row);
    if (scratch_end < output.end_row || scratch_end > data_row_limit_)
        throw std::invalid_argument("CONV scratch overlaps reserved DRAM rows");
    return {output, scratch_end};
}

ConvLayerResult PIMKernel::executeConvLayer(NumpyBurstType& weights, const ConvTensor& input,
                                            bool use_nom)
{
    const auto layer = describeConvLayer(weights, input);
    NumpyBurstType metadata;
    if (use_nom && input.storage_height != input.height)
        throw std::invalid_argument("Padded convolution is supported only without NoM");
    clearConvPadding(input);
    metadata.bShape = {input.depth / 16, input.storage_height, input.width};
    unsigned end_row = 0;
    executeConv(&weights, &metadata, end_row, input.end_row,
                num_pim_chans_ - input.active_channels, input.begin_row, use_nom);
    return layer;
}

VGGBlockResult PIMKernel::describeVggBlock(const vector<NumpyBurstType>& weights,
                                          const ConvTensor& input) const
{
    if (weights.empty()) throw std::invalid_argument("A VGG block needs at least one convolution");
    vector<ConvTensor> activations;
    auto current = input;
    unsigned extent = input.end_row;
    for (const auto& weight : weights)
    {
        const auto layer = describeConvLayer(weight, current);
        current = layer.output;
        activations.push_back(current);
        extent = std::max(extent, layer.scratch_end_row);
    }
    const auto output = describeMaxPool(current);
    return {activations, output, std::max(extent, output.end_row)};
}

VGGBlockResult PIMKernel::executeVggBlock(vector<NumpyBurstType>& weights, const ConvTensor& input)
{
    // Validate all stages before queueing anything; no intermediate host reads.
    auto result = describeVggBlock(weights, input);
    auto current = input;
    for (size_t i = 0; i < weights.size(); ++i)
    {
        current = executeConvLayer(weights[i], current, false).output;
        result.conv_outputs[i] = current;
    }
    result.output = executeMaxPool(current);
    return result;
}

void PIMKernel::readConvTensor(const ConvTensor& tensor, BurstType* destination)
{
    const auto expected = describeConvTensor(tensor.depth, tensor.height, tensor.width, tensor.begin_row);
    if (!destination || tensor.end_row != expected.end_row ||
        tensor.active_channels != expected.active_channels ||
        tensor.storage_height != expected.storage_height)
        throw std::invalid_argument("Invalid CONV readback descriptor/destination");
    visitConvLayout(tensor, [&](uint64_t address, size_t index) {
        if (index != SIZE_MAX)
            mem_->addTransaction(false, address, "output", &destination[index]);
    });
}

PoolTensor PIMKernel::describeMaxPool(const ConvTensor& input, unsigned output_begin_row) const
{
    const auto expected = describeConvTensor(input.depth, input.height, input.width, input.begin_row);
    if (input.end_row != expected.end_row || input.active_channels != expected.active_channels ||
        input.storage_height != expected.storage_height)
        throw std::invalid_argument("Pooling input disagrees with convolution placement");
    if (output_begin_row == UINT32_MAX) output_begin_row = input.end_row;
    const uint64_t end = uint64_t(output_begin_row) + (input.end_row - input.begin_row) / 2;
    // Row bit 13 selects reserved/control space and is masked during PIM reads.
    if (input.end_row > data_row_limit_ || end > data_row_limit_ ||
        (output_begin_row < input.end_row && end > input.begin_row))
        throw std::invalid_argument("Pooling destination overlaps input or reserved rows");
    return {input, output_begin_row, static_cast<unsigned>(end)};
}

PoolTensor PIMKernel::executeMaxPool(const ConvTensor& input, unsigned output_begin_row)
{
    const auto output = describeMaxPool(input, output_begin_row);
    const unsigned groups = input.depth / 64;
    const unsigned rows = (input.end_row - input.begin_row) / groups;
    const unsigned active = input.active_channels;
    auto commands = getMaxPoolCmds((rows / 2) * groups);
    setControl(&bst_hab_pim_, true, getToggleCond(), false, false, false);
    setControl(&bst_hab_, false, getToggleCond(), false, false, false);
    parkIn();
    changePIMMode(dramMode::SB, dramMode::HAB, active);
    programCrf(commands, 0, active);
    changePIMMode(dramMode::HAB, dramMode::HAB_PIM, active);

    auto readCorner = [&](unsigned row, unsigned dx, const string& tag) {
        for (int parity = 0; parity < 2; ++parity)
        {
            for (unsigned index = 0; index < 14; ++index)
            {
                const unsigned col = 1 + 16 * (index / 7) + 2 * (index % 7) + dx;
                addTransactionAll(false, parity, 0, row, col, tag, &null_bst_, false, 1, active);
            }
            addBarrier(active);
        }
    };
    for (unsigned y = 0; y < rows; y += 2)
        for (unsigned group = 0; group < groups; ++group)
        {
            const unsigned top = input.begin_row + y * groups + group;
            readCorner(top, 0, "POOL_LOAD_TOP_LEFT");
            readCorner(top, 1, "POOL_MAX_TOP_RIGHT");
            readCorner(top + groups, 0, "POOL_MAX_BOTTOM_LEFT");
            readCorner(top + groups, 1, "POOL_MAX_BOTTOM_RIGHT");
            const unsigned destination = output.begin_row + (y / 2) * groups + group;
            for (int parity = 0; parity < 2; ++parity)
            {
                for (unsigned chunk = 0; chunk < 2; ++chunk)
                    addTransactionAll(true, parity, 0, destination, 16 * chunk + 1, "POOL_WRITE_RESULT",
                                       &null_bst_, false, 7, active);
                addBarrier(active);
            }
        }
    changePIMMode(dramMode::HAB_PIM, dramMode::HAB, active);
    changePIMMode(dramMode::HAB, dramMode::SB, active);
    parkOut();
    return output;
}

void PIMKernel::readMaxPool(const PoolTensor& output, BurstType* destination)
{
    const auto expected = describeMaxPool(output.input_layout, output.begin_row);
    if (output.end_row != expected.end_row)
        throw std::invalid_argument("Invalid pooling readback descriptor/destination");
#ifndef NO_STORAGE
    if (!destination) throw std::invalid_argument("Functional pooling readback needs a destination");
#endif
    const auto& input = output.input_layout;
    const unsigned groups = input.depth / 64;
    const unsigned rows = (input.end_row - input.begin_row) / groups;
    const unsigned channels_per_tile = input.active_channels / (input.width / 28);
    for (unsigned chunk = 0; chunk < input.depth / 16; ++chunk)
        for (unsigned y = 0; y < output.height(); ++y)
            for (unsigned x = 0; x < output.width(); ++x)
            {
                const unsigned unit = (2 * y) / rows;
                const unsigned channel = (x / 14) * channels_per_tile +
                                          unit / (num_banks_per_bg_ * num_pim_ranks_);
                const unsigned rank = (unit / num_banks_per_bg_) % num_pim_ranks_;
                const unsigned bank = unit % num_banks_per_bg_;
                const unsigned bg = (x % 14 >= 7 ? 2 : 0) + (chunk % 4 >= 2 ? 1 : 0);
                unsigned row = output.begin_row + ((2 * y) % rows / 2) * groups + chunk / 4;
                unsigned col = 16 * (chunk % 2) + 1 + x % 7;
                const auto address = pim_addr_mgr_->addrGenSafe(channel, rank, bg, bank, row, col);
                const size_t index = size_t(chunk) * output.height() * output.width() +
                                      y * output.width() + x;
                mem_->addTransaction(false, address, "POOL_OUTPUT", destination ? &destination[index] : &null_bst_);
            }
}

void PIMKernel::preloadConv(NumpyBurstType* operand, unsigned& ending_row,
                             unsigned& unused_channels, unsigned starting_row, bool skip_allocation)
{
    const auto tensor = loadConvTensor(*operand, starting_row, skip_allocation);
    ending_row = tensor.end_row;
    unused_channels = num_pim_chans_ - tensor.active_channels;
}

void PIMKernel::visitConvLayout(const ConvTensor& tensor,
                                const std::function<void(uint64_t, size_t)>& visit)
{
    int ch_idx = 0, ra_idx = 0, bg_idx = 0, bank_idx = 0;
    unsigned starting_row = tensor.begin_row, starting_col = 0;
    unsigned row = starting_row, col = 0;
    uint64_t addr;
    int z_count = tensor.depth / 64;
    int y_per_pim = (tensor.end_row - tensor.begin_row) / z_count;
    for (int x = 0; x < tensor.width; x += 28)
    {
        int y1 = 0, y2 = 0; // TODO: Need extra code to support more than 4 bank groups
        int y = 0;
        while (y2 < tensor.storage_height)
        {   
            for (int z = 0; z < z_count; z += 1)
            {
                y = (bg_idx < 2) ? y1 : y2;

                for (int i = 0; i < 4; i++)
                {
                    if (((4*z)+i) >= (tensor.depth / 16)) break;
                    bool is_odd = (i < 2) ? false : true;
                    int col_shift = (bg_idx < 2) ? 0 : 14;

                    for (int j = 0; j < 14; j++)
                    {
                        col = (i % 2) * 16 + j + 1;
                        addr = pim_addr_mgr_->addrGenSafe(ch_idx, ra_idx, bg_idx + is_odd, bank_idx,
                                                        row, col);
                        visit(addr, y < tensor.height ?
                                    size_t(4*z + i) * tensor.height * tensor.width +
                                    y * tensor.width + x + col_shift + j : SIZE_MAX);

                    }
                }
                row++;

            }
             
            if (bg_idx < 2) y1++;
            else y2++;

            if(((y % y_per_pim) == (y_per_pim - 1)) && (y_per_pim != 1))
            {
                changeBank(pimBankType::EVEN_BANK, ch_idx, ra_idx, bg_idx, bank_idx,
                                        starting_row, starting_col, row, col);
                row = starting_row;
            }
        }
    }
}

// A padded row can acquire nonzero convolution outputs. Clear it before every
// convolution so it never becomes a neighbor beyond the logical boundary.
void PIMKernel::clearConvPadding(const ConvTensor& tensor)
{
    if (tensor.storage_height == tensor.height) return;
    addBarrier(tensor.active_channels);
    visitConvLayout(tensor, [&](uint64_t address, size_t index) {
        if (index == SIZE_MAX)
            mem_->addTransaction(true, address, "CONV_PADDING_ZERO", &zero_bst_);
    });
    addBarrier(tensor.active_channels);
}

void PIMKernel::preloadGemv(NumpyBurstType* operand, unsigned starting_row, unsigned starting_col)
{
    int input_tile_size = num_grfA_;
    int output_tile_size = num_grfB_ * num_total_pim_blocks_;

    int ch_idx = 0, ra_idx = 0, bg_idx = 0, bank_idx = 0;
    unsigned row = 0, col = 0;
    uint64_t addr;

    unsigned even_starting_row = starting_row, odd_starting_row = starting_row;
    unsigned even_starting_col = starting_col, odd_starting_col = starting_col;

    for (int y = 0; y < operand->bShape[0]; y += output_tile_size)
    {
        for (int x = 0; x < operand->bShape[1]; x += input_tile_size)
        {
            bool is_odd = ((x / input_tile_size) % 2 == 1) ? true : false;

            for (int tiled_y = 0; tiled_y < output_tile_size; tiled_y += num_grfB_)
            {
                row = (is_odd) ? odd_starting_row : even_starting_row;
                col = (is_odd) ? odd_starting_col : even_starting_col;

                for (int grfb_idx = 0; grfb_idx < num_grfB_; grfb_idx++)
                {
                    for (int grfa_idx = 0; grfa_idx < num_grfA_; grfa_idx++, col++)
                    {
                        addr = pim_addr_mgr_->addrGenSafe(ch_idx, ra_idx, bg_idx + is_odd, bank_idx,
                                                          row, col);
                        int d_idx = (y + tiled_y + grfb_idx) * operand->bShape[1] + x + grfa_idx;
                        mem_->addTransaction(true, addr, &operand->bData[d_idx]);
                    }
                }
                is_odd ? changeBank(pimBankType::ODD_BANK, ch_idx, ra_idx, bg_idx, bank_idx,
                                    odd_starting_row, odd_starting_col, row, col)
                       : changeBank(pimBankType::EVEN_BANK, ch_idx, ra_idx, bg_idx, bank_idx,
                                    even_starting_row, even_starting_col, row, col);
            }
        }
    }
}

void PIMKernel::preloadNoReplacement(NumpyBurstType* operand, unsigned starting_row,
                                     unsigned starting_col)
{
    uint64_t init_addr = pim_addr_mgr_->addrGenSafe(0, 0, 0, 0, starting_row, starting_col);

    for (int x = 0; x < operand->getTotalDim(); x++)
    {
        uint64_t addr = init_addr + x * transaction_size_;
        mem_->addTransaction(true, addr, &operand->bData[x]);
    }
}
/*
void PIMKernel::preloadEltwise(NumpyBurstType* operand, pimBankType pb_type,
                              unsigned starting_row, unsigned starting_col)
{
   int ch_idx = 0;
   int ra_idx = 0;
   int bg_idx = 0;
   int bank_idx = 0;
   int bank_offset =  (int)pb_type % 2;
   uint64_t addr_op;
   int dim_operand = operand->getTotalDim();

   for (int x=0; x < dim_operand; x+=num_grf_)
   {
       unsigned col = starting_col;
       unsigned row = starting_row;

       for (int grf_idx = 0; grf_idx < num_grf_; grf_idx++)
       {
           addr_op = pim_addr_mgr_->addrGenSafe(ch_idx, ra_idx, bg_idx + bank_offset, bank_idx, row,
                                                col);
           mem_->addTransaction(true, addr_op, &operand->bData[x + grf_idx]);
           col++;
       }
       changeBank(pb_type, ch_idx, ra_idx, bg_idx, bank_idx, starting_row, starting_col, row, col);
   }
}
*/

void PIMKernel::issueNomHaloTransfers(unsigned in_starting_row, unsigned in_ending_row, unsigned num_working_channels)
{
    vector<PIMCmd> pim_cmds = PIMCmdGen::getPIMCmds(KernelType::CONV, 2, in_ending_row - in_starting_row);
    parkIn();
    changePIMMode(dramMode::SB, dramMode::HAB, num_working_channels);
    programCrf(pim_cmds, 3, num_working_channels);
    changePIMMode(dramMode::HAB, dramMode::HAB_PIM, num_working_channels);

    for (unsigned row = in_starting_row; row < in_ending_row; row++)
    {
        for (int c_idx = 1; c_idx < 32; c_idx = c_idx + 16)
        {
            addTransactionAll(false, 0, 0, row, c_idx, "NOM_HALO_RIGHT", &null_bst_, false, 1, num_working_channels);
        }
        addBarrier(num_working_channels);
        for (int c_idx = 1; c_idx < 32; c_idx = c_idx + 16)
        {
            addTransactionAll(false, 0, 0, row, c_idx, "NOM_HALO_LEFT", &null_bst_, false, 1, num_working_channels);
        }
        addBarrier(num_working_channels);
    }
        
    changePIMMode(dramMode::HAB_PIM, dramMode::HAB, num_working_channels);
    changePIMMode(dramMode::HAB, dramMode::SB, num_working_channels);
    parkOut();
}

// Read all sources before writing any destination: transfers may overlap.
// Buffers belong to the caller and must survive the pending writes.
void PIMKernel::executeTransfers(const vector<Transfers>& transfers,
                                  vector<BurstType>& buffers,
                                  const vector<uint64_t>& zero_addresses,
                                  unsigned active_channels, const string& read_tag,
                                  const string& write_tag, const string& zero_tag)
{
    buffers.resize(transfers.size());
    for (size_t i = 0; i < transfers.size(); ++i)
        mem_->addTransaction(false, transfers[i].read_addr, read_tag, &buffers[i]);
    addBarrier(active_channels);
    runPIM();
    for (size_t i = 0; i < transfers.size(); ++i)
        mem_->addTransaction(true, transfers[i].write_addr, write_tag, &buffers[i]);
    for (uint64_t address : zero_addresses)
        mem_->addTransaction(true, address, zero_tag, &zero_bst_);
    addBarrier(active_channels);
}

void PIMKernel::issueConvHaloFills(unsigned in_starting_row, unsigned in_ending_row,
                                   int channel_shift, int num_channels_per_row,
                                   unsigned num_working_channels, bool use_nom)
{
    halo_transfers_.clear();
    halo_transfer_data_.clear();
    vector<uint64_t> halo_zero_addrs;
    auto addHaloTransfer = [&](uint64_t read_addr, uint64_t write_addr)
    {
        halo_transfers_.push_back({read_addr, write_addr});
    };

    for (unsigned i = in_starting_row; i < in_ending_row; i++)
    {
        for (int j = 0; j < channel_shift; j++)
        {
            for (int k = 0; k < num_channels_per_row; k++)
            {
                for (int& ra_idx : pim_ranks_)
                {
                    for (int bank_idx = 0; bank_idx < num_banks_per_bg_; bank_idx++)
                    {
                        for (int bg_idx = 0; bg_idx < (num_bank_groups_ / 2); bg_idx++)
                        {
                            for (unsigned m = 0; m < 32; m += 16)
                            {
                                int ch = j + k * channel_shift;
                                unsigned cols[4] = {m + 14, m + 0, m + 1, m + 15};

                                if (!use_nom)
                                {
                                    uint64_t read_addr = pim_addr_mgr_->addrGenSafe(ch, ra_idx, bg_idx, bank_idx, i, cols[0]);
                                    uint64_t write_addr = pim_addr_mgr_->addrGenSafe(ch, ra_idx, bg_idx + 2, bank_idx, i, cols[1]);
                                    addHaloTransfer(read_addr, write_addr);

                                    read_addr = pim_addr_mgr_->addrGenSafe(ch, ra_idx, bg_idx + 2, bank_idx, i, cols[2]);
                                    write_addr = pim_addr_mgr_->addrGenSafe(ch, ra_idx, bg_idx, bank_idx, i, cols[3]);
                                    addHaloTransfer(read_addr, write_addr);
                                }

                                if (k == 0)
                                {
                                    halo_zero_addrs.push_back(pim_addr_mgr_->addrGenSafe(ch, ra_idx, bg_idx, bank_idx, i, cols[1]));
                                }

                                if (k != (num_channels_per_row - 1))
                                {
                                    int next_ch = ch + channel_shift;

                                    uint64_t read_addr = pim_addr_mgr_->addrGenSafe(ch, ra_idx, bg_idx + 2, bank_idx, i, cols[0]);
                                    uint64_t write_addr = pim_addr_mgr_->addrGenSafe(next_ch, ra_idx, bg_idx, bank_idx, i, cols[1]);
                                    addHaloTransfer(read_addr, write_addr);

                                    read_addr = pim_addr_mgr_->addrGenSafe(next_ch, ra_idx, bg_idx, bank_idx, i, cols[2]);
                                    write_addr = pim_addr_mgr_->addrGenSafe(ch, ra_idx, bg_idx + 2, bank_idx, i, cols[3]);
                                    addHaloTransfer(read_addr, write_addr);
                                }
                                else
                                {
                                    halo_zero_addrs.push_back(pim_addr_mgr_->addrGenSafe(ch, ra_idx, bg_idx + 2, bank_idx, i, cols[3]));
                                }

                            }
                        }
                    }
                }
            }
        }
    }

    if (use_nom)
        issueNomHaloTransfers(in_starting_row, in_ending_row, num_working_channels);

    executeTransfers(halo_transfers_, halo_transfer_data_, halo_zero_addrs, num_working_channels,
                     use_nom ? "HALO_FILL_READ_CHANNEL_BOUNDARY" : "HALO_FILL_READ",
                     use_nom ? "HALO_FILL_WRITE_CHANNEL_BOUNDARY" : "HALO_FILL_WRITE",
                     "HALO_FILL_ZERO");
}

void PIMKernel::issueNomAlignTransfers(unsigned base_partial_row, int y_per_pim, int iter_count,
                                       unsigned num_working_channels)
{
    vector<PIMCmd> pim_cmds = PIMCmdGen::getPIMCmds(KernelType::CONV, 3);
    parkIn();
    changePIMMode(dramMode::SB, dramMode::HAB, num_working_channels);
    programCrf(pim_cmds, 4, num_working_channels);
    changePIMMode(dramMode::HAB, dramMode::HAB_PIM, num_working_channels);

    for (int k = 0; k < iter_count; k++)
    {
        unsigned prev_row = base_partial_row + ((y_per_pim - 1) * iter_count + k) * 3;
        unsigned next_row = base_partial_row + k * 3 + 2;

        for (int c_idx = 1; c_idx < 32; c_idx = c_idx + 16)
        {
            addTransactionAll(false, 0, 0, next_row, c_idx, "NOM_ALIGN_PREV_RIGHT", &null_bst_, true, num_grfB_-2, num_working_channels);
        }
        for (int c_idx = 1; c_idx < 32; c_idx = c_idx + 16)
        {
            addTransactionAll(false, 0, 0, prev_row, c_idx, "NOM_ALIGN_NEXT_LEFT", &null_bst_, true, num_grfB_-2, num_working_channels);
        }
    }

    changePIMMode(dramMode::HAB_PIM, dramMode::HAB, num_working_channels);
    changePIMMode(dramMode::HAB, dramMode::SB, num_working_channels);
    parkOut();
}

void PIMKernel::issueConvAlignTransfers(unsigned in_ending_row, int output_rows_per_pim,
                                        int y_per_pim, int iter_count,
                                        int channel_shift, int num_channels_per_row,
                                        unsigned num_working_channels, bool use_nom)
{
    align_transfers_.clear();
    align_transfer_data_.clear();
    zero_write_addrs_.clear();

    auto addZeroWrite = [&](uint64_t write_addr)
    {
        zero_write_addrs_.push_back(write_addr);
    };

    auto addAlignTransfer = [&](uint64_t read_addr, uint64_t write_addr)
    {
        align_transfers_.push_back({read_addr, write_addr});
    };

    unsigned base_partial_row = in_ending_row + output_rows_per_pim;

    for (int seg_idx = 0; seg_idx < num_channels_per_row; seg_idx++)
    {
        for (int bg_idx = 0; bg_idx < num_bank_groups_; bg_idx++)
        {
            for (int j = 0; j < channel_shift; j++)
            {
                int ch_idx = seg_idx * channel_shift + j;

                for (int ra_idx = 0; ra_idx < num_pim_ranks_; ra_idx++)
                {
                    for (int bank_idx = 0; bank_idx < num_banks_per_bg_; bank_idx++)
                    {
                        int local_pos = j * num_banks_per_bg_ + bank_idx;
                        int last_pos = channel_shift * num_banks_per_bg_ - 1;

                        bool has_prev_bank = (local_pos > 0);
                        bool has_next_bank = (local_pos < last_pos);

                        int prev_ch = ch_idx;
                        int prev_bank = bank_idx;

                        if (has_prev_bank)
                        {
                            int prev_pos = local_pos - 1;
                            prev_ch = seg_idx * channel_shift + (prev_pos / num_banks_per_bg_);
                            prev_bank = use_nom ? 0 : (prev_pos % num_banks_per_bg_);
                        }

                        int next_ch = ch_idx;
                        int next_bank = bank_idx;

                        if (has_next_bank)
                        {
                            int next_pos = local_pos + 1;
                            next_ch = seg_idx * channel_shift + (next_pos / num_banks_per_bg_);
                            next_bank = use_nom ? (num_banks_per_bg_ - 1) : (next_pos % num_banks_per_bg_);
                        }

                        for (int k = 0; k < iter_count; k++)
                        {
                            for (unsigned n = 1; n < 32; n = n + 16)
                            {
                                for (unsigned m = 0; m < 14; m++)
                                {
                                    unsigned col_val = n + m;

                                    unsigned dst_row_prev = base_partial_row + ((y_per_pim - 1) * iter_count + k) * 3;
                                    uint64_t dst_addr_prev = pim_addr_mgr_->addrGenSafe(ch_idx, ra_idx, bg_idx, bank_idx, dst_row_prev, col_val);

                                    if (has_prev_bank)
                                    {
                                        if (!use_nom || prev_ch != ch_idx)
                                        {
                                            uint64_t src_addr_prev = pim_addr_mgr_->addrGenSafe(prev_ch, ra_idx, bg_idx, prev_bank, dst_row_prev, col_val);
                                            addAlignTransfer(src_addr_prev, dst_addr_prev);
                                        }
                                    }
                                    else
                                    {
                                        addZeroWrite(dst_addr_prev);
                                    }

                                    unsigned dst_row_next = base_partial_row + k * 3 + 2;
                                    uint64_t dst_addr_next = pim_addr_mgr_->addrGenSafe(ch_idx, ra_idx, bg_idx, bank_idx, dst_row_next, col_val);

                                    if (has_next_bank)
                                    {
                                        if (!use_nom || next_ch != ch_idx)
                                        {
                                            uint64_t src_addr_next = pim_addr_mgr_->addrGenSafe(next_ch, ra_idx, bg_idx, next_bank, dst_row_next, col_val);
                                            addAlignTransfer(src_addr_next, dst_addr_next);
                                        }
                                    }
                                    else
                                    {
                                        addZeroWrite(dst_addr_next);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (use_nom)
        issueNomAlignTransfers(base_partial_row, y_per_pim, iter_count, num_working_channels);

    executeTransfers(align_transfers_, align_transfer_data_, zero_write_addrs_, num_working_channels,
                     use_nom ? "ALIGN_PARTIAL_RESULTS_READ_CHANNEL_BOUNDARY" : "ALIGN_PARTIAL_RESULTS_READ",
                     use_nom ? "ALIGN_PARTIAL_RESULTS_WRITE_CHANNEL_BOUNDARY" : "ALIGN_PARTIAL_RESULTS_WRITE",
                     "ALIGN_PARTIAL_RESULTS_ZERO");
}

void PIMKernel::executeConv(NumpyBurstType* w_data, NumpyBurstType* i_data, unsigned& out_ending_row,
                            unsigned in_ending_row, unsigned unused_channels,
                            unsigned in_starting_row, bool use_nom)
{
    bool is_odd = false;
    unsigned current_row = in_starting_row;
    unsigned row, col;
    unsigned num_working_channels = num_pim_chans_ - unused_channels;

    int z_count = i_data->bShape[0] / 4; //TODO: Check whether ceil is needed
    int iter_count_1 = w_data->bShape[0] / 64; //TODO: Check whether ceil is needed
    const auto placement = getConvPlacement(i_data->bShape[1], i_data->bShape[2],
                                            num_pim_chans_, num_pim_blocks_ * num_pim_ranks_);
    if (placement.active_channels != num_working_channels)
        throw std::invalid_argument("CONV active channels disagree with placement");
    int z_per_pim = z_count;
    int y_per_pim = placement.rows_per_pim;
    int allo_per_pim = z_per_pim * y_per_pim;
    int output_rows_per_pim = y_per_pim * iter_count_1;

    out_ending_row = in_ending_row + output_rows_per_pim;

    if (allo_per_pim != (in_ending_row - in_starting_row)) {
        std::cerr << "ERROR: allo_per_pim != (in_ending_row - in_starting_row) not handled" << std::endl;
        exit(-1);
    }

    // preloadConv visits width tiles outside the height/channel traversal.
    // Neighboring width tiles therefore start one vertical stripe apart.
    int width_tiles = i_data->bShape[2] / 28;
    int channel_shift = width_tiles > 0 ? num_working_channels / width_tiles : 0;
    if (z_count <= 0 || iter_count_1 <= 0 || allo_per_pim <= 0 || z_per_pim <= 0 ||
        y_per_pim <= 0)
    {
        std::cerr << "ERROR: Invalid CONV tiling: z_count=" << z_count
                  << " iter_count_1=" << iter_count_1
                  << " allo_per_pim=" << allo_per_pim
                  << " z_per_pim=" << z_per_pim
                  << " y_per_pim=" << y_per_pim
                  << " output_rows_per_pim=" << output_rows_per_pim << std::endl;
        exit(-1);
    }
    if (i_data->bShape[2] % 28 != 0 || channel_shift <= 0)
    {
        std::cerr << "ERROR: CONV width must be a positive multiple of 28. width="
                  << i_data->bShape[2] << std::endl;
        exit(-1);
    }
    if (width_tiles <= 0 || (num_working_channels % width_tiles) != 0)
    {
        std::cerr << "ERROR: CONV channel count must be divisible by channel_shift. channels="
                  << num_working_channels << " channel_shift=" << channel_shift << std::endl;
        exit(-1);
    }
    if ((allo_per_pim % z_per_pim) != 0)
    {
        std::cerr << "ERROR: allo_per_pim must be divisible by z_per_pim. allo_per_pim="
                  << allo_per_pim << " z_per_pim=" << z_per_pim << std::endl;
        exit(-1);
    }

    // Transfer: Halo fills

    int num_channels_per_row = num_working_channels / channel_shift;
    setControl(&bst_hab_nom_, true, getToggleCond(), false, false, false, true, true);
    issueConvHaloFills(in_starting_row, in_ending_row, channel_shift, num_channels_per_row,
                       num_working_channels, use_nom);

    // Kernel: Compute partial results
    vector<PIMCmd> pim_cmds;
    pim_cmds = PIMCmdGen::getPIMCmds(KernelType::CONV, 0, z_per_pim);
    setControl(&bst_hab_pim_, true, getToggleCond(), false, true, true);
    setControl(&bst_rst_grf_, true, getToggleCond(), false, true, false, false);
    // needed to exit HAB_PIM
    setControl(&bst_hab_, false, getToggleCond(), false, false, false);
    parkIn();
    changePIMMode(dramMode::SB, dramMode::HAB, num_working_channels);
    programCrf(pim_cmds, 0, num_working_channels);
    crf_bst_[1][1] = crf_bst_[0][1];
    crf_bst_[1][1].u32Data_[1] = PIMCmd(PIMCmdType::FILL, PIMOpdType::GRF_A, PIMOpdType::GRF_C, 14 - 1, 1, 0, 0, 0, 0, 1).toInt();
    int crf_idx = 0;
    for (int i = 0; i < y_per_pim; i++){
        for (int j = 0; j < 3; j++){
            for (int k = 0; k < iter_count_1; k++){
                row = in_ending_row + output_rows_per_pim + 3 * iter_count_1 * i + 3 * k + j;
                for (int m = 0; m < 4; m++) {
                    if (m == 2) { // Partial result use the opposite parity when relu needed for final result
                        is_odd = false;
                        crf_idx = 1;
                    } else if (m == 0) {
                        is_odd = true;
                        crf_idx = 0;
                    }
                    if ((m == 0) || (m == 2))
                        addTransactionAll(true, 0, 1, pim_reg1_ra_, 0x4 + 1, "PROGRAM_CRF", &(crf_bst_[crf_idx][1]), true, 1, num_working_channels);

                    col = (m % 2 == 0) ? 1 : 17;
                    changePIMMode(dramMode::HAB, dramMode::HAB_PIM, num_working_channels);  // PC reset.
                    computeConv(w_data, current_row, i, j, k, m, z_per_pim, num_working_channels);
                    // TODO: Check whether direct GRF_C to bank is possible
                    addTransactionAll(false, 0, 0, 0, 1, "FILL_GRF_*_FROM_GRF_C", &null_bst_, true, num_grfB_-2, num_working_channels);
                    addTransactionAll(true, is_odd, 0, row, col, "GRF_*_TO_BANK", &null_bst_, true, num_grfB_-2, num_working_channels);
                    changePIMMode(dramMode::HAB_PIM, dramMode::HAB, num_working_channels);  // for grfBReset 
                }
            }
        }
        current_row = current_row + z_per_pim;
    }
    changePIMMode(dramMode::HAB, dramMode::SB, num_working_channels);
    parkOut();

    // Transfer: Align partial results
    issueConvAlignTransfers(in_ending_row, output_rows_per_pim, y_per_pim, iter_count_1,
                            channel_shift, num_channels_per_row, num_working_channels, use_nom);

    // Kernel: Accumulate partial results
    pim_cmds = PIMCmdGen::getPIMCmds(KernelType::CONV, 1, output_rows_per_pim);
    parkIn();
    changePIMMode(dramMode::SB, dramMode::HAB, num_working_channels);
    programCrf(pim_cmds, 2, num_working_channels);
    changePIMMode(dramMode::HAB, dramMode::HAB_PIM, num_working_channels);
    for (int i = 0; i < 2; i++) {
        is_odd = (i == 0);
        for (int y = 0; y < y_per_pim; y++){
            for (int k = 0; k < iter_count_1; k++){
                int out_row_idx = y * iter_count_1 + k;
                int prev_row_idx = ((y == 0) ? (y_per_pim - 1) : (y - 1)) * iter_count_1 + k;
                int next_row_idx = ((y == (y_per_pim - 1)) ? 0 : (y + 1)) * iter_count_1 + k;

                // TODO: Check whether read/write has difference in pim 
                row = in_ending_row + output_rows_per_pim + out_row_idx * 3 + 1;
                addTransactionAll(false, is_odd, 0, row, 1, "FILL_GRF_C_FROM_BANK", &null_bst_, true, num_grfB_-2, num_working_channels);
                addTransactionAll(false, is_odd, 0, row, 17, "FILL_GRF_*_FROM_BANK", &null_bst_, true, num_grfB_-2, num_working_channels);
                row = in_ending_row + output_rows_per_pim + prev_row_idx * 3;
                addTransactionAll(false, is_odd, 0, row, 1, "ADD", &null_bst_, true, num_grfB_-2, num_working_channels);
                addTransactionAll(false, is_odd, 0, row, 17, "ADD", &null_bst_, true, num_grfB_-2, num_working_channels);
                row = in_ending_row + output_rows_per_pim + next_row_idx * 3 + 2;
                addTransactionAll(false, is_odd, 0, row, 1, "ADD", &null_bst_, true, num_grfB_-2, num_working_channels);
                addTransactionAll(false, is_odd, 0, row, 17, "ADD", &null_bst_, true, num_grfB_-2, num_working_channels);
                row = in_ending_row + out_row_idx;
                addTransactionAll(false, 0, 0, 0, 1, "FILL_GRF_*_FROM_GRF_C", &null_bst_, true, num_grfB_-2, num_working_channels);
                addTransactionAll(true, !is_odd, 0, row, 1, "GRF_*_TO_BANK", &null_bst_, true, num_grfB_-2, num_working_channels);
                addTransactionAll(false, 0, 0, 0, 1, "FILL_GRF_*_FROM_GRF_*", &null_bst_, true, num_grfB_-2, num_working_channels);
                addTransactionAll(true, !is_odd, 0, row, 17, "GRF_*_TO_BANK", &null_bst_, true, num_grfB_-2, num_working_channels);
            }
        }
    }
    changePIMMode(dramMode::HAB_PIM, dramMode::HAB, num_working_channels);
    changePIMMode(dramMode::HAB, dramMode::SB, num_working_channels);
    parkOut();
}

void PIMKernel::executeGemv(NumpyBurstType* w_data, NumpyBurstType* i_data, bool is_tree)
{
    int num_output_tiles = ceil(((double)w_data->bShape[0] / (num_total_pim_blocks_)) / num_grfB_);
    int num_input_tiles = ceil((double)w_data->bShape[1] / (double)num_grfA_);
    int num_batch = i_data->bShape[0];
    int zero_row = 1000;

    if (is_tree)
    {
        for (int ch = 0; ch < num_pim_chans_; ch++)
        {
            for (int bg_idx = 0; bg_idx < num_bank_groups_; bg_idx++)
            {
                for (int ba = 0; ba < num_banks_per_bg_; ba++)
                {
                    for (int ca = 0; ca < num_grfA_; ca++)
                    {
                        uint64_t addr = pim_addr_mgr_->addrGen(ch, 0, bg_idx, ba, zero_row, ca);
                        mem_->addTransaction(true, addr, &null_bst_);
                    }
                }
            }
        }
    }

    vector<PIMCmd> pim_cmds;
    if (is_tree)
    {
        int num_jump = ceil((double)num_input_tiles / 2) - 1;
        pim_cmds = PIMCmdGen::getPIMCmds(KernelType::GEMVTREE, num_jump, 0, 0);
    }
    else
    {
        int num_jump_of_even_bank = num_grfB_ * ceil((double)num_input_tiles / 2) - 1;
        int num_jump_of_odd_bank = num_grfB_ * floor(num_input_tiles / 2) - 1;
        pim_cmds =
            PIMCmdGen::getPIMCmds(KernelType::GEMV, 0, num_jump_of_odd_bank, num_jump_of_even_bank);
    }
    setControl(&bst_hab_pim_, true, getToggleCond(), false, true);
    parkIn();
    changePIMMode(dramMode::SB, dramMode::HAB);
    programCrf(pim_cmds);

    for (int j = 0; j < num_output_tiles; j++)
    {
        for (int b = 0; b < num_batch; b++)
        {
            changePIMMode(dramMode::HAB, dramMode::HAB_PIM);  // PC reset.

            int col = num_output_tiles * num_input_tiles / 2 * num_grfA_ * num_grfB_ +
                      (j + b) * num_grfB_;
            if (is_tree)
            {
                for (int i = 0; i < num_input_tiles; i++, col += num_grfB_)
                {
                    computeGemv(i_data, num_input_tiles, num_output_tiles, i, j, b,
                                (i % 2 == 0) ? pimBankType::EVEN_BANK : pimBankType::ODD_BANK);
                    addTransactionAll(true, 1, 0, 0, col, "GRFB_TO_BANK_", &null_bst_, true,
                                      num_grf_);
                    addTransactionAll(false, 0, 0, zero_row, 0, "RESET_GRF_B", &null_bst_, true,
                                      num_grfB_);
                }
            }
            else
            {
                for (int i = 0; i < num_input_tiles; i += 2)
                    computeGemv(i_data, num_input_tiles, num_output_tiles, i, j, b,
                                pimBankType::EVEN_BANK);
                for (int i = 1; i < num_input_tiles; i += 2)
                    computeGemv(i_data, num_input_tiles, num_output_tiles, i, j, b,
                                pimBankType::ODD_BANK);
                addTransactionAll(true, 1, 0, 0, col, "GRFB_TO_BANK_", &null_bst_, true, num_grf_);
            }
            changePIMMode(dramMode::HAB_PIM, dramMode::HAB);  // for grfBReset
        }
    }
    changePIMMode(dramMode::HAB, dramMode::SB);
    parkOut();
    runPIM();
}

void PIMKernel::computeConv(NumpyBurstType* data, unsigned starting_row, int activation_row, int kernel_row, 
                            int k1, int m1, int z_per_pim, unsigned num_working_channels)
{
    unsigned row = starting_row;
    pimBankType pb_type;        
    for (int i = 0; i < z_per_pim; i++) // TODO: Need per_pim GRF_A control for z_per_pim < z_count
    {
        for (int j = 15; j >= 0; j--)
        {     
            for (int ch_idx = 0; ch_idx < num_working_channels; ch_idx++)
            {
                for (int ra_idx = 0; ra_idx < num_pim_ranks_; ra_idx++)
                {   
                    for (int k = 0; k < 2; k++)
                    {
                        // input weights to GRF_A
                        for (int gidx = 0; gidx < 6; gidx++)
                        {
                            string str = "WRIO_TO_GRF_";
                            uint64_t addr = pim_addr_mgr_->addrGen(ch_idx, ra_idx, 0, 0, pim_reg1_ra_, 0x10 + gidx + k*8);

#ifdef NO_STORAGE
                            // Dummy performance tensors contain shape metadata only.
                            // Preserve the weight-load transaction without indexing absent data.
                            mem_->addTransaction(true, addr, str, &null_bst_);
#else
                            mem_->addTransaction(true, addr, str, &data->getBurst(64*k1 + 16*m1 + j, i*4 + k*2 + gidx/3, kernel_row, gidx%3));
#endif
                        }
                    }
                }
            }
            addBarrier(num_working_channels);

            for (int k = 0; k < 2; k++)
            {       
                pb_type = (k == 0) ? pimBankType::EVEN_BANK : pimBankType::ODD_BANK;    
                
                for (int c_idx = 18; c_idx >= 16; c_idx--)
                {
                    addTransactionAll(false, (int)pb_type, 0, row, c_idx, "MACX_", &null_bst_, true, num_grfB_-2, num_working_channels);
                }

                for (int c_idx = 2; c_idx >= 0; c_idx--)
                {
                    addTransactionAll(false, (int)pb_type, 0, row, c_idx, "MACX_", &null_bst_, true, num_grfB_-2, num_working_channels);
                }
            }
            addTransactionAll(false, 0, 0, row, 0, "REDUCE_", &null_bst_, true, 1, num_working_channels);
            addTransactionAll(true, 0, 0, pim_reg1_ra_, 0x0, "RESET_GRF_B_", &bst_rst_grf_, true, 1, num_working_channels);
        }
        row++;
    }
}

void PIMKernel::computeGemv(NumpyBurstType* data, int num_input_tiles, int num_output_tiles,
                            int inputTile, int outputTile, int batchIdx, pimBankType pb_type)
{
    for (int ch_idx = 0; ch_idx < num_pim_chans_; ch_idx++)
    {
        for (int ra_idx = 0; ra_idx < num_pim_ranks_; ra_idx++)
        {
            // input upload to GRF
            for (int gidx = 0; gidx < num_grfA_; gidx++)
            {
                string str = "WRIO_TO_GRF_";
                uint64_t addr =
                    pim_addr_mgr_->addrGen(ch_idx, ra_idx, 0, 1, pim_reg1_ra_, 0x10 + gidx);
                int input_idx =
                    batchIdx * num_grfA_ * num_input_tiles + inputTile * num_grfA_ + gidx;
                mem_->addTransaction(true, addr, str, &data->bData[input_idx]);
            }
            mem_->addBarrier(ch_idx);
        }
    }

    unsigned row = 0;
    unsigned col = (num_grfA_ * num_grfB_) * (inputTile / 2 + outputTile * num_input_tiles / 2);

    for (int c_idx = 0; c_idx < 64; c_idx += 8)
        addTransactionAll(false, (int)pb_type, 0, row, col + c_idx, "MAC_", &null_bst_, true,
                          num_grfA_);
}

void PIMKernel::readResult(BurstType* resultBst, pimBankType pb_type, int output_dim,
                           uint64_t base_addr, unsigned starting_row, unsigned starting_col)
{
    int ch_idx = 0;
    int ra_idx = 0;
    int bg_idx = 0;
    int bank_idx = 0;
    int bank_offset = (int)pb_type % 2;
    uint64_t addr;

    for (int x = 0; x < output_dim; x += num_grf_)
    {
        unsigned row = starting_row;
        unsigned col = starting_col;

        for (int grf_idx = 0; grf_idx < num_grf_; grf_idx++)
        {
            addr = pim_addr_mgr_->addrGenSafe(ch_idx, ra_idx, bg_idx + bank_offset, bank_idx, row,
                                              col);
            mem_->addTransaction(false, base_addr + addr, "output", &resultBst[x + grf_idx]);
            col++;
        }
        changeBank(pb_type, ch_idx, ra_idx, bg_idx, bank_idx, starting_row, starting_col, row, col);
    }
}

void PIMKernel::readResultConv(BurstType* resultBst, NumpyBurstType* result,
                               unsigned starting_row, unsigned ending_row, unsigned unused_channels)
{
    if (result->bShape.size() != 3)
        throw std::invalid_argument("CONV result must have three packed dimensions");
    const auto tensor = describeConvTensor(result->bShape[0] * 16, result->bShape[1],
                                            result->bShape[2], starting_row);
    if (tensor.end_row != ending_row || tensor.active_channels != num_pim_chans_ - unused_channels)
        throw std::invalid_argument("CONV result row/channel allocation disagrees with shape");
    readConvTensor(tensor, resultBst);
}

void PIMKernel::executeEltwise(int dim, pimBankType pb_type, KernelType ktype, int input0_row,
                               int result_row, int input1_row)
{
    int num_tile = dim / (num_banks_ * num_pim_chans_ * num_pim_ranks_ * num_grf_);
    int num_jump_to_be_taken = num_tile - 1;
    vector<PIMCmd> pim_cmds = PIMCmdGen::getPIMCmds(ktype, num_jump_to_be_taken, 0, 0);

    setControl(&bst_hab_pim_, true, getToggleCond(pb_type), false, false);
    setControl(&bst_hab_, false, getToggleCond(pb_type), false, false);

    parkIn();
    changePIMMode(dramMode::SB, dramMode::HAB);
    programCrf(pim_cmds);
    changePIMMode(dramMode::HAB, dramMode::HAB_PIM);

    if (ktype == KernelType::ADD || ktype == KernelType::MUL)
        computeAddOrMul(num_tile, input0_row, result_row, input1_row);
    else if (ktype == KernelType::RELU)
        computeRelu(num_tile, input0_row, result_row);
    /*
       else if (ktype == KernelType::BN)
       computeBn(num_tile, input0_row, result_row);
     */

    changePIMMode(dramMode::HAB_PIM, dramMode::HAB);
    changePIMMode(dramMode::HAB, dramMode::SB);
    parkOut();
}

void PIMKernel::computeAddOrMul(int num_tile, int input0_row, int result_row, int input1_row)
{
    for (int i = 0; i < num_tile; i++)
    {
        int c = num_grf_ * i;
        for (int b = 0; b < 2; b++)  // for even/odd banks, respectively
        {
            addTransactionAll(false, b, 0, input0_row, c, "BANK_TO_GRF_", &null_bst_, true,
                              num_grf_);
            addTransactionAll(false, b, 0, input1_row, c, "ADD", &null_bst_, true, num_grf_);
            addTransactionAll(true, b, 0, result_row, c, "GRF_TO_BANK", &null_bst_, true, num_grf_);
        }
    }
}

/*
void PIMKernel::computeBn(int num_tile, int input0_row, int result_row)
{
    for (int ch_idx = 0; ch_idx < num_pim_chans_; ch_idx++)
    {
        for (int ra_idx = 0; ra_idx < num_pim_ranks_; ra_idx++)
        {
            int srf_bst_num = (input0_row != result_row)? (ch_idx * num_pim_ranks_ + ra_idx) : 0;
            mem_->addTransaction(true, pim_addr_mgr_->addrGen(ch_idx, ra_idx, 0, 0, pim_reg1_ra_,
                                       0x1), &srf_bst_[srf_bst_num]);
        }
    }
    addBarrier();

    if (input0_row != result_row)
        input0_row = result_row = 0;
    for (int i = 0; i < num_tile; i++)
    {
        for (int b = 0; b < 2; b++) // for even/ddd banks, respectively
        {
            addTransactionAll(false, b, 0, input0_row, num_grf_ * i, "MAD1", &null_bst_,
                              true, num_grf_);
            addTransactionAll(false, b, 0, input0_row, num_grf_ * i, "MAD2", &null_bst_,
                              true, num_grf_);
            addTransactionAll(true , b, 0, result_row, num_grf_ * i, "GRF_TO_BANK", &null_bst_,
                              true, num_grf_);
        }
    }
}
*/

void PIMKernel::computeRelu(int num_tile, int input0_row, int result_row)
{
    for (int i = 0; i < num_tile; i++)
    {
        int c = num_grf_ * i;
        addTransactionAll(false, 0, 0, input0_row, c, "FILL&ReLU", &null_bst_, true, num_grf_);
        addTransactionAll(true, 0, 0, result_row, c, "GRF_A_TO_EVEN_BANK", &null_bst_, true,
                          num_grf_);
        addTransactionAll(false, 1, 0, input0_row, c, "FILL&ReLU", &null_bst_, true, num_grf_);
        addTransactionAll(true, 1, 0, result_row, c, "GRF_B_TO_ODD_BANK", &null_bst_, true,
                          num_grf_);
    }
}

void PIMKernel::readData(BurstType* bst_data, size_t bst_cnt, unsigned starting_row,
                         unsigned starting_col)
{
    uint64_t init_addr = pim_addr_mgr_->addrGenSafe(0, 0, 0, 0, starting_row, starting_col);

    for (uint64_t addr = init_addr, i = 0; i < bst_cnt; addr += transaction_size_, i++)
    {
        mem_->addTransaction(false, addr, &bst_data[i]);
    }
}

void PIMKernel::adderTree(BurstType* result, int output_dim, int num_tile, int step, fp16* temp)
{
    if (num_tile == 1)
        return;

    int iter = num_tile / 2;
    if (step == 0)
    {
        for (int i = 0; i < iter; i++)
        {
            temp[i] = result[2 * i * output_dim].fp16AdderTree() +
                      result[(2 * i + 1) * output_dim].fp16AdderTree();
        }
    }
    else
    {
        for (int i = 0; i < iter; i++) temp[i] = temp[i * 2] + temp[i * 2 + 1];

        if (num_tile % 2 == 1)
            temp[iter] = temp[num_tile];
    }

    adderTree(result, output_dim, ceil(double(num_tile) / (double)2), step + 1, temp);

    return;
}
