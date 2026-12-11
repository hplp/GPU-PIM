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

#ifndef __PIM_CMD_HPP__
#define __PIM_CMD_HPP__

#include <bitset>
#include <cstdint>  // Needed it for newer GCC version
#include <iostream>
#include <sstream>
#include <string>
#include <stdexcept>

using namespace std;

namespace DRAMSim
{
enum class PIMCmdType
{
    NOP,
    ADD,
    MUL,
    MAC,
    MACX,
    MAD,
    REDUCE,
    MAX,
    MOV,
    FILL,
    NOM1,
    NOM2,
    REV1,
    REV2,
    JUMP,
    EXIT
};

enum class PIMOpdType
{
    A_OUT,
    M_OUT,
    EVEN_BANK,
    ODD_BANK,
    GRF_A,
    GRF_B,
    GRF_C,
    SRF_M,
    SRF_A
};

// Explicit column-derived indexing; LEGACY leaves existing isAuto/grfFull behavior intact.
enum class PIMIndexMode
{
    LEGACY = 0,
    PAIR_EVEN = 1, // 0,1 -> 0; ...; 16,17 -> 8
    PAIR_ODD = 2,  // 1,2 -> 1; ...; 17,18 -> 9; boundary columns excluded
    SEGMENTED = 3 // 0..7 -> 0..7; 16..23 -> 8..15 (writeback or register operands)
};

class PIMCmd
{
  public:
    PIMCmdType type_;
    PIMOpdType dst_;
    PIMOpdType src0_;
    PIMOpdType src1_;
    PIMOpdType src2_;
    int loopCounterIdx_;
    int loopCount_;
    int loopOffset_;
    int isAuto_;
    int dstIdx_;
    int src0Idx_;
    int src1Idx_;
    int isRelu_;
    int grfFull_;
    int direction_;
    // Shared positions for FILL/MOV/ADD/MUL/MAX; major operand/control fields stay fixed.
    static constexpr unsigned indexModeShift = 17;
    static constexpr unsigned indexModeWidth = 2;
    static constexpr unsigned reluShift = 20;
    PIMIndexMode indexMode_ = PIMIndexMode::LEGACY;

    static unsigned columnGrfIndex(unsigned column, PIMIndexMode mode)
    {
        if (column >= 32)
            throw std::invalid_argument("Column indexing requires columns 0..31");
        const unsigned local = column % 16;
        const unsigned base = 8 * (column / 16);
        switch (mode)
        {
            case PIMIndexMode::PAIR_EVEN:
                return base + local / 2;
            case PIMIndexMode::PAIR_ODD:
                if (local >= 1 && local <= 14) return base + (local + 1) / 2;
                break;
            case PIMIndexMode::SEGMENTED:
                if (local < 8) return base + local;
                break;
            default:
                break;
        }
        throw std::invalid_argument("Column is outside the selected indexing mode's domain");
    }

    PIMCmd()
        : type_(PIMCmdType::NOP),
          dst_(PIMOpdType::A_OUT),
          src0_(PIMOpdType::A_OUT),
          src1_(PIMOpdType::A_OUT),
          src2_(PIMOpdType::A_OUT),
          loopCounterIdx_(0),
          loopCount_(0),
          loopOffset_(0),
          isAuto_(0),
          dstIdx_(0),
          src0Idx_(0),
          src1Idx_(0),
          isRelu_(0),
          grfFull_(0)
    {
    }

    // NOP, CTRL
    PIMCmd(PIMCmdType type, int loop_count, int grf_full = 0)
        : type_(type),
          dst_(PIMOpdType::A_OUT),
          src0_(PIMOpdType::A_OUT),
          src1_(PIMOpdType::A_OUT),
          src2_(PIMOpdType::A_OUT),
          loopCounterIdx_(0),
          loopCount_(loop_count),
          loopOffset_(0),
          isAuto_(0),
          dstIdx_(0),
          src0Idx_(0),
          src1Idx_(0),
          isRelu_(0),
          grfFull_(grf_full)
    {
    }

    // JUMP
    PIMCmd(PIMCmdType type, int loop_count, int loop_offset, int loop_counter_idx)
        : type_(type),
          dst_(PIMOpdType::A_OUT),
          src0_(PIMOpdType::A_OUT),
          src1_(PIMOpdType::A_OUT),
          src2_(PIMOpdType::A_OUT),
          loopCounterIdx_(loop_counter_idx),
          loopCount_(loop_count),
          loopOffset_(loop_offset),
          isAuto_(0),
          dstIdx_(0),
          src0Idx_(0),
          src1Idx_(0),
          isRelu_(0),
          grfFull_(0)
    {
    }

    // NOM
    PIMCmd(PIMCmdType type, int direction, int is_auto, int dst_idx, int src0_idx)
        : type_(type),
          dst_(PIMOpdType::A_OUT),
          src0_(PIMOpdType::A_OUT),
          src1_(PIMOpdType::A_OUT),
          src2_(PIMOpdType::A_OUT),
          loopCounterIdx_(0),
          loopCount_(0),
          loopOffset_(0),
          isAuto_(is_auto),
          dstIdx_(dst_idx),
          src0Idx_(src0_idx),
          src1Idx_(0),
          isRelu_(0),
          grfFull_(0),
          direction_(direction)
    {
    }

    PIMCmd(PIMCmdType type, PIMOpdType dst, PIMOpdType src0, int loop_count, int is_auto, int dst_idx = 0,
           int src0_idx = 0, int src1_idx = 0, int is_relu = 0, int grf_full = 0)
        : type_(type),
          dst_(dst),
          src0_(src0),
          src1_(PIMOpdType::A_OUT),
          src2_(PIMOpdType::A_OUT),
          loopCounterIdx_(0),
          loopCount_(loop_count),
          loopOffset_(0),
          isAuto_(is_auto),
          dstIdx_(dst_idx),
          src0Idx_(src0_idx),
          src1Idx_(src1_idx),
          isRelu_(is_relu),
          grfFull_(grf_full)
    {
    }

    // REDUCE
    PIMCmd(PIMCmdType type, PIMOpdType dst, PIMOpdType src0, int loop_counter_idx) // TODO: Fit this to some category (can fit with FILL, MOV)
        : type_(type),
          dst_(dst),
          src0_(src0),
          src1_(PIMOpdType::A_OUT),
          src2_(PIMOpdType::A_OUT),
          loopCounterIdx_(loop_counter_idx),
          loopCount_(0),
          loopOffset_(0),
          isAuto_(0),
          dstIdx_(0),
          src0Idx_(0),
          src1Idx_(0),
          isRelu_(0),
          grfFull_(0)
    {
    }

    PIMCmd(PIMCmdType type, PIMOpdType dst, PIMOpdType src0, PIMOpdType src1, int is_auto = 0,
           int dst_idx = 0, int src0_idx = 0, int src1_idx = 0, int grf_full = 0)
        : type_(type),
          dst_(dst),
          src0_(src0),
          src1_(src1),
          src2_(PIMOpdType::A_OUT),
          loopCounterIdx_(0),
          loopCount_(0),
          loopOffset_(0),
          isAuto_(is_auto),
          dstIdx_(dst_idx),
          src0Idx_(src0_idx),
          src1Idx_(src1_idx),
          isRelu_(0),
          grfFull_(grf_full)
    {
    }

    PIMCmd(PIMCmdType type, PIMOpdType dst, PIMOpdType src0, PIMOpdType src1, PIMOpdType src2,
           int is_auto = 0, int dst_idx = 0, int src0_idx = 0, int src1_idx = 0, int grf_full = 0)
        : type_(type),
          dst_(dst),
          src0_(src0),
          src1_(src1),
          src2_(src2),
          loopCounterIdx_(0),
          loopCount_(0),
          loopOffset_(0),
          isAuto_(is_auto),
          dstIdx_(dst_idx),
          src0Idx_(src0_idx),
          src1Idx_(src1_idx),
          isRelu_(0),
          grfFull_(grf_full)
    {
    }

    uint32_t bitmask(int bit) const
    {
        return (1 << bit) - 1;
    }

    uint32_t toBit(uint32_t val, int bit_len, int bit_pos) const
    {
        return ((val & bitmask(bit_len)) << bit_pos);
    }
    uint32_t fromBit(uint32_t val, int bit_len, int bit_pos) const
    {
        return ((val >> bit_pos) & bitmask(bit_len));
    }

    std::string opdToStr(PIMOpdType opd, int idx = 0) const
    {
        switch (opd)
        {
            case PIMOpdType::A_OUT:
                return "A_OUT";
            case PIMOpdType::M_OUT:
                return "M_OUT";
            case PIMOpdType::EVEN_BANK:
                return "EVEN_BANK";
            case PIMOpdType::ODD_BANK:
                return "ODD_BANK";
            case PIMOpdType::GRF_A:
                return "GRF_A[" + to_string(idx) + "]";
            case PIMOpdType::GRF_B:
                return "GRF_B[" + to_string(idx) + "]";
            case PIMOpdType::GRF_C:
                return "GRF_C[" + to_string(idx) + "]";
            case PIMOpdType::SRF_M:
                return "SRF_M[" + to_string(idx) + "]";
            case PIMOpdType::SRF_A:
                return "SRF_A[" + to_string(idx) + "]";
            default:
                return "NOT_DEFINED";
        }
    }

    std::string cmdToStr(PIMCmdType type) const
    {
        switch (type_)
        {
            case PIMCmdType::EXIT:
                return "EXIT";
            case PIMCmdType::NOP:
                return "NOP";
            case PIMCmdType::JUMP:
                return "JUMP";
            case PIMCmdType::REDUCE:
                return "REDUCE";
            case PIMCmdType::FILL:
                return "FILL";
            case PIMCmdType::MOV:
                return "MOV";
            case PIMCmdType::MAX:
                return "MAX";
            case PIMCmdType::ADD:
                return "ADD";
            case PIMCmdType::MUL:
                return "MUL";
            case PIMCmdType::MAC:
                return "MAC";
            case PIMCmdType::MACX:
                return "MACX";
            case PIMCmdType::MAD:
                return "MAD";
            case PIMCmdType::NOM1:
                return "NOM1";
            case PIMCmdType::NOM2:
                return "NOM2";
            default:
                return "NOT_DEFINED";
        }
    }

    void fromInt(uint32_t val);
    void validationCheck() const;
    uint32_t toInt() const;
    std::string toStr() const;
};

bool operator==(const PIMCmd& lhs, const PIMCmd& rhs);
bool operator!=(const PIMCmd& lhs, const PIMCmd& rhs);

}  // namespace DRAMSim
#endif