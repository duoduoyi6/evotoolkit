
#include "kernel_operator.h"

class KernelSoftmax {
private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outQueue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sharedBuf;
    AscendC::GlobalTensor<float> inputGm;
    AscendC::GlobalTensor<float> outputGm;
    uint32_t tileLength;
    uint32_t rowsPerCore;
    uint32_t tileStride;

public:
    __aicore__ inline KernelSoftmax() {}
    
    __aicore__ inline void Init(GM_ADDR input_ptr, GM_ADDR output_ptr, uint32_t tileLength, 
                                uint32_t rowsPerCore, uint32_t tileStride)
    {
        this->tileLength = tileLength;
        this->rowsPerCore = rowsPerCore;
        this->tileStride = tileStride;

        // Calculate starting offset for this core
        uint32_t blockIdx = AscendC::GetBlockIdx();
        uint32_t rowStart = blockIdx * rowsPerCore;
        
        // Each row has 2 tiles of tileLength elements each
        // Total elements per core = rowsPerCore * 2 * tileLength
        uint32_t elementsPerRow = 2 * tileLength;
        uint32_t totalElements = rowsPerCore * elementsPerRow;
        
        // Calculate starting address for this core's data
        uint32_t startOffset = rowStart * elementsPerRow;
        
        // Set global buffers for input and output
        inputGm.SetGlobalBuffer((__gm__ float *)input_ptr + startOffset, totalElements);
        outputGm.SetGlobalBuffer((__gm__ float *)output_ptr + startOffset, totalElements);

        // Initialize pipe buffers
        // inQueue: input tile buffer (used in copyin)
        pipe.InitBuffer(inQueue, 1, tileLength * sizeof(float));
        
        // outQueue: exponential/output buffer (used in copyout)
        pipe.InitBuffer(outQueue, 1, tileLength * sizeof(float));
        
        // sharedBuf: reduction workspace (used in compute)
        pipe.InitBuffer(sharedBuf, tileLength * sizeof(float));
    }
    
    __aicore__ inline void Process()
    {
        // Main processing loop over rows assigned to this core
        for (uint32_t rowIdx = 0; rowIdx < rowsPerCore; ++rowIdx) {
            ProcessRow(rowIdx);
        }
    }
    
private:
    __aicore__ inline void ProcessRow(uint32_t rowIdx)
    {
        float rowMax = -1e38f;  // Replaced INFINITY with safe minimum value
        float rowSum = 0.0f;
        
        // PASS 1: Compute row maximum across 2 tiles
        for (uint32_t tileIdx = 0; tileIdx < 2; ++tileIdx) {
            CopyInForPass1(rowIdx, tileIdx);
            ComputeForPass1(rowMax);
        }
        
        // PASS 2: Compute sum of exponentials across 2 tiles
        for (uint32_t tileIdx = 0; tileIdx < 2; ++tileIdx) {
            CopyInForPass2(rowIdx, tileIdx);
            ComputeForPass2(rowMax, rowSum);
        }
        
        // PASS 3: Normalize and output 2 tiles
        for (uint32_t tileIdx = 0; tileIdx < 2; ++tileIdx) {
            CopyInForPass3(rowIdx, tileIdx);
            ComputeForPass3(rowMax, rowSum, rowIdx, tileIdx);
            CopyOutForPass3(rowIdx, tileIdx);
        }
    }
    
    __aicore__ inline void CopyInForPass1(uint32_t rowIdx, uint32_t tileIdx)
    {
        uint32_t tileOffset = CalculateTileOffset(rowIdx, tileIdx);
        AscendC::LocalTensor<float> inputLocal = inQueue.AllocTensor<float>();
        AscendC::DataCopy(inputLocal, inputGm[tileOffset], tileLength);
        inQueue.EnQue(inputLocal);
    }
    
    __aicore__ inline void ComputeForPass1(float &rowMax)
    {
        AscendC::LocalTensor<float> inputLocal = inQueue.DeQue<float>();
        AscendC::LocalTensor<float> sharedLocal = sharedBuf.Get<float>();
        
        // Compute tile maximum
        AscendC::ReduceMax(sharedLocal, inputLocal, sharedLocal, tileLength);
        float tileMax = sharedLocal.GetValue(0);
        
        // Update row maximum
        if (tileMax > rowMax) {
            rowMax = tileMax;
        }
        
        inQueue.FreeTensor(inputLocal);
    }
    
    __aicore__ inline void CopyInForPass2(uint32_t rowIdx, uint32_t tileIdx)
    {
        uint32_t tileOffset = CalculateTileOffset(rowIdx, tileIdx);
        AscendC::LocalTensor<float> inputLocal = inQueue.AllocTensor<float>();
        AscendC::DataCopy(inputLocal, inputGm[tileOffset], tileLength);
        inQueue.EnQue(inputLocal);
    }
    
    __aicore__ inline void ComputeForPass2(float rowMax, float &rowSum)
    {
        AscendC::LocalTensor<float> inputLocal = inQueue.DeQue<float>();
        AscendC::LocalTensor<float> expLocal = outQueue.AllocTensor<float>();
        AscendC::LocalTensor<float> sharedLocal = sharedBuf.Get<float>();
        
        // Subtract row max for numerical stability
        AscendC::Adds(expLocal, inputLocal, -rowMax, tileLength);
        
        // Compute exponentials
        AscendC::Exp(expLocal, expLocal, tileLength);
        
        // Compute sum of exponentials in this tile
        AscendC::ReduceSum(sharedLocal, expLocal, sharedLocal, tileLength);
        float tileSum = sharedLocal.GetValue(0);
        
        // Accumulate to row sum
        rowSum += tileSum;
        
        outQueue.FreeTensor(expLocal);
        inQueue.FreeTensor(inputLocal);
    }
    
    __aicore__ inline void CopyInForPass3(uint32_t rowIdx, uint32_t tileIdx)
    {
        uint32_t tileOffset = CalculateTileOffset(rowIdx, tileIdx);
        AscendC::LocalTensor<float> inputLocal = inQueue.AllocTensor<float>();
        AscendC::DataCopy(inputLocal, inputGm[tileOffset], tileLength);
        inQueue.EnQue(inputLocal);
    }
    
    __aicore__ inline void ComputeForPass3(float rowMax, float rowSum, uint32_t rowIdx, uint32_t tileIdx)
    {
        AscendC::LocalTensor<float> inputLocal = inQueue.DeQue<float>();
        AscendC::LocalTensor<float> expLocal = outQueue.AllocTensor<float>();
        AscendC::LocalTensor<float> sharedLocal = sharedBuf.Get<float>();
        
        // Subtract row max and compute exponentials
        AscendC::Adds(expLocal, inputLocal, -rowMax, tileLength);
        AscendC::Exp(expLocal, expLocal, tileLength);
        
        // Normalize by row sum using scalar division
        float reciprocalSum = 1.0f / rowSum;  // Fixed: use scalar division instead of tensor reciprocal
        AscendC::Muls(expLocal, expLocal, reciprocalSum, tileLength);
        
        // Enqueue result for copyout
        outQueue.EnQue(expLocal);
        
        inQueue.FreeTensor(inputLocal);
    }
    
    __aicore__ inline void CopyOutForPass3(uint32_t rowIdx, uint32_t tileIdx)
    {
        uint32_t tileOffset = CalculateTileOffset(rowIdx, tileIdx);
        AscendC::LocalTensor<float> outputLocal = outQueue.DeQue<float>();
        AscendC::DataCopy(outputGm[tileOffset], outputLocal, tileLength);
        outQueue.FreeTensor(outputLocal);
    }
    
    __aicore__ inline uint32_t CalculateTileOffset(uint32_t rowIdx, uint32_t tileIdx)
    {
        return (rowIdx * 2 * tileLength) + (tileIdx * tileStride);
    }
};

extern "C" __global__ __aicore__ void softmax_custom(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    KernelSoftmax op;
    op.Init(x, y, tiling_data.tileLength, tiling_data.rowsPerCore, tiling_data.tileStride);
    op.Process();
}
