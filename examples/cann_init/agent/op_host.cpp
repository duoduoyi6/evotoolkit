


#include "softmax_custom_tiling.h"
#include "register/op_def_registry.h"


namespace optiling {
const uint32_t BLOCK_DIM = 32;
const uint32_t TILE_LENGTH = 8192;
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{

  SoftmaxCustomTilingData tiling;
  const gert::StorageShape* input_shape = context->GetInputShape(0);
  
  // Extract shape dimensions for 2D tensor
  uint32_t nRows = input_shape->GetStorageShape().GetDim(0);
  uint32_t nCols = input_shape->GetStorageShape().GetDim(1);
  
  context->SetBlockDim(BLOCK_DIM);
  
  // Calculate rows per core: (n_rows + n_cores - 1) // n_cores
  uint32_t rowsPerCore = (nRows + BLOCK_DIM - 1) / BLOCK_DIM;
  
  // Set tiling parameters from host logic
  tiling.set_rowsPerCore(rowsPerCore);
  tiling.set_tileLength(TILE_LENGTH);
  tiling.set_tileStride(TILE_LENGTH);  // Contiguous tiles
  
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
  
  size_t *currentWorkspace = context->GetWorkspaceSizes(1);
  currentWorkspace[0] = 0;

  return ge::GRAPH_SUCCESS;
}
}


namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x1_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x1_shape;
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
const auto inputDataType = context->GetInputDataType(0);
context->SetOutputDataType(0, inputDataType);
return ge::GRAPH_SUCCESS;
}
}


namespace ops {
class SoftmaxCustom : public OpDef {
public:
    explicit SoftmaxCustom(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");

    }
};

OP_ADD(SoftmaxCustom);
}


