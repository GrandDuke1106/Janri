// C++20 libtorch (<torch/torch.h>) unity translation unit for Janri v1 & v2.
// Split into modular headers/inlines while retaining a single TU for zero cross-TU overhead:
//   - bridge_common.hpp    : common headers, TorchEngineImpl struct, lifecycle/weight/optim FFI
//   - v1_spatial_graph.inl : standalone Janri v1 Spatial-Graph Transformer + V1 train/infer FFI
//   - v2_ftt_model.inl     : Janri v2 FTT / Q_oracle / RingPool / Muon+AdamW model implementation
//   - v2_ftt_ffi.inl       : Janri v2 FTT extern "C" FFI entry points

#include "bridge_common.hpp"
#include "v1_spatial_graph.inl"
#include "v2_ftt_model.inl"
#include "v2_ftt_ffi.inl"
