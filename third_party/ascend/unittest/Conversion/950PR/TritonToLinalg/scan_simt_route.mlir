// RUN: triton-opt %s --triton-to-linalg='compile-on-910-95=true' --split-input-file | FileCheck %s --check-prefixes=ON-CHECK-LABEL,ON-CHECK-SAME
// RUN: triton-opt %s --triton-to-linalg='compile-on-910-95=false' --split-input-file | FileCheck %s --check-prefixes=OFF-CHECK-LABEL,OFF-CHECK-SAME

// isSimtScan() decides which tt.scan ops are routed to the SIMT scan
// templates; the observable signal is the converted func.func carrying
// parallel_mode = "mix_simd_simt" (vs "simd").
//
// Routed:
//   - cumsum (single arith.addf/arith.addi body) collapsed to 1-D
//   - >=16-bit cumprod (single arith.mulf/arith.muli body) collapsed to 1-D
//   - >=16-bit cumprod scanning the innermost axis of any rank (the last-axis
//     2D/3D templates are SIMT chain kernels; their async_invoke entries fault
//     in a pure SIMD kernel)
// Not routed (stay SIMD):
//   - 8-bit cumprod (scalar path in the template library)
//   - cumprod on a non-innermost axis
//   - multi-dim cumsum (only the 1-D collapse is SIMT)
//   - combine bodies that are not a single add or mul

// ON-CHECK-LABEL: func.func @cumsum_1d_f32
// ON-CHECK-SAME: parallel_mode = "mix_simd_simt"
// OFF-CHECK-LABEL: func.func @cumsum_1d_f32
// OFF-CHECK-SAME: parallel_mode = "simd"
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @cumsum_1d_f32(%arg0: tensor<1024xf32>) -> tensor<1024xf32> {
    %0 = "tt.scan"(%arg0) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %1 = arith.addf %a, %b : f32
      tt.scan.return %1 : f32
    }) : (tensor<1024xf32>) -> tensor<1024xf32>
    tt.return %0 : tensor<1024xf32>
  }
}

// -----

// ON-CHECK-LABEL: func.func @cumsum_1d_i32
// ON-CHECK-SAME: parallel_mode = "mix_simd_simt"
// OFF-CHECK-LABEL: func.func @cumsum_1d_i32
// OFF-CHECK-SAME: parallel_mode = "simd"
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @cumsum_1d_i32(%arg0: tensor<1024xi32>) -> tensor<1024xi32> {
    %0 = "tt.scan"(%arg0) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i32, %b: i32):
      %1 = arith.addi %a, %b : i32
      tt.scan.return %1 : i32
    }) : (tensor<1024xi32>) -> tensor<1024xi32>
    tt.return %0 : tensor<1024xi32>
  }
}

// -----

// ON-CHECK-LABEL: func.func @cumprod_1d_f32
// ON-CHECK-SAME: parallel_mode = "mix_simd_simt"
// OFF-CHECK-LABEL: func.func @cumprod_1d_f32
// OFF-CHECK-SAME: parallel_mode = "simd"
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @cumprod_1d_f32(%arg0: tensor<1024xf32>) -> tensor<1024xf32> {
    %0 = "tt.scan"(%arg0) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %1 = arith.mulf %a, %b : f32
      tt.scan.return %1 : f32
    }) : (tensor<1024xf32>) -> tensor<1024xf32>
    tt.return %0 : tensor<1024xf32>
  }
}

// -----

// >=16-bit cumprod along the innermost axis of a 2-D tensor: routed to the
// SIMT chain kernels.
// ON-CHECK-LABEL: func.func @cumprod_2d_innermost_f32
// ON-CHECK-SAME: parallel_mode = "mix_simd_simt"
// OFF-CHECK-LABEL: func.func @cumprod_2d_innermost_f32
// OFF-CHECK-SAME: parallel_mode = "simd"
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @cumprod_2d_innermost_f32(%arg0: tensor<8x128xf32>) -> tensor<8x128xf32> {
    %0 = "tt.scan"(%arg0) <{axis = 1 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %1 = arith.mulf %a, %b : f32
      tt.scan.return %1 : f32
    }) : (tensor<8x128xf32>) -> tensor<8x128xf32>
    tt.return %0 : tensor<8x128xf32>
  }
}

// -----

// >=16-bit cumprod along the innermost axis of a 3-D tensor: routed.
// ON-CHECK-LABEL: func.func @cumprod_3d_innermost_f32
// ON-CHECK-SAME: parallel_mode = "mix_simd_simt"
// OFF-CHECK-LABEL: func.func @cumprod_3d_innermost_f32
// OFF-CHECK-SAME: parallel_mode = "simd"
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @cumprod_3d_innermost_f32(%arg0: tensor<2x4x256xf32>) -> tensor<2x4x256xf32> {
    %0 = "tt.scan"(%arg0) <{axis = 2 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %1 = arith.mulf %a, %b : f32
      tt.scan.return %1 : f32
    }) : (tensor<2x4x256xf32>) -> tensor<2x4x256xf32>
    tt.return %0 : tensor<2x4x256xf32>
  }
}

// -----

// bf16 cumprod (16-bit) is routed as well.
// ON-CHECK-LABEL: func.func @cumprod_1d_bf16
// ON-CHECK-SAME: parallel_mode = "mix_simd_simt"
// OFF-CHECK-LABEL: func.func @cumprod_1d_bf16
// OFF-CHECK-SAME: parallel_mode = "simd"
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @cumprod_1d_bf16(%arg0: tensor<1024xbf16>) -> tensor<1024xbf16> {
    %0 = "tt.scan"(%arg0) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: bf16, %b: bf16):
      %1 = arith.mulf %a, %b : bf16
      tt.scan.return %1 : bf16
    }) : (tensor<1024xbf16>) -> tensor<1024xbf16>
    tt.return %0 : tensor<1024xbf16>
  }
}

// -----

// 8-bit cumprod stays on the scalar SIMD path: the <16-bit guard.
// ON-CHECK-LABEL: func.func @cumprod_1d_i8
// ON-CHECK-SAME: parallel_mode = "simd"
// OFF-CHECK-LABEL: func.func @cumprod_1d_i8
// OFF-CHECK-SAME: parallel_mode = "simd"
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @cumprod_1d_i8(%arg0: tensor<1024xi8>) -> tensor<1024xi8> {
    %0 = "tt.scan"(%arg0) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i8, %b: i8):
      %1 = arith.muli %a, %b : i8
      tt.scan.return %1 : i8
    }) : (tensor<1024xi8>) -> tensor<1024xi8>
    tt.return %0 : tensor<1024xi8>
  }
}

// -----

// cumprod on a NON-innermost axis stays SIMD (the 2D dim0 template is SIMD).
// ON-CHECK-LABEL: func.func @cumprod_2d_outer_f32
// ON-CHECK-SAME: parallel_mode = "simd"
// OFF-CHECK-LABEL: func.func @cumprod_2d_outer_f32
// OFF-CHECK-SAME: parallel_mode = "simd"
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @cumprod_2d_outer_f32(%arg0: tensor<128x8xf32>) -> tensor<128x8xf32> {
    %0 = "tt.scan"(%arg0) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %1 = arith.mulf %a, %b : f32
      tt.scan.return %1 : f32
    }) : (tensor<128x8xf32>) -> tensor<128x8xf32>
    tt.return %0 : tensor<128x8xf32>
  }
}

// -----

// Multi-dim cumsum stays SIMD: only the 1-D collapse is SIMT for cumsum.
// ON-CHECK-LABEL: func.func @cumsum_2d_f32
// ON-CHECK-SAME: parallel_mode = "simd"
// OFF-CHECK-LABEL: func.func @cumsum_2d_f32
// OFF-CHECK-SAME: parallel_mode = "simd"
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @cumsum_2d_f32(%arg0: tensor<8x128xf32>) -> tensor<8x128xf32> {
    %0 = "tt.scan"(%arg0) <{axis = 1 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %1 = arith.addf %a, %b : f32
      tt.scan.return %1 : f32
    }) : (tensor<8x128xf32>) -> tensor<8x128xf32>
    tt.return %0 : tensor<8x128xf32>
  }
}

// -----

// A combine body whose yielded value is fed by more than one op is neither a
// plain cumsum nor a plain cumprod: stays SIMD.
// ON-CHECK-LABEL: func.func @scan_compound_body
// ON-CHECK-SAME: parallel_mode = "simd"
// OFF-CHECK-LABEL: func.func @scan_compound_body
// OFF-CHECK-SAME: parallel_mode = "simd"
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @scan_compound_body(%arg0: tensor<1024xf32>) -> tensor<1024xf32> {
    %0 = "tt.scan"(%arg0) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %1 = arith.mulf %a, %b : f32
      %2 = arith.addf %1, %b : f32
      tt.scan.return %2 : f32
    }) : (tensor<1024xf32>) -> tensor<1024xf32>
    tt.return %0 : tensor<1024xf32>
  }
}
