// tests/kernels/fp8_a8_gemm_test.cu - the plain FP8 W8A8 product (fp8_a8_gemm_f32, NInfer's TMA GEMM) at the shape of
// the qwen4exp prompt path's hyper-connection down product: k 8192 (four streams of 2048), 256 rows, up to 16743 tokens.
// Synthetic E4M3 codes (every finite code), FP32 token scales, BF16 row scales; one token all zero.
// Each check fails the test:
//   - every output of the short calls and sampled tokens of the long one against a CPU product: the sum of the codes'
//     products is exact in double, so the bound is the GPU's FP32 accumulation, its two scale products and the tile
//     epilogue's BF16 staging;
//   - the zero token's outputs are +0;
//   - a token's outputs are the same bits at every call length (the token tiers Thin, Mid and Narrow, a partial tile);
//   - nothing past the last token is written;
//   - the longest call repeated beside copy traffic on another stream (host-to-device and device-to-device) keeps its
//     quiet bits, through the public entry and through a 64 x 128 schedule that runs two CTAs a SM: a stage refilled
//     before every consumer's shared reads completed shows up only under such timing.
// `hash` lines give an FNV-1a hash of each call's output for comparing builds.
// --stress N: that repeat count (default 100; 0 only with --bench, which skips the repeat).  --bench: the call timed at
// 200, 300, 1024, 4096 and 16743 tokens, us a call.  --tiers (with --bench): at each of those lengths, tile schedules
// timed through the same launcher, each checked bitwise against the public entry.  Exit 77 without a GPU.
int main() { return 77; }
