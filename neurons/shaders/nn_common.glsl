// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis
//
// What every training kernel shares: one binding table and one push-constant
// block (mirrored by `Push` in src/vk_trainer.zig; keep them in step).
//
// Layouts (P networks, B rows per step, TW = sum of layer widths):
//   params, m, v, grad   [P][PC]         one network's block as in spec.zig
//   x  [N][INPUTS]       y  [N][OUTPUTS]
//   acts, deltas         [P][B][TW]      layer l of row j at [p][j][start(l)]
//   loss                 [P][B]
//   lr                   [P]
//   groups               [2 * n_groups]  (start, len) pairs of the softmax loss
//   convs                [16 * layers]   conv geometry per layer (below)
// An acts / deltas row is TW = the layers' widths, then one slot per input
// channel of every hub layer (its average in acts, its gradient in deltas).

layout(set = 0, binding = 0) buffer Params { float params[]; };
layout(set = 0, binding = 1) buffer M { float m[]; };
layout(set = 0, binding = 2) buffer V { float v[]; };
layout(set = 0, binding = 3) buffer Grad { float grad[]; };
layout(set = 0, binding = 4) readonly buffer X { float x[]; };
layout(set = 0, binding = 5) readonly buffer Y { float y[]; };
layout(set = 0, binding = 6) buffer Acts { float acts[]; };
layout(set = 0, binding = 7) buffer Deltas { float deltas[]; };
layout(set = 0, binding = 8) buffer Loss { float loss[]; };
layout(set = 0, binding = 9) readonly buffer Lr { float lr[]; };
layout(set = 0, binding = 10) readonly buffer Groups { uint groups[]; };

layout(push_constant) uniform Push {
    uint P;          // networks
    uint PC;         // parameters per network
    uint B;          // rows per step
    uint N;          // rows of data
    uint INPUTS;
    uint OUTPUTS;
    uint TW;         // sum of layer widths
    uint row0;       // (step * B) mod N: the first row of this step
    uint w_off;      // this layer's weights in a network's block
    uint b_off;      // this layer's biases
    uint n_in;       // this layer's input width
    uint width;      // this layer's width
    uint act;        // this layer's activation: 0 identity, 1 relu, 2 tanh,
                     // 3 leaky relu, 4 sigmoid, 5 softplus, 6 elu (spec.Activation)
    uint in_off;     // where this layer's input sits in an acts row; NO_IN = read x
    uint out_off;    // where this layer's output sits in an acts row
    uint below_act;  // activation of the layer below (delta kernel)
    uint loss_kind;  // 0 squared error, 1 softmax groups
    uint n_groups;
    float c1;        // Adam: 1 / (1 - beta1^t)
    float c2;        // Adam: 1 / (1 - beta2^t)
    float beta1;
    float beta2;
    float eps;
    float inv_b;     // 1 / B
    uint method;     // 0 Adam, 1 momentum (spec.Method)
    float momentum;  // momentum method: how much of the last step carries over
    float weight_decay; // decoupled: w -= lr * weight_decay * w each step
    uint drop_below; // dropout threshold for the layer whose outputs this
                     // dispatch masks (0: none; spec.Drop)
    float drop_scale; // 1 / (1 - dropout)
    uint drop_seed;  // network p's mask seed is drop_seed + p
    uint drop_step;  // batch number of this step
    uint layer;      // this layer's index (conv kernels read convs[16 * layer ..])
} pc;

const uint NO_IN = 0xFFFFFFFFu;

const float LEAKY_SLOPE = 0.01; // spec.leaky_slope

float activate(uint a, float z) {
    if (a == 1u) return max(z, 0.0);
    if (a == 2u) return tanh(z);
    if (a == 3u) return z > 0.0 ? z : LEAKY_SLOPE * z;
    if (a == 4u) return 1.0 / (1.0 + exp(-z));
    if (a == 5u) return max(z, 0.0) + log(1.0 + exp(-abs(z)));
    if (a == 6u) return z > 0.0 ? z : exp(z) - 1.0;
    return z;
}

// Derivative of the activation, in terms of its output.
float activateGrad(uint a, float o) {
    if (a == 1u) return o > 0.0 ? 1.0 : 0.0;
    if (a == 2u) return 1.0 - o * o;
    if (a == 3u) return o > 0.0 ? 1.0 : LEAKY_SLOPE;
    if (a == 4u) return o * (1.0 - o);
    if (a == 5u) return 1.0 - exp(-o);
    if (a == 6u) return o > 0.0 ? 1.0 : o + 1.0;
    return 1.0;
}

// spec.zig mix32 / dropHash: the same mask as every other backend.
uint mix32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Is unit u (its place in an acts row) of batch row j of network p kept?
bool keepUnit(uint p, uint j, uint u) {
    if (pc.drop_below == 0u) return true;
    uint h = mix32(u ^ mix32(j ^ mix32(pc.drop_step ^ mix32(pc.drop_seed + p))));
    return h >= pc.drop_below;
}

// Input i of row j's current layer for network p.
float layerInput(uint p, uint j, uint i) {
    if (pc.in_off == NO_IN) return x[((pc.row0 + j) % pc.N) * pc.INPUTS + i];
    return acts[(p * pc.B + j) * pc.TW + pc.in_off + i];
}

// Conv layers ("blocks", spec.Conv): 16 values per layer, indexed by pc.layer:
//   H, W, CIN, COUT, K, mask words 0-1, masked (0: whole window),
//   D (depth), KD (window depth), mask words 2-3, HUB (0 or 1), HUB_OFF
//   (the hub's slots in an acts / deltas row), 2 unused.
// Cell (z, y, x) is (z*H + y)*W + x, unit (cell, c) at cell*C + c; window
// position (kz, ky, kx) is (kz*K + ky)*K + kx. Weights per out channel: a
// row of ROW = (WIN + HUB)*CIN, the window's [pos][ci], then the hub's [ci].
layout(set = 0, binding = 11) readonly buffer Convs { uint convs[]; };

struct ConvInfo { uint H; uint W; uint CIN; uint COUT; uint K; uint m0; uint m1; uint masked; uint D; uint KD; uint m2; uint m3; uint HUB; uint HUB_OFF; };

ConvInfo convInfo() {
    uint c = pc.layer * 16u;
    return ConvInfo(convs[c], convs[c + 1u], convs[c + 2u], convs[c + 3u], convs[c + 4u], convs[c + 5u], convs[c + 6u], convs[c + 7u],
        convs[c + 8u], convs[c + 9u], convs[c + 10u], convs[c + 11u], convs[c + 12u], convs[c + 13u]);
}

uint convCells(ConvInfo cv) { return cv.D * cv.H * cv.W; }
uint convWin(ConvInfo cv) { return cv.KD * cv.K * cv.K; }
// Weights of one out channel: the window's, then the hub's.
uint convRow(ConvInfo cv) { return (convWin(cv) + cv.HUB) * cv.CIN; }

// Does the block see window position `pos`?
bool convSees(ConvInfo cv, uint pos) {
    if (cv.masked == 0u) return true;
    uint word = pos < 32u ? cv.m0 : pos < 64u ? cv.m1 : pos < 96u ? cv.m2 : cv.m3;
    return ((word >> (pos & 31u)) & 1u) == 1u;
}

// The input cell window position `pos` of output cell `cell` reads
// (zero padding: -1 outside the grid).
int convIn(ConvInfo cv, uint cell, uint pos) {
    // Flat layers (the same for every invocation, so no divergence): the
    // 2D arithmetic, two divisions fewer. The 3D form cost flat boards
    // 12-25% on the card (blockspeed, D3).
    if (cv.D == 1u && cv.KD == 1u) {
        int fy = int(cell / cv.W) + int(pos / cv.K) - int(cv.K / 2u);
        int fx = int(cell % cv.W) + int(pos % cv.K) - int(cv.K / 2u);
        if (fy < 0 || fy >= int(cv.H) || fx < 0 || fx >= int(cv.W)) return -1;
        return fy * int(cv.W) + fx;
    }
    int z = int(cell / (cv.H * cv.W)) + int(pos / (cv.K * cv.K)) - int(cv.KD / 2u);
    int y = int((cell / cv.W) % cv.H) + int((pos / cv.K) % cv.K) - int(cv.K / 2u);
    int x = int(cell % cv.W) + int(pos % cv.K) - int(cv.K / 2u);
    if (z < 0 || z >= int(cv.D) || y < 0 || y >= int(cv.H) || x < 0 || x >= int(cv.W)) return -1;
    return (z * int(cv.H) + y) * int(cv.W) + x;
}

// The output cell that reads input cell `cell` through window position
// `pos` (-1 outside the grid): convIn turned around.
int convOut(ConvInfo cv, uint cell, uint pos) {
    if (cv.D == 1u && cv.KD == 1u) {
        int fy = int(cell / cv.W) - int(pos / cv.K) + int(cv.K / 2u);
        int fx = int(cell % cv.W) - int(pos % cv.K) + int(cv.K / 2u);
        if (fy < 0 || fy >= int(cv.H) || fx < 0 || fx >= int(cv.W)) return -1;
        return fy * int(cv.W) + fx;
    }
    int z = int(cell / (cv.H * cv.W)) - int(pos / (cv.K * cv.K)) + int(cv.KD / 2u);
    int y = int((cell / cv.W) % cv.H) - int((pos / cv.K) % cv.K) + int(cv.K / 2u);
    int x = int(cell % cv.W) - int(pos % cv.K) + int(cv.K / 2u);
    if (z < 0 || z >= int(cv.D) || y < 0 || y >= int(cv.H) || x < 0 || x >= int(cv.W)) return -1;
    return (z * int(cv.H) + y) * int(cv.W) + x;
}

// Column n of a row of inputs for (network p, batch row j, output cell):
// the window's (n < WIN*CIN), then the hub's average (n - WIN*CIN).
float convInput(ConvInfo cv, uint p, uint j, uint cell, uint n) {
    uint wc = convWin(cv) * cv.CIN;
    if (n >= wc) return acts[(p * pc.B + j) * pc.TW + cv.HUB_OFF + (n - wc)];
    int ic = convIn(cv, cell, n / cv.CIN);
    if (ic < 0) return 0.0;
    return layerInput(p, j, uint(ic) * cv.CIN + n % cv.CIN);
}

// Does weight column n count (masked window positions do not; the hub's always do)?
bool convColumnOn(ConvInfo cv, uint n) {
    uint wc = convWin(cv) * cv.CIN;
    return n >= wc || convSees(cv, n / cv.CIN);
}

// Conv gradient tiling (nn_conv_grad_w / nn_conv_grad_sum; mirrored by
// `gradTiling` in src/vk_trainer.zig, keep them in step). The gradient is a
// product: out channel co (rows) by column n of a weight row (convRow), plus
// n = ROW for the bias, summed over q = (row j, cell) of the batch.
// Tiles of GT x GT outputs; the q sum is cut into S slices of L each (a
// multiple of GQ), each slice's partial sums kept apart, then added in slice
// order. S depends on the layer and B only, never on P, so a population's
// networks get the same bits as lone runs.
const uint GT = 32u;          // tile side (channels x columns)
const uint GQ = 32u;          // q values per shared-memory step
const uint G_TARGET = 1024u;  // workgroups a network's layer aims for
const uint G_MIN_STEPS = 2u;  // shared-memory steps a slice has at least
const uint G_PART_MAX = 524288u; // floats of partial sums per network and layer

struct GradTiling { uint cols; uint tilesM; uint tilesN; uint S; uint L; };

GradTiling gradTiling(ConvInfo cv) {
    uint cols = convRow(cv) + 1u;
    uint tilesM = (cv.COUT + GT - 1u) / GT;
    uint tilesN = (cols + GT - 1u) / GT;
    uint chunks = (pc.B * convCells(cv) + GQ - 1u) / GQ;
    uint s = min((G_TARGET + tilesM * tilesN - 1u) / (tilesM * tilesN), (chunks + G_MIN_STEPS - 1u) / G_MIN_STEPS);
    s = min(s, max(1u, G_PART_MAX / (cv.COUT * cols)));
    s = max(s, 1u);
    uint per = (chunks + s - 1u) / s;
    return GradTiling(cols, tilesM, tilesN, (chunks + per - 1u) / per, per * GQ);
}
