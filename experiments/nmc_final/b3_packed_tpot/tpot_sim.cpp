// Dependency-Accurate Single-Timeline 30-Layer + lm_head + Host-Ops Ramulator 2.1 Simulator
// Models SmolLM2-135M batch=1 decode at 4,096 context on DDR4-1600K (tCK = 1.25 ns) + 500 MHz NMC/host.
// Carries continuous DRAM bank/row/refresh/queue state across all operators, layers, and lm_head.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ramulator/base/config.h"
#include "ramulator/base/factory.h"
#include "ramulator/base/request.h"
#include "ramulator/frontend/i_frontend.h"
#include "ramulator/memory_system/i_memory_system.h"

namespace {

constexpr int BURST = 64;
constexpr int ROW = 8192;
constexpr int64_t ROWS_PER_BANK = 32768;
constexpr int64_t BANK_STRIDE = static_cast<int64_t>(ROW) * ROWS_PER_BANK;
constexpr double DRAM_TCK_NS = 1.25;
constexpr double HOST_TCK_NS = 2.0;  // 500 MHz
constexpr int WRITE_GUARD_CYCLES = 9 + 4 + 12;  // nCWL + nBL + nWR = 25 DRAM cycles

// 8 banks for 2-shard reads (4 banks per shard across all 4 bank groups)
constexpr int LINEAR_BANKS[2][4] = {
    {0, 4, 8, 12},
    {9, 13, 1, 5},  // BG-phase offset by 2 bank groups
};
constexpr int APPEND_BANK = 15;

inline int64_t ceildiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

inline int64_t ns_to_dram_ceil(double ns) {
  return static_cast<int64_t>(std::ceil((ns - 1e-9) / DRAM_TCK_NS));
}

inline int64_t dram_to_host500_ceil(int64_t dram_cyc) {
  return (dram_cyc * 5 + 7) / 8;  // ceil(dram_cyc * 1.25 / 2.0)
}

struct ReadReq {
  int bank;
  int64_t addr;
};

struct StreamState {
  std::vector<ReadReq> reads;
  size_t next = 0;
  int pending = 0;
};

// Advance Ramulator idle ticks until dram_cycle >= target_dram_cycle
void advance_dram_to(Ramulator::IMemorySystem* mem, int64_t& dram_cycle, int64_t target_dram_cycle) {
  while (dram_cycle < target_dram_cycle) {
    mem->tick();
    ++dram_cycle;
  }
}

// Generate staggered 8 KiB open-row BG-interleaved reads for 2 shards starting at base_row_offset
void build_staggered_reads(int64_t shard_bursts[2], int stripe_bursts, int64_t base_row_offset,
                           std::vector<StreamState>& streams) {
  streams.assign(2, StreamState{});
  for (int s = 0; s < 2; ++s) {
    streams[s].reads.reserve(shard_bursts[s]);
    int64_t cursors[4];
    for (int slot = 0; slot < 4; ++slot) {
      cursors[slot] = base_row_offset * ROW + slot * (ROW / 4);
    }
    for (int64_t i = 0; i < shard_bursts[s]; ++i) {
      int slot = static_cast<int>((i / stripe_bursts) % 4);
      int bank = LINEAR_BANKS[s][slot];
      int64_t bank_off = cursors[slot];
      cursors[slot] += BURST;
      if (bank_off >= BANK_STRIDE) throw std::runtime_error("DRAM bank offset overflow");
      int64_t addr = static_cast<int64_t>(bank) * BANK_STRIDE + bank_off;
      streams[s].reads.push_back({bank, addr});
    }
  }
}

// Drain a 2-shard read stream (+ optional causal Bank-15 append writes) on the persistent Ramulator instance.
// Returns {last_read_dram_cycle, append_done_dram_cycle, total_reads}.
struct DramRunResult {
  int64_t start_dram_cycle = 0;
  int64_t end_dram_cycle = 0;
  int64_t last_read_dram_cycle = 0;
  int64_t append_done_dram_cycle = 0;
  int64_t total_reads = 0;
  int64_t total_writes = 0;
};

DramRunResult run_dram_stream(Ramulator::IFrontEnd* frontend, Ramulator::IMemorySystem* mem,
                              int64_t& dram_cycle, std::vector<StreamState>& streams,
                              int window, bool shared_pool,
                              int write_bursts = 0, int64_t write_trigger_dram_cycle = -1,
                              int64_t append_row = 2048) {
  DramRunResult res;
  res.start_dram_cycle = dram_cycle;
  size_t total_reads = streams[0].reads.size() + streams[1].reads.size();
  res.total_reads = static_cast<int64_t>(total_reads);
  res.total_writes = write_bursts;

  const int shards = 2;
  const int quota = shared_pool ? window : (window / shards);
  int live = 0;
  int sender = 0;
  size_t reads_issued = 0;
  size_t completed = 0;

  int writes_issued = 0;
  int writes_ready = 0;
  int64_t last_write_ready = -1;
  const int64_t append_addr = static_cast<int64_t>(APPEND_BANK) * BANK_STRIDE + append_row * ROW;

  while (completed < total_reads || writes_ready < write_bursts ||
         (write_bursts > 0 && dram_cycle < last_write_ready + 1 + WRITE_GUARD_CYCLES)) {
    bool sent_this_cycle = false;
    if (write_bursts > 0 && writes_issued < write_bursts && dram_cycle >= write_trigger_dram_cycle) {
      if (frontend->receive_external_requests(
              Ramulator::Request::Type::Write, append_addr + 64 * writes_issued, 0,
              [&](Ramulator::Request&) {
                ++writes_ready;
                last_write_ready = dram_cycle;
              },
              64)) {
        ++writes_issued;
        sent_this_cycle = true;
      }
    }

    if (!sent_this_cycle && live < window && reads_issued < total_reads) {
      int chosen = -1;
      for (int j = 0; j < shards; ++j) {
        int id = (sender + j) % shards;
        if (streams[id].next < streams[id].reads.size() && streams[id].pending < quota) {
          chosen = id;
          break;
        }
      }
      if (chosen >= 0) {
        auto req = streams[chosen].reads[streams[chosen].next];
        int id = chosen;
        if (frontend->receive_external_requests(
                Ramulator::Request::Type::Read, req.addr, 0,
                [&, id](Ramulator::Request&) {
                  ++completed;
                  --live;
                  --streams[id].pending;
                  res.last_read_dram_cycle = dram_cycle;
                },
                64)) {
          ++streams[id].next;
          ++streams[id].pending;
          ++live;
          ++reads_issued;
          sender = (id + 1) % shards;
        }
      }
    }
    mem->tick();
    ++dram_cycle;
  }

  res.end_dram_cycle = dram_cycle;
  if (write_bursts > 0) {
    res.append_done_dram_cycle = last_write_ready + 1 + WRITE_GUARD_CYCLES;
  }
  return res;
}

struct OpBreakdown {
  double embed_ns = 0.0;
  double rmsnorm_ns = 0.0;
  double act_prep_bcast_ns = 0.0;
  double qkv_dram_ns = 0.0;
  double qkv_tail_ns = 0.0;
  double rope_kvquant_ns = 0.0;
  double attn_ns = 0.0;
  double o_dram_ns = 0.0;
  double o_tail_ns = 0.0;
  double residual_ns = 0.0;
  double gateup_dram_ns = 0.0;
  double gateup_tail_ns = 0.0;
  double swiglu_ns = 0.0;
  double down_dram_ns = 0.0;
  double down_tail_ns = 0.0;
  double final_norm_ns = 0.0;
  double lm_head_ns = 0.0;
  double argmax_ns = 0.0;

  int64_t linear_read_bytes = 0;
  int64_t kv_read_bytes = 0;
  int64_t kv_write_bytes = 0;
  int64_t lm_head_read_bytes = 0;
  int64_t embed_read_bytes = 0;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 6) {
    std::cerr << "Usage: tpot_sim <ddr4_cfg> <weight_scheme: w8|w4_g32> <kv_scheme: int8|kivi4> "
                 "<lm_head_mode: bank_w8|bank_w4|host_w8|host_w4|none> <stats_yaml> [layers=30]\n";
    return 2;
  }
  const std::string cfg_path = argv[1];
  const std::string w_scheme = argv[2];
  const std::string kv_scheme = argv[3];
  const std::string lm_mode = argv[4];
  const std::string stats_path = argv[5];
  const int layers = (argc >= 7) ? std::stoi(argv[6]) : 30;

  // Exact per-projection bytes (including W8 FP16 row scales 10,368 B/L, or W4-g32 FP16 scale+zp 0.625 B/w)
  int64_t b_qkv = 0, b_o = 0, b_gateup = 0, b_down = 0;
  if (w_scheme == "w8") {
    b_qkv    = (576 + 192 + 192) * 578;   // 554,880 B (incl. 1,920 B FP16 row scales)
    b_o      = 576 * 578;                 // 332,928 B (incl. 1,152 B FP16 row scales)
    b_gateup = (1536 + 1536) * 578;       // 1,775,616 B (incl. 6,144 B FP16 row scales)
    b_down   = 576 * 1538;                // 885,888 B (incl. 1,152 B FP16 row scales)
  } else if (w_scheme == "w4_g32") {
    b_qkv    = (576 + 192 + 192) * 360;   // 345,600 B (0.5B weight + 0.125B scale+zp)
    b_o      = 576 * 360;                 // 207,360 B
    b_gateup = (1536 + 1536) * 360;       // 1,105,920 B
    b_down   = 576 * 960;                 // 552,960 B
  } else {
    throw std::runtime_error("Unknown weight_scheme: " + w_scheme);
  }

  // Exact KV cold bursts per shard at 4,096 context (matching verified generate_quant_traces.py)
  int64_t kv_shard_bursts[2] = {0, 0};
  int kv_append_bursts = 0;
  int kv_quant_cyc_500 = 0;
  int kv_ingress_cyc_500 = 0;
  if (kv_scheme == "int8") {
    kv_shard_bursts[0] = 10631;
    kv_shard_bursts[1] = 10624;
    kv_append_bursts = 7;
    kv_quant_cyc_500 = 224;    // 3K+3V per-head max-abs + 6 FP16 scales + quant/pack (4-lane @ 500 MHz)
    kv_ingress_cyc_500 = 344;  // (2*1152B Q + 7*64B append) / 8 B/cyc
  } else if (kv_scheme == "kivi4") {
    kv_shard_bursts[0] = 5266;
    kv_shard_bursts[1] = 5266;
    kv_append_bursts = 4;
    kv_quant_cyc_500 = 256;    // K residual/group pack + V per-token g32 min/max + pack
    kv_ingress_cyc_500 = 320;  // (2*1152B Q + 4*64B append) / 8 B/cyc
  } else {
    throw std::runtime_error("Unknown kv_scheme: " + kv_scheme);
  }

  // Host/controller operator cycles @ 500 MHz (2.0 ns/cycle, 4-lane SIMD + 4 GB/s = 8 B/cyc host link)
  const int rmsnorm_576_cyc = 320;
  const int residual_576_cyc = 144;
  const int rope_cyc = 192;
  const int swiglu_1536_cyc = 1536;
  // Activation prep (W4 group-sum or W8 absmax+quant) + unicast broadcast to 2 bank-side shards over 4 GB/s
  const int act_576_cyc = (w_scheme == "w4_g32") ? (72 + 298) : (144 + 146);     // 370 vs 290 cyc
  const int act_1536_cyc = (w_scheme == "w4_g32") ? (192 + 792) : (384 + 386);   // 984 vs 770 cyc
  // Final tile MAC/scale/zp pipeline drain + output readback over 4 GB/s host link
  const int qkv_tail_cyc = 64 + 240;     // 64 tail + 1920B / 8
  const int o_tail_cyc = 64 + 144;       // 64 tail + 1152B / 8
  const int gateup_tail_cyc = 64 + 768;  // 64 tail + 6144B / 8
  const int down_tail_cyc = 96 + 144;    // 96 tail + 1152B / 8
  // Attention shard compute: verified II=1 3-stage pipeline (kv_shard_int8_opt & kv_shard_kivi4)
  // Steady-state 1 head/cycle = 9 cycles/token -> 2049 * 9 = 18,441 cyc + 2 pipeline fill, plus 616-cyc Root & delivery
  const int attn_shard_compute_cyc = 2049 * 9 + 2;  // 18,443 cyc
  const int attn_root_delivery_cyc = 616;

  auto config = Ramulator::Config::parse_config_file(cfg_path);
  auto* frontend = Ramulator::Factory::create_frontend(config);
  auto* mem = Ramulator::Factory::create_memory_system(config);
  frontend->connect_memory_system(mem);
  mem->connect_frontend(frontend);

  int64_t dram_cycle = 0;
  double cur_ns = 0.0;
  OpBreakdown br;

  // Helper: advance host-only operator (and advance Ramulator ticks so refresh/timing stays continuous)
  auto run_host_op = [&](int cyc_500, double& bucket_ns) {
    double dt = cyc_500 * HOST_TCK_NS;
    cur_ns += dt;
    bucket_ns += dt;
    advance_dram_to(mem, dram_cycle, ns_to_dram_ceil(cur_ns));
  };

  // Helper: run a 2-shard bank-side linear weight stream (w32)
  auto run_linear_op = [&](int64_t total_bytes, int64_t row_offset, double& bucket_ns) {
    int64_t total_bursts = total_bytes / BURST;
    int64_t sb[2] = {total_bursts / 2, total_bursts - total_bursts / 2};
    std::vector<StreamState> streams;
    build_staggered_reads(sb, 4, row_offset, streams);  // 256B staggered open-row
    advance_dram_to(mem, dram_cycle, ns_to_dram_ceil(cur_ns));
    double t_start = cur_ns;
    auto dr = run_dram_stream(frontend, mem, dram_cycle, streams, 32, false);
    double t_end = dr.end_dram_cycle * DRAM_TCK_NS;
    if (t_end < cur_ns) t_end = cur_ns;
    bucket_ns += (t_end - t_start);
    cur_ns = t_end;
    br.linear_read_bytes += total_bytes;
  };

  // --- 0. Embedding Lookup (1 token row of 576 elems from DRAM) ---
  {
    int64_t emb_bursts = (lm_mode == "bank_w4" || lm_mode == "host_w4") ? 6 : 10;
    int64_t sb[2] = {emb_bursts / 2, emb_bursts - emb_bursts / 2};
    std::vector<StreamState> streams;
    build_staggered_reads(sb, 1, 20000, streams);
    double t0 = cur_ns;
    auto dr = run_dram_stream(frontend, mem, dram_cycle, streams, 8, true);
    cur_ns = dr.end_dram_cycle * DRAM_TCK_NS + 32 * HOST_TCK_NS;  // +32 cyc dequant
    advance_dram_to(mem, dram_cycle, ns_to_dram_ceil(cur_ns));
    br.embed_ns += (cur_ns - t0);
    br.embed_read_bytes += emb_bursts * BURST;
  }

  // Distinct physical row offsets per layer:
  // Linear weights: rows [0 .. 1900] across 8 banks (60 rows/layer)
  // KV cache: rows [4000 .. 6000] across 8 banks (40 rows/layer)
  // Append target: Bank 15, row (2048 + layer)
  // lm_head: rows [10000 .. 11000] across 8 banks

  for (int layer = 0; layer < layers; ++layer) {
    int64_t w_base = static_cast<int64_t>(layer) * 64;
    int64_t kv_base = 4000 + static_cast<int64_t>(layer) * 40;

    // 1. Pre-Attention RMSNorm + Activation prep/broadcast
    run_host_op(rmsnorm_576_cyc, br.rmsnorm_ns);
    run_host_op(act_576_cyc, br.act_prep_bcast_ns);

    // 2. QKV Projection (Q, K, V only — O is strictly AFTER Attention!)
    run_linear_op(b_qkv, w_base, br.qkv_dram_ns);
    run_host_op(qkv_tail_cyc, br.qkv_tail_ns);

    // 3. RoPE + Online KV Quant/Pack (strictly after QKV)
    // Note: Cold KV DRAM prefetch can begin as soon as QKV DRAM is idle (causal: cold KV addresses are known),
    // while Bank-15 KV append writes trigger strictly AFTER RoPE + KV quant + host ingress!
    double attn_start_ns = cur_ns;
    int64_t host_prep_cyc = rope_cyc + kv_quant_cyc_500 + kv_ingress_cyc_500;
    double ingress_done_ns = attn_start_ns + host_prep_cyc * HOST_TCK_NS;
    int64_t write_trigger_dram = ns_to_dram_ceil(ingress_done_ns) + 1;

    // Account RoPE + KV quant separately in breakdown, and overlap cold KV DRAM prefetch with ingress
    br.rope_kvquant_ns += (rope_cyc + kv_quant_cyc_500) * HOST_TCK_NS;

    // 4. Attention (Real Ramulator 2.1 cold KV reads + Bank-15 append + shard compute + 616-cyc Root)
    std::vector<StreamState> kv_streams;
    build_staggered_reads(kv_shard_bursts, 4, kv_base, kv_streams);  // 256B staggered, w16 shared_pool
    advance_dram_to(mem, dram_cycle, ns_to_dram_ceil(attn_start_ns));
    auto kv_dr = run_dram_stream(frontend, mem, dram_cycle, kv_streams, 16, true,
                                 kv_append_bursts, write_trigger_dram, 2048 + layer);
    br.kv_read_bytes += kv_dr.total_reads * BURST;
    br.kv_write_bytes += kv_dr.total_writes * BURST;

    double last_read_ns = kv_dr.last_read_dram_cycle * DRAM_TCK_NS;
    double append_done_ns = kv_dr.append_done_dram_cycle * DRAM_TCK_NS;
    double shard_compute_done_ns = ingress_done_ns + attn_shard_compute_cyc * HOST_TCK_NS;
    double shard_done_ns = std::max({last_read_ns + 20 * HOST_TCK_NS,
                                     append_done_ns + 20 * HOST_TCK_NS,
                                     shard_compute_done_ns});
    double attn_done_ns = shard_done_ns + attn_root_delivery_cyc * HOST_TCK_NS;
    // Attribute attention time beyond RoPE+KVquant to attn_ns (so sum of buckets == exact total_ns!)
    br.attn_ns += (attn_done_ns - (attn_start_ns + (rope_cyc + kv_quant_cyc_500) * HOST_TCK_NS));
    cur_ns = attn_done_ns;
    advance_dram_to(mem, dram_cycle, ns_to_dram_ceil(cur_ns));

    // 5. O_proj (STRICTLY AFTER Attention completes!)
    run_host_op(act_576_cyc, br.act_prep_bcast_ns);
    run_linear_op(b_o, w_base + 12, br.o_dram_ns);
    run_host_op(o_tail_cyc, br.o_tail_ns);

    // 6. Residual + Post-Attn RMSNorm + Activation prep/broadcast
    run_host_op(residual_576_cyc, br.residual_ns);
    run_host_op(rmsnorm_576_cyc, br.rmsnorm_ns);
    run_host_op(act_576_cyc, br.act_prep_bcast_ns);

    // 7. Gate/Up Projection (shared input x_ffn)
    run_linear_op(b_gateup, w_base + 20, br.gateup_dram_ns);
    run_host_op(gateup_tail_cyc, br.gateup_tail_ns);

    // 8. SwiGLU + 1536-dim Activation prep/broadcast (STRICTLY AFTER Gate/Up!)
    run_host_op(swiglu_1536_cyc, br.swiglu_ns);
    run_host_op(act_1536_cyc, br.act_prep_bcast_ns);

    // 9. Down_proj (STRICTLY AFTER SwiGLU!)
    run_linear_op(b_down, w_base + 48, br.down_dram_ns);
    run_host_op(down_tail_cyc, br.down_tail_ns);

    // 10. Residual Add
    run_host_op(residual_576_cyc, br.residual_ns);
  }

  const double block_30L_ns = cur_ns - br.embed_ns;

  // --- Final RMSNorm + lm_head (49,152 x 576) + Vocabulary Argmax ---
  if (lm_mode != "none") {
    run_host_op(rmsnorm_576_cyc, br.final_norm_ns);
    const bool lm_is_w4 = (lm_mode == "bank_w4" || lm_mode == "host_w4");
    const bool lm_is_bank = (lm_mode == "bank_w8" || lm_mode == "bank_w4");
    const int64_t b_lm = lm_is_w4 ? (49152LL * 360) : (49152LL * 578);  // 17,694,720 B vs 28,409,856 B
    const int lm_act_cyc = lm_is_w4 ? (72 + 298) : (144 + 146);

    if (lm_is_bank) {
      run_host_op(lm_act_cyc, br.final_norm_ns);
      int64_t total_bursts = b_lm / BURST;
      int64_t sb[2] = {total_bursts / 2, total_bursts - total_bursts / 2};
      std::vector<StreamState> streams;
      build_staggered_reads(sb, 4, 10000, streams);
      advance_dram_to(mem, dram_cycle, ns_to_dram_ceil(cur_ns));
      double t0 = cur_ns;
      auto dr = run_dram_stream(frontend, mem, dram_cycle, streams, 32, false);
      double t_dram = dr.end_dram_cycle * DRAM_TCK_NS;
      if (t_dram < cur_ns) t_dram = cur_ns;
      br.lm_head_ns += (t_dram - t0);
      cur_ns = t_dram;
      br.lm_head_read_bytes += b_lm;
      // Bank-side local argmax: each shard tracks (max_logit, max_idx) on the fly -> only 16B (2 pairs) + 64 cyc tail
      run_host_op(64 + 4, br.argmax_ns);
    } else {
      // Host-side lm_head over 4 GB/s link: max(DRAM drain, 4 GB/s link transfer) + host argmax
      int64_t total_bursts = b_lm / BURST;
      int64_t sb[2] = {total_bursts / 2, total_bursts - total_bursts / 2};
      std::vector<StreamState> streams;
      build_staggered_reads(sb, 4, 10000, streams);
      advance_dram_to(mem, dram_cycle, ns_to_dram_ceil(cur_ns));
      double t0 = cur_ns;
      auto dr = run_dram_stream(frontend, mem, dram_cycle, streams, 32, false);
      double dram_dt = dr.end_dram_cycle * DRAM_TCK_NS - t0;
      double link_dt = static_cast<double>(b_lm) / 4.0;  // 4 GB/s = 4 B/ns
      double dt = std::max(dram_dt, link_dt);
      cur_ns = t0 + dt;
      advance_dram_to(mem, dram_cycle, ns_to_dram_ceil(cur_ns));
      br.lm_head_ns += dt;
      br.lm_head_read_bytes += b_lm;
      // Host argmax over 49,152 logits (4-lane @ 500 MHz = 12,288 cyc)
      run_host_op(12288, br.argmax_ns);
    }
  }

  // Dump Ramulator stats
  {
    frontend->finalize();
    mem->finalize();
    std::ofstream stats(stats_path);
    if (!stats) throw std::runtime_error("cannot open stats_path");
    mem->print_stats(stats);
  }

  const double full_tpot_ns = cur_ns;
  const double sum_check_ns =
      br.embed_ns + br.rmsnorm_ns + br.act_prep_bcast_ns + br.qkv_dram_ns + br.qkv_tail_ns +
      br.rope_kvquant_ns + br.attn_ns + br.o_dram_ns + br.o_tail_ns + br.residual_ns +
      br.gateup_dram_ns + br.gateup_tail_ns + br.swiglu_ns + br.down_dram_ns + br.down_tail_ns +
      br.final_norm_ns + br.lm_head_ns + br.argmax_ns;

  std::cout << std::fixed << std::setprecision(4)
            << "{"
            << "\"weight_scheme\":\"" << w_scheme << "\","
            << "\"kv_scheme\":\"" << kv_scheme << "\","
            << "\"lm_head_mode\":\"" << lm_mode << "\","
            << "\"layers\":" << layers << ","
            << "\"total_dram_cycles\":" << dram_cycle << ","
            << "\"block_30L_ms\":" << (block_30L_ns / 1e6) << ","
            << "\"full_token_tpot_ms\":" << (full_tpot_ns / 1e6) << ","
            << "\"sum_check_ms\":" << (sum_check_ns / 1e6) << ","
            << "\"bytes\":{"
            << "\"embed_read\":" << br.embed_read_bytes << ","
            << "\"linear_30L_read\":" << br.linear_read_bytes << ","
            << "\"kv_30L_read\":" << br.kv_read_bytes << ","
            << "\"kv_30L_write\":" << br.kv_write_bytes << ","
            << "\"lm_head_read\":" << br.lm_head_read_bytes
            << "},"
            << "\"breakdown_ms\":{"
            << "\"embed\":" << (br.embed_ns / 1e6) << ","
            << "\"rmsnorm_30L\":" << (br.rmsnorm_ns / 1e6) << ","
            << "\"act_prep_bcast_30L\":" << (br.act_prep_bcast_ns / 1e6) << ","
            << "\"qkv_dram_30L\":" << (br.qkv_dram_ns / 1e6) << ","
            << "\"qkv_tail_30L\":" << (br.qkv_tail_ns / 1e6) << ","
            << "\"rope_kvquant_30L\":" << (br.rope_kvquant_ns / 1e6) << ","
            << "\"attn_30L\":" << (br.attn_ns / 1e6) << ","
            << "\"o_dram_30L\":" << (br.o_dram_ns / 1e6) << ","
            << "\"o_tail_30L\":" << (br.o_tail_ns / 1e6) << ","
            << "\"residual_30L\":" << (br.residual_ns / 1e6) << ","
            << "\"gateup_dram_30L\":" << (br.gateup_dram_ns / 1e6) << ","
            << "\"gateup_tail_30L\":" << (br.gateup_tail_ns / 1e6) << ","
            << "\"swiglu_30L\":" << (br.swiglu_ns / 1e6) << ","
            << "\"down_dram_30L\":" << (br.down_dram_ns / 1e6) << ","
            << "\"down_tail_30L\":" << (br.down_tail_ns / 1e6) << ","
            << "\"final_norm\":" << (br.final_norm_ns / 1e6) << ","
            << "\"lm_head\":" << (br.lm_head_ns / 1e6) << ","
            << "\"argmax\":" << (br.argmax_ns / 1e6)
            << "}"
            << "}\n";
  return 0;
}
