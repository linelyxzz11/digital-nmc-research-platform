// Unified Bank-Side NMC Single-Timeline 28-Layer + lm_head Ramulator 2.1 Simulator
// Target Model: Qwen/Qwen2.5-1.5B-Instruct (L=28, d=1536, H_q=12, H_kv=2 [6:1 GQA], d_h=128, d_ff=8960, V=151,936)
// Hardware: 1x DDR4-1600K x64 (tCK = 1.25 ns, 12.8 GB/s peak) + 500 MHz NMC/host, 7.5 MiB warm KV SRAM.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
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
constexpr int WRITE_GUARD_CYCLES = 9 + 4 + 12;

constexpr int LINEAR_BANKS[2][4] = {
    {0, 4, 8, 12},
    {9, 13, 1, 5},
};
constexpr int APPEND_BANK = 15;

inline int64_t ns_to_dram_ceil(double ns) {
  return static_cast<int64_t>(std::ceil((ns - 1e-9) / DRAM_TCK_NS));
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

void advance_dram_to(Ramulator::IMemorySystem* mem, int64_t& dram_cycle, int64_t target_dram_cycle) {
  while (dram_cycle < target_dram_cycle) {
    mem->tick();
    ++dram_cycle;
  }
}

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

struct DramRunResult {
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

}  // namespace

int main(int argc, char** argv) {
  if (argc < 6) {
    std::cerr << "Usage: qwen_tpot_sim <ddr4_cfg> <w_scheme: w8|w4_g32|w4_g64> <kv_scheme: fp16|int8|kivi4> "
                 "<lm_mode: bank_w8|bank_w4g32|bank_w4g64|host_w8> <stats_yaml> [ctx=4096]\n";
    return 2;
  }
  const std::string cfg_path = argv[1];
  const std::string w_scheme = argv[2];
  const std::string kv_scheme = argv[3];
  const std::string lm_mode = argv[4];
  const std::string stats_path = argv[5];
  const int ctx = (argc >= 7) ? std::stoi(argv[6]) : 4096;
  const int layers = 28;

  // Exact per-layer bytes for Qwen2.5-1.5B (d=1536, q=1536, k=256, v=256, o=1536, ff=8960)
  // W8: 1B weight + 2B FP16 row scale per output row
  // W4-g32: 0.5B weight + 4B/32 = 0.625 B/weight (1536*0.625=960, 8960*0.625=5600)
  // W4-g64: 0.5B weight + 4B/64 = 0.5625 B/weight (1536*0.5625=864, 8960*0.5625=5040)
  int64_t b_qkv = 0, b_o = 0, b_gateup = 0, b_down = 0;
  if (w_scheme == "w8") {
    b_qkv    = (1536 + 256 + 256) * 1538LL;   // 3,149,824 B
    b_o      = 1536 * 1538LL;                 // 2,362,368 B
    b_gateup = (8960 + 8960) * 1538LL;        // 27,560,960 B
    b_down   = 1536 * 8962LL;                 // 13,765,632 B
  } else if (w_scheme == "w4_g32") {
    b_qkv    = (1536 + 256 + 256) * 960LL;    // 1,966,080 B
    b_o      = 1536 * 960LL;                  // 1,474,560 B
    b_gateup = (8960 + 8960) * 960LL;         // 17,203,200 B
    b_down   = 1536 * 5600LL;                 // 8,601,600 B
  } else if (w_scheme == "w4_g64") {
    b_qkv    = (1536 + 256 + 256) * 864LL;    // 1,769,472 B
    b_o      = 1536 * 864LL;                  // 1,327,104 B
    b_gateup = (8960 + 8960) * 864LL;         // 15,482,880 B
    b_down   = 1536 * 5040LL;                 // 7,741,440 B
  } else {
    throw std::runtime_error("Unknown w_scheme: " + w_scheme);
  }

  // Exact KV cache cold bursts per shard at context ctx (7.5 MiB warm SRAM / 28 layers = 280,868 B/layer)
  // H_kv=2, d_h=128 -> 256 K + 256 V = 512 elems/tok/layer
  int64_t kv_shard_bursts[2] = {0, 0};
  int kv_append_bursts = 0;
  int kv_quant_cyc_500 = 0;
  int kv_ingress_cyc_500 = 0;
  int attn_shard_compute_cyc = 0;
  int warm_tokens = 0;
  int cold_tokens = 0;

  if (kv_scheme == "fp16") {
    warm_tokens = 280868 / 1024;  // 274
    cold_tokens = std::max(0, ctx - warm_tokens);
    int64_t total_bursts = static_cast<int64_t>(cold_tokens) * 16;  // 1024B / 64B = 16
    kv_shard_bursts[0] = total_bursts / 2;
    kv_shard_bursts[1] = total_bursts - kv_shard_bursts[0];
    kv_append_bursts = 16;
    kv_quant_cyc_500 = 0;
    kv_ingress_cyc_500 = (2 * 3072 + 1024) / 8;  // 896 cyc
    attn_shard_compute_cyc = (ctx / 2 + 1) * 24 + 2;  // 12 Q heads * 2 cycles (d_h=128 on 64-lane)
  } else if (kv_scheme == "int8") {
    warm_tokens = 280868 / 520;  // 540
    cold_tokens = std::max(0, ctx - warm_tokens);
    int64_t total_bursts = (static_cast<int64_t>(cold_tokens) * 520 + 63) / 64;
    kv_shard_bursts[0] = total_bursts / 2;
    kv_shard_bursts[1] = total_bursts - kv_shard_bursts[0];
    kv_append_bursts = 9;  // ceil(520/64)
    kv_quant_cyc_500 = 256;
    kv_ingress_cyc_500 = (2 * 3072 + 9 * 64) / 8;
    attn_shard_compute_cyc = (ctx / 2 + 1) * 24 + 2;
  } else if (kv_scheme == "kivi4") {
    // Strict Codex M3 accounting: reserve 4 sinks + 64 FP16 residual = 68 * 1024 = 69,632 B -> 211,236 B left
    // 690 warm quantized tokens * 288 B + 12 whole 1024 B K-tiles = 211,008 B <= 211,236 B
    // Live warm at ctx (with 4 empty residual slots excluded when ctx%64==0 -> 60 live residual + 4 sinks + 690 = 754)
    warm_tokens = 754;
    cold_tokens = std::max(0, ctx - warm_tokens);
    int64_t c0 = cold_tokens / 2;
    int64_t c1 = cold_tokens - c0;
    int64_t tiles0 = (c0 + 63) / 64 + 1;
    int64_t tiles1 = (c1 + 63) / 64 + 1;
    kv_shard_bursts[0] = (c0 * 288 + 63) / 64 + tiles0 * 16;
    kv_shard_bursts[1] = (c1 * 288 + 63) / 64 + tiles1 * 16;
    kv_append_bursts = 16;  // FP16 residual append (1024B)
    kv_quant_cyc_500 = 320;
    kv_ingress_cyc_500 = (2 * 3072 + 16 * 64) / 8;
    attn_shard_compute_cyc = (ctx / 2 + 1) * 24 + 2;
  } else {
    throw std::runtime_error("Unknown kv_scheme: " + kv_scheme);
  }

  // Host/controller operator cycles @ 500 MHz (scaled to d=1536, d_ff=8960)
  const int rmsnorm_1536_cyc = 854;
  const int residual_1536_cyc = 384;
  const int rope_cyc = 384;
  const int swiglu_8960_cyc = 8960;
  const bool is_w4 = (w_scheme != "w8");
  const int act_1536_cyc = is_w4 ? (192 + 792) : (384 + 386);
  const int act_8960_cyc = is_w4 ? (1120 + 4608) : (2240 + 2242);
  const int qkv_tail_cyc = 64 + (2048 * 2) / 8;
  const int o_tail_cyc = 64 + (1536 * 2) / 8;
  const int gateup_tail_cyc = 64 + (17920 * 2) / 8;
  const int down_tail_cyc = 96 + (1536 * 2) / 8;
  const int attn_root_delivery_cyc = 1536 + 64;  // 12 heads * 128 dims + 64 pipe/recip

  auto config = Ramulator::Config::parse_config_file(cfg_path);
  auto* frontend = Ramulator::Factory::create_frontend(config);
  auto* mem = Ramulator::Factory::create_memory_system(config);
  frontend->connect_memory_system(mem);
  mem->connect_frontend(frontend);

  int64_t dram_cycle = 0;
  double cur_ns = 0.0;
  double qkv_ns = 0.0, o_ns = 0.0, gateup_ns = 0.0, down_ns = 0.0, attn_ns = 0.0;
  double host_ops_ns = 0.0, tail_act_ns = 0.0, lm_head_ns = 0.0, other_ns = 0.0;
  int64_t linear_bytes = 0, kv_read_bytes = 0, kv_write_bytes = 0, lm_head_bytes = 0;

  auto run_host_op = [&](int cyc_500, double& bucket_ns) {
    double dt = cyc_500 * HOST_TCK_NS;
    cur_ns += dt;
    bucket_ns += dt;
    advance_dram_to(mem, dram_cycle, ns_to_dram_ceil(cur_ns));
  };

  auto run_linear = [&](int64_t total_bytes, int64_t row_offset, double& bucket_ns) {
    int64_t total_bursts = (total_bytes + BURST - 1) / BURST;
    int64_t sb[2] = {total_bursts / 2, total_bursts - total_bursts / 2};
    std::vector<StreamState> streams;
    build_staggered_reads(sb, 4, row_offset, streams);
    advance_dram_to(mem, dram_cycle, ns_to_dram_ceil(cur_ns));
    double t0 = cur_ns;
    auto dr = run_dram_stream(frontend, mem, dram_cycle, streams, 32, false);
    double t1 = dr.end_dram_cycle * DRAM_TCK_NS;
    if (t1 < cur_ns) t1 = cur_ns;
    bucket_ns += (t1 - t0);
    cur_ns = t1;
    linear_bytes += total_bytes;
  };

  // Embed lookup (1536 elems)
  {
    int64_t sb[2] = {12, 12};
    std::vector<StreamState> streams;
    build_staggered_reads(sb, 1, 31000, streams);
    double t0 = cur_ns;
    auto dr = run_dram_stream(frontend, mem, dram_cycle, streams, 8, true);
    cur_ns = dr.end_dram_cycle * DRAM_TCK_NS + 64 * HOST_TCK_NS;
    advance_dram_to(mem, dram_cycle, ns_to_dram_ceil(cur_ns));
    other_ns += (cur_ns - t0);
  }

  for (int layer = 0; layer < layers; ++layer) {
    int64_t w_base = static_cast<int64_t>(layer) * 760;  // 28*760 = 21,280 rows
    int64_t kv_base = 22000 + static_cast<int64_t>(layer) * 140;  // 22000..25920 (supports up to 8K FP16!)

    run_host_op(rmsnorm_1536_cyc, host_ops_ns);
    run_host_op(act_1536_cyc, tail_act_ns);
    run_linear(b_qkv, w_base, qkv_ns);
    run_host_op(qkv_tail_cyc, tail_act_ns);

    double attn_start_ns = cur_ns;
    int64_t host_prep_cyc = rope_cyc + kv_quant_cyc_500 + kv_ingress_cyc_500;
    double ingress_done_ns = attn_start_ns + host_prep_cyc * HOST_TCK_NS;
    int64_t write_trigger_dram = ns_to_dram_ceil(ingress_done_ns) + 1;
    host_ops_ns += (rope_cyc + kv_quant_cyc_500) * HOST_TCK_NS;

    std::vector<StreamState> kv_streams;
    build_staggered_reads(kv_shard_bursts, 4, kv_base, kv_streams);
    advance_dram_to(mem, dram_cycle, ns_to_dram_ceil(attn_start_ns));
    auto kv_dr = run_dram_stream(frontend, mem, dram_cycle, kv_streams, 16, true,
                                 kv_append_bursts, write_trigger_dram, 2048 + layer);
    kv_read_bytes += kv_dr.total_reads * BURST;
    kv_write_bytes += kv_dr.total_writes * BURST;

    double last_read_ns = kv_dr.last_read_dram_cycle * DRAM_TCK_NS;
    double append_done_ns = kv_dr.append_done_dram_cycle * DRAM_TCK_NS;
    double shard_compute_done_ns = ingress_done_ns + attn_shard_compute_cyc * HOST_TCK_NS;
    double shard_done_ns = std::max({last_read_ns + 20 * HOST_TCK_NS,
                                     append_done_ns + 20 * HOST_TCK_NS,
                                     shard_compute_done_ns});
    double attn_done_ns = shard_done_ns + attn_root_delivery_cyc * HOST_TCK_NS;
    attn_ns += (attn_done_ns - (attn_start_ns + (rope_cyc + kv_quant_cyc_500) * HOST_TCK_NS));
    cur_ns = attn_done_ns;
    advance_dram_to(mem, dram_cycle, ns_to_dram_ceil(cur_ns));

    run_host_op(act_1536_cyc, tail_act_ns);
    run_linear(b_o, w_base + 60, o_ns);
    run_host_op(o_tail_cyc, tail_act_ns);

    run_host_op(residual_1536_cyc, host_ops_ns);
    run_host_op(rmsnorm_1536_cyc, host_ops_ns);
    run_host_op(act_1536_cyc, tail_act_ns);

    run_linear(b_gateup, w_base + 110, gateup_ns);
    run_host_op(gateup_tail_cyc, tail_act_ns);

    run_host_op(swiglu_8960_cyc, host_ops_ns);
    run_host_op(act_8960_cyc, tail_act_ns);

    run_linear(b_down, w_base + 540, down_ns);
    run_host_op(down_tail_cyc, tail_act_ns);
    run_host_op(residual_1536_cyc, host_ops_ns);
  }

  double block_28L_ns = cur_ns - other_ns;

  // Final RMSNorm + lm_head (151,936 x 1,536) + argmax
  run_host_op(rmsnorm_1536_cyc, other_ns);
  {
    int64_t b_lm = 0;
    bool lm_is_bank = (lm_mode != "host_w8");
    if (lm_mode == "bank_w8" || lm_mode == "host_w8") {
      b_lm = 151936LL * 1538LL;  // 233,677,568 B
    } else if (lm_mode == "bank_w4g32") {
      b_lm = 151936LL * 960LL;   // 145,858,560 B
    } else if (lm_mode == "bank_w4g64") {
      b_lm = 151936LL * 864LL;   // 131,272,704 B
    }
    if (lm_is_bank) run_host_op(act_1536_cyc, other_ns);
    int64_t total_bursts = (b_lm + BURST - 1) / BURST;
    int64_t sb[2] = {total_bursts / 2, total_bursts - total_bursts / 2};
    std::vector<StreamState> streams;
    build_staggered_reads(sb, 4, 26000, streams);
    advance_dram_to(mem, dram_cycle, ns_to_dram_ceil(cur_ns));
    double t0 = cur_ns;
    auto dr = run_dram_stream(frontend, mem, dram_cycle, streams, 32, false);
    double dram_dt = dr.end_dram_cycle * DRAM_TCK_NS - t0;
    double dt = lm_is_bank ? dram_dt : std::max(dram_dt, static_cast<double>(b_lm) / 4.0);
    cur_ns = t0 + dt;
    advance_dram_to(mem, dram_cycle, ns_to_dram_ceil(cur_ns));
    lm_head_ns += dt;
    lm_head_bytes += b_lm;
    run_host_op(lm_is_bank ? 68 : 37984, other_ns);
  }

  frontend->finalize();
  mem->finalize();
  std::ofstream stats(stats_path);
  mem->print_stats(stats);

  std::cout << std::fixed << std::setprecision(4)
            << "{"
            << "\"w_scheme\":\"" << w_scheme << "\","
            << "\"kv_scheme\":\"" << kv_scheme << "\","
            << "\"lm_mode\":\"" << lm_mode << "\","
            << "\"ctx\":" << ctx << ","
            << "\"warm_tokens\":" << warm_tokens << ","
            << "\"cold_tokens\":" << cold_tokens << ","
            << "\"block_28L_ms\":" << (block_28L_ns / 1e6) << ","
            << "\"lm_head_ms\":" << (lm_head_ns / 1e6) << ","
            << "\"full_tpot_ms\":" << (cur_ns / 1e6) << ","
            << "\"tok_per_sec\":" << (1000.0 / (cur_ns / 1e6)) << ","
            << "\"breakdown_ms\":{"
            << "\"qkv\":" << (qkv_ns / 1e6) << ","
            << "\"o\":" << (o_ns / 1e6) << ","
            << "\"gateup\":" << (gateup_ns / 1e6) << ","
            << "\"down\":" << (down_ns / 1e6) << ","
            << "\"attn\":" << (attn_ns / 1e6) << ","
            << "\"host_ops\":" << (host_ops_ns / 1e6) << ","
            << "\"tail_act\":" << (tail_act_ns / 1e6) << ","
            << "\"lm_head\":" << (lm_head_ns / 1e6) << ","
            << "\"other\":" << (other_ns / 1e6)
            << "},"
            << "\"bytes\":{"
            << "\"linear_28L\":" << linear_bytes << ","
            << "\"kv_read_28L\":" << kv_read_bytes << ","
            << "\"kv_write_28L\":" << kv_write_bytes << ","
            << "\"lm_head\":" << lm_head_bytes
            << "}"
            << "}\n";
  return 0;
}
