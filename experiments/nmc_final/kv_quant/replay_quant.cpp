// Parameterized Ramulator 2.1 DDR4-1600K replay with configurable append bursts
// Derived directly from NMC_kv_attention_rtl_20261207/replay_with_append.cpp
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ramulator/base/config.h"
#include "ramulator/base/factory.h"
#include "ramulator/base/request.h"
#include "ramulator/frontend/i_frontend.h"
#include "ramulator/memory_system/i_memory_system.h"

struct Read {
  int bank;
  std::int64_t address;
};

struct Stream {
  std::vector<Read> reads;
  std::size_t next = 0;
  std::size_t completed = 0;
  int pending = 0;
  int last_cycle = -1;
};

int main(int argc, char** argv) {
  if (argc != 8) {
    std::cerr << "replay_quant config trace shard_count window append_bursts callbacks stats\n";
    return 2;
  }
  const int shards = std::stoi(argv[3]);
  const int window = std::stoi(argv[4]);
  const int write_bursts = std::stoi(argv[5]);
  if (shards < 1 || window < shards || window % shards) {
    throw std::runtime_error("credit window must be divisible by shard count");
  }
  if (write_bursts < 1 || write_bursts > 64) {
    throw std::runtime_error("invalid append_bursts");
  }
  std::vector<Stream> state(shards);
  std::ifstream file(argv[2]);
  if (!file) throw std::runtime_error("cannot open trace");
  std::size_t total = 0;
  for (int stream, bank; file >> stream >> bank; ) {
    std::int64_t addr;
    if (!(file >> addr) || stream < 0 || stream >= shards || bank < 0 ||
        bank >= 16 || addr < 0 || addr % 64)
      throw std::runtime_error("invalid read trace");
    state[stream].reads.push_back({bank, addr});
    ++total;
  }
  if (!file.eof() || !total) throw std::runtime_error("invalid/empty read trace");

  auto config = Ramulator::Config::parse_config_file(argv[1]);
  auto* frontend = Ramulator::Factory::create_frontend(config);
  auto* memory = Ramulator::Factory::create_memory_system(config);
  frontend->connect_memory_system(memory);
  memory->connect_frontend(frontend);
  if (memory->get_tx_bytes() != 64)
    throw std::runtime_error("trace requires a 64 byte burst");
  std::ofstream callbacks(argv[6]);
  if (!callbacks) throw std::runtime_error("cannot open completion log");
  callbacks << "shard,bank,address,send_cycle,done_cycle,controller_depart\n";
  int cycle = 0;
  int writes_issued = 0, writes_ready = 0;
  // Bank 13, row 2048. The existing cold layout uses only low rows.
  constexpr std::int64_t append_address = (13LL * 32768 + 2048) * 8192;
  while (writes_ready < write_bursts) {
    if (cycle == 10000) throw std::runtime_error("KV append did not issue");
    if (writes_issued < write_bursts && frontend->receive_external_requests(
        Ramulator::Request::Type::Write, append_address + 64 * writes_issued, 0,
        [&](Ramulator::Request&) { ++writes_ready; }, 64)) ++writes_issued;
    memory->tick();
    ++cycle;
  }
  // Charge nCWL + nBL + nWR (9 + 4 + 12 = 25 DRAM cycles) before allowing new KV use.
  constexpr int write_guard_cycles = 9 + 4 + 12;
  for (int i = 0; i < write_guard_cycles; ++i, ++cycle) memory->tick();
  const int append_done_cycle = cycle;
  int live = 0;
  int peak_live = 0;
  int sender = 0;
  std::size_t completed = 0;
  const int quota = window / shards;
  while (completed < total) {
    if (cycle == 10000000) throw std::runtime_error("timed out with undrained reads");
    if (live < window) {
      for (int j = 0; j < shards; ++j) {
        int id = (sender + j) % shards;
        auto& stream = state[id];
        if (stream.next == stream.reads.size() || stream.pending >= quota) continue;
        auto request = stream.reads[stream.next];
        int issue = cycle;
        if (frontend->receive_external_requests(
                Ramulator::Request::Type::Read, request.address, 0,
                [&, id, request, issue](Ramulator::Request& returned) {
                  if (returned.addr != request.address || returned.addr_vec.at(2) * 4 +
                      returned.addr_vec.at(3) != request.bank ||
                      returned.addr_vec.at(0) != 0 || cycle < issue ||
                      state[id].pending <= 0)
                    throw std::runtime_error("completion address, bank or credit differs");
                  callbacks << id << ',' << request.bank << ',' << request.address << ','
                            << issue << ',' << cycle << ',' << returned.depart << '\n';
                  ++completed;
                  --live;
                  --state[id].pending;
                  ++state[id].completed;
                  state[id].last_cycle = cycle;
                }, 64)) {
          ++stream.next;
          ++stream.pending;
          ++live;
          peak_live = std::max(peak_live, live);
          sender = (id + 1) % shards;
        }
        break;
      }
    }
    memory->tick();
    ++cycle;
  }
  if (live != 0)
    throw std::runtime_error("all reads completed but credits still outstanding");
  for (const auto& stream : state) {
    if (stream.completed != stream.reads.size() || stream.pending)
      throw std::runtime_error("read count mismatch");
  }
  frontend->finalize();
  memory->finalize();
  std::ofstream stats(argv[7]);
  if (!stats) throw std::runtime_error("cannot open stats log");
  memory->print_stats(stats);
  std::cout << "{\"completed_reads\":" << completed << ",\"elapsed_cycles\":" << cycle
            << ",\"clock_ns\":" << memory->get_tCK()
            << ",\"append_bursts\":" << write_bursts
            << ",\"append_done_cycle\":" << append_done_cycle
            << ",\"peak_outstanding\":" << peak_live << "}\n";
}
