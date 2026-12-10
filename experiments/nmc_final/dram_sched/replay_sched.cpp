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
  if (argc < 7 || argc > 11) {
    std::cerr << "replay_sched config trace shard_count window callbacks stats "
                 "[append_mode=serial_before|overlap_start|none] "
                 "[issue_mode=rr|bg_aware|shared_pool|shard1_first] "
                 "[write_bursts=12] [append_bank=13]\n";
    return 2;
  }
  const int shards = std::stoi(argv[3]);
  const int window = std::stoi(argv[4]);
  const std::string append_mode = (argc >= 8) ? argv[7] : "serial_before";
  const std::string issue_mode = (argc >= 9) ? argv[8] : "rr";
  const int write_bursts = (argc >= 10) ? std::stoi(argv[9]) : 12;
  const int append_bank = (argc >= 11) ? std::stoi(argv[10]) : 13;

  if (shards < 1 || window < shards || window % shards) {
    throw std::runtime_error("credit window must be divisible by shard count");
  }
  if (append_bank < 0 || append_bank >= 16) {
    throw std::runtime_error("invalid append_bank");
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

  std::ofstream callbacks(argv[5]);
  if (!callbacks) throw std::runtime_error("cannot open completion log");
  callbacks << "shard,bank,address,send_cycle,done_cycle,controller_depart\n";

  int cycle = 0;
  int writes_issued = 0;
  int writes_ready = 0;
  int last_write_ready_cycle = -1;
  int append_done_cycle = 0;
  // Bank append_bank, row 2048. The cold layout uses only low rows.
  const std::int64_t append_address = (static_cast<std::int64_t>(append_bank) * 32768 + 2048) * 8192;
  // Ramulator's write callback fires on WR command, not media completion.
  // Charge nCWL + nBL + nWR = 9 + 4 + 12 = 25 DRAM cycles before consumption.
  constexpr int write_guard_cycles = 9 + 4 + 12;

  int overlap_trigger_cycle = -1;
  if (append_mode == "overlap_at_614") {
    overlap_trigger_cycle = 615;
  } else if (append_mode.rfind("overlap_at:", 0) == 0) {
    overlap_trigger_cycle = std::stoi(append_mode.substr(11));
    if (overlap_trigger_cycle < 0) throw std::runtime_error("invalid overlap_at trigger");
  }

  if (append_mode == "serial_before" && write_bursts > 0) {
    while (writes_ready < write_bursts) {
      if (cycle == 10000) throw std::runtime_error("KV append did not issue");
      if (writes_issued < write_bursts && frontend->receive_external_requests(
          Ramulator::Request::Type::Write, append_address + 64 * writes_issued, 0,
          [&](Ramulator::Request&) { ++writes_ready; last_write_ready_cycle = cycle; }, 64)) {
        ++writes_issued;
      }
      memory->tick();
      ++cycle;
    }
    for (int i = 0; i < write_guard_cycles; ++i, ++cycle) memory->tick();
    append_done_cycle = cycle;
  } else if (append_mode == "none") {
    writes_issued = write_bursts;
    writes_ready = write_bursts;
    append_done_cycle = 0;
  } else if (append_mode != "overlap_start" && append_mode != "overlap_tail" &&
             overlap_trigger_cycle < 0) {
    throw std::runtime_error("unknown append_mode: " + append_mode);
  }

  int live = 0;
  int peak_live = 0;
  int sender = (issue_mode == "shard1_first" && shards > 1) ? 1 : 0;
  int last_bg = -1;
  std::size_t completed = 0;
  const int quota = (issue_mode == "shared_pool") ? window : (window / shards);

  // For overlap_tail, start issuing writes once 90% of reads are issued
  const std::size_t tail_write_trigger = (total * 9) / 10;
  std::size_t reads_issued = 0;

  while (completed < total || writes_ready < write_bursts ||
         (write_bursts > 0 && append_mode != "serial_before" && append_mode != "none" &&
          cycle < last_write_ready_cycle + 1 + write_guard_cycles)) {
    if (cycle == 10000000) throw std::runtime_error("timed out with undrained requests");

    bool sent_this_cycle = false;
    // In overlap_start, overlap_at:<N> (causal: after Q+append host link finishes), or overlap_tail
    if ((append_mode == "overlap_start" ||
         (overlap_trigger_cycle >= 0 && cycle >= overlap_trigger_cycle) ||
         (append_mode == "overlap_tail" && reads_issued >= tail_write_trigger)) &&
        writes_issued < write_bursts) {
      if (frontend->receive_external_requests(
              Ramulator::Request::Type::Write, append_address + 64 * writes_issued, 0,
              [&](Ramulator::Request&) {
                ++writes_ready;
                last_write_ready_cycle = cycle;
              }, 64)) {
        ++writes_issued;
        sent_this_cycle = true;
      }
    }

    if (!sent_this_cycle && live < window && reads_issued < total) {
      int chosen = -1;
      if (issue_mode == "bg_aware") {
        // First pass: look for a ready shard targeting a different bank group than last_bg
        for (int j = 0; j < shards; ++j) {
          int id = (sender + j) % shards;
          auto& stream = state[id];
          if (stream.next == stream.reads.size() || stream.pending >= quota) continue;
          int bg = stream.reads[stream.next].bank / 4;
          if (bg != last_bg) {
            chosen = id;
            break;
          }
        }
        // Fallback: any ready shard
        if (chosen < 0) {
          for (int j = 0; j < shards; ++j) {
            int id = (sender + j) % shards;
            auto& stream = state[id];
            if (stream.next == stream.reads.size() || stream.pending >= quota) continue;
            chosen = id;
            break;
          }
        }
      } else {
        for (int j = 0; j < shards; ++j) {
          int id = (sender + j) % shards;
          auto& stream = state[id];
          if (stream.next == stream.reads.size() || stream.pending >= quota) continue;
          chosen = id;
          break;
        }
      }

      if (chosen >= 0) {
        auto& stream = state[chosen];
        auto request = stream.reads[stream.next];
        int issue = cycle;
        int id = chosen;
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
          ++reads_issued;
          peak_live = std::max(peak_live, live);
          last_bg = request.bank / 4;
          sender = (id + 1) % shards;
        }
      }
    }

    memory->tick();
    ++cycle;
  }

  if (append_mode != "serial_before" && append_mode != "none" && write_bursts > 0) {
    append_done_cycle = last_write_ready_cycle + 1 + write_guard_cycles;
  }

  if (live != 0)
    throw std::runtime_error("all reads completed but credits still outstanding");
  for (const auto& stream : state) {
    if (stream.completed != stream.reads.size() || stream.pending)
      throw std::runtime_error("read count mismatch");
  }

  int last_read_cycle = 0;
  for (const auto& stream : state) {
    last_read_cycle = std::max(last_read_cycle, stream.last_cycle + 1);
  }

  frontend->finalize();
  memory->finalize();
  std::ofstream stats(argv[6]);
  if (!stats) throw std::runtime_error("cannot open stats log");
  memory->print_stats(stats);

  std::cout << "{\"completed_reads\":" << completed
            << ",\"elapsed_cycles\":" << cycle
            << ",\"last_read_cycle\":" << last_read_cycle
            << ",\"clock_ns\":" << memory->get_tCK()
            << ",\"append_done_cycle\":" << append_done_cycle
            << ",\"peak_outstanding\":" << peak_live
            << ",\"shard_last_cycles\":[";
  for (int i = 0; i < shards; ++i) {
    if (i) std::cout << ',';
    std::cout << (state[i].last_cycle + 1);
  }
  std::cout << "]}\n";
}
