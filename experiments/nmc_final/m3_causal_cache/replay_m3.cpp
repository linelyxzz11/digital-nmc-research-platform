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

struct ReadReq {
  int bank;
  std::int64_t address;
};

struct WriteReq {
  int bank;
  std::int64_t address;
};

struct Stream {
  std::vector<ReadReq> reads;
  std::size_t next = 0;
  std::size_t completed = 0;
  int pending = 0;
  int last_cycle = -1;
};

int main(int argc, char** argv) {
  if (argc < 7 || argc > 12) {
    std::cerr
        << "replay_m3 config read_trace shard_count window callbacks stats "
           "[write_mode=none|overlap_at:<N>|serial_before|serial_after:<D>] "
           "[issue_mode=shared_pool|rr|bg_aware] "
           "[write_bursts_or_file=0] [append_bank=15]\n";
    return 2;
  }
  const int shards = std::stoi(argv[3]);
  const int window = std::stoi(argv[4]);
  const std::string write_mode = (argc >= 8) ? argv[7] : "none";
  const std::string issue_mode = (argc >= 9) ? argv[8] : "shared_pool";
  const std::string write_spec = (argc >= 10) ? argv[9] : "0";
  const int append_bank = (argc >= 11) ? std::stoi(argv[10]) : 15;

  if (shards < 1 || window < shards || window % shards) {
    throw std::runtime_error("credit window must be divisible by shard count");
  }
  if (append_bank < 0 || append_bank >= 16) {
    throw std::runtime_error("invalid append_bank");
  }

  std::vector<Stream> state(shards);
  std::ifstream rfile(argv[2]);
  if (!rfile) throw std::runtime_error("cannot open read trace");
  std::size_t total_reads = 0;
  for (int stream, bank; rfile >> stream >> bank;) {
    std::int64_t addr;
    if (!(rfile >> addr) || stream < 0 || stream >= shards || bank < 0 ||
        bank >= 16 || addr < 0 || addr % 64) {
      throw std::runtime_error("invalid read trace");
    }
    state[stream].reads.push_back({bank, addr});
    ++total_reads;
  }
  if (!rfile.eof() || !total_reads) {
    throw std::runtime_error("invalid/empty read trace");
  }

  // Parse writes: either an integer count (contiguous in append_bank row 2048)
  // or a path to a write trace file with lines: "<bank> <addr>"
  std::vector<WriteReq> writes;
  if (write_mode != "none") {
    bool is_int = !write_spec.empty() &&
                  std::all_of(write_spec.begin(), write_spec.end(), ::isdigit);
    if (is_int) {
      int n = std::stoi(write_spec);
      const std::int64_t base_addr =
          (static_cast<std::int64_t>(append_bank) * 32768 + 2048) * 8192;
      writes.reserve(n);
      for (int i = 0; i < n; ++i) {
        writes.push_back({append_bank, base_addr + 64LL * i});
      }
    } else {
      std::ifstream wfile(write_spec);
      if (!wfile) throw std::runtime_error("cannot open write trace: " + write_spec);
      for (int bank; wfile >> bank;) {
        std::int64_t addr;
        if (!(wfile >> addr) || bank < 0 || bank >= 16 || addr < 0 || addr % 64) {
          throw std::runtime_error("invalid write trace");
        }
        writes.push_back({bank, addr});
      }
      if (!wfile.eof()) throw std::runtime_error("malformed write trace");
    }
  }
  const int total_writes = static_cast<int>(writes.size());

  auto config = Ramulator::Config::parse_config_file(argv[1]);
  auto* frontend = Ramulator::Factory::create_frontend(config);
  auto* memory = Ramulator::Factory::create_memory_system(config);
  frontend->connect_memory_system(memory);
  memory->connect_frontend(frontend);
  if (memory->get_tx_bytes() != 64) {
    throw std::runtime_error("trace requires a 64 byte burst");
  }

  const bool log_callbacks = (std::string(argv[5]) != "none");
  std::ofstream callbacks;
  if (log_callbacks) {
    callbacks.open(argv[5]);
    if (!callbacks) throw std::runtime_error("cannot open completion log");
    callbacks << "shard,bank,address,send_cycle,done_cycle,controller_depart\n";
  }

  // Ramulator's write callback fires on WR command, not media completion.
  // Charge nCWL + nBL + nWR = 9 + 4 + 12 = 25 DRAM cycles before consumption.
  constexpr int write_guard_cycles = 9 + 4 + 12;

  int overlap_trigger_cycle = -1;
  int serial_after_delay = -1;
  if (write_mode == "none" || write_mode == "serial_before") {
    // handled directly
  } else if (write_mode.rfind("overlap_at:", 0) == 0) {
    overlap_trigger_cycle = std::stoi(write_mode.substr(11));
    if (overlap_trigger_cycle < 0) throw std::runtime_error("invalid overlap_at");
  } else if (write_mode.rfind("serial_after:", 0) == 0) {
    serial_after_delay = std::stoi(write_mode.substr(13));
    if (serial_after_delay < 0) throw std::runtime_error("invalid serial_after");
  } else {
    throw std::runtime_error("unknown write_mode: " + write_mode);
  }

  int cycle = 0;
  int writes_issued = 0;
  int writes_ready = 0;
  int first_write_issue_cycle = -1;
  int last_write_ready_cycle = -1;
  int write_done_cycle = 0;

  if (write_mode == "serial_before" && total_writes > 0) {
    while (writes_ready < total_writes) {
      if (cycle == 100000) throw std::runtime_error("serial_before write timeout");
      if (writes_issued < total_writes) {
        const auto& w = writes[writes_issued];
        if (frontend->receive_external_requests(
                Ramulator::Request::Type::Write, w.address, 0,
                [&](Ramulator::Request&) {
                  ++writes_ready;
                  last_write_ready_cycle = cycle;
                },
                64)) {
          if (first_write_issue_cycle < 0) first_write_issue_cycle = cycle;
          ++writes_issued;
        }
      }
      memory->tick();
      ++cycle;
    }
    for (int i = 0; i < write_guard_cycles; ++i, ++cycle) memory->tick();
    write_done_cycle = cycle;
  }

  int live = 0;
  int peak_live = 0;
  int sender = 0;
  int last_bg = -1;
  std::size_t completed_reads = 0;
  std::size_t reads_issued = 0;
  const int quota = (issue_mode == "shared_pool") ? window : (window / shards);

  int reads_finished_cycle = -1;

  auto writes_pending = [&]() -> bool {
    if (total_writes == 0 || write_mode == "none" || write_mode == "serial_before") {
      return false;
    }
    if (writes_ready < total_writes) return true;
    return cycle < last_write_ready_cycle + 1 + write_guard_cycles;
  };

  while (completed_reads < total_reads || writes_pending()) {
    if (cycle == 10000000) throw std::runtime_error("timed out with undrained requests");

    if (completed_reads == total_reads && reads_finished_cycle < 0) {
      reads_finished_cycle = cycle;
    }

    bool sent_this_cycle = false;
    bool allow_write = false;
    if (writes_issued < total_writes) {
      if (overlap_trigger_cycle >= 0 && cycle >= overlap_trigger_cycle) {
        allow_write = true;
      } else if (serial_after_delay >= 0 && reads_finished_cycle >= 0 &&
                 cycle >= reads_finished_cycle + serial_after_delay) {
        allow_write = true;
      }
    }

    if (allow_write) {
      const auto& w = writes[writes_issued];
      if (frontend->receive_external_requests(
              Ramulator::Request::Type::Write, w.address, 0,
              [&](Ramulator::Request&) {
                ++writes_ready;
                last_write_ready_cycle = cycle;
              },
              64)) {
        if (first_write_issue_cycle < 0) first_write_issue_cycle = cycle;
        ++writes_issued;
        sent_this_cycle = true;
      }
    }

    if (!sent_this_cycle && live < window && reads_issued < total_reads) {
      int chosen = -1;
      if (issue_mode == "bg_aware") {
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
      }
      if (chosen < 0) {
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
                  if (returned.addr != request.address ||
                      returned.addr_vec.at(2) * 4 + returned.addr_vec.at(3) != request.bank ||
                      returned.addr_vec.at(0) != 0 || cycle < issue ||
                      state[id].pending <= 0) {
                    throw std::runtime_error("completion address, bank or credit differs");
                  }
                  if (log_callbacks) {
                    callbacks << id << ',' << request.bank << ',' << request.address
                              << ',' << issue << ',' << cycle << ',' << returned.depart << '\n';
                  }
                  ++completed_reads;
                  --live;
                  --state[id].pending;
                  ++state[id].completed;
                  state[id].last_cycle = cycle;
                },
                64)) {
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

  if (total_writes > 0 && write_mode != "serial_before" && write_mode != "none") {
    write_done_cycle = last_write_ready_cycle + 1 + write_guard_cycles;
  }

  if (live != 0) throw std::runtime_error("all reads completed but credits still outstanding");
  for (const auto& stream : state) {
    if (stream.completed != stream.reads.size() || stream.pending) {
      throw std::runtime_error("read count mismatch");
    }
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

  std::cout << "{\"completed_reads\":" << completed_reads
            << ",\"completed_writes\":" << writes_ready
            << ",\"elapsed_cycles\":" << cycle
            << ",\"last_read_cycle\":" << last_read_cycle
            << ",\"write_start_cycle\":" << first_write_issue_cycle
            << ",\"write_done_cycle\":" << write_done_cycle
            << ",\"clock_ns\":" << memory->get_tCK()
            << ",\"peak_outstanding\":" << peak_live
            << ",\"shard_last_cycles\":[";
  for (int i = 0; i < shards; ++i) {
    if (i) std::cout << ',';
    std::cout << (state[i].last_cycle + 1);
  }
  std::cout << "]}\n";
}
