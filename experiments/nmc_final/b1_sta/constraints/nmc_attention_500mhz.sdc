# ==============================================================================
# SDC Timing Constraints for SmolLM2-135M NMC Attention RTL (500 MHz Target)
# Target: HX1P35 FPGA / 16nm-class ASIC Sign-off (2.000 ns clock period)
# Modules covered: kv_attention_stream (top), kv_shard / kv_shard_int8_opt /
#                  kv_shard_kivi4 (2x shards), kv_root (merge + reciprocal)
# ==============================================================================

# 1. Primary 500 MHz system clock (2.000 ns period, 50% duty cycle)
create_clock -name clk -period 2.000 -waveform {0.000 1.000} [get_ports clk]

# 2. Clock uncertainty (jitter + skew budget for 500 MHz sign-off)
#    Setup uncertainty: 0.120 ns (6% of 2.0 ns period)
#    Hold  uncertainty: 0.050 ns
set_clock_uncertainty -setup 0.120 [get_clocks clk]
set_clock_uncertainty -hold  0.050 [get_clocks clk]

# 3. Reset false-path (synchronous release assumed at system boundary)
set_false_path -from [get_ports rst_n]

# 4. Registered I/O boundary budgets (20% of period = 0.400 ns max external delay,
#    assuming on-chip SRAM / reorder-buffer / host-bridge registers directly drive
#    and capture all 512-bit stream beats and 32-bit output words)
set_input_delay  -clock clk -max 0.400 [remove_from_collection [all_inputs] [get_ports {clk rst_n}]]
set_input_delay  -clock clk -min 0.100 [remove_from_collection [all_inputs] [get_ports {clk rst_n}]]
set_output_delay -clock clk -max 0.400 [all_outputs]
set_output_delay -clock clk -min 0.100 [all_outputs]

# 5. Explicitly forbid unverified multicycle/false-path waivers on arithmetic paths:
#    - Shard DOT -> UPDATE pipeline must close single-cycle (1.880 ns net budget)
#    - Shard -> Root inspect_head/inspect_lane -> inspect_max/den/num read path
#      must close single-cycle (or be explicitly registered at the shard boundary
#      with +1 cycle latency in kv_root)
#    - Root output_ready -> pipe_advance stall fanout must close single-cycle
#      across all 8 pipeline stages (consider registering output_ready via skid
#      buffer if P&R routing fanout violates 2.0 ns on the target part).
