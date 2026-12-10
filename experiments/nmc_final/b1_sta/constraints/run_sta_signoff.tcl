# ==============================================================================
# Sign-off STA & P&R Script Template (Vivado / OpenSTA compatible)
# Run on target HX1P35 FPGA (Vivado) or ASIC cell library (OpenSTA/PrimeTime)
# to close Codex Blocker B1 (500 MHz timing sign-off).
# ==============================================================================
#
# --- OpenSTA flow (ASIC / Liberty cell library) ---
#   read_liberty <target_foundry_slow_corner.lib>
#   read_verilog <synthesized_gate_netlist.v>
#   link_design kv_attention_stream
#   read_sdc nmc_attention_500mhz.sdc
#   report_checks -path_delay max -fields {slew cap input_pins nets fanout} -digits 4 -group_count 10
#   report_checks -path_delay min -digits 4 -group_count 5
#   report_tns
#   report_wns
#   report_clock_min_period
#   report_power
#
# --- Vivado / FPGA P&R flow (HX1P35 or UltraScale+ reference part) ---
#   set PART "xcvu9p-flga2104-2L-e" ;# Replace with proprietary HX1P35 part ID
#   read_verilog -sv [list \
#       ../../NMC_kv_attention_rtl_20261207/kv_math.sv \
#       ../rtl/kv_shard_kivi4_pipe.sv \
#       ../rtl/kv_root_pipe.sv \
#   ]
#   synth_design -top kv_shard_kivi4 -part $PART -include_dirs {/tmp/nmc_b1_sta}
#   read_xdc nmc_attention_500mhz.sdc
#   opt_design
#   place_design
#   phys_opt_design -directive AggressiveExplore
#   route_design
#   phys_opt_design -directive AggressiveExplore
#   report_timing_summary -delay_type min_max -report_unconstrained -max_paths 10 -file post_route_timing.rpt
#   report_utilization -hierarchical -file post_route_util.rpt
#   report_power -file post_route_power.rpt
