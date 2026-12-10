`timescale 1ns/1ps
module tb_nmc_mesh_system;
    localparam integer N=64;
    logic clk=0,rst_n=0;
    always #5 clk=~clk;
    initial begin #100000000; $fatal(1,"global RTL setup/execution timeout"); end
    logic [N-1:0] task_valid=0,compute_mask=0,result_psum=0;
    wire [N-1:0] task_ready,local_done;
    logic [15:0] local_m[0:N-1],local_k[0:N-1],row_base[0:N-1];
    logic [7:0] result_dst[0:N-1],endpoint_parent[0:N-1];
    logic [N-1:0] endpoint_enable=0,endpoint_reduce=0,endpoint_forward=0;
    logic [15:0] endpoint_base[0:N-1],endpoint_count[0:N-1];
    logic [63:0] endpoint_sources[0:N-1];
    logic mask_cfg_valid=0;
    logic [7:0] mask_cfg_tile=0,mask_cfg_index=0;
    logic [63:0] mask_cfg_sources=0;
    logic host_packet_valid=0,host_packet_two=1,host_response_ready=1;
    wire host_packet_ready,host_response_valid;
    logic [127:0] host_header=0,host_payload=0;
    wire [127:0] host_response;
    logic [N-1:0] eject_enable='1;
    logic memory_select=0,memory_valid=0,memory_write=0,memory_response_ready=0;
    logic [7:0] memory_tile=0;
    logic [15:0] memory_address=0;
    logic [31:0] memory_data=0;
    logic [3:0] memory_strb=0;
    wire memory_ready,memory_response_valid,memory_error;
    wire [31:0] memory_response;
    wire idle,error;
    wire [N-1:0] trace_rx_valid,trace_rx_ready,trace_result_valid,trace_result_ready;
    wire [129:0] trace_rx_flit[0:N-1];
    logic transaction_clear=0;
    logic retain_mask_cfg=0;
    logic weight_packet_valid=0,weight_gateway_sel=0;
    logic [127:0] weight_header=0,weight_payload=0;
    wire weight_packet_ready;
    wire [7:0] weight_ingress_tile;
    logic local_ingress,pingpong,prefetch;
    integer weight_counts[0:63],prefetch_start,prefetch_end,prefetch_bytes;
    integer weight_end,read_end,traffic_fd,last_weight_send=-2;
    integer weight_request_hops[0:N-1][0:3];
    integer weight_ack_hops[0:N-1][0:3];
    integer gateway_packets[0:N-1];
    logic [15:0] task_weight_base=0;
    localparam [N-1:0] WIDE_WEIGHT_TILES=64'h0001030f1f3f7ffe;
    nmc_mesh_system #(.WIDE_WEIGHT_TILES(WIDE_WEIGHT_TILES), .FAST_WEIGHT_WRITES(1),
        .LOCAL_WEIGHT_INGRESS(1), .PINGPONG_WEIGHT(1)) dut(.*);
    string case_dir,wave_path;
    integer config_file,weights_file,masks_file,inputs_file,trace_fd,summary_fd,read_fd;
    integer code,tile,m,k,base,destination,psum,forwarding,reducing,enabled,outputs;
    integer cycle=0,load_start=0,compute_start=0,finish_cycle=0,phase=0;
    integer config_words[0:3],stall_until=0,abort_cycle=-1;
    integer input_limit=8,input_sent=0,window_fd;
    integer observed_sent=0,observed_acks=0;
    integer acks=0,dones=0,phase_done_count=0;
    logic recording=0;
    logic kernel_recording=0;
    integer observations_fd,writes_fd;
    // Testbench-only counters; production hardware and ready/valid are unchanged.
    integer observed[0:N-1][0:12];
    logic [63:0] mask;
    logic [15:0] address;
    logic [31:0] data,returned;
    logic [3:0] strb;
    logic [127:0] packet_h,packet_p;
    wire abort_now=recording && phase==0 && abort_cycle>=0 && cycle-compute_start==abort_cycle;

    for (genvar t=0;t<N;t=t+1) begin: checks
        for (genvar d=0;d<4;d=d+1) begin: weight_hops
            logic packet_is_weight=0;
            wire [129:0] flit=dut.mesh.routers[t].router.out_flit[d];
            always @(posedge clk) begin
                if (!rst_n) begin
                    packet_is_weight<=0;
                    weight_request_hops[t][d]<=0;
                    weight_ack_hops[t][d]<=0;
                end else if (dut.mesh.routers[t].router.out_valid[d] &&
                             dut.mesh.routers[t].router.out_ready[d]) begin
                    case (flit[129:128])
                        2'b00: begin
                            packet_is_weight<=flit[3:0]==5;
                            if (flit[3:0]==5)
                                weight_request_hops[t][d]<=weight_request_hops[t][d]+1;
                        end
                        2'b01, 2'b10: begin
                            if (packet_is_weight)
                                weight_request_hops[t][d]<=weight_request_hops[t][d]+1;
                            if (flit[129:128]==2'b10) packet_is_weight<=0;
                        end
                        2'b11: if (flit[3:0]==3 && flit[59:44]>=16'h4000)
                            weight_ack_hops[t][d]<=weight_ack_hops[t][d]+1;
                    endcase
                end
            end
        end
        logic held=0;
        logic [174:0] snapshot;
        wire [174:0] bundle={dut.result_tid[t],dut.result_destination[t],dut.result_base[t],
                             dut.result_mask[t],dut.result_data[t],dut.result_kind[t],dut.result_last[t]};
        logic out_held=0;
        logic [129:0] out_snapshot;
        always @(posedge clk) begin
            if (!rst_n || !recording) begin
                for(integer s=0;s<13;s=s+1) observed[t][s]<=0;
            end else begin
                observed[t][0]<=observed[t][0]+1;
                if(kernel_recording) observed[t][1]<=observed[t][1]+1;
                if(dut.nodes[t].compute.mac_enable) observed[t][2]<=observed[t][2]+1;
                if(dut.tx_valid[t] && !dut.tx_ready[t]) observed[t][3]<=observed[t][3]+1;
                if(dut.nodes[t].endpoint_rx_valid && dut.nodes[t].endpoint_rx_ready) observed[t][6]<=observed[t][6]+1;
                if(dut.nodes[t].endpoint.state!=0) observed[t][7]<=observed[t][7]+1;
                if(dut.nodes[t].root_write && !dut.nodes[t].root_ready) observed[t][8]<=observed[t][8]+1;
                if(dut.nodes[t].ni.count>observed[t][11]) observed[t][11]<=dut.nodes[t].ni.count;
                if(dut.nodes[t].endpoint.count>observed[t][12]) observed[t][12]<=int'(dut.nodes[t].endpoint.count);
                if(dut.nodes[t].root_write && dut.nodes[t].root_ready) begin
                    observed[t][9]<=observed[t][9]+$countones(dut.nodes[t].root_mask);
                    $fdisplay(writes_fd,"%0d,%0d,%0d,%04h,%h,%032h",phase,cycle,t,
                        dut.nodes[t].root_addr,dut.nodes[t].root_mask,dut.nodes[t].root_data);
                end
                // Blocking additions are confined to testbench diagnostic sums.
                for(integer p=0;p<5;p=p+1) begin
                    if(dut.mesh.routers[t].router.out_valid[p] && !dut.mesh.routers[t].router.out_ready[p])
                        observed[t][4]=observed[t][4]+1;
                    if(p<4 && dut.mesh.routers[t].router.out_valid[p] && dut.mesh.routers[t].router.out_ready[p])
                        observed[t][5]=observed[t][5]+1;
                    if(dut.mesh.routers[t].router.count[p]>observed[t][10])
                        observed[t][10]=dut.mesh.routers[t].router.count[p];
                end
            end
            if (!rst_n) begin held<=0;out_held<=0;end
            else begin
                if (held && (!trace_result_valid[t] || bundle!==snapshot))
                    $fatal(1,"Tile %0d ResultBeat changed while blocked",t);
                held<=trace_result_valid[t] && !trace_result_ready[t];snapshot<=bundle;
                if (out_held && (!trace_rx_valid[t] || trace_rx_flit[t]!==out_snapshot))
                    $fatal(1,"Tile %0d routed flit changed while blocked",t);
                out_held<=trace_rx_valid[t] && !trace_rx_ready[t];out_snapshot<=trace_rx_flit[t];
                for (integer p=0;p<5;p=p+1)
                    if (dut.mesh.routers[t].router.count[p]<0 || dut.mesh.routers[t].router.count[p]>4)
                        $fatal(1,"router FIFO bound violated");
                if (dut.nodes[t].ni.count<0 || dut.nodes[t].ni.count>4)
                    $fatal(1,"NI bound violated");
                if (dut.nodes[t].endpoint.count>2) $fatal(1,"endpoint queue bound violated");
            end
        end
        for(genvar p=0;p<5;p=p+1) begin: router_stability
            logic blocked=0;
            logic [129:0] previous_flit;
            always @(posedge clk) begin
                if(!rst_n) blocked<=0;
                else begin
                    if(blocked && (!dut.mesh.routers[t].router.out_valid[p] ||
                        dut.mesh.routers[t].router.out_flit[p]!==previous_flit))
                        $fatal(1,"router %0d port %0d changed blocked payload",t,p);
                    blocked<=dut.mesh.routers[t].router.out_valid[p] && !dut.mesh.routers[t].router.out_ready[p];
                    previous_flit<=dut.mesh.routers[t].router.out_flit[p];
                end
            end
        end
    end
    always @(posedge clk) if (rst_n && recording) begin
        if (error) $fatal(1,"integrated protocol error at cycle %0d",cycle);
        for (integer t=0;t<N;t=t+1) if (trace_rx_valid[t] && trace_rx_ready[t])
            $fdisplay(trace_fd,"%0d,%0d,%0d,%0d,%032h",phase,cycle,t,trace_rx_flit[t][129:128],trace_rx_flit[t][127:0]);
        if (host_response_valid && host_response_ready) begin
            if (host_response[3:0]==3) acks=acks+1;
            else if (host_response[3:0]==4) begin
                if(!dut.nodes[0].endpoint.completed ||
                   dut.nodes[0].endpoint.completed_words!=endpoint_count[0] ||
                   dut.nodes[0].endpoint.last_seen!=endpoint_sources[0])
                    $fatal(1,"global Done precedes expected source completion");
                for(integer i=0;i<outputs;i=i+1)
                    if(dut.nodes[0].endpoint.accepted[i]!==dut.nodes[0].endpoint.expected[i])
                        $fatal(1,"global Done precedes complete output source coverage");
                dones=dones+1;phase_done_count=phase_done_count+1;
            end
        end
        cycle=cycle+1;
        if (cycle>4000000) $fatal(1,"integrated timeout");
    end

    task automatic access_memory(input bit writing,input integer node,input logic [15:0] addr,
                                 input logic [31:0] value,input logic [3:0] byte_mask,
                                 output logic [31:0] result);
        begin
            @(negedge clk);memory_select=1;memory_valid=1;memory_tile=8'(node);
            memory_write=writing;memory_address=addr;memory_data=value;memory_strb=byte_mask;
            memory_response_ready=0;
            #1; // Let the selected-node ready mux settle before its first edge.
            while (!memory_ready) @(negedge clk);
            @(posedge clk);@(negedge clk);memory_valid=0;
            while (!memory_response_valid) @(negedge clk);
            if (memory_error) $fatal(1,"memory error Tile %0d address %h",node,addr);
            result=memory_response;
            memory_response_ready=1;
            @(posedge clk);@(negedge clk);memory_response_ready=0;memory_select=0;
        end
    endtask
    task automatic configure_masks;
        begin
            masks_file=$fopen({case_dir,"/masks.txt"},"r");
            while (!$feof(masks_file)) begin
                code=$fscanf(masks_file,"%d %d %h\n",tile,base,mask);
                if (code==3) begin
                    @(negedge clk);mask_cfg_valid=1;mask_cfg_tile=8'(tile);mask_cfg_index=8'(base);mask_cfg_sources=mask;
                    @(posedge clk);
                end
            end
            @(negedge clk);mask_cfg_valid=0;$fclose(masks_file);
        end
    endtask
    task automatic load_inputs_serial;
        begin
            inputs_file=$fopen({case_dir,"/inputs.txt"},"r");
            load_start=cycle;
            while (!$feof(inputs_file)) begin
                code=$fscanf(inputs_file,"%h %h\n",packet_h,packet_p);
                if (code==2) begin
                    @(negedge clk);host_packet_valid=1;host_header=packet_h;host_payload=packet_p;
                    #1;
                    while (!host_packet_ready) @(negedge clk);
                    @(posedge clk);@(negedge clk);host_packet_valid=0;
                    while (!host_response_valid) @(negedge clk);
                    if (host_response[3:0]!=3 || host_response[11:4]!=packet_h[19:12] ||
                        host_response[35:20]!=packet_h[35:20] || host_response[59:44]!=packet_h[79:64])
                        $fatal(1,"unexpected input ACK");
                    @(posedge clk);@(negedge clk);
                end
            end
            $fclose(inputs_file);
        end
    endtask

    task automatic load_inputs(input string filename);
        begin
            inputs_file=$fopen({case_dir,"/",filename},"r");
            if (inputs_file==0) $fatal(1,"cannot open packet stream");
            load_start=cycle;input_sent=acks;
            while (!$feof(inputs_file)) begin
                code=$fscanf(inputs_file,"%h %h\n",packet_h,packet_p);
                if (code==2) begin
                    while (input_sent-acks>=input_limit) @(negedge clk);
                    @(negedge clk);
                    host_packet_valid=1;host_header=packet_h;host_payload=packet_p;
                    #1;
                    while (!host_packet_ready) @(negedge clk);
                    @(posedge clk);@(negedge clk);
                    host_packet_valid=0;input_sent=input_sent+1;
                end
            end
            while (acks<input_sent) @(negedge clk);
            $fclose(inputs_file);
        end
    endtask
    integer delivery_fd, schedule_fd, phase_count, expected_weights;
    integer phase_start, weight_start, input_start, read_start;
    integer weight_acks_before, input_acks_before, weight_ack_count, input_ack_count;
    integer dram_fd,dram_bytes_per_cycle=8,phase_weight_bytes;
    string root_dir, previous_dir;
    logic fast_rearm, reuse_mask_cfg;
    integer reuse_inputs_file;

    // Reuse only the exact same software configuration. Clear dynamic Root
    // state on every phase as before. A changed mask file takes the old path.
    function automatic bit same_masks(input string old_dir, new_dir);
        integer old_fd, new_fd, old_status, new_status;
        string old_line, new_line;
        bit identical;
        old_fd=$fopen({old_dir,"/masks.txt"},"r");
        new_fd=$fopen({new_dir,"/masks.txt"},"r");
        if (old_fd==0 || new_fd==0) $fatal(1,"cannot compare reduction masks");
        identical=1;
        do begin
            old_status=$fgets(old_line,old_fd);
            new_status=$fgets(new_line,new_fd);
            if (old_status!=new_status || (old_status!=0 && old_line!=new_line)) identical=0;
        end while (identical && old_status!=0);
        $fclose(old_fd);
        $fclose(new_fd);
        return identical;
    endfunction

    // A single 16 B staging register and a single two-cycle source timer feed
    // both gateways. The global window observes both ingress paths and all ACKs.
    task automatic load_weights(input integer target_phase, output integer bytes_read);
        integer file_handle, status, selector, ready_cycle, sent, index;
        logic [127:0] header_flit, payload_flit;
        string weight_file;
        begin
            weight_file={root_dir,$sformatf("/phase_%0d/weight_packets.txt",target_phase)};
            file_handle=$fopen(weight_file,"r");
            if (file_handle==0) $fatal(1,"cannot open weight stream");
            bytes_read=0;
            sent=acks;
            index=0;
            while (!$feof(file_handle)) begin
                status=$fscanf(file_handle,"%h %h %d\n",header_flit,payload_flit,selector);
                if (status==3) begin
                    if (header_flit[3:0]!=5 || selector<0 || selector>1)
                        $fatal(1,"invalid weight request");
                    ready_cycle=cycle+2;
                    do @(negedge clk); while (cycle<ready_cycle || sent-acks>=input_limit);
                    bytes_read=bytes_read+16;
                    if (local_ingress) begin
                        weight_gateway_sel=1'(selector);
                        weight_header=header_flit;
                        weight_payload=payload_flit;
                        weight_packet_valid=1;
                        #1;
                        while (!weight_packet_ready) @(negedge clk);
                        @(posedge clk);@(negedge clk);
                        weight_packet_valid=0;
                    end else begin
                        host_header=header_flit;
                        host_payload=payload_flit;
                        host_packet_valid=1;
                        #1;
                        while (!host_packet_ready) @(negedge clk);
                        @(posedge clk);@(negedge clk);
                        host_packet_valid=0;
                    end
                    sent=sent+1;
                    index=index+1;
                end else if (!$feof(file_handle)) begin
                    $fatal(1,"invalid weight stream");
                end
            end
            while (acks<sent) @(negedge clk);
            if (index!=weight_counts[target_phase]) $fatal(1,"incorrect weight request count");
            $fclose(file_handle);
        end
    endtask

    task automatic configure_projection;
        begin
            config_file=$fopen({case_dir,"/nodes.txt"},"r");
            if (config_file==0) $fatal(1,"cannot read node configuration");
            compute_mask=0;result_psum=0;
            endpoint_enable=0;endpoint_reduce=0;endpoint_forward=0;
            for (integer t=0;t<N;t=t+1) begin
                local_m[t]=0;local_k[t]=0;row_base[t]=0;result_dst[t]=0;
                endpoint_parent[t]=0;endpoint_base[t]=0;endpoint_count[t]=0;endpoint_sources[t]=0;
            end
            while (!$feof(config_file)) begin
                code=$fscanf(config_file,"%d %d %d %d %d %d %d %d %d %d %h\n",
                    tile,m,k,base,destination,psum,enabled,reducing,forwarding,outputs,mask);
                if (code!=11) $fatal(1,"invalid node configuration");
                local_m[tile]=16'(m);local_k[tile]=16'(k);row_base[tile]=16'(base);
                result_dst[tile]=8'(destination);result_psum[tile]=1'(psum);compute_mask[tile]=(m!=0);
                endpoint_enable[tile]=1'(enabled);endpoint_reduce[tile]=1'(reducing);
                endpoint_forward[tile]=1'(forwarding);endpoint_parent[tile]=8'(destination);
                endpoint_base[tile]=16'(base);endpoint_count[tile]=16'(outputs);endpoint_sources[tile]=mask;
            end
            $fclose(config_file);
            outputs=int'(endpoint_count[0]);
            if (!reuse_mask_cfg) configure_masks();
        end
    endtask

    task automatic finish_phase(input bit require_idle);
        begin
            while (!(phase_done_count==1 && (local_done & compute_mask)==compute_mask &&
                     (!require_idle || idle)))
                @(negedge clk);
            read_start=cycle;
            read_fd=$fopen({case_dir,"/memory.csv"},"w");
            if (read_fd==0) $fatal(1,"cannot open readback file");
            $fdisplay(read_fd,"index,data");
            for (integer i=0;i<outputs;i=i+1) begin
                access_memory(0,0,16'h2000+16'(4*i),0,0,returned);
                $fdisplay(read_fd,"%0d,%08h",i,returned);
            end
            $fclose(read_fd);
            read_end=cycle;
        end
    endtask

    initial begin
        fast_rearm=1;
        local_ingress=$test$plusargs("LOCAL_INGRESS");
        pingpong=$test$plusargs("PINGPONG");
        if (!$value$plusargs("CASE_DIR=%s",root_dir)) $fatal(1,"CASE_DIR required");
        if ($value$plusargs("DRAM_BYTES_PER_CYCLE=%d",dram_bytes_per_cycle) &&
            (dram_bytes_per_cycle<1 || dram_bytes_per_cycle>16))
            $fatal(1,"invalid effective DRAM bandwidth, expected 1..16 bytes per cycle");
        schedule_fd=$fopen({root_dir,"/schedule.txt"},"r");
        if (schedule_fd==0) $fatal(1,"cannot read schedule");
        if ($fscanf(schedule_fd,"%d\n",phase_count)!=1 || phase_count<1)
            $fatal(1,"invalid phase count");
        if (phase_count>64 || dram_bytes_per_cycle!=8) $fatal(1,"invalid fixed-budget run");
        for(integer i=0;i<phase_count;i=i+1)
            if ($fscanf(schedule_fd,"%d\n",weight_counts[i])!=1 || weight_counts[i]<=0)
                $fatal(1,"missing weight count");
        for(integer i=0;i<N;i=i+1) gateway_packets[i]=0;
        traffic_fd=$fopen({root_dir,"/traffic.csv"},"w");
        if (traffic_fd==0) $fatal(1,"cannot open traffic log");
        $fdisplay(traffic_fd,"node,request_hops,ack_hops,injected_packets");
        trace_fd=$fopen({root_dir,"/packets.csv"},"w");
        window_fd=$fopen({root_dir,"/input_window.csv"},"w");
        writes_fd=$fopen({root_dir,"/root_writes.csv"},"w");
        delivery_fd=$fopen({root_dir,"/delivery.csv"},"w");
        dram_fd=$fopen({root_dir,"/dram.csv"},"w");
        if (trace_fd==0 || window_fd==0 || writes_fd==0 || delivery_fd==0 || dram_fd==0)
            $fatal(1,"cannot open trace files");
        $fdisplay(trace_fd,"phase,cycle,node,type,data");
        $fdisplay(window_fd,"phase,cycle,event,node,sequence,outstanding");
        $fdisplay(writes_fd,"phase,cycle,node,address,mask,data");
        $fdisplay(delivery_fd,"phase,start,weight_start,input_start,compute_start,read_start,end,weight_acks,input_acks,prefetch_start,prefetch_end,read_end,weight_wait");
        $fdisplay(dram_fd,"phase,source_bytes,bytes_per_cycle,max_staged_payload_bytes");
        repeat (3) @(negedge clk);
        rst_n=1;
        for (phase=0;phase<phase_count;phase=phase+1) begin
            case_dir={root_dir,$sformatf("/phase_%0d",phase)};
            phase_start=cycle;
            reuse_mask_cfg=0;
            if (phase!=0 && fast_rearm) reuse_mask_cfg=same_masks(previous_dir,case_dir);
            if (phase!=0) begin
                if (!idle || !(&task_ready)) $fatal(1,"mesh must be idle before transaction clear");
                retain_mask_cfg=reuse_mask_cfg;
                transaction_clear=1;
                @(negedge clk);
                transaction_clear=0;
                retain_mask_cfg=0;
                if (local_done!=0) $fatal(1,"stale LocalDone bits");
            end
            // Old schedules leave the task base at zero.
            if (WIDE_WEIGHT_TILES!='0) begin
                config_file=$fopen({case_dir,"/weight_base.hex"},"r");
                if (config_file==0) $fatal(1,"missing resident weight base");
                if ($fscanf(config_file,"%h",task_weight_base)!=1) $fatal(1,"invalid weight base");
                $fclose(config_file);
            end
            configure_projection();
            previous_dir=case_dir;
            prefetch=pingpong && phase+1<phase_count;
            phase_done_count=0;
            kernel_recording=0;
            recording=1;
            weight_start=cycle;
            phase_weight_bytes=0;
            weight_acks_before=acks;
            if (!pingpong || phase==0)
                load_weights(phase,phase_weight_bytes);
            weight_ack_count=acks-weight_acks_before;
            weight_end=cycle;
            input_start=cycle;
            input_acks_before=acks;
            reuse_inputs_file=$fopen({case_dir,"/reuse_inputs"},"r");
            if (reuse_inputs_file!=0) begin
                $fclose(reuse_inputs_file);
                if (phase==0) $fatal(1,"first phase must load inputs");
            end else load_inputs("inputs.txt");
            input_ack_count=acks-input_acks_before;

            @(negedge clk);
            task_valid=compute_mask;compute_start=cycle;kernel_recording=1;
            if ((task_ready & compute_mask)!==compute_mask) $fatal(1,"Tile not ready for launch");
            @(negedge clk);
            task_valid=0;
            prefetch_start=cycle;
            prefetch_end=cycle;
            if (prefetch) begin
                fork
                    begin
                        load_weights(phase+1,prefetch_bytes);
                        prefetch_end=cycle;
                    end
                    begin
                        finish_phase(1'b0);
                    end
                join
                phase_weight_bytes=phase_weight_bytes+prefetch_bytes;
                weight_ack_count=weight_ack_count+prefetch_bytes/16;
            end else begin
                finish_phase(1'b1);
            end
            if (!idle || ((local_done & compute_mask)!=compute_mask))
                $fatal(1,"phase must drain before buffer swap");

            $fdisplay(dram_fd,"%0d,%0d,8,16",phase,phase_weight_bytes);
            $fdisplay(delivery_fd,"%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
                phase,phase_start,weight_start,input_start,compute_start,read_start,cycle,
                weight_ack_count,input_ack_count,prefetch_start,prefetch_end,read_end,
                weight_end-weight_start+cycle-read_end);
            $fflush(delivery_fd);
            $fflush(dram_fd);
            $display("FFN phase %0d complete at cycle %0d",phase,cycle);
        end
        if (dones!=phase_count || error || !idle) $fatal(1,"invalid FFN completion");
        $fclose(schedule_fd);$fclose(trace_fd);$fclose(window_fd);$fclose(writes_fd);$fclose(delivery_fd);$fclose(dram_fd);
        for(integer i=0;i<N;i=i+1) begin
            integer req_sum, ack_sum;
            req_sum=0;ack_sum=0;
            for(integer p=0;p<4;p=p+1) begin
                req_sum=req_sum+weight_request_hops[i][p];
                ack_sum=ack_sum+weight_ack_hops[i][p];
            end
            $fdisplay(traffic_fd,"%0d,%0d,%0d,%0d",i,req_sum,ack_sum,gateway_packets[i]);
        end
        $fclose(traffic_fd);
        $display("SMOLLM2 STREAM FFN RTL PASS");$finish;
    end
    always @(posedge clk) begin
        if (!rst_n || !recording) begin
            observed_sent=0;observed_acks=0;
        end else begin
            if ((host_packet_valid && host_packet_ready) ||
                (weight_packet_valid && weight_packet_ready)) begin
                logic [127:0] sent_header;
                logic [7:0] ingress;
                if (host_packet_valid && weight_packet_valid)
                    $fatal(1,"more than one source staging request");
                sent_header=weight_packet_valid ? weight_header : host_header;
                ingress=weight_packet_valid ? weight_ingress_tile : 0;
                observed_sent=observed_sent+1;
                $fdisplay(window_fd,"%0d,%0d,send,%0d,%0d,%0d",phase,cycle,
                    sent_header[19:12],sent_header[79:64],observed_sent-observed_acks);
                if (sent_header[3:0]==5) begin
                    if (cycle-last_weight_send<2) $fatal(1,"aggregate DRAM rate cap violated");
                    last_weight_send=cycle;
                    gateway_packets[ingress]=gateway_packets[ingress]+1;
                end
            end
            if (host_response_valid && host_response_ready && host_response[3:0]==3) begin
                observed_acks=observed_acks+1;
                $fdisplay(window_fd,"%0d,%0d,ack,%0d,%0d,%0d",phase,cycle,
                    host_response[11:4],host_response[59:44],observed_sent-observed_acks);
            end
            if (observed_sent-observed_acks<0 || observed_sent-observed_acks>input_limit)
                $fatal(1,"Host outstanding input window exceeded");
        end
    end

endmodule
