    integer delivery_fd, weight_start, input_start, read_start, phase_start;
    integer weight_acks_before, input_acks_before, weight_ack_count, input_ack_count;
    bit reuse_input;
    string root_dir;

    initial begin
        if (!$value$plusargs("CASE_DIR=%s",root_dir)) $fatal(1,"CASE_DIR required");
        reuse_input=$test$plusargs("REUSE_INPUT");
        case_dir={root_dir,"/k"};
        config_file=$fopen({case_dir,"/nodes.txt"},"r");
        if (config_file==0) $fatal(1,"cannot read node configuration");
        for (integer t=0;t<N;t=t+1) begin
            local_m[t]=0;local_k[t]=0;row_base[t]=0;result_dst[t]=0;endpoint_parent[t]=0;
            endpoint_base[t]=0;endpoint_count[t]=0;endpoint_sources[t]=0;
        end
        while (!$feof(config_file)) begin
            code=$fscanf(config_file,"%d %d %d %d %d %d %d %d %d %d %h\n",tile,m,k,base,destination,psum,enabled,reducing,forwarding,outputs,mask);
            if (code!=11) $fatal(1,"bad node configuration");
            local_m[tile]=16'(m);local_k[tile]=16'(k);row_base[tile]=16'(base);
            result_dst[tile]=8'(destination);result_psum[tile]=1'(psum);compute_mask[tile]=(m!=0);
            endpoint_enable[tile]=1'(enabled);endpoint_reduce[tile]=1'(reducing);
            endpoint_forward[tile]=1'(forwarding);endpoint_parent[tile]=8'(destination);
            endpoint_base[tile]=16'(base);endpoint_count[tile]=16'(outputs);endpoint_sources[tile]=mask;
        end
        $fclose(config_file);
        outputs=int'(endpoint_count[0]);
        trace_fd=$fopen({root_dir,"/packets.csv"},"w");
        window_fd=$fopen({root_dir,"/input_window.csv"},"w");
        writes_fd=$fopen({root_dir,"/root_writes.csv"},"w");
        delivery_fd=$fopen({root_dir,"/delivery.csv"},"w");
        if (trace_fd==0 || window_fd==0 || writes_fd==0 || delivery_fd==0)
            $fatal(1,"cannot open trace files");
        $fdisplay(trace_fd,"phase,cycle,node,type,data");
        $fdisplay(window_fd,"phase,cycle,event,node,sequence,outstanding");
        $fdisplay(writes_fd,"phase,cycle,node,address,mask,data");
        $fdisplay(delivery_fd,"phase,start,weight_start,input_start,compute_start,read_start,end,weight_acks,input_acks");
        repeat (3) @(negedge clk);
        rst_n=1;
        configure_masks();
        for (phase=0;phase<2;phase=phase+1) begin
            phase_start=cycle;
            if (phase==1) begin
                case_dir={root_dir,"/v"};
                if (!idle || !(&task_ready)) $fatal(1,"mesh must be idle before transaction clear");
                transaction_clear=1;
                @(negedge clk);
                transaction_clear=0;
                if (local_done!=0) $fatal(1,"stale LocalDone bits");
                configure_masks();
            end
            phase_done_count=0;
            kernel_recording=0;
            recording=1;
            weight_start=cycle;
            weight_acks_before=acks;
            load_inputs("weight_packets.txt");
            weight_ack_count=acks-weight_acks_before;
            if (weight_ack_count!=27648) $fatal(1,"incomplete weight writes");
            input_start=cycle;
            input_acks_before=acks;
            if (phase==0 || !reuse_input)
                load_inputs("inputs.txt");
            input_ack_count=acks-input_acks_before;
            if (input_ack_count!=((phase==1 && reuse_input)?0:160))
                $fatal(1,"incomplete activation writes");
            @(negedge clk);
            task_valid=compute_mask;compute_start=cycle;kernel_recording=1;
            if ((task_ready & compute_mask)!==compute_mask) $fatal(1,"Tile not ready for launch");
            @(negedge clk);
            task_valid=0;
            while (!(phase_done_count==1 && (local_done & compute_mask)==compute_mask && idle))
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
            $fdisplay(delivery_fd,"%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",phase,phase_start,
                weight_start,input_start,compute_start,read_start,cycle,weight_ack_count,input_ack_count);
        end
        if (dones!=2 || error || !idle) $fatal(1,"invalid K/V completion");
        $fclose(trace_fd);$fclose(window_fd);$fclose(writes_fd);$fclose(delivery_fd);
        $display("K/V DELIVERY RTL PASS");$finish;
    end
