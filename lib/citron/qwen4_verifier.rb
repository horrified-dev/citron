require_relative 'qwen4_prompt_graph'
require_relative 'vision'

module Citron
  # All widths share a single set of weights, KV caches and recurrent state.
  class Qwen4VerifierGraph < Qwen4PromptGraph
    # The widest verification checks a passage that the reply copies from the
    # conversation (PromptLookup): sixteen rows share one pass over the dense
    # weights, which two rounds of eight would each make.
    WIDE = 16
    WIDTH_MODES = {1=>0, 2=>2, 3=>16, 4=>3, 5=>17, 6=>18, 7=>19, 8=>4, WIDE=>41}.freeze
    SAVE = 5
    RESTORE = 6
    # Commit of 1 to 8 accepted verification rows.
    COMMIT_MODES = {1=>7, 2=>8, 3=>9, 4=>10, 5=>11, 6=>12, 7=>13, 8=>24}.merge((9..WIDE).to_h { |rows| [rows,24+rows] }).freeze
    PROMPT_FEATURES = 15
    TAIL_WIDTH = 32
    STATE_OPERANDS = {1=>3,28=>5,29=>2}.freeze
    attr_reader :raw_logits, :vocab_size, :tap
    # The widths that this graph can verify.
    def verification_widths = [1,*@verify.keys].sort
    # Set it before the graph runs to have decode and verification steps
    # return the experts that each layer routed to (ExpertOffload::Following).
    attr_accessor :report_routing

    def initialize(*args, taps: [], device_features: false, **kwargs)
      @usage_ids, @usage_sorted, @usage_layers = {}, {}, args[1].to_a
      @prefix_states = {}
      @recurrent_commits = []
      @device_features = device_features
      @tap_layers = taps
      super(*args, **kwargs)
      @copies = @zero.map { |src,words| [src,reserve(words),words] }
    end

    # The eight experts of each verification row, for each layer. One block
    # holds the layers of the graph, so that a step returns them in one transfer.
    ROUTING_WORDS = 8*WIDE
    def routing_ids(layer)
      @usage_block ||= reserve(ROUTING_WORDS*@usage_layers.size)
      @usage_ids[layer] ||= @usage_block+ROUTING_WORDS*@usage_layers.index(layer)
    end

    # How many rows of a prompt batch routed to each expert of a layer, which
    # the batch's ordering of its expert jobs leaves here.
    def routing_counts(layer)
      @usage_counts ||= reserve(256*@usage_layers.size)
      @usage_counts+256*@usage_layers.index(layer)
    end

    # For each layer, the addresses of its expert IDs and of its counts.
    def routing_layout
      @usage_layers.each_with_index.map do |layer,i|
        [layer, (@usage_block+ROUTING_WORDS*i if @usage_block), (@usage_counts+256*i if @usage_counts)]
      end
    end

    # One ideal read per active tensor element. The GGUF row size includes
    # scale and quantization metadata. Only selected expert slices contribute.
    def active_weight_bytes(gguf: false)
      @weights.values.sum do |_,t,expand|
        rows = t.dims.drop(1).reduce(1,:*)
        if t.name.end_with?('_exps.weight')
          rows = rows / t.dims.last * meta('expert_used_count')
        end
        rows * (gguf ? Weights.row_size(t) : weight_row_bytes(t, expand))
      end
    end

    def head_weight
      @weights.fetch('output.weight').first
    end

    def verification_times(ctx, width)
      prompt_times(ctx,*@verify.fetch(width))
    end

    private

    # DFlash2 consumes each tapped attention block's normalized, gated input.
    def mix(x, prefix, **kwargs)
      result = super
      if prefix == 'hc_attn' && @tap_layers.include?(@layer)
        raise 'multiple feature taps in one group' if @tap
        @tap = result.first
      end
      result
    end

    # Small states keep a snapshot after each verification row.
    def state(words, rows: true)
      live = super(words)
      return live unless rows
      saved = reserve(WIDE*words)
      @prefix_states[live] = saved
      @strides[saved] = words
      live
    end

    def recurrent_state(words) = state(words, rows: false)
    # A verification merges the attention of all of its rows at once.
    def attention_rows = WIDE
    def recurrent_inputs(words) = reserve(words)

    def recurrent_commit(inputs, coefficients, state, kh, vh)
      @recurrent_commits << [inputs, coefficients, state, kh, vh]
    end

    def prompt_op(kernel,groups,args,first,count)
      if @saving_prefix && kernel.zero? && (operand=STATE_OPERANDS[args.first])
        args = args.dup
        args[13] = @prefix_states.fetch(args[operand])
        args[14] = @batch
      end
      super
    end

    def prefix_state(state) = @prefix_states.fetch(state)

    # [source, destination, words] copied along with the state at SAVE,
    # RESTORE, or a commit of `rows` accepted rows.
    def extra_state_copies(_mode,_rows) = []

    def token_fields(op)
      @saving_prefix && STATE_OPERANDS.key?(op) ? super+[13] : super
    end

    def compact_tap? = @shared_scratch && @device_features && @batch > 2048 && @tap
    def pinned_temporaries = compact_tap? ? super : super + [@tap].compact

    def pack_temporaries(spans,base)
      spans.fetch(@tap)[1] = @dispatches.size if compact_tap?
      super
    end

    def relocate_extra_inputs(resolve)
      super
      if @tap
        @tap = resolve.call(@tap)
        if compact_tap?
          @tap_source = @tap
          @tap = reserve(@emb*2048)
        end
      end
    end

    def relocate_extra_schedules(resolve)
      super
      @verify.each_value do |schedule|
        schedule[1] = schedule[1].unpack('L*').map(&resolve).pack('L*')
        schedule.last.each { |op| op[1] = op[1].unpack('L*').map(&resolve).pack('L*') }
      end
    end

    def extra_transfer_ranges
      ranges = []
      ranges << [@tap,@emb*@batch] if @tap && !@device_features
      ranges << [@raw_logits,@vocab_size] if @raw_logits
      if @report_routing
        ranges << [@usage_block,ROUTING_WORDS*@usage_layers.size] if @usage_block
        ranges << [@usage_counts,256*@usage_layers.size] if @usage_counts
      end
      ranges
    end

    def record_aux_outputs(ctx,width)
      if @report_routing
        # Decode and verification rows return IDs; a prompt batch, counts.
        rows = width <= 8 || @verification_width
        Compute.output(ctx,@usage_block*4,ROUTING_WORDS*4*@usage_layers.size) if @usage_block && rows
        Compute.output(ctx,@usage_counts*4,1024*@usage_layers.size) if @usage_counts && !rows
      end
      if @tap_source
        rows = [width,2048].min
        Compute.link(ctx,ctx,@tap*4,(@tap_source+(width-rows)*@emb)*4,rows*@emb*4)
      end
      return unless @tap && !@device_features
      # Full-batch features stay in their pinned device ranges until requested.
      return if width == @batch && width > TAIL_WIDTH
      Compute.output(ctx,@tap*4,width*@emb*4)
    end

    def select_output(greedy)
      @raw_logits, @vocab_size = @output, @output_size
      super
    end

    def build_prompt_schedule
      max_batch = @batch
      raise 'verifier needs storage for at least eight rows' if max_batch < 8
      super
      main = [@prompt_base,@prompt_params,@prompt_dispatches]
      @verify = {}
      @saving_prefix = true
      @param_prefixes = {}
      WIDTH_MODES.keys.reverse_each do |width|
        next if width == 1 || width > max_batch
        @batch = width
        @expert_order = nil
        if width == max_batch && @zero.empty?
          @verify[width] = main
        else
          super
          mark_independent_projections(@prompt_dispatches) { |op| [op[0],op[1].unpack('L16')] }
          @verify[width] = [@prompt_base,@prompt_params,@prompt_dispatches]
        end
      end
      @param_prefixes = nil
      # Kernel ids are final once the layers have registered their weights.
      @commit_kernel = prompt_kernel('qwen4_delta_commit') unless @recurrent_commits.empty?
      @saving_prefix = false
      @batch = max_batch
      @prompt_base,@prompt_params,@prompt_dispatches = main
      build_tail_schedules { super }
    end

    def upload_extra_parameters(arena)
      super
      @verify.each_value { |base,data,_| arena[base*4,data.bytesize] = data }
    end

    def record_extra_schedules(ctx, previous, readback)
      super
      @verify.each do |width,(_,_,dispatches)|
        mode = WIDTH_MODES.fetch(width)
        if (replay = ENV['CITRON_REPLAY'])
          # Timing diagnostic: run one category of dispatches twice. Generic
          # per-token ops are named by opcode, e.g. op29.
          names = replay.split(',')
          kernels = @prompt_kernels.invert
          dispatches = dispatches.flat_map do |d|
            name = kernels[d[0]]&.first.to_s
            if name.start_with?('decode_qwen4_prompt')
              # Verification widths may share another width's parameter rows.
              word = d[1].unpack1('L')*16
              b,ps, = @verify.values.find { |b,ps,_| word >= b && word < b+ps.bytesize/4 }
              name = "op#{ps.byteslice((word-b)*4,4).unpack1('L')}" if b
            end
            names.any? { |n| name == n || (n.end_with?('*') && name.start_with?(n.chomp('*'))) } ? [d,d] : [d]
          end
        end
        Compute.check(Compute.begin_extra(ctx, mode-2))
        @verification_width = width
        record_prompt_rows(ctx,previous,width,dispatches)
        record_aux_outputs(ctx,width)
        @verification_width = nil
        Compute.output(ctx,@output*4,width*@output_size*4) if readback
        Compute.check(Compute.finish(ctx))
      end
      if @batch > TAIL_WIDTH && !@device_features
        Compute.check(Compute.begin_extra(ctx,PROMPT_FEATURES-2))
        Compute.output(ctx,@tap*4,@batch*@emb*4) if @tap
        Compute.check(Compute.finish(ctx))
      end
      commits = COMMIT_MODES.select { |rows,_| rows <= @verify.keys.max }
      [[SAVE,nil],[RESTORE,nil],*commits.map(&:reverse)].each do |mode,rows|
        Compute.check(Compute.begin_extra(ctx,mode-2))
        regions = @copies.filter_map do |live,saved,words|
          if mode == SAVE
            [live,saved,words]
          elsif mode == RESTORE
            [saved,live,words]
          elsif (snapshots = @prefix_states[live])
            [snapshots+(rows-1)*words,live,words]
          end
        end
        regions.concat(extra_state_copies(mode,rows))
        Compute.local_copies(ctx,regions.flatten.map { |v| v*4 }.pack('Q*'),regions.size) unless regions.empty?
        if rows
          # Apply the accepted rows to each DeltaNet state. The layers are
          # independent; the last dispatch's barrier covers them all.
          @recurrent_commits.each_with_index do |(inputs,coefficients,state,kh,vh),i|
            params = [inputs,coefficients,state,0,kh,vh,rows,0].fill(0,8...16).pack('L16')
            record_grid(ctx,@commit_kernel,params,128*vh/2,1,i+1 < @recurrent_commits.size)
          end
        end
        # Only the explicit logits audit submits SAVE on the output head.
        Compute.output(ctx,@raw_logits*4,@vocab_size*4) if @raw_logits && mode == SAVE
        Compute.check(Compute.finish(ctx))
      end
    end
  end

  class Qwen4Verifier
    attr_reader :position, :device

    def self.open(model, capacity, gpu_index: nil, langfix: false, candidates: 20, sampling: nil, taps: [], batch: 32, device_features: false, prompt_tokens: nil, split_ffn: ENV.key?('CITRON_SPLIT_FFN'), ordinary: false, looped: nil, lifetime: nil, companion_bytes: 0, mtp: nil, vision: nil, runtime_sampling: false, narrow: nil, &work)
      raise ArgumentError, 'invalid context' unless capacity.between?(1,model.metadata.fetch('qwen4exp.context_length'))
      raise ArgumentError, 'invalid candidate count' unless candidates.between?(1,64)
      layers = model.metadata.fetch('qwen4exp.block_count')-model.metadata.fetch('qwen4exp.nextn_predict_layers')
      raise ArgumentError, 'MTP drafting needs the verifier and a single pass over the trunk' if mtp && (ordinary || looped)
      # The MTP block reads the last layer's residual of every prompt row.
      options = {split_ffn: split_ffn, prompt_tokens: prompt_tokens, prompt_cache_layer: mtp ? nil : layers-1}
      # Images give rows rotary positions that differ from their cache slots.
      options[:spatial] = true if vision
      assemble = lambda do |options|
        if ordinary
          groups = Qwen4CompletionGraph.groups(model,0...layers,capacity,batch,looped:looped,**options)
          groups << Qwen4.new(model,[],capacity,logits:true,langfix:langfix,candidates:candidates,sampling:sampling,runtime_penalties:runtime_sampling)
        else
          groups = Qwen4VerifierGraph.groups(model,0...layers,capacity,batch,taps:taps,looped:looped,device_features:device_features,**options)
          groups << Qwen4VerifierGraph.new(model,[],capacity,batch:Qwen4VerifierGraph::WIDE,logits:true,langfix:langfix,candidates:candidates,sampling:sampling,runtime_penalties:runtime_sampling)
        end
        extra = companion_bytes
        if mtp
          block = Qwen4MtpGraph.new(mtp,layers,capacity,batch:batch,prompt_tokens:prompt_tokens,split_ffn:split_ffn,spatial: !!vision)
          scratch = (groups+[block]).filter_map(&:workspace_bytes).max
          (groups+[block]).each { |g| g.workspace_bytes = scratch if g.workspace_bytes }
          logits = Qwen4MtpHead.new(model,[],capacity,logits:true,candidates:MTP::CANDIDATES,owner:groups.last,start:groups.last.arena_bytes/4)
          groups.last.storage_bytes = logits.arena_bytes
          extra += block.resident_arena_bytes
        end
        # The drafter loads after the target and shares its device.
        [groups, block, logits, ExpertOffload.plan(groups, gpu_index: gpu_index, extra: extra)]
      end
      # Only the plan says how many experts stay in system memory, and the
      # kernels that suit them are chosen when a graph is built.
      plan = lambda do
        built = assemble.call(options)
        ExpertOffload.host_kernels?(built.last, built.first) ? assemble.call(options.merge(host_experts: true)) : built
      end
      groups, block, logits, offload = plan.call
      # The scratch of a wider prompt batch is device memory that the experts
      # do without for as long as the model is loaded. A caller that serves
      # many replies names the width to keep to when that costs too much.
      if narrow && narrow < batch && offload
        width, batch = batch, narrow
        slim = plan.call
        if ExpertOffload.dear?(offload, slim.last)
          warn 'prompt batch: %d tokens wide; %d would keep %d more experts, %.1f%% of profiled routing, in system memory' %
            [narrow, width, offload.experts-(slim.last&.experts || 0), 100*(offload.share-(slim.last&.share || 0))]
          groups, block, logits, offload = slim
        else
          batch = width
        end
      end
      ExpertOffload.report(offload)
      residency, following = offload&.residency, offload&.following
      embedding = Qwen4Embedding.new(model)
      lifetime&.defer { embedding.close }
      bind = lambda do |active,device|
        if active.size == groups.size && block
          trunk,ctx, = active[-2]
          block.run(resident:true,previous:[ctx,trunk.output],gpu_index:gpu_index,readback:false,lifetime:lifetime) do |block_ctx,block_arena,_|
            logits.run(resident:true,previous:[block_ctx,block.output],gpu_index:gpu_index,lifetime:lifetime) do |logits_ctx,logits_arena,_|
              drafter = [[block,block_ctx,block_arena],[logits,logits_ctx,logits_arena]]
              work.call(new(active,embedding,capacity,candidates,device,batch,sampling,track: !!lifetime,mtp:drafter,vision:vision,residency:residency,following:following,runtime:runtime_sampling))
            end
          end
        elsif active.size == groups.size
          # The three-pass adapter's bridges have not met a padded batch.
          work.call(new(active,embedding,capacity,candidates,device,batch,sampling,track: !!lifetime,vision:vision,residency:residency,following:following,runtime:runtime_sampling,padding: !looped))
        else
          g = groups.fetch(active.size)
          prev = [active.last[1],active.last[0].output] unless active.empty?
          g.run(resident:true,previous:prev,gpu_index:gpu_index,readback:g==groups.last,lifetime:lifetime) do |ctx,arena,name|
            bind.call(active+[[g,ctx,arena]],name)
          end
        end
      end
      bind.call([],nil)
    ensure
      embedding&.close unless lifetime
    end

    def initialize(active, embedding, capacity, candidates, device, batch, sampling=nil, track: false, mtp: nil, vision: nil, residency: nil, following: nil, runtime: false, padding: true)
      @residency = residency
      # Whether the last batch of a prompt may be one that it does not fill.
      @padding = padding
      # Where each layer leaves the experts it routed to: [layer, arena, byte offset].
      @following = following
      @routing = active.flat_map do |graph,_,arena|
        graph.report_routing ? graph.routing_layout.map { |layer,ids,counts| [layer,arena,ids && ids*4,counts && counts*4] } : []
      end if following
      # The widths that read a prompt in batches, each of which orders its jobs.
      @counted_modes = ([[batch,1]] + active.first.first.tail_modes).select { |width,_| width > 8 }.map(&:last)
      # The candidates a row returns, of those the head computes.
      @top = candidates
      @active, @embedding, @capacity, @candidates, @device = active, embedding, capacity, candidates, device
      @batch = batch
      @chain = active.map { |_,ctx,_| ctx }
      @mtp, @mtp_logits = mtp
      @vision = vision
      @rope = Vision::Positions.new if vision
      @mtp_chain = mtp.map { |_,ctx,_| ctx } if mtp
      # Groups with recurrent state, and with K/V.
      @stateful = active[0...-1] + [@mtp].compact
      @cached = active + [@mtp].compact
      @tokens = [] if track
      @initial_history = embedding.checkpoint if track
      @position = 0
      @penalty_history = [] if sampling&.penalties? || runtime
    end

    # A head opened with runtime_sampling serves any request: it computes the
    # most candidates a request may ask for, in order, and applies the
    # penalties named here. Call it before each generation.
    def sampling=(sampling)
      @top = sampling.greedy_throughout? ? 1 : sampling.top_k
      raise ArgumentError, 'more candidates than the head computes' if @top > @candidates
      @active.last.first.penalties = [Float(sampling.presence_penalty),Float(sampling.repetition_penalty)]
    end

    attr_reader :tokens
    attr_writer :langfix_phase

    def state_bytes = @cached.sum { |g,_,_| g.zero.sum { |_,words| words*4 } }
    def kv_bytes(tokens) = @cached.sum { |g,_,_| g.kv_bytes(tokens) }

    def transfer_kv(tokens, data = nil)
      @residency&.reach(tokens) if data
      reader = data&.each
      @cached.flat_map { |g,ctx,_| g.transfer_kv(ctx,tokens,reader) }
    end

    # One MTP draft step: the candidates that follow token `id` at `position`.
    # The first step after committed rows continues from the target's residual,
    # later ones from the previous step's.
    def draft(id, position)
      raise 'no MTP block' unless @mtp
      raise RangeError, 'draft exceeds context' unless position.between?(0,@capacity-1)
      graph,_,arena = @mtp
      arena[graph.position*4,4] = [position].pack('L<')
      arena[graph.rope*4,Qwen4::ROPE_WORDS*4] = @rope.rows(position,[id],@vision) if @rope
      @embedding.write_rows([id],arena,graph.token_input)
      Compute.check(Compute.run_chain(@mtp_chain,2,Qwen4MtpGraph::DRAFT))
      logits,_,output = @mtp_logits
      output[logits.output*4,MTP::CANDIDATES*8]
    end

    def snapshot
      if @deferred_restore
        Compute.check(Compute.run_chain(@chain,@active.size-1,@deferred_restore))
        @deferred_restore = nil
      end
      Compute.check(Compute.run_chain(@chain,@active.size-1,Compute::SAVE_STATE))
      Compute.check(Compute.run_chain(@mtp_chain,1,Compute::SAVE_STATE)) if @mtp
      states = @stateful.flat_map { |g,_,arena| Compute.read_state(arena,g.zero) }
      [states,@embedding.checkpoint]
    end

    def rewind(position, snapshot)
      raise ArgumentError, "missing checkpoint at #{position}" if position.positive? && !snapshot
      states, history = snapshot
      reader = states&.each
      @stateful.each do |g,_,arena|
        Compute.write_state(arena,g.zero,reader && Array.new(g.zero.size) { reader.next })
      end
      Compute.check(Compute.run_chain(@chain,@active.size-1,Compute::LOAD_STATE))
      Compute.check(Compute.run_chain(@mtp_chain,1,Compute::LOAD_STATE)) if @mtp
      @tokens.slice!(position..)
      @position = position
      @rope&.rebuild(@tokens,@vision)
      @embedding.restore(history || @initial_history)
      @penalty_history = plain(@tokens.last(Sampling::HISTORY)) if @penalty_history
      @pending = @deferred_restore = nil
    end

    def active_weight_bytes(gguf: false) = @active.sum { |g,_,_| g.active_weight_bytes(gguf:gguf) }

    # `ahead` holds the tokens that a later call will prefill after `ids`.
    def prefill(ids,ahead=[])
      raise 'pending verification' if @pending
      raise RangeError, 'prompt exceeds context' if @position+ids.size > @capacity
      @residency&.reach(@position+ids.size+ahead.size, prompt: true)
      offset = 0
      widths = [[@batch,1]] + @active.first.first.tail_modes + [[1,0]]
      # Each full batch asks for the n-gram rows of the batch after it, so
      # that they arrive from the file while the GPU works.
      upcoming = ids+ahead
      @embedding.prefetch(plain(upcoming.first(@batch)))
      # What the full batches leave is read in few batches, the last of
      # which need not be full: every batch costs a fixed amount.
      padding = @padding && ENV['CITRON_PROMPT_PADDING'] != 'off'
      Qwen4PromptGraph.read_plan(ids.size,widths,padding:padding).each do |width,mode,rows|
        forward(ids.slice(offset,rows),mode,false,ahead:(upcoming.slice(offset+rows,@batch) if width == @batch),width:width)
        yield(@position-rows,rows) if block_given?
        offset += rows
      end
      # The experts follow the prompt once it has been read.
      @following&.step(0)
    end

    def accumulate_prefill_times(sums)
      @active[0...-1].each do |graph,ctx,_|
        graph.prompt_times(ctx).each { |name,ms| sums[name] += ms }
      end
    end

    def verification_times(width)
      sums = Hash.new(0.0)
      @active.each do |graph,ctx,_|
        graph.verification_times(ctx,width).each { |name,ms| sums[name] += ms }
      end
      sums
    end

    def draft_buffers
      taps = @active.filter_map { |g,ctx,_| [ctx,g.tap] if g.tap }
      raise 'expected five target feature taps' unless taps.size==5
      head,ctx, = @active.last
      taps + [[ctx,head.head_weight]]
    end

    def features(count)
      if @pending_prompt_features
        Compute.check(Compute.run_chain(@chain,@active.size-1,Qwen4VerifierGraph::PROMPT_FEATURES))
        @pending_prompt_features = false
      end
      layers = @active.filter_map { |g,_,arena| arena[g.tap*4,count*8192] if g.tap }
      raise 'expected five target feature taps' unless layers.size==5
      count.times.map { |i| layers.map { |data| data.byteslice(i*8192,8192) }.join }.join
    end

    # The numbers of rows that one verification can check: those that every
    # group, the head and the MTP block have a schedule for.
    def verification_widths
      graphs = @active.map(&:first)
      graphs << @mtp.first if @mtp
      graphs.map { |graph| graph.respond_to?(:verification_widths) ? graph.verification_widths : [1] }.reduce(:&)
    end

    # Rows describe the distribution AFTER each input (anchor first). Keep
    # the sampled replacement or bonus pending as the next round's anchor.
    def verify(ids, minimum_keep: 0)
      raise 'pending verification' if @pending
      raise ArgumentError, "no verification of #{ids.size} rows" unless verification_widths.include?(ids.size)
      mode = Qwen4VerifierGraph::WIDTH_MODES.fetch(ids.size)
      raise RangeError, 'verification exceeds context' if @position+ids.size > @capacity
      raise RangeError, 'invalid minimum prefix' unless minimum_keep.between?(0,ids.size)
      @pending = [@position,@embedding.checkpoint,ids.dup,minimum_keep]
      forward(ids,mode,true,checkpoint:minimum_keep.zero?)
    end

    def commit(count, defer: false)
      raise 'no pending verification' unless @pending
      pos, history, ids, minimum_keep = @pending
      raise RangeError, 'invalid accepted prefix' unless count.between?(minimum_keep,ids.size)
      # Width-1 verification is a decode step, which updates the state itself.
      if count < ids.size || ids.size > 1
        restore = count.zero? ? Qwen4VerifierGraph::RESTORE : Qwen4VerifierGraph::COMMIT_MODES.fetch(count)
        if defer
          @deferred_restore = restore
        else
          run(restore,false)
        end
        # The next draft continues from the accepted row.
        Compute.check(Compute.run_chain(@mtp_chain,1,restore)) if @mtp
        @position = pos+count
        @embedding.restore(history)
        # KV and pooled-key rows are indexed by absolute position. The causal
        # bound hides the discarded suffix until new tokens overwrite it.
        count.times { |i| @embedding.advance_history(ids[i]) }
      end
      @penalty_history = (@penalty_history + ids.first(count)).last(Sampling::HISTORY) if @penalty_history
      count.times { |i| @langfix_phase.consume(ids[i]) } if @langfix_phase
      @tokens&.concat(ids.first(count))
      @pending = nil
    end

    def step(id)
      raise 'pending verification' if @pending
      forward([id],0,true).first
    end

    # Read the complete vocabulary after a scalar step for parity checks.
    def audit_logits
      graph,ctx,arena = @active.last
      Compute.check(Compute.run_chain([ctx],1,Qwen4VerifierGraph::SAVE))
      arena[graph.raw_logits*4,graph.vocab_size*4]
    end

    private

    def plain(ids) = @vision ? @vision.plain(ids) : ids

    # [row, embedding] for every image patch among `ids`.
    def image_patches(ids)
      return [] unless @vision
      ids.each_with_index.filter_map do |id,row|
        [row,@vision.embedding(*@vision.resolve(id))] if Vision.image?(id)
      end
    end

    def run(mode,head,checkpoint:false)
      Compute.check(Compute.run_target(@chain,@active.size,head ? 1 : 0,mode,@deferred_restore || -1,checkpoint ? 1 : 0))
      @deferred_restore = nil
    end

    # `width` is that of the schedule when `ids` do not fill it. The rows
    # that remain repeat the last token at its position, which the kernels
    # take as padding: it leaves the caches and every state alone.
    def forward(ids,mode,head,checkpoint:false,ahead:nil,width:nil)
      raise RangeError, 'input exceeds context' if @position+ids.size > @capacity
      @residency&.reach(@position+ids.size)
      # Image patches arrive as IDs above the vocabulary, which the cached
      # token history keeps. The model sees the image token and the patch's
      # embedding in their place.
      slots = ids
      patches = image_patches(ids)
      ids = plain(ids) unless patches.empty?
      padding = width ? width-ids.size : 0
      fed = ids
      if padding.positive?
        fed = ids+[ids.last]*padding
        history = @embedding.checkpoint
      end
      @embedding.write_inputs(@active,fed,patches)
      if history
        # The n-gram history ends at the last real token.
        @embedding.restore(history)
        ids.each { |id| @embedding.advance_history(id) }
      end
      @embedding.prefetch(plain(ahead)) if ahead
      positions = ((@position...@position+ids.size).to_a+[@position+ids.size-1]*padding).pack('L<*')
      rope = @rope&.rows(@position,slots,@vision)
      rope += rope.byteslice(-Qwen4::ROPE_WORDS*4..)*padding if rope
      @active.each do |g,_,arena|
        next if !head && g==@active.last.first
        arena[g.position*4,positions.bytesize] = positions
        arena[g.rope*4,rope.bytesize] = rope if g.rope
      end
      if @mtp
        graph,_,arena = @mtp
        arena[graph.position*4,positions.bytesize] = positions
        arena[graph.rope*4,rope.bytesize] = rope if graph.rope
        @embedding.write_rows(fed,arena,graph.token_input,patches)
      end
      if @penalty_history
        if head
          graph,_,arena = @active.last
          history = graph.write_penalty_history(arena,@penalty_history,ids)
          @penalty_history = history unless @pending
        else
          @penalty_history = (@penalty_history + ids.last(Sampling::HISTORY)).last(Sampling::HISTORY)
        end
      end
      if head && @langfix_phase
        graph,_,arena = @active.last
        # Verification may cross </think> in a suffix that is later rejected.
        phase = @pending ? @langfix_phase.dup : @langfix_phase
        graph.write_langfix_phase(arena,phase,ids)
      end
      run(mode,head,checkpoint:checkpoint)
      if @mtp
        # The block follows the same rows once the trunk's residuals exist.
        Compute.check(Compute.run_chain(@mtp_chain,1,Qwen4VerifierGraph::SAVE)) if checkpoint
        Compute.check(Compute.run_chain(@mtp_chain,1,mode))
      end
      @pending_prompt_features = mode == 1 && @batch > Qwen4VerifierGraph::TAIL_WIDTH
      if @following && Qwen4VerifierGraph::WIDTH_MODES[ids.size] == mode
        @routing.each { |layer,arena,offset,_| @following.note(layer,arena[offset,ids.size*32].unpack('L<*')) if offset }
        @following.step(ids.size)
      elsif @following && @counted_modes.include?(mode)
        @routing.each { |layer,arena,_,offset| @following.count(layer,arena[offset,1024].unpack('L<*')) if offset }
        @following.step(ids.size, settle: false)
      end
      @tokens&.concat(slots) unless @pending
      @position += ids.size
      return unless head
      graph,_,arena = @active.last
      bytes = @candidates*8
      ids.size.times.map { |i| arena[graph.output*4+i*bytes,@top*8] }
    end
  end
end
