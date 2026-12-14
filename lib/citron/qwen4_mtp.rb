require_relative 'qwen4_verifier'

module Citron
  # Qwen4's multi-token prediction block as the drafter. The block is one more
  # full-attention layer after the trunk. At position p it reads the trunk's
  # residual of position p-1 and the embedding of token p, and predicts token
  # p+1; its own residual stands in for the trunk's on the following step.
  module MTP
    CANDIDATES = 16
    # Each step costs a pass over the block and the output projection.
    STEPS = Integer(ENV.fetch('CITRON_MTP_STEPS','7'))
    # Stop drafting once the chance that the target accepts everything so far
    # falls below this.
    SURVIVAL = Float(ENV.fetch('CITRON_MTP_SURVIVAL','0.45'))
    # A draft step scores only the first token IDs, which halves its cost.
    # IDs follow merge order, so the low ones cover most text (about 98% of
    # English and code tokens, fewer for CJK); a draft ends at any other token.
    VOCABULARY = Integer(ENV.fetch('CITRON_MTP_VOCABULARY','65536'))
    GEOMETRY = %w[embedding_length hyper_connection.count hyper_connection.low_rank expert_count expert_used_count
                  attention.head_count attention.head_count_kv attention.key_length].freeze

    # The block's tensors, read with the target's geometry.
    Model = Struct.new(:path, :metadata, :tensors)

    def self.file?(path)
      File.open(path,'rb') { |io| io.read(4) } == 'GGUF' && GGUF.new(path).metadata['general.architecture'] == 'qwen4exp'
    end

    def self.layer(target)
      meta = target.metadata
      raise ArgumentError, 'expected a single MTP block' unless meta.fetch('qwen4exp.nextn_predict_layers') == 1
      meta.fetch('qwen4exp.block_count')-1
    end

    # `path` names a GGUF that holds the block (a target, or an --mtp export).
    def self.model(target, path = nil)
      source = path && File.expand_path(path) != File.expand_path(target.path) ? GGUF.new(path) : target
      prefix = "blk.#{layer(target)}."
      tensors = source.tensors.select { |name,_| name.start_with?(prefix) }
      raise ArgumentError, "#{source.path} has no MTP block" unless tensors.key?(prefix+'nextn.eh_proj.weight')
      GEOMETRY.each do |key|
        key = "qwen4exp.#{key}"
        raise ArgumentError, "MTP block mismatch: #{key}" unless source.metadata[key] == target.metadata.fetch(key)
      end
      Model.new(source.path,target.metadata,tensors)
    end

    # The decode loop's view of the block, which lives beside the verifier's
    # trunk and follows its prompt, verification and rollback by itself.
    class Drafter
      def initialize(verifier) = @verifier = verifier

      # Draft token by token while the block stays confident in each token
      # and in the draft as a whole.
      def propose(pos,anchor,width,sampling,rng,min_confidence,adaptive=nil)
        proposals = []
        confidences = [] if adaptive
        id = anchor
        survival = 1.0
        [width-1,STEPS].min.times do |i|
          row = @verifier.draft(id,pos+i)
          ids, logits = row.unpack('L<e'*CANDIDATES).each_slice(2).to_a.transpose
          temp = sampling.temperature
          q = Sampling.distribution(ids,logits,temp)
          confidence = temp.zero? ? Sampling.distribution(ids,logits,1.0).values.max : q.values.max
          break if confidence < min_confidence
          confidences << confidence if adaptive
          id = Sampling.draw(q,rng)
          proposals << [id,q]
          sampling = sampling.after_token(id)
          survival *= confidence
          break if survival < SURVIVAL
        end
        adaptive ? proposals.first(adaptive.choose(confidences,min_confidence)) : proposals
      end

      def inject(*,**) = nil
      def flush_injection = nil
      def snapshot = nil
      def rewind(_) = nil
      def state_bytes = 0
    end
  end

  # The block as one more group after the trunk. Every target schedule has a
  # counterpart here that writes the same rows' K/V and pooled index keys, so
  # the block's cache covers exactly the target's context. Row i reads the
  # target residual of row i-1; the residual of the last committed row waits
  # in `@pending` for the next schedule.
  class Qwen4MtpGraph < Qwen4VerifierGraph
    # This graph has no feature taps, which leaves their schedule slot free.
    DRAFT = PROMPT_FEATURES
    attr_reader :token_input

    def initialize(model,layer,capacity,**options)
      super(model,[layer],capacity,checkpoints:false,device_features:true,prompt_cache_layer:layer,**options)
      width = input_width
      # The target residual of each verification row.
      @rows = reserve(SELECT_ROWS*width)
      # A draft step reads and leaves its residual here. Drafts also keep
      # their own index-key ring: the live one belongs to committed rows.
      @draft_state = reserve(width)
      key = @dispatches.find { |kernel,_,args| kernel.zero? && args.first == 29 }
      @ring = key && key[2][2]
      @ring_words = @zero.assoc(@ring).last if @ring
      @ring_draft = reserve(@ring_words) if @ring
    end

    private

    def token_fields(op) = op == 4 ? [1,3] : super
    def extra_inputs = super + [[@token_input,@emb]]

    def relocate_extra_inputs(resolve)
      super
      @token_input, @residual = resolve.call(@token_input), resolve.call(@residual)
    end

    # A draft step reads the previous step's residual after the head mixer.
    def pack_temporaries(spans,base)
      spans.fetch(@residual)[1] = @dispatches.size if spans.key?(@residual)
      super
    end

    def upload_extra_parameters(arena)
      super
      arena[@zeros*4,@emb*4] = "\0"*(@emb*4)
    end

    def copy(from,to,words)
      record(0,(words+63)/64,4,from,@zeros,to,words)
    end

    # A padded batch ends in rows that repeat its last real row. The carry
    # is the residual of that row, which the block's input holds one row
    # further on (op 46), not of the batch's last row.
    def prompt_operations
      operations = super
      return operations if @saving_prefix || @batch < PADDED_WIDTH
      carry = [46,@input,@carry,input_width,@position,@batch].pack('L*').ljust(64,"\0")
      [[:direct,nil,[0,carry,(input_width+63)/64,1]]] + operations
    end

    # RMS-normalize the hidden state as one vector and the token embedding,
    # then project each stream's [embedding, hidden] pair.
    def nextn_input(hidden)
      width = input_width
      @pending = state(width,rows:false)
      # The target residual of the last row of a batch.
      @carry = reserve(width)
      @zeros = reserve(@emb)
      @token_input = alloc(@emb)
      normalized = alloc(width)
      record(0,1,0,hidden,weight('nextn.hnorm.weight').first,normalized,width,@eps)
      embedding_norm = weight('nextn.enorm.weight').first
      projected = Array.new(streams) do |stream|
        pair = alloc(2*@emb)
        record(0,1,0,@token_input,embedding_norm,pair,@emb,@eps)
        copy(view(normalized,stream*@emb),view(pair,@emb),@emb)
        matrix('nextn.eh_proj',pair)
      end
      residual = alloc(width)
      projected.each_with_index { |y,stream| copy(y,view(residual,stream*@emb),@emb) }
      residual
    end

    # The graph's output is the head mixer's, ready for the output projection.
    def build_layer(x,layer)
      @layer = layer
      @residual = super(nextn_input(x),layer)
      @layer = layer
      mix(@residual,'nextn.hc_head',head:true).first
    end

    def record_input_link(ctx,previous,width)
      source, output = previous
      row = input_width
      if @verification_width
        Compute.link(ctx,source,@rows*4,output*4,width*row*4)
      else
        Compute.link(ctx,source,@carry*4,(output+(width-1)*row)*4,row*4)
      end
      Compute.link(ctx,source,(@input+row)*4,output*4,(width-1)*row*4) if width > 1
      Compute.link(ctx,ctx,@input*4,@pending*4,row*4)
    end

    def local_copies(ctx,regions)
      Compute.local_copies(ctx,regions.flatten.map { |v| v*4 }.pack('Q*'),regions.size)
    end

    # Committed rows: the last one's residual pairs with the next token.
    def record_aux_outputs(ctx,width)
      super
      return if @verification_width
      regions = [[@carry,@pending,input_width],[@carry,@draft_state,input_width]]
      regions << [@ring,@ring_draft,@ring_words] if @ring
      local_copies(ctx,regions)
    end

    def extra_state_copies(mode,rows)
      width = input_width
      if rows
        row = @rows+(rows-1)*width
        regions = [[row,@pending,width],[row,@draft_state,width]]
        regions << [prefix_state(@ring)+(rows-1)*@ring_words,@ring_draft,@ring_words] if @ring
        regions
      elsif mode == RESTORE
        regions = [[@copies.assoc(@pending)[1],@draft_state,width]]
        regions << [@copies.assoc(@ring)[1],@ring_draft,@ring_words] if @ring
        regions
      else
        []
      end
    end

    def record_extra_schedules(ctx,previous,readback)
      super
      dispatches = @dispatches.map do |kernel,groups,args,independent|
        if kernel.zero? && args.first == 29
          args = args.dup
          args[2] = @ring_draft
        end
        [kernel,groups,args,independent]
      end
      Compute.check(Compute.begin_extra(ctx,DRAFT-2))
      Compute.link(ctx,ctx,@input*4,@draft_state*4,input_width*4)
      Compute.input(ctx,@position*4,4)
      extra_inputs.each { |addr,words| Compute.input(ctx,addr*4,words*4) }
      record_scalar_grids(ctx,dispatches)
      Compute.link(ctx,ctx,@draft_state*4,@residual*4,input_width*4)
      Compute.check(Compute.finish(ctx))
    end
  end

  # The output projection of a draft step. It lives in the target head's
  # arena to read the same weights.
  class Qwen4MtpHead < Qwen4
    private

    def input_width = @emb
    def head_input(x) = x

    def output_projection(x)
      offset, tensor = weight('output.weight')
      cols, rows = tensor.dims
      rows = [MTP::VOCABULARY,rows].min
      raise ArgumentError, 'the MTP draft vocabulary must be a multiple of 256' unless (rows%256).zero?
      @output_size = rows
      quantized = alloc(10*cols/32)
      record(2,cols/32,x,0,0,0,0,quantized,0)
      kernel, groups = projection_layout(cols,rows,projection_format(tensor),0)
      y = alloc(rows)
      record(kernel,groups,x,quantized,y,cols,offset,0,0,0,@table_offset,rows)
      y
    end

    def record_extra_schedules(ctx,previous,_readback)
      Compute.check(Compute.begin_extra(ctx,Qwen4MtpGraph::DRAFT-2))
      record_input_link(ctx,previous,1)
      record_scalar_grids(ctx)
      Compute.output(ctx,@output*4,@output_size*4)
      Compute.check(Compute.finish(ctx))
    end
  end
end
