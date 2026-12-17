require 'digest'
require 'fileutils'
require_relative 'generation'

module Citron
  # One resident sequence. The token history describes the KV actually written on
  # device, including any accepted draft tokens. Checkpoints only belong to this history.
  class PromptCache
    SPACING = 8192
    MAX_CHECKPOINTS = 32
    # Conversations that share their instructions part where the instructions
    # end, which is rarely a multiple of SPACING. A checkpoint is kept at the
    # last few such places (`branches`), so that a new conversation starts
    # there and not at the multiple before it. One is taken when it saves a
    # later request this many tokens or more.
    BRANCHES = 3
    BRANCH = 256
    Parked = Struct.new(:key, :tokens, :kv, :target, :draft, :checkpoints, :bytes, :branches)
    # A cache file opens with this line and the fingerprint of the graphs
    # that wrote it. It holds at most this many bytes of sessions.
    STORE = "citron sessions 1\n"
    STORE_LIMIT = 4 << 30
    attr_reader :cached_tokens

    # `store` names a file that keeps the sessions from one run to the next.
    def initialize(model, vocab, capacity, draft: nil, looped: nil, langfix: false, gpu_index: nil, sessions: 4, ram_mib: 8192, vision: nil, store: nil)
      @vision = vision
      @store = store
      @looped = Weights.loop_adapter(looped) if looped
      @langfix = langfix
      @session_limit, @budget = sessions, ram_mib*1024**2
      @parked = []
      @checkpoints = {}
      @branches = []
      @model, @vocab, @capacity, @draft, @gpu_index = model, vocab, capacity, draft, gpu_index
    end

    # Load the graphs, and the sessions of an earlier run, before a request
    # needs them. True when this call loaded them.
    def load(sampling)
      return false if @target
      bind(sampling)
      true
    end

    def close
      save if @store && @target
      @parked.clear
      release_graph
    end

    private def release_graph
      @lifetime&.close
      @lifetime = @configuration = @target = @drafter = nil
      @checkpoints = {}
      @branches = []
    end

    # `marks` are positions of `ids` where other conversations are likely to
    # part from this one, such as the end of the system prompt.
    def generate(ids, limit, sampling:, seed:, reuse:, key: nil, timings: nil, marks: [], &emit)
      sampling = sampling.for_generation(@vocab, ids)
      bind(sampling)
      boundary = ids.size - 1
      position = select_session(key,ids,boundary,reuse)
      unless position == @target.position
        target_state, draft_state = @checkpoints[position]
        @target.rewind(position,target_state)
        @drafter&.rewind(draft_state)
        @checkpoints.delete_if { |n,_| n > position }
        @branches.delete_if { |n| n > position }
      end
      # The branch that a request starts from is the one in use.
      @branches << @branches.delete(position) if @branches.include?(position)
      stops = branch_stops(position,boundary,marks+[@parted].compact)
      trim_parked(@session_limit-1, @checkpoints.size*state_bytes)
      @key = key
      @cached_tokens = @target.position
      fresh = ids.size - @cached_tokens - (limit.zero? ? 1 : 0)
      timings&.start_prompt(fresh, @cached_tokens)
      @drafter&.flush_injection
      while @target.position < boundary
        pos = @target.position
        stop = [boundary, (pos / SPACING + 1) * SPACING, *stops.select { |n| n > pos }].min
        if @drafter && stop-pos > 2048
          # Everything before this suffix falls out of the drafter's sliding window.
          @drafter.rewind(nil)
        end
        @target.prefill(ids.slice(pos,stop-pos),ids.slice(stop,SPACING) || []) do |first,n|
          next unless @drafter
          offset = [stop-2048-first,0].max
          retained = [n-2048,0].max
          (offset...n).step(32) do |i|
            @drafter.inject(first+i,[32,n-i].min,source_row:i-retained)
          end
        end
        checkpoint(stop, branch: stops.include?(stop))
      end
      if limit.zero?
        timings&.finish_prompt
        return
      end

      rng = Random.new(seed)
      @target.langfix_phase = LangFixPhase.new(@vocab,@vision ? @vision.plain(ids) : ids) if @langfix
      row = @target.step(ids.last)
      token = sampling.sample(row,rng)
      timings&.finish_prompt
      if @drafter
        @drafter.inject(boundary,1,defer:true)
        adaptive = DFlash2::AdaptiveWindow.new if sampling.greedy_throughout?
        # The reply's own tokens join the lookup as they are emitted.
        @lookup = @lookup&.continue(ids) || PromptLookup.open(ids,@vocab,@model.tensors.fetch('output.weight').dims.last)
        DFlash2.decode(@target,@drafter,@vocab,token,limit,@capacity,8,sampling,rng,
                       Random.new(seed ^ 0x85ebca6b),0.35,adaptive,lookup:@lookup,&emit)
      else
        limit.times do |i|
          break if Vocab.eog?(@vocab,token)
          yield token
          sampling = sampling.after_token(token)
          token = sampling.sample(@target.step(token),rng) if i+1 < limit
        end
      end
    rescue StandardError
      # A failed dispatch may already have changed part of the device state.
      release_graph
      raise
    end

    private

    def bind(sampling)
      # Record the long-prompt schedules once; the same graphs accept short tails.
      # They serve every later request, so their tail schedules are the
      # general ones and not those that fit this request's prompt. A prompt is
      # then split into batches the same way whatever came before it.
      # Measure the board once, before these graphs occupy it.
      @device_bytes ||= Compute.device_memory(@gpu_index).first
      # CITRON_PROMPT_BATCH names the width; otherwise the widest that suits
      # the board, or a narrower one where its memory serves experts better.
      forced = ENV['CITRON_PROMPT_BATCH']&.then { |value| Integer(value) }
      raise ArgumentError, 'CITRON_PROMPT_BATCH must be at least 8' if forced && forced < 8
      batch = forced || Qwen4.prefill_batch(@capacity, model: @model, capacity: @capacity, verifier: !!@draft, looped: @looped,
                                            device_bytes: @device_bytes)
      # The head serves every candidate count and penalty, so that a request
      # which changes them does not load the model again.
      key = [batch]
      if key == @configuration
        @target.sampling = sampling
        return
      end
      park(@session_limit) if @target
      release_graph
      @lifetime = Compute::Lifetime.new
      # A qwen4exp file as the draft names the MTP block to draft with.
      mtp = MTP.model(@model,@draft) if @draft && MTP.file?(@draft)
      draft = DraftGraph.new(@draft,8,target:@model) if @draft && !mtp
      Qwen4Verifier.open(@model,@capacity,gpu_index:@gpu_index,langfix:@langfix,candidates:Sampling::MAX_TOP_K,runtime_sampling:true,
                         taps:draft ? draft.taps : [],batch:batch,ordinary:!@draft,looped:@looped,device_features:true,
                         lifetime:@lifetime,prompt_tokens:nil,companion_bytes:draft ? draft.arena_bytes : 0,
                         mtp:mtp,vision:@vision,narrow:forced ? nil : Qwen4::NARROW_BATCH) do |target|
        @target = target
        @drafter = MTP::Drafter.new(target) if mtp
        draft&.run(buffers:target.draft_buffers,lifetime:@lifetime) { |handle| @drafter = handle }
      end
      @target.sampling = sampling
      @configuration = key
      restore if @store && !@restored
    end

    # Everything that saved rows and states depend on: the model and its
    # companions, the context size, and the code and shaders that lay the
    # states out. A file written under any other is not read.
    def fingerprint
      root = File.expand_path('../..',__dir__)
      stamp = ->(path) { stat = File.stat(path); [File.realpath(path),stat.size,stat.mtime.to_f] }
      model = @model&.path
      inputs = model ? Dir[model.sub(/-\d{5}-of-(\d{5})\.gguf\z/) { "-*-of-#{$1}.gguf" }] : []
      inputs += [ENV['CITRON_TABLE'],(@draft if @draft.is_a?(String))].compact
      code = Dir[File.join(root,'lib/**/*.rb'),File.join(root,'build/{,workspace/}*.spv')].select { |path| File.file?(path) }.sort.map do |path|
        [path.delete_prefix(root),Digest::SHA256.file(path).hexdigest]
      end
      native = Dir[File.join(root,'build/citron-native/*.so')].sort.map(&stamp)
      Digest::SHA256.hexdigest(Marshal.dump([inputs.sort.map(&stamp),code,native,@capacity,@configuration,!!@looped,!!@langfix,!!@vision,
                                             state_bytes,@target.kv_bytes(1024)]))
    end

    # Write the sessions, the resident one included, newest last.
    def save
      park(@session_limit)
      kept, bytes = [], 0
      @parked.reverse_each do |entry|
        break if bytes+entry.bytes > STORE_LIMIT
        kept.unshift(entry)
        bytes += entry.bytes
      end
      return if kept.empty?
      FileUtils.mkdir_p(File.dirname(@store))
      temporary = "#{@store}.#{Process.pid}"
      File.open(temporary,'wb',0o600) do |file|
        file.write(STORE,fingerprint,"\n")
        Marshal.dump(kept.map(&:to_a),file)
      end
      File.rename(temporary,@store)
      warn 'citron: kept %d sessions (%d MiB) in %s' % [kept.size,bytes >> 20,@store]
    rescue StandardError => e
      warn "citron: the sessions were not kept: #{e.message}"
      File.delete(temporary) if temporary && File.exist?(temporary)
    end

    # Read the sessions of an earlier run as parked ones, the oldest first.
    def restore
      @restored = true
      entries = File.open(@store,'rb') do |file|
        next unless file.gets == STORE && file.gets&.chomp == fingerprint
        Marshal.load(file).map { |values| Parked.new(*values) }
      end
      return warn("citron: #{@store} is from other graphs and was not read") unless entries
      entries.shift while !entries.empty? && (entries.size+@parked.size > @session_limit-1 || entries.sum(&:bytes)+parked_bytes > @budget)
      @parked = entries+@parked
      warn 'citron: %d sessions (%d MiB) from %s' % [entries.size,entries.sum(&:bytes) >> 20,@store]
    rescue Errno::ENOENT
      nil
    rescue StandardError => e
      warn "citron: #{@store} was not read: #{e.message}"
    end

    # Where a request can start in a history, and how many of its tokens the
    # history shares. `whole: false` leaves a history that the request merely
    # extends to its checkpoints.
    def reusable(tokens, checkpoints, ids, boundary, whole: true)
      n = 0
      max = [tokens.size,boundary].min
      n += 1 while n < max && ids[n] == tokens[n]
      return [n,n] if whole && n == tokens.size
      [checkpoints.keys.select { |pos| pos <= n }.max || 0, n]
    end

    def select_session(key, ids, boundary, reuse)
      live = @target.tokens
      active, shared = if !reuse
                         [0,0]
                       elsif key == @key
                         reusable(live,@checkpoints,ids,boundary)
                       else
                         # Another conversation may start where conversations part:
                         # the rows before a branch hold the same tokens for both.
                         reusable(live,@checkpoints.slice(*@branches),ids,boundary,whole:false)
                       end
      best = nil
      position = active
      branches = @branches
      if reuse
        @parked.each do |entry|
          next unless entry.key == key
          n, common = reusable(entry.tokens,entry.checkpoints,ids,boundary)
          next if key.nil? && n*4 < entry.tokens.size
          best, position, shared, branches = entry, n, common, entry.branches || [] if n > position
        end
      end
      # Where the request leaves the history it starts from, when it has to
      # read tokens again to get there. A request that starts from the end of
      # the last prompt is the same conversation with its last answer told
      # differently, which no other request will share.
      @parted = (shared if shared > position && (position % SPACING == 0 || branches.include?(position)))
      if best
        @parked.delete_if { |entry| entry.equal?(best) }
        park unless key && key == @key
        @target.transfer_kv(position,best.kv)
        @target.tokens.replace(best.tokens.first(position))
        target_state,draft_state = if position == best.tokens.size
                                     [best.target,best.draft]
                                   else
                                     best.checkpoints.fetch(position)
                                   end
        @target.rewind(position,target_state)
        @drafter&.rewind(draft_state)
        @checkpoints = best.checkpoints.select { |n,_| n <= position }
        @branches = (best.branches || []).select { |n| @checkpoints.key?(n) }
      elsif !live.empty? && (key != @key || (reuse && !key && active*2 < live.size))
        park
      end
      if !best && key != @key
        # Different explicit identities have independent rollback histories,
        # past the branch that this one starts from.
        @branches = @branches.select { |n| n <= position }
        @checkpoints = @checkpoints.slice(*@branches)
      end
      position
    end

    # The places of this read at which to keep a branch: those that save a
    # later request BRANCH tokens over the checkpoint before them.
    def branch_stops(position, boundary, places)
      places.uniq.select do |n|
        n > position && n < boundary && !@checkpoints.key?(n) && n-[position,n/SPACING*SPACING].max >= BRANCH
      end
    end

    def state_bytes = @target.state_bytes + (@drafter&.state_bytes || 0)
    def parked_bytes = @parked.sum(&:bytes)

    def trim_parked(count, reserved_bytes)
      @parked.shift while !@parked.empty? && (@parked.size > count || parked_bytes+reserved_bytes > @budget)
    end

    def park(max_entries = @session_limit-1)
      tokens = @target.tokens
      return if tokens.empty? || max_entries.zero?
      bytes = @target.kv_bytes(tokens.size) + state_bytes + tokens.size*8
      return if bytes > @budget
      @parked.delete_if { |entry| entry.key == @key } if @key
      points = @checkpoints.dup
      points.shift until points.empty? || bytes + points.size*state_bytes <= @budget
      bytes += points.size*state_bytes
      trim_parked(max_entries-1, bytes)
      @parked << Parked.new(@key,tokens.dup,@target.transfer_kv(tokens.size),@target.snapshot,
                            @drafter&.snapshot,points,bytes,@branches & points.keys)
    end

    def checkpoint(position, branch: false)
      @checkpoints.delete_if { |n,_| n % SPACING != 0 && !@branches.include?(n) }
      bytes = state_bytes
      return if bytes > @budget
      if branch
        @branches << position
        while @branches.size > BRANCHES
          # The branch that went unused the longest gives way.
          old = @branches.shift
          @checkpoints.delete(old) unless old % SPACING == 0
        end
      end
      while !@checkpoints.empty? && (@checkpoints.size >= MAX_CHECKPOINTS || (@checkpoints.size+1)*bytes + parked_bytes > @budget)
        # Branches outlive the checkpoints of the conversation around them.
        old = @checkpoints.each_key.find { |n| !@branches.include?(n) } || @checkpoints.each_key.first
        @checkpoints.delete(old)
        @branches.delete(old)
      end
      trim_parked(@session_limit-1, (@checkpoints.size+1)*bytes)
      @checkpoints[position] = [@target.snapshot,@drafter&.snapshot]
    end
  end
end
