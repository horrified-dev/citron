require_relative 'compute'

module Citron
  # A board with less memory than the graphs need keeps part of them in system
  # memory: first the attention cache of the context beyond its first tokens,
  # which costs nothing until a conversation grows that long, then its
  # least-used experts. The arena pages are bound to host allocations, so the
  # shaders address everything as before and read those pages over the bus.
  module ExpertOffload
    # Device memory left to the desktop and to driver allocations.
    RESERVE = 384 << 20
    # Tokens of context whose attention cache always stays on the device.
    # Most conversations are shorter than the context is long, and the cache
    # of 8,192 tokens is the size of 45 experts of a Q4_K model: on a 9060 XT
    # a hundred experts more on the device decode about 1% faster.
    RESIDENT_CONTEXT = 8192
    MINIMUM_RESIDENT = 8192
    MAGIC = 'CXU1'
    USAGE = File.expand_path('qwen4-expert-usage.bin', __dir__)

    # `resident` is the context kept on the device at first, nil when all of
    # it is. `residency` then moves more of it there as a conversation grows.
    Plan = Struct.new(:bytes, :experts, :share, :resident, :capacity, :context_bytes, :residency, :following)

    # Keeps the attention cache of the tokens in use in device memory. When a
    # conversation outgrows the resident part, pages of its cache trade places
    # with pages of the least-used experts still on the device, and they
    # trade back once shorter conversations follow. Where a page lives never
    # changes a result, only how fast the GPU reads it.
    class Residency
      STEP = 8192
      # Prompts in a row that must fit a smaller part before it shrinks.
      PATIENCE = 3
      # `caches` are [byte offset, bytes per token] and `queue` the pages of
      # the experts still on the device, least used first, as [page, pages]
      # and whatever else the plan keeps with a run.
      Entry = Struct.new(:graph, :caches, :queue, :trades)

      attr_reader :resident

      def initialize(entries, resident, capacity, page, &swap)
        @entries, @resident, @floor, @capacity, @page = entries, resident, resident, capacity, page
        @swap = swap || ->(graph,trade) { Compute.check(Compute.swap_ranges(graph.ctx,trade.flatten.pack('Q*'),trade.size)) }
        @short = 0
      end

      # Call it before the GPU uses the cache of the first `tokens` tokens.
      # Memory returns to the experts only where a prompt starts.
      def reach(tokens, prompt: false)
        target = [[(tokens+STEP-1)/STEP*STEP, @floor].max, @capacity].min
        if target > @resident
          @short = 0
          grow(target)
        elsif prompt
          @short = target < @resident ? @short+1 : 0
          shrink(target) if @short >= PATIENCE
        end
      end

      private

      # The first whole page of a cache at or after a token.
      def edge(offset, stride, tokens)
        tokens >= @capacity ? (offset+@capacity*stride)/@page : (offset+tokens*stride+@page-1)/@page
      end

      def grow(target)
        # An entry changes as it trades, so the hash goes by identity.
        trades = {}.compare_by_identity
        from = @resident
        while from < target
          to = [(from/STEP+1)*STEP, target].min
          @entries.each do |entry|
            trade = entry.caches.flat_map { |offset,stride| take(entry, edge(offset,stride,from), edge(offset,stride,to)) }
            next if trade.empty?
            entry.trades << [from,trade]
            (trades[entry] ||= []).concat(trade)
          end
          from = to
        end
        trades.each { |entry,trade| @swap.call(entry.graph,trade) }
        @resident = target
        note
      end

      def note
        warn "context residency: #{@resident} tokens in device memory" if ENV['CITRON_RESIDENT_LOG']
      end

      # Pair the pages of a cache with pages of the next experts in line.
      def take(entry, first, last)
        pairs = []
        while first < last && (expert = entry.queue.first)
          start, pages = expert
          n = [pages, last-first].min
          pairs << [start*@page, first*@page, n*@page]
          first += n
          n == pages ? entry.queue.shift : entry.queue[0] = [start+n, pages-n]
        end
        pairs
      end

      def shrink(target)
        @entries.each do |entry|
          undone = []
          while entry.trades.last && entry.trades.last.first >= target
            trade = entry.trades.pop.last
            entry.queue.unshift(*trade.map { |expert,_,bytes| [expert/@page, bytes/@page] })
            undone.concat(trade)
          end
          @swap.call(entry.graph,undone) unless undone.empty?
        end
        @resident = target
        @short = 0
        note
      end
    end

    # Keeps the experts that the conversation at hand uses in device memory.
    # The usage map says which experts a mixed corpus needs least; one
    # conversation needs fewer, and other ones. So the routing of the rows
    # the model decodes is counted, and every INTERVAL rows the most used
    # experts in system memory trade places with the least used ones on the
    # device, within their graph. As with Residency, where a page lives
    # changes how fast the GPU reads it and never a result.
    #
    # What the model writes says most about what it writes next. A prompt
    # says less: after a long document the answer is seldom more of the
    # document, and on a recorded session the experts of 65,000 prompt tokens
    # left more of the answer's reads in system memory than the usage map
    # alone. So a prompt, however long, counts for PROMPT rows of decoding
    # and the usage map for PRIOR rows, and both give way as rows are decoded.
    class Following
      INTERVAL = 256
      # Bytes that a rearrangement may move in each direction for INTERVAL
      # rows, and the most of them: a prompt batch earns more than a step.
      BUDGET = 512 << 20
      BUDGETS = 2
      # An expert displaces one that is in use less than half as much,
      BARGAIN = 2.0
      # and only when the rows that count routed to it a few times.
      MINIMUM = 4
      # What remains of the decoded rows' counts after a rearrangement, and
      # of the prompt's.
      DECAY = 0.8
      PROMPT_DECAY = 0.5
      # Expert reads of a layer that a prompt and the usage map count for:
      # 64 and 128 rows of eight experts.
      PROMPT = 64*8
      PRIOR = 128*8
      # Device memory that the exchanges of every graph pass through
      # (EXCHANGE_BYTES in src/compute.c).
      SCRATCH = 32 << 20
      # `host` are the page runs of experts in system memory and `queue`
      # those on the device, least used first: [page, pages, layer*experts+
      # expert]. Residency lends pages of `queue` to the attention cache and
      # returns them without the third element, which `index` restores: every
      # run of the graph by its first page.
      Entry = Struct.new(:graph, :host, :queue, :index)

      attr_reader :moved, :rearrangements

      def initialize(entries, prior, experts, page, ready: nil, &exchange)
        @entries, @experts, @page = entries, experts, page
        @exchange = exchange || ->(graph,trade) { Compute.check(Compute.exchange_ranges(graph.ctx,trade.flatten.pack('Q*'),trade.size)) }
        # Whether a graph has the few megabytes of device memory to work through.
        @ready = ready || (exchange ? ->(_graph) { true } : ->(graph) { Compute.exchange_ready(graph.ctx).zero? })
        keys = entries.flat_map { |entry| entry.index.map(&:last) }
        size = [keys.max.to_i+1, prior ? prior.size : 0].max
        @heat, @prompt = Array.new(size, 0.0), Array.new(size, 0.0)
        total = prior ? prior.sum : 0
        # The map's share of each expert, as reads of its layer.
        @prior = prior.map { |count| count*PRIOR*(size/experts).fdiv(total) } if total.positive?
        @rows = @moved = @rearrangements = 0
      end

      # The experts that a layer routed to, for one or more decoded rows.
      def note(layer, experts)
        base = layer*@experts
        experts.each { |expert| @heat[base+expert] += 1 }
      end

      # How many rows of a prompt batch a layer routed to each of its experts.
      def count(layer, rows)
        base = layer*@experts
        total = 0.0
        rows.each_with_index { |n,expert| total += (@prompt[base+expert] += n) }
        @prompted = true
        return unless total > PROMPT
        scale = PROMPT/total
        rows.size.times { |expert| @prompt[base+expert] *= scale }
      end

      # Call it with the rows of each step, after their routing was noted.
      # The batches of a prompt wait for its end (`settle: false`): each one
      # reads nearly every expert wherever it lives, so rearranging between
      # them gains nothing.
      def step(rows, settle: true)
        @rows += rows
        self.settle if settle && @rows >= INTERVAL
      end

      def settle
        rows, @rows = @rows, 0
        return if @entries.empty?
        unless @prepared
          @prepared = true
          unless @entries.all? { |entry| @ready.call(entry.graph) }
            warn 'expert following: off, the device has no memory left to work through'
            @entries = []
            return
          end
        end
        seen = @heat.zip(@prompt).map { |decoded,read| decoded+read }
        score = @prior ? seen.zip(@prior).map { |count,share| count+share } : seen
        budget = [BUDGET*[rows.fdiv(INTERVAL),BUDGETS].min/@page/@entries.size, 1].max.to_i
        started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        pages = @entries.sum { |entry| rearrange(entry, score, seen, budget) }
        # A prompt's batches stand until rows are decoded after them.
        unless @prompted
          @heat.map! { |count| count*DECAY }
          @prompt.map! { |count| count*PROMPT_DECAY }
        end
        @prompted = false
        return if pages.zero?
        @moved += pages
        @rearrangements += 1
        return unless ENV['CITRON_RESIDENT_LOG']
        warn 'expert following: %.1f MiB traded places in %.0f ms' %
          [pages*@page.fdiv(1 << 20), 1000*(Process.clock_gettime(Process::CLOCK_MONOTONIC)-started)]
      end

      private

      def key(entry, run)
        run[2] ||= begin
          i = entry.index.bsearch_index { |first,_,_| first > run[0] } || entry.index.size
          entry.index.fetch(i-1).last
        end
      end

      # Pair the most used runs in system memory with the least used on the
      # device, page for page, while the trade is a bargain. `seen` are the
      # reads of this conversation and `score` adds the usage map, which
      # orders the experts that the conversation has not reached. Returns
      # the pages that moved to the device.
      def rearrange(entry, score, seen, budget)
        hot, rest = entry.host.partition { |run| seen[key(entry,run)] >= MINIMUM }
        return 0 if hot.empty?
        hot.sort_by! { |run| -score[run[2]] }
        coldest = entry.queue.min_by { |run| score[key(entry,run)] }
        return 0 unless coldest && score[hot.first[2]] > BARGAIN*score[coldest[2]]
        cold = entry.queue.sort_by { |run| score[run[2]] }
        trade, arrived, left = [], [], []
        moved = h = c = 0
        while h < hot.size && c < cold.size && moved < budget
          up, down = hot[h], cold[c]
          break unless score[up[2]] > BARGAIN*score[down[2]]
          n = [up[1], down[1], budget-moved].min
          trade << [down[0]*@page, up[0]*@page, n*@page]
          arrived << [up[0],n,up[2]]
          left << [down[0],n,down[2]]
          moved += n
          n == up[1] ? h += 1 : hot[h] = [up[0]+n,up[1]-n,up[2]]
          n == down[1] ? c += 1 : cold[c] = [down[0]+n,down[1]-n,down[2]]
        end
        return 0 if trade.empty?
        @exchange.call(entry.graph, trade)
        entry.host = joined(rest+hot.drop(h)+left)
        # Residency takes from the front, so the least used stay there.
        entry.queue.replace(joined(cold.drop(c)+arrived).sort_by { |run| score[run[2]] })
        moved
      end

      # Runs of one expert that touch become one again.
      def joined(runs)
        runs.sort_by(&:first).each_with_object([]) do |run,list|
          last = list.last
          if last && last[2] == run[2] && last[0]+last[1] == run[0]
            list[-1] = [last[0],last[1]+run[1],last[2]]
          else
            list << run
          end
        end
      end
    end

    # How often each layer routed to each expert on a mixed corpus, written
    # by diagnostics/expert-usage. Layers are consecutive rows.
    def self.usage(layers, experts, path = ENV['CITRON_EXPERT_USAGE'] || USAGE)
      data = File.binread(path) if File.exist?(path)
      return unless data && data.bytesize == 12+4*layers*experts && data.unpack('a4L<2') == [MAGIC,layers,experts]
      data.unpack('@12L<*')
    end

    def self.write_usage(path, layers, experts, counts)
      File.binwrite(path, [MAGIC,layers,experts,*counts].pack('a4L<*'))
    end

    # Whether a plan moves enough experts to system memory for the graphs to
    # be built again with the kernels that read them fastest from there
    # (`host_experts`). Below one expert in fifty the two choices are level.
    HOST_KERNELS = 50
    # Share of the profiled routing that a wider prompt batch may move to
    # system memory. On a 9060 XT a point of it costs 2% to 3% of the decoding
    # speed, on every token of every reply, and the width gains 8% to 17% on
    # prompts of many thousand tokens only.
    WIDTH_SHARE = 0.001

    # Whether the plan of a wider prompt batch gives up more of the routing
    # than the width is worth, next to the plan of a narrower one (nil when
    # everything fits). Without a usage profile nothing says so.
    def self.dear?(wide, narrow)
      return false unless wide&.share
      wide.share-(narrow&.share || 0) > WIDTH_SHARE
    end

    def self.host_kernels?(plan, graphs)
      return false unless plan
      experts = graphs.sum { |graph| graph.expert_tensors.map { |layer,_,_,count| [layer,count] }.uniq.sum(&:last) }
      plan.experts*HOST_KERNELS > experts
    end

    # Bytes that must leave the device for these graphs to fit, given what
    # else the caller will allocate there. CITRON_HOST_EXPERTS sets the amount
    # in GiB, or keeps every expert on the device with "off".
    def self.required(graphs, extra, local)
      setting = ENV['CITRON_HOST_EXPERTS']
      return 0 if setting == 'off'
      return (Float(setting)*1024**3).ceil if setting
      graphs.sum(&:resident_arena_bytes) + graphs.first.workspace_bytes.to_i + extra + RESERVE - local
    end

    # Decide what leaves the device for these graphs to fit, given the bytes
    # that the caller will also allocate there.
    def self.plan(graphs, gpu_index: nil, extra: 0)
      local, host, page = Compute.device_memory(gpu_index)
      need = required(graphs, extra, local)
      return unless need.positive?
      need += Following::SCRATCH unless ENV['CITRON_EXPERT_FOLLOWING'] == 'off'
      assign(graphs, need, host, page)
    end

    # The context that is on the device from the start when memory is short.
    # CITRON_RESIDENT_CONTEXT sets it in tokens, or keeps every token there
    # with "all". CITRON_RESIDENT_GROWTH=off keeps it from growing.
    def self.resident_context(capacity)
      setting = ENV['CITRON_RESIDENT_CONTEXT']
      return capacity if setting == 'all'
      (setting ? Integer(setting) : RESIDENT_CONTEXT).clamp([MINIMUM_RESIDENT,capacity].min, capacity)
    end

    # Bind to system memory the attention cache of the last tokens of the
    # context, as many as `need` asks for and `resident` allows, then experts
    # in order of increasing use for what remains, and give each graph its
    # ranges. Without usage counts the highest-numbered experts of every
    # layer go first.
    def self.assign(graphs, need, host, page, counts = nil, resident: nil)
      slices = Hash.new { |hash,key| hash[key] = [] }
      graphs.each do |graph|
        graph.expert_tensors.each do |layer,base,stride,count|
          count.times { |expert| slices[[layer,expert]] << [graph,base+expert*stride,stride] }
        end
      end
      caches = graphs.flat_map { |graph| graph.respond_to?(:context_caches) ? graph.context_caches.map { |cache| [graph,*cache] } : [] }
      capacity = caches.map(&:last).min
      resident ||= resident_context(capacity) if capacity
      # An isolated slice loses up to a page at each end to whole-page binding.
      bound = ->(bytes) { [bytes-2*page,0].max }
      spare = capacity ? capacity-resident : 0
      available = slices.each_value.sum { |parts| parts.sum { |_,_,bytes| bound.call(bytes) } } +
                  caches.sum { |_,_,stride,| bound.call(spare*stride) }
      if page.zero? || need > available || need > host
        raise 'the graphs need %.3f GiB more device memory than the board has free%s' %
          [need/1024.0**3, page.zero? ? '' : ', more than can move to system memory']
      end
      ranges = Hash.new { |hash,key| hash[key] = [] }
      moved = 0
      tokens = [spare, (need+2*page*caches.size).fdiv([caches.sum { |_,_,stride,| stride },1].max).ceil].min
      if tokens.positive?
        caches.each do |graph,offset,stride,|
          ranges[graph] << [offset+(capacity-tokens)*stride,tokens*stride]
          moved += bound.call(tokens*stride)
        end
      end
      whole = ->(offset,length) { [(offset+length)/page - (offset+page-1)/page, 0].max * page }
      context_bytes = ranges.each_value.sum { |list| list.sum { |range| whole.call(*range) } }
      chosen = 0
      share = nil
      order = []
      unless slices.empty?
        layers = slices.keys.map(&:first).max+1
        experts = slices.keys.map(&:last).max+1
        counts ||= usage(layers,experts)
        order = slices.keys.sort_by { |layer,expert| [counts ? counts[layer*experts+expert] : 0, -expert, layer] }
        order.each do |key|
          break if moved >= need
          slices.fetch(key).each do |graph,offset,bytes|
            ranges[graph] << [offset,bytes]
            moved += bound.call(bytes)
          end
          chosen += 1
        end
        share = counts && order.first(chosen).sum { |layer,expert| counts[layer*experts+expert] }.fdiv(counts.sum)
      end
      bytes = ranges.sum do |graph,list|
        graph.host_ranges = merge(list)
        graph.host_ranges.sum { |range| whole.call(*range) }
      end
      # The whole pages of each expert, by graph: those in system memory, and
      # those on the device in order of increasing use.
      hosts, queues = Array.new(2) { Hash.new { |hash,graph| hash[graph] = [] }.compare_by_identity }
      order.each_with_index do |key,i|
        slices.fetch(key).each do |graph,offset,length|
          first, last = (offset+page-1)/page, (offset+length)/page
          (i < chosen ? hosts : queues)[graph] << [first,last-first,key[0]*experts+key[1]] if last > first
        end
      end
      if chosen.positive? && ENV['CITRON_EXPERT_FOLLOWING'] != 'off'
        # CITRON_EXPERT_FOLLOWING=off keeps every expert where the map put it.
        entries = hosts.keys.select { |graph| graph.respond_to?(:report_routing=) }.map do |graph|
          graph.report_routing = true
          Following::Entry.new(graph, hosts[graph], queues[graph], (hosts[graph]+queues[graph]).sort)
        end
        following = Following.new(entries, counts, experts, page) unless entries.empty?
      end
      return Plan.new(bytes, chosen, share, nil, capacity, 0, nil, following) unless tokens.positive?
      if ENV['CITRON_RESIDENT_GROWTH'] != 'off'
        # The experts that stay on the device give way to a growing context,
        # each within its own graph.
        entries = caches.group_by(&:first).map do |graph,list|
          Residency::Entry.new(graph, list.map { |_,offset,stride,| [offset,stride] }, queues[graph], [])
        end
        residency = Residency.new(entries, capacity-tokens, capacity, page)
      end
      Plan.new(bytes-context_bytes, chosen, share, capacity-tokens, capacity, context_bytes, residency, following)
    end

    def self.merge(ranges)
      ranges.sort.each_with_object([]) do |(offset,bytes),merged|
        if merged.last && merged.last.sum == offset
          merged.last[1] += bytes
        else
          merged << [offset,bytes]
        end
      end
    end

    def self.report(plan)
      return unless plan
      if plan.resident
        warn 'context offload: the first %d of %d tokens in device memory%s, the rest (%.3f GiB) in system memory' %
          [plan.resident, plan.capacity, plan.residency ? ' and more as a conversation grows' : '', plan.context_bytes/1024.0**3]
      end
      return if plan.experts.zero?
      warn 'expert offload: %d experts (%.3f GiB) in system memory%s%s' %
        [plan.experts, plan.bytes/1024.0**3, plan.share ? ', %.1f%% of profiled routing' % (100*plan.share) : ', no usage profile',
         plan.following ? ', following each conversation' : '']
    end
  end
end
