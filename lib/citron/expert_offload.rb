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
    RESIDENT_CONTEXT = 32_768
    MINIMUM_RESIDENT = 8192
    MAGIC = 'CXU1'
    USAGE = File.expand_path('qwen4-expert-usage.bin', __dir__)

    # `resident` is the context kept on the device at first, nil when all of
    # it is. `residency` then moves more of it there as a conversation grows.
    Plan = Struct.new(:bytes, :experts, :share, :resident, :capacity, :context_bytes, :residency)

    # Keeps the attention cache of the tokens in use in device memory. When a
    # conversation outgrows the resident part, pages of its cache trade places
    # with pages of the least-used experts still on the device, and they
    # trade back once shorter conversations follow. Where a page lives never
    # changes a result, only how fast the GPU reads it.
    class Residency
      STEP = 16_384
      # Prompts in a row that must fit a smaller part before it shrinks.
      PATIENCE = 3
      # `caches` are [byte offset, bytes per token] and `queue` the pages of
      # the experts still on the device, least used first, as [page, pages].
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
      assign(graphs, need, host, page) if need.positive?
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
      return Plan.new(bytes, chosen, share, nil, capacity, 0) unless tokens.positive?
      if ENV['CITRON_RESIDENT_GROWTH'] != 'off'
        # The experts that stay on the device give way to a growing context,
        # each within its own graph.
        queues = Hash.new { |hash,graph| hash[graph] = [] }
        order.drop(chosen).each do |key|
          slices.fetch(key).each do |graph,offset,length|
            first, last = (offset+page-1)/page, (offset+length)/page
            queues[graph] << [first,last-first] if last > first
          end
        end
        entries = caches.group_by(&:first).map do |graph,list|
          Residency::Entry.new(graph, list.map { |_,offset,stride,| [offset,stride] }, queues[graph], [])
        end
        residency = Residency.new(entries, capacity-tokens, capacity, page)
      end
      Plan.new(bytes-context_bytes, chosen, share, capacity-tokens, capacity, context_bytes, residency)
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
      warn 'expert offload: %d experts (%.3f GiB) in system memory%s' %
        [plan.experts, plan.bytes/1024.0**3, plan.share ? ', %.1f%% of profiled routing' % (100*plan.share) : ', no usage profile']
    end
  end
end
