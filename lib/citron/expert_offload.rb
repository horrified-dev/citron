require_relative 'compute'

module Citron
  # A board with less memory than the graphs need keeps its least-used experts
  # in system memory. Their arena pages are bound to host allocations, so the
  # shaders address every expert as before and read the cold ones over the bus.
  module ExpertOffload
    # Device memory left to the desktop and to driver allocations.
    RESERVE = 384 << 20
    MAGIC = 'CXU1'
    USAGE = File.expand_path('qwen4-expert-usage.bin', __dir__)

    Plan = Struct.new(:bytes, :experts, :share)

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

    # Choose experts in order of increasing use until enough bytes are bound
    # to system memory, and give each graph its ranges. Without usage counts
    # the highest-numbered experts of every layer go first.
    def self.assign(graphs, need, host, page, counts = nil)
      slices = Hash.new { |hash,key| hash[key] = [] }
      graphs.each do |graph|
        graph.expert_tensors.each do |layer,base,stride,count|
          count.times { |expert| slices[[layer,expert]] << [graph,base+expert*stride,stride] }
        end
      end
      # An isolated slice loses up to a page at each end to whole-page binding.
      bound = ->(bytes) { [bytes-2*page,0].max }
      available = slices.each_value.sum { |parts| parts.sum { |_,_,bytes| bound.call(bytes) } }
      if page.zero? || need > available || need > host
        raise 'the graphs need %.3f GiB more device memory than the board has free%s' %
          [need/1024.0**3, page.zero? ? '' : ', more than expert offload can move to system memory']
      end
      layers = slices.keys.map(&:first).max+1
      experts = slices.keys.map(&:last).max+1
      counts ||= usage(layers,experts)
      order = slices.keys.sort_by { |layer,expert| [counts ? counts[layer*experts+expert] : 0, -expert, layer] }
      ranges = Hash.new { |hash,key| hash[key] = [] }
      moved = chosen = 0
      order.each do |key|
        break if moved >= need
        slices.fetch(key).each do |graph,offset,bytes|
          ranges[graph] << [offset,bytes]
          moved += bound.call(bytes)
        end
        chosen += 1
      end
      bytes = ranges.sum do |graph,list|
        graph.host_ranges = merge(list)
        graph.host_ranges.sum { |offset,length| [(offset+length)/page - (offset+page-1)/page, 0].max * page }
      end
      share = counts && order.first(chosen).sum { |layer,expert| counts[layer*experts+expert] }.fdiv(counts.sum)
      Plan.new(bytes, chosen, share)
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
      warn 'expert offload: %d experts (%.3f GiB) in system memory%s' %
        [plan.experts, plan.bytes/1024.0**3, plan.share ? ', %.1f%% of profiled routing' % (100*plan.share) : ', no usage profile']
    end
  end
end
