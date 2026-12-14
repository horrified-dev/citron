require 'minitest/autorun'
require 'tmpdir'
require_relative '../lib/citron/expert_offload'

class ExpertOffloadTest < Minitest::Test
  PAGE = 4096
  STRIDE = 10*PAGE
  Group = Struct.new(:expert_tensors, :host_ranges)

  # Two layers of four experts. The second layer's tensors start off a page.
  def groups
    [Group.new([[0,8*PAGE,STRIDE,4],[0,64*PAGE,STRIDE,4]]), Group.new([[1,100,STRIDE,4]])]
  end

  def test_least_used_experts_move_first
    first, second = graphs = groups
    counts = [9,0,1,7, 0,5,5,2]
    plan = Citron::ExpertOffload.assign(graphs, 3*(STRIDE-2*PAGE), 1 << 40, PAGE, counts)
    # Layer 0 expert 1 holds two tensors; layer 1 expert 0 completes the amount.
    assert_equal 2, plan.experts
    assert_equal [[8*PAGE+STRIDE,STRIDE],[64*PAGE+STRIDE,STRIDE]], first.host_ranges
    assert_equal [[100,STRIDE]], second.host_ranges
    # The unaligned slice binds only the whole pages inside it.
    assert_equal 2*STRIDE + STRIDE-PAGE, plan.bytes
    assert_in_delta 0.0, plan.share
  end

  def test_adjacent_experts_merge_into_one_range
    first, = graphs = groups
    counts = [9,0,0,7, 9,9,9,9]
    Citron::ExpertOffload.assign(graphs, 4*(STRIDE-2*PAGE), 1 << 40, PAGE, counts)
    assert_equal [[8*PAGE+STRIDE,2*STRIDE],[64*PAGE+STRIDE,2*STRIDE]], first.host_ranges
  end

  def test_without_counts_the_last_experts_of_each_layer_move
    first, second = graphs = groups
    Citron::ExpertOffload.assign(graphs, 3*(STRIDE-2*PAGE), 1 << 40, PAGE, Array.new(8,0))
    assert_equal [[8*PAGE+3*STRIDE,STRIDE],[64*PAGE+3*STRIDE,STRIDE]], first.host_ranges
    assert_equal [[100+3*STRIDE,STRIDE]], second.host_ranges
  end

  def test_refuses_more_than_the_experts_or_the_host_hold
    assert_raises(RuntimeError) { Citron::ExpertOffload.assign(groups, 1 << 30, 1 << 40, PAGE, Array.new(8,0)) }
    assert_raises(RuntimeError) { Citron::ExpertOffload.assign(groups, STRIDE, STRIDE-1, PAGE, Array.new(8,0)) }
    assert_raises(RuntimeError) { Citron::ExpertOffload.assign(groups, STRIDE, 1 << 40, 0, Array.new(8,0)) }
  end

  Cached = Struct.new(:expert_tensors, :context_caches, :host_ranges)

  # Four experts and one cache of 100 tokens, a page per token.
  def cached = Cached.new([[0,8*PAGE,STRIDE,4]], [[200*PAGE,PAGE,100]])

  def test_context_beyond_the_resident_tokens_moves_before_any_expert
    graph = cached
    plan = Citron::ExpertOffload.assign([graph], 10*PAGE, 1 << 40, PAGE, [1,1,1,1], resident: 60)
    # Twelve tokens cover the amount and the page lost at each end.
    assert_equal [[288*PAGE,12*PAGE]], graph.host_ranges
    assert_equal [0, 0, 88, 100, 12*PAGE], [plan.experts, plan.bytes, plan.resident, plan.capacity, plan.context_bytes]
  end

  def test_experts_move_once_the_resident_context_is_reached
    graph = cached
    plan = Citron::ExpertOffload.assign([graph], 45*PAGE, 1 << 40, PAGE, [5,1,5,5], resident: 60)
    assert_equal [[8*PAGE+STRIDE,STRIDE],[260*PAGE,40*PAGE]], graph.host_ranges
    assert_equal [1, STRIDE, 60, 40*PAGE], [plan.experts, plan.bytes, plan.resident, plan.context_bytes]
  end

  def test_a_fully_resident_context_leaves_the_plan_to_the_experts
    graph = cached
    plan = Citron::ExpertOffload.assign([graph], 6*PAGE, 1 << 40, PAGE, [5,1,5,5], resident: 100)
    assert_equal [[8*PAGE+STRIDE,STRIDE]], graph.host_ranges
    assert_nil plan.resident
    assert_equal 0, plan.context_bytes
  end

  # Two graphs. The first has two caches of a page per token from pages
  # 1000 and 2000, the second one cache from page 3000 that starts off a page.
  def residency(resident = 16_384, capacity = 65_536)
    swaps = []
    step = Citron::ExpertOffload::Residency::STEP
    entries = [
      Citron::ExpertOffload::Residency::Entry.new(:a, [[1000*PAGE,PAGE],[2000*PAGE,PAGE]], [[10,step+5],[90_000,1 << 20]], []),
      Citron::ExpertOffload::Residency::Entry.new(:b, [[3000*PAGE+100,PAGE]], [[20,1 << 20]], [])
    ]
    [Citron::ExpertOffload::Residency.new(entries, resident, capacity, PAGE) { |graph,trade| swaps << [graph,trade] }, swaps, entries]
  end

  def test_a_growing_conversation_trades_cache_pages_for_expert_pages
    keeper, swaps, entries = residency
    step = Citron::ExpertOffload::Residency::STEP
    keeper.reach(step)
    assert_empty swaps
    keeper.reach(step+1)
    assert_equal 2*step, keeper.resident
    # Each cache page pairs with a page of the next expert in line.
    assert_equal [[:a,[[10*PAGE,(1000+step)*PAGE,step*PAGE],
                       [(10+step)*PAGE,(2000+step)*PAGE,5*PAGE],[90_000*PAGE,(2000+step+5)*PAGE,(step-5)*PAGE]]],
                  [:b,[[20*PAGE,(3000+step+1)*PAGE,step*PAGE]]]], swaps
    assert_equal [[90_000+step-5,(1 << 20)-(step-5)]], entries.first.queue
  end

  def test_a_long_prompt_grows_once_and_stops_at_the_capacity
    keeper, swaps, = residency
    keeper.reach(60_000)
    assert_equal 65_536, keeper.resident
    assert_equal %i[a b], swaps.map(&:first)
    # The last page of the off-page cache is partial and never moves.
    assert_equal 3*16_384-1, swaps.last.last.sum(&:last)/PAGE
    keeper.reach(65_536)
    assert_equal 2, swaps.size
  end

  def test_shorter_prompts_return_the_pages_after_a_few_in_a_row
    keeper, swaps, entries = residency
    before = entries.map { |entry| entry.queue.map(&:dup) }
    keeper.reach(50_000)
    grown = swaps.dup
    2.times { keeper.reach(100, prompt: true) }
    # A prompt that needs it all starts the count again.
    keeper.reach(60_000, prompt: true)
    2.times { keeper.reach(100, prompt: true) }
    keeper.reach(100)
    assert_equal grown, swaps
    keeper.reach(100, prompt: true)
    assert_equal 16_384, keeper.resident
    # The same trades in reverse order bring every expert page back.
    assert_equal grown.map { |graph,trade| [graph,trade.sort] },
                 swaps.drop(2).map { |graph,trade| [graph,trade.sort] }
    assert_equal before.map { |queue| queue.sum(&:last) }, entries.map { |entry| entry.queue.sum(&:last) }
    assert_equal before.map { |queue| queue.first.first }, entries.map { |entry| entry.queue.first.first }
    assert entries.all? { |entry| entry.trades.empty? }
  end

  def test_a_partial_shrink_keeps_what_the_prompt_needs
    keeper, swaps, = residency
    keeper.reach(60_000)
    3.times { keeper.reach(30_000, prompt: true) }
    assert_equal 32_768, keeper.resident
    assert_equal 2*16_384, swaps.drop(2).first.last.sum(&:last)/PAGE/2
  end

  def test_an_empty_queue_leaves_the_rest_of_the_cache_where_it_is
    swaps = []
    entry = Citron::ExpertOffload::Residency::Entry.new(:a, [[0,PAGE]], [[50_000,10]], [])
    keeper = Citron::ExpertOffload::Residency.new([entry], 16_384, 65_536, PAGE) { |graph,trade| swaps << trade }
    keeper.reach(65_536)
    assert_equal [[[50_000*PAGE,16_384*PAGE,10*PAGE]]], swaps
    assert_equal 65_536, keeper.resident
  end

  def test_the_plan_queues_the_experts_that_stay_on_the_device
    graph = cached
    plan = Citron::ExpertOffload.assign([graph], 45*PAGE, 1 << 40, PAGE, [5,1,4,3], resident: 60)
    entry = plan.residency.instance_variable_get(:@entries).first
    assert_equal [[200*PAGE,PAGE]], entry.caches
    # Expert 1 left with the plan. Experts 3, 2 and 0 follow in that order.
    assert_equal [[8+30,10],[8+20,10],[8,10]], entry.queue
    assert_equal 60, plan.residency.resident
  end

  def test_resident_context_setting
    before = ENV.delete('CITRON_RESIDENT_CONTEXT')
    assert_equal 32_768, Citron::ExpertOffload.resident_context(262_144)
    assert_equal 16_384, Citron::ExpertOffload.resident_context(16_384)
    assert_equal 4096, Citron::ExpertOffload.resident_context(4096)
    ENV['CITRON_RESIDENT_CONTEXT'] = 'all'
    assert_equal 262_144, Citron::ExpertOffload.resident_context(262_144)
    ENV['CITRON_RESIDENT_CONTEXT'] = '65536'
    assert_equal 65_536, Citron::ExpertOffload.resident_context(262_144)
    ENV['CITRON_RESIDENT_CONTEXT'] = '100'
    assert_equal 8192, Citron::ExpertOffload.resident_context(262_144)
  ensure
    before ? ENV['CITRON_RESIDENT_CONTEXT'] = before : ENV.delete('CITRON_RESIDENT_CONTEXT')
  end

  def test_usage_file_round_trip
    path = File.join(Dir.mktmpdir, 'usage.bin')
    Citron::ExpertOffload.write_usage(path, 2, 4, (1..8).to_a)
    assert_equal (1..8).to_a, Citron::ExpertOffload.usage(2, 4, path)
    assert_nil Citron::ExpertOffload.usage(2, 8, path)
    assert_nil Citron::ExpertOffload.usage(2, 4, path+'.missing')
  end
end
