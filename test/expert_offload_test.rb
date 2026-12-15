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
  def residency(resident = Citron::ExpertOffload::Residency::STEP, capacity = 65_536)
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
    assert_equal 65_536-Citron::ExpertOffload::Residency::STEP-1, swaps.last.last.sum(&:last)/PAGE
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
    keeper.reach(50_000, prompt: true)
    2.times { keeper.reach(100, prompt: true) }
    keeper.reach(100)
    assert_equal grown, swaps
    keeper.reach(100, prompt: true)
    assert_equal Citron::ExpertOffload::Residency::STEP, keeper.resident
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
    # Expert 1 left with the plan. Experts 3, 2 and 0 follow in that order,
    # each with its number.
    assert_equal [[8+30,10,3],[8+20,10,2],[8,10,0]], entry.queue
    assert_equal 60, plan.residency.resident
  end

  Following = Citron::ExpertOffload::Following

  # One layer of four experts of ten pages: 0 and 1 in system memory, 2 and
  # 3 on the device, and the usage map prefers them in that order. The map
  # counts for `weight` reads of the layer, which is ten rows of these tests.
  def following(prior: [1,2,3,4], host: [[8,10,0],[18,10,1]], queue: [[28,10,2],[38,10,3]], index: (host+queue).sort, weight: 10, **options)
    trades = []
    entry = Following::Entry.new(:a, host, queue, index)
    keeper = stub_const(Following, :PRIOR, weight) do
      Following.new([entry], prior, 4, PAGE, **options) { |graph,trade| trades << trade }
    end
    [keeper, entry, trades]
  end

  def decode(keeper, rows, experts)
    rows.times do
      keeper.note(0, experts)
      keeper.step(1)
    end
  end

  def test_an_expert_in_use_trades_places_with_the_least_used_on_the_device
    keeper, entry, trades = following
    decode(keeper, Following::INTERVAL, [0,0,3,3])
    # Expert 0 comes to the device and expert 2, unused, leaves it.
    assert_equal [[[28*PAGE,8*PAGE,10*PAGE]]], trades
    assert_equal [[18,10,1],[28,10,2]], entry.host
    assert_equal [[8,10,0],[38,10,3]].sort, entry.queue.sort
    assert_equal 10, keeper.moved
    assert_equal 1, keeper.rearrangements
  end

  def test_nothing_moves_before_the_interval_or_without_a_bargain
    keeper, _, trades = following
    decode(keeper, Following::INTERVAL-1, [0,0,3,3])
    assert_empty trades
    # Experts 1 and 2 are in use alike: no trade is worth its transfer.
    keeper, _, trades = following
    decode(keeper, Following::INTERVAL, [1,2,3,3])
    assert_empty trades
    # An expert the rows reached only a few times stays where it is.
    keeper, _, trades = following
    decode(keeper, Following::INTERVAL-3, [3])
    decode(keeper, 3, [0])
    assert_empty trades
  end

  def test_the_usage_map_orders_the_experts_that_the_rows_did_not_reach
    keeper, entry, trades = following(prior: [1,2,9,3], queue: [[28,10,2],[38,10,3]])
    decode(keeper, Following::INTERVAL, [0])
    # Neither expert on the device was used; the map's favourite stays.
    assert_equal [[[38*PAGE,8*PAGE,10*PAGE]]], trades
    assert_equal [[8,10,0],[28,10,2]].sort, entry.queue.sort
  end

  def test_a_rearrangement_moves_no_more_than_its_budget
    stub_const(Following, :BUDGET, 4*PAGE) do
      keeper, entry, trades = following
      decode(keeper, Following::INTERVAL, [0,0,0,1])
      assert_equal [[[28*PAGE,8*PAGE,4*PAGE]]], trades
      # The rest of expert 0 follows with the next rows.
      assert_equal [[12,6,0],[18,10,1],[28,4,2]], entry.host
      decode(keeper, Following::INTERVAL, [0,0,0,1])
      assert_equal [[32*PAGE,12*PAGE,4*PAGE]], trades.last
    end
  end

  def test_runs_of_unequal_length_pair_page_for_page
    keeper, entry, trades = following(host: [[8,14,0]], queue: [[28,10,2],[38,10,3]], prior: [1,2,3,4])
    decode(keeper, Following::INTERVAL, [0])
    assert_equal [[[28*PAGE,8*PAGE,10*PAGE],[38*PAGE,18*PAGE,4*PAGE]]], trades
    assert_equal [[28,10,2],[38,4,3]], entry.host
    assert_equal [[8,14,0],[42,6,3]].sort, entry.queue.sort
  end

  def test_pages_that_the_context_returned_are_known_by_their_place
    # Residency hands pages back as [page, pages], without the expert.
    keeper, entry, trades = following(queue: [[30,8],[28,2],[38,10,3]], index: [[8,10,0],[18,10,1],[28,10,2],[38,10,3]])
    decode(keeper, Following::INTERVAL, [0,0,3,3])
    assert_equal 10*PAGE, trades.flatten(1).sum(&:last)
    assert_equal [[18,10,1],[28,10,2]], entry.host
  end

  def test_use_that_stops_fades
    keeper, entry, trades = following
    decode(keeper, Following::INTERVAL, [0,0,3,3])
    # The conversation turns to experts 1 and 2: 0 and 3 give way in time.
    8.times { decode(keeper, Following::INTERVAL, [1,1,2,2]) }
    assert_equal [1,2], entry.queue.map(&:last).uniq.sort
    assert_equal [0,3], entry.host.map(&:last).uniq.sort
    assert_operator trades.size, :>=, 2
  end

  def test_a_prompt_counts_for_a_few_rows_however_long_it_is
    stub_const(Following, :BUDGET, 10*PAGE) do
      keeper, entry, trades = following
      # Two batches of 2,048 rows that all routed to expert 0: nothing
      # moves until the prompt has been read,
      2.times { keeper.count(0, [16_384,0,0,0]); keeper.step(2048, settle: false) }
      assert_empty trades
      keeper.step(0)
      assert_equal [[[28*PAGE,8*PAGE,10*PAGE]]], trades
      # and then fewer decoded rows than that, on expert 1: it is next,
      decode(keeper, Following::INTERVAL, [1,1,1,1])
      assert_equal [[38*PAGE,18*PAGE,10*PAGE]], trades.last
      # and as rows are decoded the prompt gives way, which returns expert 3.
      3.times { decode(keeper, Following::INTERVAL, [1,1,3,3]) }
      assert_equal [1,3], entry.queue.map(&:last).uniq.sort
    end
  end

  def test_the_usage_map_counts_for_a_number_of_rows
    # At its real weight the map outweighs a few rows on an expert it rates low
    keeper, _, trades = following(weight: Following::PRIOR)
    decode(keeper, Following::INTERVAL, [0])
    assert_empty trades
    # until the rows are many.
    decode(keeper, Following::INTERVAL, [0,0,0,0])
    assert_equal [[[28*PAGE,8*PAGE,10*PAGE]]], trades
  end

  def test_a_device_without_memory_to_work_through_turns_it_off
    keeper, _, trades = following(ready: ->(_graph) { false })
    _, err = capture_io { decode(keeper, 2*Following::INTERVAL, [0,0,3,3]) }
    assert_empty trades
    assert_equal 1, err.scan('expert following: off').size
  end

  # Kernels that suit experts in system memory are worth building the
  # graphs again for once more than one expert in fifty lives there.
  def test_enough_experts_in_system_memory_call_for_their_kernels
    graphs = [Group.new([[0,0,400*PAGE,256],[0,PAGE<<20,400*PAGE,256],[1,PAGE<<21,400*PAGE,256]], nil)]
    plan = ->(experts) { Citron::ExpertOffload::Plan.new(0, experts) }
    refute Citron::ExpertOffload.host_kernels?(nil, graphs)
    refute Citron::ExpertOffload.host_kernels?(plan.call(10), graphs)
    assert Citron::ExpertOffload.host_kernels?(plan.call(11), graphs)
  end

  def test_the_plan_follows_graphs_that_report_their_routing
    reporting = Struct.new(:expert_tensors, :host_ranges, :report_routing)
    graph = reporting.new([[0,8*PAGE,STRIDE,4]])
    plan = Citron::ExpertOffload.assign([graph], 8*PAGE, 1 << 40, PAGE, [5,1,4,3])
    assert graph.report_routing
    entry = plan.following.instance_variable_get(:@entries).first
    assert_equal [[18,10,1]], entry.host
    assert_equal [[38,10,3],[28,10,2],[8,10,0]], entry.queue
    # Other graphs keep the map's choice.
    plain = groups
    assert_nil Citron::ExpertOffload.assign(plain, 3*(STRIDE-2*PAGE), 1 << 40, PAGE, [9,0,1,7, 0,5,5,2]).following
  end

  def test_following_can_be_turned_off
    reporting = Struct.new(:expert_tensors, :host_ranges, :report_routing)
    graph = reporting.new([[0,8*PAGE,STRIDE,4]])
    ENV['CITRON_EXPERT_FOLLOWING'] = 'off'
    assert_nil Citron::ExpertOffload.assign([graph], 10*PAGE, 1 << 40, PAGE, [5,1,4,3]).following
    refute graph.report_routing
  ensure
    ENV.delete('CITRON_EXPERT_FOLLOWING')
  end

  def stub_const(owner, name, value)
    old = owner.const_get(name)
    owner.send(:remove_const, name)
    owner.const_set(name, value)
    yield
  ensure
    owner.send(:remove_const, name)
    owner.const_set(name, old)
  end

  def test_resident_context_setting
    before = ENV.delete('CITRON_RESIDENT_CONTEXT')
    assert_equal 8192, Citron::ExpertOffload.resident_context(262_144)
    assert_equal 4096, Citron::ExpertOffload.resident_context(4096)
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

  def test_a_wider_prompt_batch_is_dear_when_it_moves_routing_off_the_board
    plan = ->(share) { Citron::ExpertOffload::Plan.new(0, 0, share) }
    limit = Citron::ExpertOffload::WIDTH_SHARE
    assert Citron::ExpertOffload.dear?(plan.(0.156), plan.(0.143))
    assert Citron::ExpertOffload.dear?(plan.(0.008), plan.(0.004))
    refute Citron::ExpertOffload.dear?(plan.(0.0004), plan.(0.0001))
    refute Citron::ExpertOffload.dear?(plan.(0.1+limit/2), plan.(0.1))
    # A board that holds everything at the narrower width has no plan there.
    assert Citron::ExpertOffload.dear?(plan.(2*limit), nil)
    refute Citron::ExpertOffload.dear?(plan.(limit/2), nil)
    # Nothing in system memory, or no usage profile to weigh it with.
    refute Citron::ExpertOffload.dear?(nil, nil)
    refute Citron::ExpertOffload.dear?(plan.(nil), plan.(nil))
  end

end
