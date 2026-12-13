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

  def test_usage_file_round_trip
    path = File.join(Dir.mktmpdir, 'usage.bin')
    Citron::ExpertOffload.write_usage(path, 2, 4, (1..8).to_a)
    assert_equal (1..8).to_a, Citron::ExpertOffload.usage(2, 4, path)
    assert_nil Citron::ExpertOffload.usage(2, 8, path)
    assert_nil Citron::ExpertOffload.usage(2, 4, path+'.missing')
  end
end
