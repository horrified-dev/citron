# frozen_string_literal: true

require 'minitest/autorun'
require 'citron'

class PromptPlanTest < Minitest::Test
  Graph = Citron::Qwen4PromptGraph
  Verifier = Citron::Qwen4VerifierGraph

  # A prompt of unknown length leaves a remainder that is read in at most
  # one batch of each width, widest first, before single rows.
  def test_the_remainder_of_a_prompt_is_read_in_descending_widths
    assert_equal [1024,512,256,128,64,32,16], Graph.tail_modes(2048).map(&:first)
    assert_equal [256,128,64,32,16], Graph.tail_modes(512).map(&:first)
    assert_equal [16], Graph.tail_modes(32).map(&:first)
    assert_empty Graph.tail_modes(8)
  end

  def test_no_remainder_needs_more_than_fifteen_single_rows
    widths = Graph.tail_modes(2048).map(&:first)
    (1...2048).each do |rows|
      batches = 0
      widths.each { |width| (batches += 1; rows -= width) while rows >= width }
      assert_operator rows, :<, 16
      assert_operator batches, :<=, widths.size
    end
  end

  # Each schedule has a slot of its own among the recorded command buffers.
  def test_the_widths_have_slots_that_nothing_else_records
    taken = Verifier::WIDTH_MODES.values + Verifier::COMMIT_MODES.values +
            [1, Verifier::SAVE, Verifier::RESTORE, Verifier::PROMPT_FEATURES, Citron::Compute::SAVE_STATE, Citron::Compute::LOAD_STATE, 21]
    modes = Graph.tail_modes(8192).map(&:last)
    assert_equal modes, modes.uniq
    assert_empty modes & taken
    slots = File.read(File.expand_path('../src/compute.c', __dir__))[/#define EXTRA_COMMANDS (\d+)/, 1].to_i
    modes.each { |mode| assert_operator mode-2, :<, slots }
  end

  WIDTHS = [[2048,1]]+Graph.tail_modes(2048)+[[1,0]]

  # Every plan reads each row once, in batches no wider than their schedule.
  def test_a_plan_reads_every_row_once
    [true,false].each do |padding|
      (0..4200).step(7) do |tokens|
        plan = Graph.read_plan(tokens,WIDTHS,padding:padding)
        assert_equal tokens, plan.sum(&:last)
        plan.each { |width,mode,rows| assert_includes WIDTHS, [width,mode]; assert_operator rows, :<=, width }
      end
    end
  end

  # Without padding, a remainder is read in at most one batch of each width.
  def test_an_exact_plan_fills_every_batch
    plan = Graph.read_plan(2048*2+447,WIDTHS,padding:false)
    assert_equal [2048,2048,256,128,32,16]+[1]*15, plan.map(&:first)
    assert(plan.all? { |width,_,rows| rows == width })
  end

  # Only the last batch may be padded, and only one whose kernels take padding.
  def test_only_the_last_batch_of_a_plan_is_padded
    (1..2047).each do |tokens|
      plan = Graph.read_plan(tokens,WIDTHS)
      *filled, last = plan
      assert(filled.all? { |width,_,rows| rows == width })
      next if last[2] == last[0]
      assert_operator last[0], :>=, Graph::PADDED_WIDTH
      assert_operator last[2], :>=, Graph::PADDED_ROWS
    end
  end

  def test_a_remainder_takes_one_padded_batch_when_that_is_cheapest
    assert_equal [[512,20,447]], Graph.read_plan(447,WIDTHS)
    assert_equal [[1024,25,747]], Graph.read_plan(747,WIDTHS)
    assert_equal [[2048,1,1700]], Graph.read_plan(1700,WIDTHS)
    assert_equal [[2048,1,2048],[512,20,300]], Graph.read_plan(2348,WIDTHS)
    # A few rows are cheaper one by one than in a batch of 64.
    assert_equal [[1,0,1]]*5, Graph.read_plan(5,WIDTHS)
  end

  # What a batch of 4,096 leaves is read with one of 2,048 when it fills
  # one, or in a padded batch of 4,096 when that costs less than its parts.
  def test_a_wide_batch_leaves_a_remainder_for_the_next_width
    wide = [[4096,1]]+Graph.tail_modes(4096)+[[1,0]]
    assert_equal [2048,1024,512,256,128,64,32,16], Graph.tail_modes(4096).map(&:first)
    assert_equal [[4096,1,4096],[2048,30,2048],[1024,25,952]], Graph.read_plan(4096+3000,wide)
    assert_equal [[4096,1,3500]], Graph.read_plan(3500,wide)
    assert_equal [[2048,30,1700]], Graph.read_plan(1700,wide)
  end

  # No plan costs more with padding than without.
  def test_padding_never_costs_more
    cost = ->(plan) { plan.sum { |width,_,_| Graph.batch_cost(width) } }
    (1..2047).each do |tokens|
      assert_operator cost.(Graph.read_plan(tokens,WIDTHS)), :<=, cost.(Graph.read_plan(tokens,WIDTHS,padding:false))
    end
  end

  # Widths that were not measured cost between their neighbours.
  def test_the_cost_of_a_batch_grows_with_its_width
    widths = [1,2,8,16,18,32,48,64,128,384,512,1024,2048,4096,8192]
    costs = widths.map { |width| Graph.batch_cost(width) }
    assert_equal costs.sort, costs
    assert_equal 386, Graph.batch_cost(512)
  end

  # A known length keeps one schedule for the aligned part of its remainder.
  def test_a_known_length_records_its_own_remainder
    assert_equal [[768,20],[32,14],[18,21]], Graph.tail_modes(2048, 6962)
    assert_equal [[32,14]], Graph.tail_modes(512, 1056)
  end
end
