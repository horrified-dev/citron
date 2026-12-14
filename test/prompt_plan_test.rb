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

  # A known length keeps one schedule for the aligned part of its remainder.
  def test_a_known_length_records_its_own_remainder
    assert_equal [[768,20],[32,14],[18,21]], Graph.tail_modes(2048, 6962)
    assert_equal [[32,14]], Graph.tail_modes(512, 1056)
  end
end
