# frozen_string_literal: true

require 'minitest/autorun'
require 'citron/prompt_lookup'

class PromptLookupTest < Minitest::Test
  Lookup = Citron::PromptLookup

  def test_nothing_is_drafted_until_the_reply_repeats_three_tokens
    lookup = Lookup.new([1,2,3,4,5,6,7,8])
    assert_nil lookup.propose(7)
    [9,2,3].each { |id| lookup.push(id) }
    assert_nil lookup.propose(7)
    lookup.push(4)
    assert_equal [5,6,7,8,9,2,3], lookup.propose(7)
  end

  def test_the_longest_passage_wins_and_then_the_most_recent
    # The first passage shares four tokens with the end, the second three.
    lookup = Lookup.new([7,1,2,3,40, 8,1,2,3,50, 7,1,2,3])
    assert_equal [4,4], lookup.match
    assert_equal [40], lookup.propose(1)
    # Both share three.
    lookup = Lookup.new([9,1,2,3,40, 8,1,2,3,50, 7,1,2,3])
    assert_equal [9,3], lookup.match
    assert_equal [50], lookup.propose(1)
  end

  def test_a_draft_ends_before_a_token_that_may_not_be_drafted
    lookup = Lookup.new([1,2,3,4,99,5, 1,2,3]) { |id| id == 99 }
    assert_equal [4], lookup.propose(7)
    lookup = Lookup.new([1,2,3,99,5, 1,2,3]) { |id| id == 99 }
    assert_nil lookup.propose(7)
  end

  def test_the_next_request_of_a_conversation_keeps_the_index
    lookup = Lookup.new([1,2,3,4,5])
    [6,7].each { |id| lookup.push(id) }
    assert_same lookup, lookup.continue([1,2,3,4,5,6,7,8,1,2,3])
    assert_equal 11, lookup.size
    assert_equal [4,5,6,7], lookup.propose(4)
    # Another conversation, or a reply that the client changed, starts anew.
    assert_nil lookup.continue([1,2,3,4,5,9,9])
    assert_nil lookup.continue([1,2,3])
  end

  def test_a_run_of_one_token_goes_on
    lookup = Lookup.new([5,5,5,5])
    assert_equal [5], lookup.propose(7)
  end

  def test_large_ids_only_collide
    slot = (1 << 18)+2
    lookup = Lookup.new([slot,1,2,7, 2,1,2])
    assert_nil lookup.match
  end

  # A class of match drafts while its tokens a second are no worse than the
  # drafter's, and is tried again now and then.
  def test_a_class_that_does_not_pay_sits_out
    ids = [1,2,3,4,5,6,7,8, 1,2,3]
    lookup = Lookup.new(ids)
    lookup.observe_drafter(3,0.030)
    # Short matches are credited with one accepted token: 2 tokens a round against 4.
    assert_nil lookup.propose(7)
    long = Lookup.new((1..20).to_a+(1..12).to_a)
    long.observe_drafter(3,0.030)
    assert_equal (13..19).to_a, long.propose(7)
    8.times { long.observe(0,7,0.030); long.propose(7) }
    assert_nil long.propose(7)
    drafted = Lookup::RETRY.times.count { long.propose(7) }
    assert_equal 1, drafted
  end

  def test_rounds_that_are_accepted_keep_a_class_drafting
    lookup = Lookup.new((1..20).to_a+(1..4).to_a)
    lookup.observe_drafter(2,0.030)
    # Four shared tokens are a short match, which waits for its trial.
    assert_nil lookup.propose(7)
    trials = (Lookup::RETRY-1).times.filter_map { lookup.propose(7) }
    assert_equal [(5..11).to_a], trials
    6.times { lookup.observe(7,7,0.028) }
    assert_equal (5..11).to_a, lookup.propose(7)
    assert_equal [6,42,42], [lookup.rounds,lookup.proposed,lookup.accepted]
  end
end
